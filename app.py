"""Two-worker circuit-breaker gateway for artifact metadata lookups.

Architecture
------------
* FastAPI/uvicorn runs two worker processes.  Each worker has its own asyncio
  event loop, so a slow upstream query never blocks another query.
* Breaker state lives in SQLite (WAL mode, ``BEGIN IMMEDIATE`` for writes), so
  it is shared by both workers and survives restarts.
* Every upstream call is bounded to ``REQUEST_TIMEOUT`` seconds end-to-end.
* A breaker failure is a connect failure, a timeout, or a 5xx response.  Any
  other completed response (2xx/3xx/4xx) resets the failure counter.

Breaker semantics (per artifact name)
-------------------------------------
* CLOSED: calls pass through.  Failures are counted in completion order.  The
  third consecutive failure opens the circuit; a healthy response resets to 0.
* OPEN: every request is answered locally with 503; the upstream is not
  contacted.  After ``COOLDOWN`` seconds the first caller atomically becomes
  the single HALF_OPEN probe; everybody else is still rejected.
* A failed/timed-out probe re-opens the breaker with a fresh cooldown.
* A probe that crashes or silently disappears releases the probe slot after a
  lease, so a new probe can eventually run.
* Results carry the epoch observed at admission.  When the breaker has tripped
  since then the result is stale: a slow success that started before the trip
  can neither reset the counter nor close the circuit.
* Probe results carry the probe generation.  A late result from an older probe
  generation is discarded, so it cannot overwrite a newer verdict.

Quarantine (artifact isolation)
-------------------------------
* An operator can quarantine an artifact with a reason.  Quarantine records
  live in the same SQLite database, so they are shared by both workers and
  survive restarts.
* Quarantine is checked *before* breaker admission.  A new query for a
  quarantined artifact is answered locally with 423 and the reason; it never
  contacts the upstream and never elects/consumes a recovery probe.
* Each admission snapshots the latest quarantine episode id.  If a new episode
  started while the call was in flight, the late result is discarded, its
  breaker effects and counters are not recorded, and the caller still gets the
  quarantine answer -- even when the quarantine has since been released.  A
  metadata payload from that call is never returned.
* If the discarded call was a HALF_OPEN probe, its probe slot is released and
  the breaker stays OPEN using the existing cooldown rules, so a new probe can
  run after release once the cooldown has elapsed.
* Release only affects newly admitted queries; it does not reset breaker
  failures, state, epochs or counters.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sqlite3
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get("GATEWAY_DB", BASE_DIR / "data" / "breaker.db"))
UPSTREAM_URL = os.environ.get("UPSTREAM_URL", "http://upstream:9000").rstrip("/")
REQUEST_TIMEOUT = float(os.environ.get("REQUEST_TIMEOUT", "1.0"))
COOLDOWN = float(os.environ.get("COOLDOWN", "2.0"))
FAILURE_THRESHOLD = int(os.environ.get("FAILURE_THRESHOLD", "3"))
# A live probe is bounded by REQUEST_TIMEOUT; anything older than this lease is
# considered abandoned (e.g. its process died before writing a verdict).
PROBE_LEASE = max(2.0, REQUEST_TIMEOUT + 1.0)

CLOSED = "closed"
OPEN = "open"
HALF_OPEN = "half_open"
QUARANTINED = "quarantined"
QUARANTINE_STATUS = 423

# Unique id of this worker process.  Used to tell our own live probe apart from
# a stale half-open record left behind by a dead process.
INSTANCE_ID = f"{os.getpid()}-{time.time_ns()}"
ACTIVE_PROBES: set[str] = set()


# ---------------------------------------------------------------------------
# SQLite helpers
# ---------------------------------------------------------------------------

SCHEMA = """
CREATE TABLE IF NOT EXISTS breakers (
    artifact        TEXT PRIMARY KEY,
    state           TEXT NOT NULL DEFAULT 'closed',
    failures        INTEGER NOT NULL DEFAULT 0,
    opened_at       REAL NOT NULL DEFAULT 0,
    probe_gen       INTEGER NOT NULL DEFAULT 0,
    probe_holder    TEXT,
    epoch           INTEGER NOT NULL DEFAULT 0,
    last_error      TEXT,
    last_transition REAL NOT NULL DEFAULT 0,
    updated_at      REAL NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS events (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    ts       REAL NOT NULL,
    artifact TEXT NOT NULL,
    kind     TEXT NOT NULL,
    detail   TEXT
);
CREATE TABLE IF NOT EXISTS upstream_stats (
    id           INTEGER PRIMARY KEY CHECK (id = 1),
    hits         INTEGER NOT NULL DEFAULT 0,
    hits_by_mode TEXT NOT NULL DEFAULT '{}'
);
INSERT OR IGNORE INTO upstream_stats (id, hits) VALUES (1, 0);
CREATE TABLE IF NOT EXISTS quarantines (
    artifact       TEXT PRIMARY KEY,
    episode        INTEGER NOT NULL DEFAULT 0,
    active         INTEGER NOT NULL DEFAULT 0,
    reason         TEXT NOT NULL DEFAULT '',
    quarantined_at REAL NOT NULL DEFAULT 0,
    released_at    REAL,
    updated_at     REAL NOT NULL DEFAULT 0
);
"""


def connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=5.0, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=5000")
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn


def init_db() -> None:
    last: Optional[Exception] = None
    for _ in range(50):
        try:
            conn = connect()
            try:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.executescript(SCHEMA)
            finally:
                conn.close()
            return
        except sqlite3.OperationalError as exc:  # two workers racing at startup
            last = exc
            time.sleep(0.1)
    raise RuntimeError(f"unable to initialise breaker database: {last}")


@contextlib.contextmanager
def write_tx():
    """Exclusive write transaction, serialising both worker processes."""
    conn = connect()
    try:
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        conn.execute("COMMIT")
    finally:
        conn.close()


def log_event(conn: sqlite3.Connection, artifact: str, kind: str, detail: str = "") -> None:
    conn.execute(
        "INSERT INTO events (ts, artifact, kind, detail) VALUES (?, ?, ?, ?)",
        (time.time(), artifact, kind, detail[:300]),
    )
    conn.execute("DELETE FROM events WHERE id <= (SELECT MAX(id) - 500 FROM events)")


# ---------------------------------------------------------------------------
# Quarantine store
# ---------------------------------------------------------------------------


@dataclass
class QuarantineStatus:
    """Persisted quarantine status for one artifact.

    ``episode`` increments on every quarantine instruction and never on
    release.  An admission snapshots it; any change while a call is in flight
    invalidates that call's result.  Keeping release out of the counter is what
    makes a quarantine that was already released still invalidate a late
    pre-quarantine result.
    """

    artifact: str
    episode: int = 0
    active: bool = False
    reason: str = ""
    quarantined_at: float = 0.0
    released_at: Optional[float] = None
    updated_at: float = 0.0


def _quarantine_from_row(artifact: str, row: Optional[sqlite3.Row]) -> QuarantineStatus:
    if row is None:
        return QuarantineStatus(artifact=artifact)
    return QuarantineStatus(
        artifact=artifact,
        episode=int(row["episode"]),
        active=bool(row["active"]),
        reason=row["reason"] or "",
        quarantined_at=float(row["quarantined_at"] or 0.0),
        released_at=row["released_at"],
        updated_at=float(row["updated_at"] or 0.0),
    )


def _quarantine_row(conn: sqlite3.Connection, artifact: str) -> Optional[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM quarantines WHERE artifact = ?", (artifact,)
    ).fetchone()


def quarantine_artifact(artifact: str, reason: str) -> QuarantineStatus:
    """Quarantine (or re-quarantine) one artifact with an operator reason.

    Re-quarantining while already active starts a new episode; that invalidates
    calls admitted under the previous episode as well.
    """
    now = time.time()
    with write_tx() as conn:
        row = _quarantine_row(conn, artifact)
        episode = (int(row["episode"]) if row else 0) + 1
        conn.execute(
            "INSERT INTO quarantines "
            "(artifact, episode, active, reason, quarantined_at, released_at, updated_at) "
            "VALUES (?, ?, 1, ?, ?, NULL, ?) ON CONFLICT(artifact) DO UPDATE SET "
            "episode = excluded.episode, active = 1, reason = excluded.reason, "
            "quarantined_at = excluded.quarantined_at, released_at = NULL, "
            "updated_at = excluded.updated_at",
            (artifact, episode, reason, now, now),
        )
        # A recovery probe that is in flight belongs to the old regime.  Free
        # its slot now (the breaker stays OPEN, cooldown unchanged) so that
        # once the quarantine is released a new probe can be elected according
        # to the usual cooldown rules.  The old probe's late verdict will be
        # discarded because its quarantine snapshot no longer matches.
        probe = conn.execute(
            "SELECT probe_holder FROM breakers WHERE artifact = ? AND state = ?",
            (artifact, HALF_OPEN),
        ).fetchone()
        if probe is not None:
            conn.execute(
                "UPDATE breakers SET state = ?, probe_holder = NULL, updated_at = ? "
                "WHERE artifact = ? AND state = ?",
                (OPEN, now, artifact, HALF_OPEN),
            )
            log_event(conn, artifact, "probe_interrupted", "quarantine cut off recovery probe")
        log_event(conn, artifact, "quarantined", reason)
        return _quarantine_from_row(artifact, _quarantine_row(conn, artifact))


def release_quarantine(artifact: str, reason: str = "") -> QuarantineStatus:
    """Release a quarantine.  Idempotent; never changes breaker state."""
    now = time.time()
    with write_tx() as conn:
        row = _quarantine_row(conn, artifact)
        if row is None:
            return QuarantineStatus(artifact=artifact)
        if not row["active"]:
            return _quarantine_from_row(artifact, row)
        conn.execute(
            "UPDATE quarantines SET active = 0, released_at = ?, updated_at = ? "
            "WHERE artifact = ?",
            (now, now, artifact),
        )
        log_event(conn, artifact, "quarantine_released", reason or "released")
        return _quarantine_from_row(artifact, _quarantine_row(conn, artifact))


def get_quarantine(artifact: str) -> QuarantineStatus:
    conn = connect()
    try:
        return _quarantine_from_row(artifact, _quarantine_row(conn, artifact))
    finally:
        conn.close()


def list_quarantines() -> list[QuarantineStatus]:
    conn = connect()
    try:
        rows = conn.execute(
            "SELECT * FROM quarantines ORDER BY updated_at DESC"
        ).fetchall()
        return [_quarantine_from_row(r["artifact"], r) for r in rows]
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Breaker state machine
# ---------------------------------------------------------------------------


@dataclass
class Admission:
    allowed: bool
    role: str  # "normal" | "probe" | "none"
    epoch: int
    probe_gen: int = 0
    holder: Optional[str] = None
    state: str = CLOSED
    retry_after: float = 0.0
    # Snapshot of the artifact's quarantine episode at admission time.  Any
    # change to this value while the call is in flight invalidates its result.
    quarantine_episode: int = 0
    quarantined: bool = False
    quarantine_reason: str = ""
    quarantine_active: bool = False
    quarantine_quarantined_at: float = 0.0
    quarantine_released_at: Optional[float] = None


@dataclass
class Outcome:
    kind: str  # "success" | "failure"
    detail: str
    status: Optional[int] = None
    payload: Any = None


def _probe_is_live(row: sqlite3.Row, now: float) -> bool:
    holder = row["probe_holder"] or ""
    if not holder:
        return False
    pid_text = holder.split("|", 1)[0]
    try:
        pid = int(pid_text)
    except ValueError:
        return False
    if pid == os.getpid():
        # Only probes this process is actively running count as live; a
        # half-open row from an earlier incarnation is stale.
        return holder in ACTIVE_PROBES
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    else:
        # A SIGKILLed worker can linger as a zombie until its parent reaps it;
        # ``kill(pid, 0)`` still succeeds for zombies, so check /proc when
        # present.
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
        except OSError:
            pass
        else:
            if stat.rsplit(")", 1)[-1].split()[0] == "Z":
                return False
    # Backstop against PID reuse / a live process that abandoned its probe: a
    # probe is bounded by REQUEST_TIMEOUT, so anything older than the lease is
    # considered dead.
    return now - row["opened_at"] <= PROBE_LEASE


def effective_state(row: sqlite3.Row, now: float) -> tuple[str, float]:
    """Persisted state with crash recovery applied.

    A HALF_OPEN row whose probe owner is gone is treated as OPEN measured from
    the probe start, so the normal cooldown rules (and its 503 responses)
    still apply before another probe is elected.
    """
    if row["state"] == HALF_OPEN and not _probe_is_live(row, now):
        return OPEN, row["opened_at"]
    return row["state"], row["opened_at"]


def _blocked_by_quarantine(q: QuarantineStatus, epoch: int = 0) -> Admission:
    return Admission(
        False,
        "none",
        epoch,
        state=QUARANTINED,
        quarantined=True,
        quarantine_episode=q.episode,
        quarantine_reason=q.reason,
        quarantine_active=True,
        quarantine_quarantined_at=q.quarantined_at,
        quarantine_released_at=q.released_at,
    )


def _with_quarantine(adm: Admission, q: QuarantineStatus) -> Admission:
    adm.quarantine_episode = q.episode
    adm.quarantine_reason = q.reason
    adm.quarantine_active = q.active
    adm.quarantine_quarantined_at = q.quarantined_at
    adm.quarantine_released_at = q.released_at
    return adm


def admit(artifact: str) -> Admission:
    """Atomically decide whether this request may call the upstream.

    Quarantine is consulted first, before any breaker fast path or probe
    election, so a quarantined artifact never reaches the upstream and never
    consumes the one recovery probe.  The quarantine episode observed here is
    snapshotted on the admission and checked again when the call completes.

    Fast paths (CLOSED and rejection-while-open) are read-only, so normal
    traffic and bursts of rejections never serialise on the SQLite write lock.
    Only the probe election takes ``BEGIN IMMEDIATE``.
    """
    now = time.time()
    conn = connect()
    try:
        q = _quarantine_from_row(artifact, _quarantine_row(conn, artifact))
        if q.active:
            return _blocked_by_quarantine(q)
        row = conn.execute("SELECT * FROM breakers WHERE artifact = ?", (artifact,)).fetchone()
    finally:
        conn.close()

    if row is not None:
        fast = _fast_admission(row, now, q)
        if fast is not None:
            return fast

    with write_tx() as conn:
        # Re-read under the write lock so the snapshot is current with the
        # admission this transaction is about to grant.
        q = _quarantine_from_row(artifact, _quarantine_row(conn, artifact))
        if q.active:
            return _blocked_by_quarantine(q)
        conn.execute(
            "INSERT OR IGNORE INTO breakers (artifact, updated_at) VALUES (?, ?)",
            (artifact, now),
        )
        row = conn.execute("SELECT * FROM breakers WHERE artifact = ?", (artifact,)).fetchone()
        now = time.time()
        state, opened_at = effective_state(row, now)
        epoch = row["epoch"]

        if state == CLOSED:
            return _with_quarantine(Admission(True, "normal", epoch, state=CLOSED), q)

        if state == HALF_OPEN:
            # A live probe is already in flight; nobody else may pass.
            return _with_quarantine(
                Admission(False, "none", epoch, state=HALF_OPEN, retry_after=0.2), q
            )

        remaining = COOLDOWN - (now - opened_at)
        if remaining > 0:
            return _with_quarantine(
                Admission(False, "none", epoch, state=OPEN, retry_after=remaining), q
            )

        # Cooldown elapsed: promote exactly one caller to probe.  BEGIN
        # IMMEDIATE serialises this across both worker processes.
        probe_gen = row["probe_gen"] + 1
        holder = f"{os.getpid()}|{INSTANCE_ID}|{probe_gen}"
        conn.execute(
            "UPDATE breakers SET state = ?, probe_gen = ?, probe_holder = ?, opened_at = ?, "
            "updated_at = ? WHERE artifact = ?",
            (HALF_OPEN, probe_gen, holder, now, now, artifact),
        )
        log_event(conn, artifact, "probe_started", f"generation {probe_gen}")
        ACTIVE_PROBES.add(holder)
        return _with_quarantine(
            Admission(True, "probe", epoch, probe_gen, holder, HALF_OPEN, 0.0), q
        )


def _fast_admission(
    row: sqlite3.Row, now: float, quarantine: QuarantineStatus
) -> Optional[Admission]:
    """Admission decision that needs no write, or ``None`` if a write is needed."""
    state, opened_at = effective_state(row, now)
    if state == CLOSED:
        return _with_quarantine(
            Admission(True, "normal", row["epoch"], state=CLOSED), quarantine
        )
    if state == HALF_OPEN:
        return _with_quarantine(
            Admission(False, "none", row["epoch"], state=HALF_OPEN, retry_after=0.2),
            quarantine,
        )
    remaining = COOLDOWN - (now - opened_at)
    if remaining > 0:
        return _with_quarantine(
            Admission(False, "none", row["epoch"], state=OPEN, retry_after=remaining),
            quarantine,
        )
    return None  # cooldown elapsed: must take the write lock to elect the probe


def record_outcome(artifact: str, adm: Admission, outcome: Outcome, hit_role: Optional[str] = None) -> dict[str, Any]:
    """Fold one completed upstream result into the shared state.

    ``hit_role`` counts this call towards the gateway's per-mode upstream
    counters in the same transaction, so each request needs one write.
    """
    now = time.time()
    result: dict[str, Any] = {"effect": "ignored", "state": None}
    with write_tx() as conn:
        q = _quarantine_from_row(artifact, _quarantine_row(conn, artifact))
        if q.episode != adm.quarantine_episode:
            # A quarantine instruction landed while this call was in flight.
            # Its result is void: no metadata escapes, no breaker verdict, and
            # no counter moves -- even if the quarantine was released again in
            # the meantime (release does not touch the episode).
            if adm.holder:
                row = conn.execute(
                    "SELECT * FROM breakers WHERE artifact = ?", (artifact,)
                ).fetchone()
                owned_probe = (
                    row is not None
                    and row["probe_gen"] == adm.probe_gen
                    and row["state"] == HALF_OPEN
                    and (row["probe_holder"] or "") == (adm.holder or "")
                )
                if owned_probe:
                    # The probe was interrupted (quarantine normally released
                    # the slot already); keep the breaker OPEN and its cooldown
                    # untouched so the normal recovery rules still apply.
                    conn.execute(
                        "UPDATE breakers SET state = ?, probe_holder = NULL, "
                        "updated_at = ? WHERE artifact = ? AND state = ?",
                        (OPEN, now, artifact, HALF_OPEN),
                    )
                    log_event(conn, artifact, "probe_interrupted", "discarded by quarantine")
            log_event(conn, artifact, "quarantine_discarded", "in-flight result suppressed")
            result.update(
                effect="quarantine_discarded",
                state=QUARANTINED if q.active else None,
                quarantine=_quarantine_dict(q),
            )
            return result

        if hit_role:
            _bump_upstream_hit(conn, hit_role)
        row = conn.execute("SELECT * FROM breakers WHERE artifact = ?", (artifact,)).fetchone()
        if row is None:
            return result

        if adm.role == "probe":
            own_probe = (
                row["probe_gen"] == adm.probe_gen
                and row["state"] == HALF_OPEN
                and (row["probe_holder"] or "") == (adm.holder or "")
            )
            if not own_probe:
                # A newer probe generation (or a newer decision) already won.
                result.update(effect="stale_probe_ignored", state=row["state"])
                log_event(conn, artifact, "probe_stale", f"generation {adm.probe_gen}")
                return result
            if outcome.kind == "success":
                conn.execute(
                    "UPDATE breakers SET state = ?, failures = 0, probe_holder = NULL, "
                    "epoch = epoch + 1, last_error = NULL, last_transition = ?, updated_at = ? "
                    "WHERE artifact = ?",
                    (CLOSED, now, now, artifact),
                )
                log_event(conn, artifact, "probe_success", "circuit closed")
                result.update(effect="closed", state=CLOSED)
            else:
                conn.execute(
                    "UPDATE breakers SET state = ?, failures = ?, opened_at = ?, "
                    "probe_holder = NULL, last_error = ?, last_transition = ?, updated_at = ? "
                    "WHERE artifact = ?",
                    (OPEN, FAILURE_THRESHOLD, now, outcome.detail, now, now, artifact),
                )
                log_event(conn, artifact, "probe_failed", outcome.detail)
                result.update(effect="reopened", state=OPEN)
            return result

        # Normal (non-probe) completed attempt.
        if row["state"] != CLOSED:
            if outcome.kind == "success":
                # Slow success started before the trip: it must not recover.
                result.update(effect="stale_success_ignored", state=row["state"])
                log_event(conn, artifact, "stale_success_ignored", "late success after trip")
            else:
                result.update(effect="stale_failure_ignored", state=row["state"])
            return result

        if adm.epoch != row["epoch"]:
            # The breaker opened (and possibly closed again) while this call
            # was in flight; this attempt belongs to an older epoch.
            result.update(effect="stale_attempt_ignored", state=row["state"])
            return result

        if outcome.kind == "success":
            conn.execute(
                "UPDATE breakers SET failures = 0, last_error = NULL, updated_at = ? "
                "WHERE artifact = ?",
                (now, artifact),
            )
            result.update(effect="reset", state=CLOSED)
        else:
            failures = row["failures"] + 1
            if failures >= FAILURE_THRESHOLD:
                conn.execute(
                    "UPDATE breakers SET state = ?, failures = ?, opened_at = ?, "
                    "epoch = epoch + 1, probe_holder = NULL, last_error = ?, "
                    "last_transition = ?, updated_at = ? WHERE artifact = ?",
                    (OPEN, failures, now, outcome.detail, now, now, artifact),
                )
                log_event(conn, artifact, "opened", f"{failures} consecutive failures: {outcome.detail}")
                result.update(effect="opened", state=OPEN)
            else:
                conn.execute(
                    "UPDATE breakers SET failures = ?, last_error = ?, updated_at = ? "
                    "WHERE artifact = ?",
                    (failures, outcome.detail, now, artifact),
                )
                log_event(conn, artifact, "failure", f"{failures}/{FAILURE_THRESHOLD} {outcome.detail}")
                result.update(effect="failure_counted", state=CLOSED)
        return result


def _quarantine_dict(q: QuarantineStatus) -> dict[str, Any]:
    return {
        "artifact": q.artifact,
        "episode": q.episode,
        "active": q.active,
        "reason": q.reason,
        "quarantined_at": round(q.quarantined_at, 3) if q.quarantined_at else None,
        "released_at": round(q.released_at, 3) if q.released_at else None,
    }


def clean_stale_probes() -> None:
    """Release HALF_OPEN rows left behind by dead processes at startup."""
    now = time.time()
    with write_tx() as conn:
        rows = conn.execute("SELECT * FROM breakers WHERE state = ?", (HALF_OPEN,)).fetchall()
        for row in rows:
            if not _probe_is_live(row, now):
                conn.execute(
                    "UPDATE breakers SET state = ?, probe_holder = NULL, updated_at = ? "
                    "WHERE artifact = ? AND state = ?",
                    (OPEN, now, row["artifact"], HALF_OPEN),
                )
                log_event(conn, row["artifact"], "probe_abandoned", "released at startup")


# ---------------------------------------------------------------------------
# Upstream call
# ---------------------------------------------------------------------------


# One pooled client per worker process: connection setup is not repeated for
# every lookup, which keeps 1s timeouts meaningful under concurrency.
_client: Optional[httpx.AsyncClient] = None


def upstream_client() -> httpx.AsyncClient:
    global _client
    if _client is None or _client.is_closed:
        limits = httpx.Limits(max_connections=100, max_keepalive_connections=50)
        _client = httpx.AsyncClient(timeout=httpx.Timeout(REQUEST_TIMEOUT), limits=limits)
    return _client


async def close_upstream_client() -> None:
    global _client
    if _client is not None and not _client.is_closed:
        await _client.aclose()
    _client = None


async def _get(url: str) -> httpx.Response:
    return await upstream_client().get(url, headers={"Accept": "application/json"})


async def call_upstream(artifact: str) -> Outcome:
    """One GET bounded by REQUEST_TIMEOUT in total (not per phase)."""
    url = f"{UPSTREAM_URL}/artifacts/{quote(artifact, safe='')}"
    try:
        resp = await asyncio.wait_for(_get(url), timeout=REQUEST_TIMEOUT)
    except (asyncio.TimeoutError, httpx.TimeoutException, httpx.ConnectError,
            httpx.NetworkError, httpx.RemoteProtocolError, httpx.HTTPError) as exc:
        return Outcome("failure", f"{type(exc).__name__}: {exc}"[:300])
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # defensive: any transport oddity counts as failure
        return Outcome("failure", f"{type(exc).__name__}: {exc}"[:300])

    if resp.status_code >= 500:
        return Outcome(
            "failure",
            f"upstream {resp.status_code}: {resp.text[:200]}",
            status=resp.status_code,
        )
    try:
        payload = resp.json()
    except ValueError:
        payload = resp.text[:2000]
    return Outcome("success", f"{resp.status_code}", status=resp.status_code, payload=payload)


# ---------------------------------------------------------------------------
# Auxiliary shared counters
# ---------------------------------------------------------------------------


def _bump_upstream_hit(conn: sqlite3.Connection, role: str) -> None:
    row = conn.execute("SELECT hits, hits_by_mode FROM upstream_stats WHERE id = 1").fetchone()
    try:
        by_mode = json.loads(row["hits_by_mode"] or "{}")
    except ValueError:
        by_mode = {}
    by_mode[role] = by_mode.get(role, 0) + 1
    conn.execute(
        "UPDATE upstream_stats SET hits = ?, hits_by_mode = ? WHERE id = 1",
        (row["hits"] + 1, json.dumps(by_mode, sort_keys=True)),
    )


def get_gateway_hits() -> dict[str, Any]:
    conn = connect()
    try:
        row = conn.execute("SELECT hits, hits_by_mode FROM upstream_stats WHERE id = 1").fetchone()
        return {"hits": row["hits"], "by_mode": json.loads(row["hits_by_mode"] or "{}")}
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# HTTP API
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    clean_stale_probes()
    try:
        yield
    finally:
        await close_upstream_client()


app = FastAPI(title="Artifact Metadata Circuit-Breaker Gateway", lifespan=lifespan)


@app.get("/healthz")
async def healthz() -> dict[str, str]:
    return {"status": "ok", "pid": str(os.getpid())}


def _finish(artifact: str, adm: Admission, outcome: Outcome, hit_role: Optional[str]) -> dict[str, Any]:
    try:
        return record_outcome(artifact, adm, outcome, hit_role=hit_role)
    finally:
        if adm.holder:
            ACTIVE_PROBES.discard(adm.holder)


def _quarantine_response(
    artifact: str, q: QuarantineStatus, *, discarded: bool = False
) -> JSONResponse:
    """Local answer for a quarantined artifact: reason only, no metadata.

    ``discarded`` marks a call that was admitted before the quarantine and is
    now void; it is answered the same way even if the quarantine was already
    released, and never carries upstream metadata or a breaker verdict.
    """
    content: dict[str, Any] = {
        "artifact": artifact,
        "error": "quarantined",
        "state": QUARANTINED,
        "reason": q.reason,
        "episode": q.episode,
        "quarantine_active": q.active,
        "quarantined_at": round(q.quarantined_at, 3) if q.quarantined_at else None,
        "released_at": round(q.released_at, 3) if q.released_at else None,
        "pid": os.getpid(),
    }
    if discarded:
        content["in_flight_discarded"] = True
    return JSONResponse(
        status_code=QUARANTINE_STATUS,
        content=content,
        headers={"X-Quarantine": "active" if q.active else "released"},
    )


@app.get("/api/meta/{artifact:path}")
async def get_meta(artifact: str) -> JSONResponse:
    artifact = artifact.strip()
    if not artifact:
        raise HTTPException(status_code=400, detail="artifact name required")

    try:
        # SQLite writes serialise across processes; run them off the event loop
        # so a request waiting on the write lock never stalls other queries in
        # the same worker.
        adm = await asyncio.to_thread(admit, artifact)
    except sqlite3.Error as exc:
        raise HTTPException(status_code=503, detail=f"breaker store unavailable: {exc}") from exc
    if adm.quarantined:
        q = QuarantineStatus(
            artifact=artifact,
            episode=adm.quarantine_episode,
            active=True,
            reason=adm.quarantine_reason,
            quarantined_at=adm.quarantine_quarantined_at,
        )
        return _quarantine_response(artifact, q)
    if not adm.allowed:
        return JSONResponse(
            status_code=503,
            content={
                "artifact": artifact,
                "error": "circuit_open",
                "state": adm.state,
                "retry_after": round(adm.retry_after, 3),
                "pid": os.getpid(),
            },
            headers={"Retry-After": f"{max(0.0, adm.retry_after):.2f}"},
        )

    started = time.time()
    try:
        outcome = await call_upstream(artifact)
    except asyncio.CancelledError:
        # Client went away / server shutdown: release the probe slot and treat
        # it as a failed probe so recovery can be retried later.
        with contextlib.suppress(Exception):
            await asyncio.shield(
                asyncio.to_thread(
                    _finish, artifact, adm, Outcome("failure", "cancelled"), None
                )
            )
        raise
    elapsed = time.time() - started
    effect = await asyncio.to_thread(_finish, artifact, adm, outcome, adm.role)

    if effect["effect"] == "quarantine_discarded":
        # The call started before a quarantine instruction and finished after
        # it.  Return the quarantine result -- never the metadata, never a
        # stale breaker verdict -- even if the quarantine has been released.
        qd = effect.get("quarantine") or {}
        q = QuarantineStatus(
            artifact=artifact,
            episode=int(qd.get("episode") or adm.quarantine_episode),
            active=bool(qd.get("active")),
            reason=qd.get("reason") or "",
            quarantined_at=float(qd.get("quarantined_at") or 0.0),
            released_at=qd.get("released_at"),
        )
        return _quarantine_response(artifact, q, discarded=True)

    body: dict[str, Any] = {
        "artifact": artifact,
        "role": adm.role,
        "upstream": outcome.kind,
        "detail": outcome.detail,
        "elapsed_ms": round(elapsed * 1000, 1),
        "breaker_effect": effect["effect"],
        "breaker_state": effect["state"],
        "pid": os.getpid(),
    }
    if outcome.payload is not None:
        body["metadata"] = outcome.payload

    headers = {"X-Breaker-Role": adm.role, "X-Worker-Pid": str(os.getpid())}
    if outcome.kind == "success":
        return JSONResponse(status_code=outcome.status or 200, content=body, headers=headers)
    return JSONResponse(status_code=502, content=body, headers=headers)


@app.get("/api/breakers")
async def breakers() -> dict[str, Any]:
    return await asyncio.to_thread(_snapshot)


def _snapshot() -> dict[str, Any]:
    now = time.time()
    conn = connect()
    try:
        rows = conn.execute("SELECT * FROM breakers ORDER BY artifact").fetchall()
        quarantine_rows = {
            r["artifact"]: r for r in conn.execute("SELECT * FROM quarantines").fetchall()
        }
        items = []
        for row in rows:
            state, opened_at = effective_state(row, now)
            remaining = (
                max(0.0, COOLDOWN - (now - opened_at)) if state == OPEN else 0.0
            )
            q = _quarantine_from_row(row["artifact"], quarantine_rows.get(row["artifact"]))
            items.append(
                {
                    "artifact": row["artifact"],
                    # ``state`` stays the breaker state; quarantine is reported
                    # separately (``quarantine``) and in the quarantine list.
                    "state": state,
                    "breaker_state": state,
                    "failures": row["failures"],
                    "opened_at": round(row["opened_at"], 3),
                    "cooldown_remaining": round(remaining, 3),
                    "probe_gen": row["probe_gen"],
                    "probe_holder": row["probe_holder"],
                    "epoch": row["epoch"],
                    "last_error": row["last_error"],
                    "quarantine": _quarantine_dict(q),
                }
            )
        # Quarantines exist without any breaker row (a quarantine can be set
        # before the first query); surface those too.
        known = {row["artifact"] for row in rows}
        for artifact, qrow in quarantine_rows.items():
            if artifact in known:
                continue
            q = _quarantine_from_row(artifact, qrow)
            items.append(
                {
                    "artifact": artifact,
                    "state": CLOSED,
                    "breaker_state": None,
                    "failures": 0,
                    "opened_at": 0,
                    "cooldown_remaining": 0.0,
                    "probe_gen": 0,
                    "probe_holder": None,
                    "epoch": 0,
                    "last_error": None,
                    "quarantine": _quarantine_dict(q),
                }
            )
        items.sort(key=lambda item: item["artifact"])
        events = [
            dict(r)
            for r in conn.execute(
                "SELECT ts, artifact, kind, detail FROM events ORDER BY id DESC LIMIT 40"
            ).fetchall()
        ]
        quarantines = [
            _quarantine_dict(_quarantine_from_row(r["artifact"], r))
            for r in conn.execute(
                "SELECT * FROM quarantines ORDER BY updated_at DESC"
            ).fetchall()
        ]
    finally:
        conn.close()
    return {
        "now": now,
        "cooldown": COOLDOWN,
        "threshold": FAILURE_THRESHOLD,
        "timeout": REQUEST_TIMEOUT,
        "breakers": items,
        "quarantines": quarantines,
        "events": events,
        "gateway_upstream": get_gateway_hits(),
        "pid": os.getpid(),
    }


# -- quarantine control plane ----------------------------------------------


def _valid_artifact_name(artifact: str) -> bool:
    artifact = artifact.strip()
    return bool(artifact) and len(artifact) <= 300 and "\x00" not in artifact


@app.get("/api/quarantine")
async def get_quarantines() -> dict[str, Any]:
    items = await asyncio.to_thread(list_quarantines)
    return {"quarantines": [_quarantine_dict(q) for q in items], "pid": os.getpid()}


@app.post("/api/quarantine/{artifact:path}")
async def quarantine_one(artifact: str, request: Request) -> JSONResponse:
    """Quarantine ``artifact``.  Body: ``{"reason": "..."}`` (reason required)."""
    artifact = artifact.strip()
    if not _valid_artifact_name(artifact):
        raise HTTPException(status_code=400, detail="artifact name required")
    try:
        payload = await request.json()
    except ValueError:
        raise HTTPException(status_code=400, detail="JSON body with a reason is required")
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="JSON body with a reason is required")
    reason = str(payload.get("reason") or "").strip()
    if not reason:
        raise HTTPException(status_code=400, detail="reason is required")
    if len(reason) > 300:
        raise HTTPException(status_code=400, detail="reason must be at most 300 characters")
    q = await asyncio.to_thread(quarantine_artifact, artifact, reason)
    return JSONResponse(status_code=200, content=_quarantine_dict(q))


@app.delete("/api/quarantine/{artifact:path}")
async def release_one(artifact: str, request: Request) -> JSONResponse:
    artifact = artifact.strip()
    if not _valid_artifact_name(artifact):
        raise HTTPException(status_code=400, detail="artifact name required")
    reason = ""
    raw = await request.body()
    if raw:
        try:
            payload = json.loads(raw)
        except ValueError:
            raise HTTPException(status_code=400, detail="invalid JSON body")
        if isinstance(payload, dict):
            reason = str(payload.get("reason") or "").strip()[:300]
    q = await asyncio.to_thread(release_quarantine, artifact, reason)
    return JSONResponse(status_code=200, content=_quarantine_dict(q))


@app.get("/api/quarantine/{artifact:path}")
async def get_quarantine_one(artifact: str) -> JSONResponse:
    artifact = artifact.strip()
    if not _valid_artifact_name(artifact):
        raise HTTPException(status_code=400, detail="artifact name required")
    q = await asyncio.to_thread(get_quarantine, artifact)
    return JSONResponse(status_code=200, content=_quarantine_dict(q))


@app.post("/api/reset")
async def reset() -> dict[str, Any]:
    await asyncio.to_thread(_reset)
    return {"ok": True}


def _reset() -> None:
    """Demo reset: clear breaker state and counters.

    Quarantines are operator decisions, so they are deliberately left alone.
    """
    with write_tx() as conn:
        conn.execute("DELETE FROM breakers")
        conn.execute("DELETE FROM events")
        conn.execute("UPDATE upstream_stats SET hits = 0, hits_by_mode = '{}' WHERE id = 1")
        log_event(conn, "*", "reset")


# -- control-plane proxy to the example upstream ----------------------------


async def _proxy(method: str, path: str, payload: Any = None) -> JSONResponse:
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(3.0)) as client:
            resp = await client.request(method, f"{UPSTREAM_URL}{path}", json=payload)
        try:
            content = resp.json()
        except ValueError:
            content = {"raw": resp.text[:1000]}
        return JSONResponse(status_code=resp.status_code, content=content)
    except Exception as exc:
        return JSONResponse(status_code=502, content={"error": str(exc)[:300]})


@app.get("/api/upstream-mode")
async def get_upstream_mode() -> JSONResponse:
    return await _proxy("GET", "/control/mode")


@app.post("/api/upstream-mode")
async def set_upstream_mode(request: Request) -> JSONResponse:
    payload = await request.json()
    return await _proxy(
        "POST",
        "/control/mode",
        {"mode": payload.get("mode"), "delay": payload.get("delay")},
    )


@app.get("/api/upstream-stats")
async def upstream_stats() -> JSONResponse:
    return await _proxy("GET", "/control/stats")


@app.post("/api/upstream-stats/reset")
async def reset_upstream_stats() -> JSONResponse:
    return await _proxy("POST", "/control/reset")


@app.post("/api/upstream-script")
async def set_upstream_script(request: Request) -> JSONResponse:
    """Install scripted upstream responses (used by the automated tests)."""
    payload = await request.json()
    return await _proxy("POST", "/control/script", payload)


# -- web UI ----------------------------------------------------------------


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(BASE_DIR / "static" / "index.html")


app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
