"""Self-tests for the circuit-breaker gateway.

Run against a live deployment (the Docker Compose stack or a locally started
pair of uvicorn processes):

    GATEWAY=http://127.0.0.1:8000 python -m pytest -q tests/test_breaker.py

The tests use only the gateway's public control proxy (``/api/upstream-*``),
so they work whether the example upstream is reachable directly or only from
inside the Compose network.  Each test resets breakers and upstream counters
first.  The persistence test additionally needs ``GATEWAY_RESTART_CMD`` (a
shell command restarting the gateway) and is skipped otherwise.
"""

from __future__ import annotations

import concurrent.futures
import os
import subprocess
import time

import httpx
import pytest

GATEWAY = os.environ.get("GATEWAY", "http://127.0.0.1:8000").rstrip("/")
RESTART_CMD = os.environ.get("GATEWAY_RESTART_CMD", "")

ART = "example-app.json"
CLIENT = httpx.Client(timeout=15.0)


def reset() -> None:
    CLIENT.post(f"{GATEWAY}/api/reset")
    CLIENT.post(f"{GATEWAY}/api/upstream-stats/reset")
    set_mode("normal")
    CLIENT.post(f"{GATEWAY}/api/upstream-script", json={"responses": []})
    # /api/reset intentionally leaves quarantines alone, so tests that set one
    # must clear it themselves.
    for q in CLIENT.get(f"{GATEWAY}/api/quarantine").json().get("quarantines", []):
        if q.get("active"):
            CLIENT.request(
                "DELETE", f"{GATEWAY}/api/quarantine/{q['artifact']}", json={"reason": "test reset"}
            )


def set_mode(mode: str, delay: float | None = None) -> None:
    payload: dict[str, object] = {"mode": mode}
    if delay is not None:
        payload["delay"] = delay
    r = CLIENT.post(f"{GATEWAY}/api/upstream-mode", json=payload)
    assert r.status_code == 200, r.text


def script(responses: list[dict]) -> None:
    r = CLIENT.post(f"{GATEWAY}/api/upstream-script", json={"responses": responses})
    assert r.status_code == 200, r.text


def meta(artifact: str = ART) -> httpx.Response:
    return CLIENT.get(f"{GATEWAY}/api/meta/{artifact}")


def breaker(artifact: str = ART) -> dict:
    data = CLIENT.get(f"{GATEWAY}/api/breakers").json()
    return next(b for b in data["breakers"] if b["artifact"] == artifact)


def gateway_hits() -> int:
    return CLIENT.get(f"{GATEWAY}/api/breakers").json()["gateway_upstream"]["hits"]


def gateway_probe_hits() -> int:
    by_mode = CLIENT.get(f"{GATEWAY}/api/breakers").json()["gateway_upstream"]["by_mode"]
    return by_mode.get("probe", 0)


def upstream_hits() -> int:
    return CLIENT.get(f"{GATEWAY}/api/upstream-stats").json()["hits"]


@pytest.fixture(autouse=True)
def _reset():
    reset()
    yield


def test_healthy_lookup_returns_metadata_and_is_spread_across_workers():
    pids: set[int] = set()

    def one(_: int) -> dict:
        with httpx.Client(timeout=10.0, headers={"Connection": "close"}) as client:
            r = client.get(f"{GATEWAY}/api/meta/{ART}")
        assert r.status_code == 200, r.text
        return r.json()

    # Concurrent requests are what the OS load-balances across the two
    # SO_REUSEPORT workers; sequential keep-alive requests may pin to one.
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        for body in pool.map(one, range(12)):
            assert body["upstream"] == "success"
            assert body["metadata"]["metadata"]["name"] == "example-app"
            pids.add(body["pid"])
    assert len(pids) == 2, f"expected both uvicorn workers to serve, got {pids}"


def test_three_consecutive_failures_open_circuit_and_block_upstream():
    set_mode("503")
    codes = [meta().status_code for _ in range(3)]
    assert codes == [502, 502, 502]
    assert breaker()["state"] == "open"
    assert breaker()["failures"] == 3

    hits_before = upstream_hits()
    for _ in range(5):
        r = meta()
        assert r.status_code == 503
        assert r.json()["error"] == "circuit_open"
    assert upstream_hits() == hits_before, "open circuit must not contact upstream"


def test_success_resets_consecutive_failure_count():
    set_mode("503")
    assert meta().status_code == 502
    assert meta().status_code == 502
    set_mode("normal")
    assert meta().status_code == 200
    assert breaker()["failures"] == 0
    set_mode("503")
    assert meta().status_code == 502
    assert meta().status_code == 502
    assert breaker()["state"] == "closed", "two failures after reset must not trip"
    assert meta().status_code == 502
    assert breaker()["state"] == "open"


def test_connect_failure_counts_as_failure():
    # Connect errors are covered deterministically in the unit tests
    # (tests/test_unit.py) by pointing the gateway at a closed port.
    pytest.skip("covered by tests/test_unit.py::test_connect_error_and_timeout_classification")


def test_timeout_is_a_failure_and_bounded():
    set_mode("delay", 3.0)
    started = time.time()
    r = meta()
    elapsed = time.time() - started
    assert r.status_code == 502
    assert 0.9 <= elapsed < 2.0, f"call must be bounded to ~1s, took {elapsed:.2f}s"
    assert "Timeout" in r.json()["detail"] or "timeout" in r.json()["detail"].lower()


def test_cooldown_admits_exactly_one_probe():
    set_mode("503")
    for _ in range(3):
        meta()
    assert breaker()["state"] == "open"
    time.sleep(2.1)

    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        results = list(pool.map(lambda _: meta(), range(10)))

    roles = [r.json().get("role") for r in results if r.json().get("role")]
    rejected = [r for r in results if r.status_code == 503]
    assert roles.count("probe") == 1, f"exactly one probe expected, roles={roles}"
    assert len(rejected) == 9


def test_probe_failure_reopens_and_cooldown_restarts():
    set_mode("503")
    for _ in range(3):
        meta()
    time.sleep(2.1)
    probe = meta()
    assert probe.status_code == 502 and probe.json()["role"] == "probe"
    b = breaker()
    assert b["state"] == "open"
    assert b["cooldown_remaining"] > 1.5, "failed probe must restart the 2s cooldown"
    assert meta().status_code == 503


def test_probe_success_closes_circuit():
    set_mode("503")
    for _ in range(3):
        meta()
    time.sleep(2.1)
    set_mode("normal")
    probe = meta()
    assert probe.status_code == 200 and probe.json()["role"] == "probe"
    assert probe.json()["breaker_effect"] == "closed"
    assert breaker()["state"] == "closed"
    assert meta().status_code == 200


def test_slow_success_started_before_trip_cannot_recover():
    """The in-flight success must be ignored, the breaker stays open."""
    script(
        [
            {"status": 200, "delay": 0.7},  # in flight when the trip happens
            {"status": 503},
            {"status": 503},
            {"status": 503},
        ]
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        slow = pool.submit(meta)
        time.sleep(0.15)
        fast = [meta() for _ in range(3)]
        slow_resp = slow.result()
    assert fast[-1].json()["breaker_effect"] == "opened"
    assert slow_resp.status_code == 200
    assert slow_resp.json()["breaker_effect"] == "stale_success_ignored"
    assert breaker()["state"] == "open", "late pre-trip success must not close the breaker"


def test_slow_queries_do_not_block_each_other():
    set_mode("delay", 0.7)
    started = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(lambda _: meta(), range(12)))
    elapsed = time.time() - started
    assert all(r.status_code == 200 for r in results)
    assert elapsed < 2.5, f"12 x 0.7s queries should overlap (took {elapsed:.2f}s)"


# ---------------------------------------------------------------------------
# Quarantine (artifact isolation)
# ---------------------------------------------------------------------------


def quarantine(artifact: str, reason: str) -> httpx.Response:
    return CLIENT.post(f"{GATEWAY}/api/quarantine/{artifact}", json={"reason": reason})


def release(artifact: str) -> httpx.Response:
    return CLIENT.request("DELETE", f"{GATEWAY}/api/quarantine/{artifact}", json={"reason": "fixed"})


def quarantine_status(artifact: str) -> dict:
    return CLIENT.get(f"{GATEWAY}/api/quarantine/{artifact}").json()


def breaker_row(artifact: str = ART) -> dict:
    data = CLIENT.get(f"{GATEWAY}/api/breakers").json()
    return next(b for b in data["breakers"] if b["artifact"] == artifact)


def test_quarantine_requires_reason():
    assert CLIENT.post(f"{GATEWAY}/api/quarantine/{ART}", json={}).status_code == 400
    assert CLIENT.post(f"{GATEWAY}/api/quarantine/{ART}", json={"reason": "  "}).status_code == 400
    assert quarantine_status(ART)["active"] is False


def test_quarantined_new_queries_return_reason_without_upstream_or_probe():
    set_mode("503")
    for _ in range(3):
        meta()
    assert breaker_row()["state"] == "open"
    # Let the cooldown elapse: without quarantine the next call would become
    # the single recovery probe.
    time.sleep(2.1)
    probe_gen_before = breaker_row()["probe_gen"]
    hits_before = upstream_hits()
    gw_hits_before = gateway_hits()
    probe_hits_before = gateway_probe_hits()

    r = quarantine(ART, "directory download URL is wrong")
    assert r.status_code == 200 and r.json()["active"] is True
    assert r.json()["reason"] == "directory download URL is wrong"

    for _ in range(5):
        resp = meta()
        assert resp.status_code == 423, resp.text
        body = resp.json()
        assert body["error"] == "quarantined"
        assert body["reason"] == "directory download URL is wrong"
        assert "metadata" not in body

    assert upstream_hits() == hits_before, "quarantined queries must not touch the directory"
    assert gateway_hits() == gw_hits_before, "quarantined queries must not be forwarded"
    assert gateway_probe_hits() == probe_hits_before, "quarantine must not consume a probe"
    row = breaker_row()
    assert row["state"] == "open"
    assert row["probe_gen"] == probe_gen_before, "quarantine must not consume a probe"
    assert row["probe_holder"] is None
    assert row["quarantine"]["active"] is True


def test_quarantine_is_shared_by_both_workers():
    r = quarantine(ART, "shared across workers")
    assert r.status_code == 200

    def one(_: int) -> httpx.Response:
        with httpx.Client(timeout=10.0, headers={"Connection": "close"}) as client:
            return client.get(f"{GATEWAY}/api/meta/{ART}")

    pids: set[int] = set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        for resp in pool.map(one, range(12)):
            assert resp.status_code == 423, resp.text
            assert resp.json()["reason"] == "shared across workers"
            pids.add(resp.json()["pid"])
    assert len(pids) == 2, f"expected both workers to answer, got {pids}"


def test_slow_in_flight_query_quarantined_and_released_still_returns_quarantine():
    script(
        [
            {"status": 200, "delay": 0.8},  # admitted before the quarantine
            {"status": 200},                # any later query
        ]
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        slow = pool.submit(meta)
        time.sleep(0.2)
        assert quarantine(ART, "bad download URL").status_code == 200
        state_during = breaker_row()
        assert release(ART).status_code == 200
        late = slow.result()

    assert late.status_code == 423, late.text
    body = late.json()
    assert body["error"] == "quarantined"
    assert body["reason"] == "bad download URL"
    assert body["in_flight_discarded"] is True
    assert "metadata" not in body
    # Breaker state and failure count are untouched by the discarded result.
    row = breaker_row()
    assert row["state"] == state_during["state"]
    assert row["failures"] == state_during["failures"]
    assert row["epoch"] == state_during["epoch"]
    assert row["probe_gen"] == state_during["probe_gen"]


def test_slow_in_flight_probe_cut_by_quarantine_can_probe_again_after_release():
    set_mode("503")
    for _ in range(3):
        meta()
    assert breaker_row()["state"] == "open"
    time.sleep(2.1)

    script([{"status": 200, "delay": 0.8}])
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        probe = pool.submit(meta)
        time.sleep(0.2)
        assert quarantine(ART, "cut the recovery probe").status_code == 200
        cut = breaker_row()
        assert cut["state"] == "open" and cut["probe_holder"] is None
        assert release(ART).status_code == 200
        late = probe.result()

    assert late.status_code == 423, late.text
    assert late.json()["in_flight_discarded"] is True
    row = breaker_row()
    assert row["state"] == "open"
    assert row["probe_gen"] == cut["probe_gen"], "late probe result must not advance generation"
    assert row["failures"] == cut["failures"]

    # Cooldown is measured from the interrupted probe start; wait it out and
    # the normal rules admit exactly one new probe, which can close the circuit.
    set_mode("normal")
    time.sleep(2.1)
    recovered = meta()
    assert recovered.status_code == 200, recovered.text
    assert recovered.json()["role"] == "probe"
    assert recovered.json()["breaker_effect"] == "closed"
    assert breaker_row()["state"] == "closed"


def test_quarantined_query_does_not_clear_failure_counters():
    set_mode("503")
    assert meta().status_code == 502
    assert meta().status_code == 502
    assert breaker_row()["failures"] == 2
    assert quarantine(ART, "hold").status_code == 200
    for _ in range(3):
        assert meta().status_code == 423
    assert breaker_row()["failures"] == 2
    assert breaker_row()["state"] == "closed"
    assert release(ART).status_code == 200
    # Release restores the original rules: the next failure is the third.
    assert meta().status_code == 502
    assert breaker_row()["state"] == "open"


def test_quarantine_listing_and_unknown_release():
    assert quarantine(ART, "listing test").status_code == 200
    items = CLIENT.get(f"{GATEWAY}/api/quarantine").json()["quarantines"]
    assert any(q["artifact"] == ART and q["active"] for q in items)
    assert any(b["quarantine"]["active"] for b in CLIENT.get(f"{GATEWAY}/api/breakers").json()["breakers"])
    # Releasing an unknown artifact is a harmless no-op.
    r = release("never-existed.json")
    assert r.status_code == 200 and r.json()["active"] is False
    assert release(ART).status_code == 200
    assert quarantine_status(ART)["active"] is False


def test_persisted_state_survives_restart():
    if not RESTART_CMD:
        pytest.skip("set GATEWAY_RESTART_CMD to test persistence across restart")
    set_mode("503")
    for _ in range(3):
        meta()
    assert breaker()["state"] == "open"
    assert quarantine(ART, "persisted quarantine").status_code == 200
    subprocess.run(RESTART_CMD, shell=True, check=True)
    for _ in range(60):
        try:
            if CLIENT.get(f"{GATEWAY}/healthz", timeout=1).status_code == 200:
                break
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    b = breaker()
    assert b["state"] == "open"
    assert b["failures"] == 3
    assert b["quarantine"]["active"] is True
    assert b["quarantine"]["reason"] == "persisted quarantine"
    hits_before = upstream_hits()
    r = meta()
    assert r.status_code == 423
    assert r.json()["reason"] == "persisted quarantine"
    assert upstream_hits() == hits_before

    # Releasing restores the original open-breaker behaviour, persisted too.
    assert release(ART).status_code == 200
    assert meta().status_code == 503
    assert breaker()["quarantine"]["active"] is False
