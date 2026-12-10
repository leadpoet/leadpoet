from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi.testclient import TestClient

from lab_arena.api import create_app
from lab_arena.service import ArenaService


def make_service(work, mode="live", quotes=True):
    config = SimpleNamespace(store=SimpleNamespace(_transport=Mock()), object_store=Mock(),
                             signer=Mock(), clock=lambda: datetime.now(timezone.utc),
                             chain=SimpleNamespace(current_settlement_epoch=lambda: 200))
    svc = ArenaService(config)
    svc.collection_mode = lambda: mode
    svc.collection_terms = lambda: {"offer_id": "dv-" + "a" * 64, "fixed_quotes": [1] if quotes else []}
    svc._collection_reward_active = lambda epoch: epoch == 200
    config.store._transport.rpc.return_value = {"work": work, "billing": "private", "enrollments": "private"}
    return svc


def test_dashboard_reads_only_live_aggregates():
    work = [
        {"mode": "pilot", "arm": "comparison", "accepted": 999},
        {"mode": "live", "arm": "comparison", "assigned": 12, "accepted": 5,
         "failed": 1, "rejected": 1, "ready": 1, "expired": 2},
        {"mode": "live", "arm": "correction", "assigned": 1, "accepted": 1,
         "failed": 0, "rejected": 0, "ready": 0, "expired": 0},
    ]
    svc = make_service(work)
    with TestClient(create_app(svc)) as client:
        reply = client.get("/arena/v1/collection/status")
        assert reply.status_code == 200
        data = reply.json()
        assert datetime.fromisoformat(data.pop("as_of")).utcoffset().total_seconds() == 0
        notice = data.pop("logging_policy_notice")
        assert notice["effective_at"] == "2026-12-03T20:00:00+00:00"
        assert "unsigned collection reward targets" in notice["message"]
        assert data == {"paid_enrollment_open": True, "champion_rewards_off": True,
                        "running_runs": 2, "verified_runs": 6}
        client.get("/arena/v1/collection/status").raise_for_status()
    svc.store._transport.rpc.assert_called_once_with("collection_participation_v1", {})


def test_empty_closed_and_malformed_data_are_distinct():
    for mode in ("pilot", "live"):
        svc = make_service([], mode, quotes=False)
        with TestClient(create_app(svc)) as client:
            status = client.get("/arena/v1/collection/status").json()
            assert ("logging_policy_notice" in status) == (mode == "live")
            assert status["paid_enrollment_open"] is False
            assert status["running_runs"] == status["verified_runs"] == 0
    for broken in (None, [{"mode": "live"}], [{"mode": "live", "assigned": 0, "accepted": 1,
         "expired": 0, "failed": 0, "ready": 0, "rejected": 0}]):
        svc = make_service(broken)
        with TestClient(create_app(svc)) as client:
            assert client.get("/arena/v1/collection/status").status_code == 503


def test_status_rechecks_retirement_and_never_serves_freshness_after_expiry(monkeypatch):
    svc = make_service([])
    tick = [0]
    monkeypatch.setattr("lab_arena.service.time.monotonic", lambda: tick[0])
    svc._collection_reward_active = lambda epoch: False
    assert svc.public_collection_status()["champion_rewards_off"] is False
    tick[0] = 31
    svc._collection_reward_active = lambda epoch: True
    assert svc.public_collection_status()["champion_rewards_off"] is True
    svc.collection_mode = lambda: "off"
    with TestClient(create_app(svc)) as client:
        assert client.get("/arena/v1/collection/status").status_code == 404


def test_a_store_timeout_reuses_the_last_run_counts_instead_of_refusing():
    """An 8s store timeout must not take the public page down while a recent reading exists."""
    from lab_arena import service as service_module
    from lab_arena.store import ArenaStoreUnavailable

    work = [{"mode": "live", "arm": "comparison", "assigned": 9, "accepted": 4,
             "failed": 0, "rejected": 0, "ready": 0, "expired": 0}]
    svc = make_service(work)
    with TestClient(create_app(svc)) as client:
        first = client.get("/arena/v1/collection/status").json()
        assert first["running_runs"] == 5 and "run_counts_stale" not in first

        svc._collection_status_cache = (0.0,) + svc._collection_status_cache[1:]
        svc.store._transport.rpc.side_effect = ArenaStoreUnavailable("rpc read timeout")

        reply = client.get("/arena/v1/collection/status")
        assert reply.status_code == 200
        stale = reply.json()
        assert stale["running_runs"] == 5 and stale["verified_runs"] == 4
        assert stale["run_counts_stale"] is True
        # The enrolment and reward flags are still derived fresh, so a reused reading
        # can never advertise an enrolment that has since closed.
        assert stale["paid_enrollment_open"] is True


def test_run_counts_are_never_reused_past_the_staleness_ceiling():
    from lab_arena import service as service_module
    from lab_arena.store import ArenaStoreUnavailable

    work = [{"mode": "live", "arm": "comparison", "assigned": 3, "accepted": 1,
             "failed": 0, "rejected": 0, "ready": 0, "expired": 0}]
    svc = make_service(work)
    with TestClient(create_app(svc)) as client:
        client.get("/arena/v1/collection/status").raise_for_status()
        expires, mode, result, read_at = svc._collection_status_cache
        aged = read_at - service_module.COLLECTION_STATUS_STALE_CEILING - 1
        svc._collection_status_cache = (0.0, mode, result, aged)
        svc.store._transport.rpc.side_effect = ArenaStoreUnavailable("rpc read timeout")

        assert client.get("/arena/v1/collection/status").status_code == 503


def test_a_refusing_store_is_retried_rather_than_hit_by_every_caller():
    """While reusing a reading the page must not spend the store budget on every request."""
    from lab_arena.store import ArenaStoreUnavailable

    work = [{"mode": "live", "arm": "comparison", "assigned": 2, "accepted": 2,
             "failed": 0, "rejected": 0, "ready": 0, "expired": 0}]
    svc = make_service(work)
    with TestClient(create_app(svc)) as client:
        client.get("/arena/v1/collection/status").raise_for_status()
        svc._collection_status_cache = (0.0,) + svc._collection_status_cache[1:]
        svc.store._transport.rpc.side_effect = ArenaStoreUnavailable("rpc read timeout")
        svc.store._transport.rpc.reset_mock()

        for _ in range(5):
            assert client.get("/arena/v1/collection/status").status_code == 200
        assert svc.store._transport.rpc.call_count == 1


def test_a_slow_store_read_does_not_hold_other_callers():
    """While one caller waits out the store budget the rest must be served at once."""
    import threading

    work = [{"mode": "live", "arm": "comparison", "assigned": 6, "accepted": 2,
             "failed": 0, "rejected": 0, "ready": 0, "expired": 0}]
    svc = make_service(work)
    with TestClient(create_app(svc)) as client:
        client.get("/arena/v1/collection/status").raise_for_status()
        svc._collection_status_cache = (0.0,) + svc._collection_status_cache[1:]

        inside, release = threading.Event(), threading.Event()

        def slow_rpc(*_args, **_kwargs):
            inside.set()
            release.wait(5)
            return {"work": work}

        svc.store._transport.rpc.side_effect = slow_rpc
        slow = threading.Thread(target=lambda: client.get("/arena/v1/collection/status"))
        slow.start()
        try:
            assert inside.wait(5)
            # The second caller must not wait on the first caller's store read.
            reply = client.get("/arena/v1/collection/status")
            assert reply.status_code == 200
            assert reply.json()["run_counts_stale"] is True
            assert reply.json()["running_runs"] == 4
        finally:
            release.set()
            slow.join(5)
