import threading
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from lab_arena.api import create_app
from lab_arena.service import COLLECTION_STATUS_STALE_CEILING, ArenaService


def make_service(work, mode="live", quotes=True):
    config = SimpleNamespace(store=SimpleNamespace(_transport=Mock()), object_store=Mock(),
                             signer=Mock(), clock=lambda: datetime.now(timezone.utc),
                             chain=SimpleNamespace(current_settlement_epoch=lambda: 200))
    svc = ArenaService(config)
    svc.collection_mode = lambda: mode
    svc.collection_terms = lambda: {"offer_id": "dv-" + "a" * 64, "fixed_quotes": [1] if quotes else []}
    svc._collection_reward_active = lambda epoch: epoch == 200
    config.store._transport.rpc.return_value = {"work": work}
    return svc


def wait_for_refresh(svc, timeout=5.0):
    """Wait for the background status refresh, if one is running, to finish."""
    # perf_counter, not monotonic: some tests freeze the service's monotonic clock.
    deadline = time.perf_counter() + timeout
    while svc._collection_status_refreshing:
        assert time.perf_counter() < deadline, "background refresh did not finish"
        time.sleep(0.005)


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
    svc.store._transport.rpc.assert_called_once_with("collection_participation_work_v1", {})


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
    # An expired reading is never passed off as fresh: it is served only marked, and
    # exactly as it was, while the background refresh rechecks retirement.
    first = svc._collection_status_cache[2]
    assert svc.public_collection_status() == dict(first, run_counts_stale=True)
    wait_for_refresh(svc)
    assert svc.public_collection_status()["champion_rewards_off"] is True
    assert "run_counts_stale" not in svc.public_collection_status()
    # With no servable reading the caller rechecks retirement itself, at once.
    tick[0] = 31 + COLLECTION_STATUS_STALE_CEILING
    svc._collection_reward_active = lambda epoch: False
    assert svc.public_collection_status()["champion_rewards_off"] is False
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
        assert reply.json()["run_counts_stale"] is True
        wait_for_refresh(svc)
        # The refresh that hit the timeout republishes the reused counts, marked.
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
        wait_for_refresh(svc)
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


def expire(svc):
    svc._collection_status_cache = (0.0,) + svc._collection_status_cache[1:]


def blocking_rpc(work):
    inside, release, calls = threading.Event(), threading.Event(), []

    def rpc(function, params):
        calls.append(function)
        inside.set()
        assert release.wait(5)
        return {"work": work}

    return rpc, inside, release, calls


def test_an_expired_reading_is_served_at_once_while_one_refresh_runs():
    """The caller that finds the reading expired must not wait on the store either."""
    work = [{"mode": "live", "arm": "comparison", "assigned": 6, "accepted": 2,
             "failed": 0, "rejected": 0, "ready": 0, "expired": 0}]
    svc = make_service(work)
    first = svc.public_collection_status()
    expire(svc)
    rpc, inside, release, calls = blocking_rpc(work + [
        {"mode": "live", "arm": "pool", "assigned": 1, "accepted": 1,
         "failed": 0, "rejected": 0, "ready": 0, "expired": 0}])
    svc.store._transport.rpc.side_effect = rpc
    try:
        started = time.monotonic()
        served = svc.public_collection_status()
        assert time.monotonic() - started < 1.0
        assert served == dict(first, run_counts_stale=True)
        assert inside.wait(5)  # the refresh runs in the background
        assert svc._collection_status_refreshing is True
    finally:
        release.set()
    wait_for_refresh(svc)
    fresh = svc.public_collection_status()
    assert fresh["running_runs"] == 4 and fresh["verified_runs"] == 3
    assert "run_counts_stale" not in fresh
    assert calls == ["collection_participation_work_v1"]


def test_concurrent_expired_reads_start_a_single_refresh():
    work = [{"mode": "live", "arm": "comparison", "assigned": 2, "accepted": 1,
             "failed": 0, "rejected": 0, "ready": 0, "expired": 0}]
    svc = make_service(work)
    svc.public_collection_status()
    expire(svc)
    rpc, inside, release, calls = blocking_rpc(work)
    svc.store._transport.rpc.side_effect = rpc
    replies, errors = [], []

    def read():
        try:
            replies.append(svc.public_collection_status())
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    readers = [threading.Thread(target=read) for _ in range(16)]
    try:
        for reader in readers:
            reader.start()
        for reader in readers:
            reader.join(5)
        assert inside.wait(5)
        assert not errors and len(replies) == 16
        assert all(reply["run_counts_stale"] is True for reply in replies)
        assert calls == ["collection_participation_work_v1"]
    finally:
        release.set()
    wait_for_refresh(svc)
    assert calls == ["collection_participation_work_v1"]


@pytest.mark.parametrize("fail", [False, True])
def test_concurrent_cold_reads_share_one_store_read_and_retry_after_error(monkeypatch, fail):
    from concurrent.futures import ThreadPoolExecutor

    from lab_arena import service as service_module
    from lab_arena.store import ArenaStoreUnavailable

    work = [{"mode": "live", "arm": "comparison", "assigned": 2, "accepted": 1,
             "failed": 0, "rejected": 0, "ready": 0, "expired": 0}]
    svc = make_service(work)
    readers = 8
    # Release the store read only once all other callers are waiting on it.
    ready = threading.Barrier(readers, timeout=10)

    class SharedRead(service_module.Future):
        def result(self, timeout=None):
            ready.wait()
            return super().result(timeout)

    def read_work(function, params):
        ready.wait()
        if fail:
            raise ArenaStoreUnavailable("rpc read timeout")
        return {"work": work}

    monkeypatch.setattr(service_module, "Future", SharedRead)
    rpc = svc.store._transport.rpc
    rpc.side_effect = read_work
    with ThreadPoolExecutor(max_workers=readers) as pool:
        requests = [pool.submit(svc.public_collection_status) for _ in range(readers)]
        for request in requests:
            if fail:
                with pytest.raises(ArenaStoreUnavailable, match="rpc read timeout"):
                    request.result(timeout=15)
            else:
                assert request.result(timeout=15)["running_runs"] == 1
    assert rpc.call_count == 1
    rpc.side_effect = None
    rpc.return_value = {"work": work}
    assert svc.public_collection_status()["running_runs"] == 1
    assert rpc.call_count == (2 if fail else 1)


def test_past_the_ceiling_the_read_is_inline_and_refuses_as_before():
    from lab_arena import service as service_module
    from lab_arena.store import ArenaStoreUnavailable

    work = [{"mode": "live", "arm": "comparison", "assigned": 3, "accepted": 1,
             "failed": 0, "rejected": 0, "ready": 0, "expired": 0}]
    svc = make_service(work)
    svc.public_collection_status()
    _, mode, result, read_at = svc._collection_status_cache
    svc._collection_status_cache = (
        0.0, mode, result, read_at - service_module.COLLECTION_STATUS_STALE_CEILING - 1)
    caller = threading.get_ident()
    readers = []

    def refusing(function, params):
        readers.append(threading.get_ident())
        raise ArenaStoreUnavailable("rpc read timeout")

    svc.store._transport.rpc.side_effect = refusing
    with TestClient(create_app(svc)) as client:
        assert client.get("/arena/v1/collection/status").status_code == 503
    assert svc._collection_status_refreshing is False
    # An answering store is read inline by the caller, never served the aged reading.
    readers.clear()

    def answering(function, params):
        readers.append(threading.get_ident())
        return {"work": work}

    svc.store._transport.rpc.side_effect = answering
    fresh = svc.public_collection_status()
    assert "run_counts_stale" not in fresh and readers == [caller]


def test_a_refresh_thread_that_cannot_start_still_serves_the_reading(monkeypatch):
    from lab_arena import service as service_module

    work = [{"mode": "live", "arm": "comparison", "assigned": 4, "accepted": 1,
             "failed": 0, "rejected": 0, "ready": 0, "expired": 0}]
    svc = make_service(work)
    first = svc.public_collection_status()
    expire(svc)
    svc.store._transport.rpc.reset_mock()

    class NoThread:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(service_module.threading, "Thread", NoThread)
    assert svc.public_collection_status() == dict(first, run_counts_stale=True)
    assert svc._collection_status_refreshing is False
    assert svc.store._transport.rpc.call_count == 0
    monkeypatch.undo()
    # The next read tries again.
    svc.public_collection_status()
    wait_for_refresh(svc)
    assert svc.store._transport.rpc.call_count == 1


def test_a_background_refresh_that_cannot_derive_the_flags_stops_serving_them():
    """Before the background refresh such a caller got an error; it must again, rather
    than old enrolment and reward flags for up to the ceiling."""
    import pytest

    work = [{"mode": "live", "arm": "comparison", "assigned": 4, "accepted": 1,
             "failed": 0, "rejected": 0, "ready": 0, "expired": 0}]
    for broken in ("terms", "chain"):
        svc = make_service(work)
        first = svc.public_collection_status()
        expire(svc)

        def fail():
            raise TimeoutError(broken)

        if broken == "terms":
            svc.collection_terms = fail
        else:
            svc._config.chain = SimpleNamespace(current_settlement_epoch=fail)
        assert svc.public_collection_status() == dict(first, run_counts_stale=True)
        wait_for_refresh(svc)
        assert svc._collection_status_cache is None
        with pytest.raises(TimeoutError):
            svc.public_collection_status()
        assert svc._collection_status_refreshing is False


def test_status_reads_counts_from_the_full_readback_until_the_migration_is_applied():
    """916 is applied by an operator, possibly after the deploy; the page must not break."""
    from lab_arena.store import ArenaStoreError

    work = [{"mode": "live", "arm": "comparison", "assigned": 3, "accepted": 1,
             "failed": 0, "rejected": 0, "ready": 0, "expired": 0}]
    svc = make_service(work)
    calls = []

    def before_migration(function, params):
        calls.append(function)
        if function == "collection_participation_work_v1":
            raise ArenaStoreError("rpc collection_participation_work_v1 failed: HTTP 404",
                                  operation="rpc", resource=function, http_status=404,
                                  code="PGRST202")
        return {"work": work, "billing": "private", "enrollments": "private"}

    svc.store._transport.rpc.side_effect = before_migration
    with TestClient(create_app(svc)) as client:
        data = client.get("/arena/v1/collection/status").json()
    assert data["running_runs"] == 2 and data["verified_runs"] == 1
    assert calls == ["collection_participation_work_v1", "collection_participation_v1"]


def test_other_store_errors_from_the_new_readback_are_not_masked():
    from lab_arena.store import ArenaStoreError

    svc = make_service([])
    calls = []

    def broken(function, params):
        calls.append(function)
        raise ArenaStoreError("rpc failed: HTTP 500", operation="rpc", resource=function,
                              http_status=500, code="XX000")

    svc.store._transport.rpc.side_effect = broken
    with TestClient(create_app(svc), raise_server_exceptions=False) as client:
        assert client.get("/arena/v1/collection/status").status_code >= 500
    assert calls == ["collection_participation_work_v1"]
