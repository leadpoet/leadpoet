"""Free privacy reads never crowd out paid requests, and a paid request the vault
never received is sent again within its original deadline."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from threading import Barrier
from types import SimpleNamespace
import ssl
import time

import pytest

from lab_arena import collection_vault
from lab_arena.collection_vault import StandingRequest
from lab_arena.lead_orders import vault_client
from lab_arena.lead_orders.vault_client import VaultClient, VaultUnavailable
from lead_order_vault import envelope, privacy
from scripts.prepare_collection_experiment import (
    VAULT_READ_PERMITS,
    VAULT_REQUEST_PERMITS,
    lock_pool_vault_request,
)

PAID = {"method": "POST", "url": "https://openrouter.ai/api/v1/chat/completions"}
READ = {"method": "GET", "url": privacy.CONTENT_URL + "?id=gen-1"}


def _request(send, gate=None, request="generate-4"):
    scoped = StandingRequest(SimpleNamespace(standing_call=send), "job", "lease", request, gate=gate)
    scoped.receipt = {"document": {}}  # a read follows an earlier paid receipt
    return scoped


@pytest.fixture
def no_pause(monkeypatch):
    monkeypatch.setattr(collection_vault, "_UNSENT_RETRY_DELAYS", (0.0, 0.0))


def test_warm_permit_scan_avoids_directory_creation(tmp_path, monkeypatch):
    from pathlib import Path

    # A waiting worker probes every slot. No writes or mkdir/stat exception
    # path should be needed once the first wave has created the directories.
    root = tmp_path / "new" / "offers"
    with ExitStack() as full:
        for lane in range(VAULT_REQUEST_PERMITS):
            full.enter_context(lock_pool_vault_request(root, lane, 2))
        monkeypatch.setattr(Path, "mkdir", lambda *a, **kw: pytest.fail("recreating a warm permit"))
        for read in (True, False):
            with pytest.raises(TimeoutError):
                full.enter_context(lock_pool_vault_request(root, 0, 0.05, read=read))


def test_reads_use_only_their_band_and_a_paid_request_still_enters(tmp_path):
    sent = []

    def send(document, scope, timeout):
        sent.append(document["method"])
        return {"receipt": {"document": {}}}

    gate = lambda lane: lambda seconds, **kind: lock_pool_vault_request(tmp_path, lane, seconds, **kind)
    with ExitStack() as reads:
        for lane in range(VAULT_READ_PERMITS):
            reads.enter_context(lock_pool_vault_request(tmp_path, lane, 5, read=True))
        started = time.monotonic()
        with pytest.raises(VaultUnavailable) as busy:
            _request(send, gate(40)).call(dict(READ, timeout_seconds=8), 8)
        assert busy.value.code == "standing_vault_queue_timeout" and busy.value.forwarded is False
        assert time.monotonic() - started < collection_vault.READ_GATE_SECONDS + 0.5
        assert _request(send, gate(40)).call(dict(PAID, timeout_seconds=2), 2)["receipt"]
    assert sent == ["POST"]


@pytest.mark.parametrize("free_lane", range(VAULT_READ_PERMITS))
def test_privacy_read_reaches_the_only_free_permit_before_timeout(tmp_path, free_lane):
    sent = []

    def send(document, scope, timeout):
        sent.append((document["method"], scope["original_receipt"]))
        return {"status": 404}

    with ExitStack() as busy:
        for lane in range(VAULT_READ_PERMITS):
            if lane != free_lane:
                busy.enter_context(lock_pool_vault_request(tmp_path, lane, 5, read=True))
        gate = lambda seconds, **kind: lock_pool_vault_request(tmp_path, 0, seconds, **kind)
        request = _request(send, gate)
        assert request.call(dict(READ), 8) == {"status": 404}
    assert sent == [("GET", request.receipt)]


def test_peak_paid_load_leaves_all_32_privacy_permits_available(tmp_path):
    # Reproduce the observed peak with lanes that used to land in the read
    # band and lanes that collide when mapped into the 80 paid-only slots.
    with ExitStack() as requests:
        for lane in range(96, 96 + 2 * 59, 2):
            requests.enter_context(lock_pool_vault_request(tmp_path, lane, 1))
        for lane in range(32):
            requests.enter_context(lock_pool_vault_request(tmp_path, lane, 0.25, read=True))
        with pytest.raises(TimeoutError):
            requests.enter_context(lock_pool_vault_request(tmp_path, 32, 0.05, read=True))


def test_full_read_band_leaves_80_paid_permits_and_no_113th_request(tmp_path):
    assert VAULT_REQUEST_PERMITS == 112
    with ExitStack() as requests:
        for lane in range(32):
            requests.enter_context(lock_pool_vault_request(tmp_path, lane, 1, read=True))
        for lane in range(80):
            requests.enter_context(lock_pool_vault_request(tmp_path, 111, 0.5))
        with pytest.raises(TimeoutError):
            requests.enter_context(lock_pool_vault_request(tmp_path, 111, 0.05))


def test_a_paid_request_may_use_a_free_read_permit(tmp_path):
    def send(document, scope, timeout):
        return {"receipt": {"document": {}}}

    with ExitStack() as paid:
        for lane in range(VAULT_REQUEST_PERMITS - VAULT_READ_PERMITS):
            paid.enter_context(lock_pool_vault_request(tmp_path, lane, 5))
        # Leave just one shared permit, last in lane 100's probe order.
        for offset in range(VAULT_READ_PERMITS - 1):
            paid.enter_context(lock_pool_vault_request(tmp_path, 100 + offset * 5, 1, read=True))
        request = _request(send, lambda seconds: lock_pool_vault_request(tmp_path, 100, seconds))
        assert request.call(dict(PAID, timeout_seconds=1), 1)["receipt"]
        reader = _request(send, lambda seconds, **kind: lock_pool_vault_request(tmp_path, 3, seconds, **kind))
        assert reader.call(dict(READ, timeout_seconds=8), 8)["receipt"]


def test_waiting_read_finds_late_release_before_paid_overflow(tmp_path, monkeypatch):
    from scripts import prepare_collection_experiment as pool

    # Release the last slot in lane zero's stride only after its first scan.
    clock = [0.0]
    with ExitStack() as full, ExitStack() as last:
        for lane in range(80):
            full.enter_context(lock_pool_vault_request(tmp_path, lane, 5))
        for offset in range(32):
            (last if offset == 31 else full).enter_context(
                lock_pool_vault_request(tmp_path, offset * 5, 5, read=True))

        def sleep(delay):
            first = not clock[0]
            clock[0] += delay
            if first:
                last.close()
                with pytest.raises(TimeoutError):
                    with lock_pool_vault_request(tmp_path, 155, 0.05):
                        pytest.fail("paid overflow took a waiting reader's slot")

        monkeypatch.setattr(pool, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=sleep))
        with lock_pool_vault_request(tmp_path, 0, 1, read=True):
            assert 0 < clock[0] < 1
        # A departed waiter must never strand overflow capacity.
        with lock_pool_vault_request(tmp_path, 155, 1):
            pass


def test_waiter_signal_never_blocks_read_admission_or_paid_deadlines(tmp_path):
    import fcntl
    import os

    marker = tmp_path / ".vault-read-waiters"
    marker.mkdir()
    fd = os.open(marker, os.O_DIRECTORY | os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        # Even a suspended borrower holding the probe cannot block a read.
        with lock_pool_vault_request(tmp_path, 0, 1, read=True):
            pass
        fcntl.flock(fd, fcntl.LOCK_SH)
        with ExitStack() as paid:
            for lane in range(80):
                paid.enter_context(lock_pool_vault_request(tmp_path, lane, 1))
            with pytest.raises(TimeoutError):
                paid.enter_context(lock_pool_vault_request(tmp_path, 81, 0.1))
    finally:
        os.close(fd)


@pytest.mark.parametrize("released", [68, 75])  # 20th step and final slot of lane zero's stride.
def test_paid_waiter_finds_a_released_paid_slot_within_its_budget(tmp_path, monkeypatch, released):
    from scripts import prepare_collection_experiment as pool

    clock = [0.0]
    with ExitStack() as busy, ExitStack() as late:
        for lane in range(112):
            (late if lane == released else busy).enter_context(lock_pool_vault_request(tmp_path, lane, 2))

        def sleep(delay):
            clock[0] += delay
            late.close()

        monkeypatch.setattr(pool, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=sleep))
        with lock_pool_vault_request(tmp_path, 0, 1) as left:
            assert 0 < left < 1


def test_an_admitted_read_keeps_its_whole_budget_and_a_paid_wait_is_spent():
    gates, sent = [], []

    @contextmanager
    def gate(seconds, **kind):
        gates.append((seconds, kind))
        time.sleep(0.05)
        yield seconds - 0.05

    def send(document, scope, timeout):
        sent.append((document["timeout_seconds"], timeout))
        return {"receipt": {"document": {}}}

    _request(send, gate).call(dict(READ, timeout_seconds=8), 8)
    _request(send, gate).call(dict(PAID, timeout_seconds=60), 60)
    assert gates[0] == (collection_vault.READ_GATE_SECONDS, {"read": True})
    assert gates[1] == (60, {})
    assert sent[0] == (8, 8)
    assert sent[1][0] == sent[1][1] and 59.9 < sent[1][1] < 60


@pytest.mark.parametrize("failure", [
    VaultUnavailable("vault_unreachable", forwarded=False, reason="connect_timeout"),
    VaultUnavailable("vault_unverified", forwarded=False, reason="base_owner"),
])
def test_a_paid_request_the_vault_never_received_is_sent_again(failure, no_pause):
    calls = []

    def send(document, scope, timeout):
        calls.append((dict(scope), timeout))
        if len(calls) == 1:
            raise failure
        return {"receipt": {"document": {"generation_id": "gen-2"}}}

    request = _request(send)
    assert request.call(dict(PAID, timeout_seconds=120), 120)["receipt"]["document"]["generation_id"] == "gen-2"
    assert [scope for scope, _ in calls] == [request.scope, request.scope]
    assert 60 <= calls[1][1] <= 120
    assert request.receipt == {"document": {"generation_id": "gen-2"}}


@pytest.mark.parametrize("gated", [False, True])
def test_a_repeated_request_asks_the_vault_only_for_its_remaining_time(gated, monkeypatch, no_pause):
    clock = [1000.0]
    monkeypatch.setattr(collection_vault.time, "monotonic", lambda: clock[0])
    sent = []

    @contextmanager
    def gate(seconds):
        yield seconds

    def send(document, scope, timeout):
        sent.append((document["timeout_seconds"], timeout))
        if len(sent) == 1:
            clock[0] += 50
            raise VaultUnavailable("vault_unreachable", forwarded=False, reason="connect_timeout")
        return {"receipt": {"document": {}}}

    _request(send, gate if gated else None).call(dict(PAID, timeout_seconds=120), 120)
    assert sent[0] == (120, 120)
    assert sent[1][0] == sent[1][1] and 69 <= sent[1][1] <= 70


@pytest.mark.parametrize("failure", [
    VaultUnavailable("vault_unreachable", forwarded=None, reason="read_timeout"),
    VaultUnavailable("vault_standing_reservation_unavailable", forwarded=False, status=403),
    VaultUnavailable("vault_vault_error", forwarded=None, status=500),
    VaultUnavailable("standing_vault_receipt_invalid", forwarded=None),
])
def test_a_paid_request_that_may_have_been_sent_or_was_refused_is_never_repeated(failure, no_pause):
    calls = []

    def send(document, scope, timeout):
        calls.append(timeout)
        raise failure

    with pytest.raises(VaultUnavailable) as caught:
        _request(send).call(dict(PAID, timeout_seconds=120), 120)
    assert caught.value is failure and len(calls) == 1


def test_unsent_retries_are_bounded_and_keep_the_original_deadline(no_pause):
    calls = []

    def send(document, scope, timeout):
        calls.append(timeout)
        raise VaultUnavailable("vault_unreachable", forwarded=False, reason="connect_error")

    with pytest.raises(VaultUnavailable):
        _request(send).call(dict(PAID, timeout_seconds=120), 120)
    assert len(calls) == 1 + len(collection_vault._UNSENT_RETRY_DELAYS)
    assert calls == sorted(calls, reverse=True) and calls[-1] <= 120


def test_no_retry_once_half_the_budget_is_gone(monkeypatch, no_pause):
    clock = [1000.0]
    monkeypatch.setattr(collection_vault.time, "monotonic", lambda: clock[0])
    calls = []

    def send(document, scope, timeout):
        calls.append(timeout)
        clock[0] += 61
        raise VaultUnavailable("vault_unreachable", forwarded=False, reason="connect_timeout")

    with pytest.raises(VaultUnavailable):
        _request(send).call(dict(PAID, timeout_seconds=120), 120)
    assert calls == [120]


def test_reads_are_not_repeated_by_the_request(no_pause):
    calls = []

    def send(document, scope, timeout):
        calls.append(timeout)
        raise VaultUnavailable("vault_unreachable", forwarded=False, reason="connect_timeout")

    with pytest.raises(VaultUnavailable):
        _request(send).call(dict(READ, timeout_seconds=8), 8)
    assert calls == [8]


def test_a_read_waits_as_long_as_the_vault_can_work_on_it():
    client = VaultClient({"url": "https://unused.invalid"}, "token")
    seen = []

    def post(path, document, timeout):
        seen.append(timeout)
        raise VaultUnavailable("stop", forwarded=None)

    client._post = post
    with pytest.raises(VaultUnavailable):
        client.standing_call(dict(READ, timeout_seconds=8), {}, 8)
    assert seen == [privacy.CONTENT_TIMEOUT_SECONDS + envelope.STANDING_CONSUME_TIMEOUT_SECONDS
                    + vault_client.VAULT_OVERHEAD_SECONDS]


def _verifying_client(monkeypatch, *, fails=False, pause=0.3):
    verified = []

    def connect(deployment):
        verified.append(1)
        time.sleep(pause)
        return {"compose_hash": "c"}, "pem"

    def on_chain(deployment, identity, rpc, batch=False):
        if fails:
            raise vault_client.trust.TrustError("Base does not confirm the vault (rate_limited).")
        return "owner"

    monkeypatch.setattr(vault_client.trust, "connect", connect)
    monkeypatch.setattr(vault_client.trust, "on_chain", on_chain)
    monkeypatch.setattr(vault_client.trust, "tls_context", lambda pem: ssl.create_default_context())
    return VaultClient({"url": "https://unused.invalid"}, "token", batch_owner_reads=True), verified


def test_concurrent_connect_failures_verify_the_vault_once(monkeypatch):
    client, verified = _verifying_client(monkeypatch, pause=0)
    first = client._pinned()
    monkeypatch.setattr(vault_client.trust, "connect",
                        lambda d: verified.append(1) or time.sleep(0.3) or ({"compose_hash": "c"}, "pem"))
    start = Barrier(12)

    def failed():
        start.wait()
        return client._pinned(failed=first)

    with ThreadPoolExecutor(12) as pool:
        clients = list(pool.map(lambda _: failed(), range(12)))
    assert len({id(c) for c in clients}) == 1 and clients[0] is not first
    assert len(verified) == 2


def test_callers_that_waited_take_a_failed_verification_without_reading_base_again(monkeypatch):
    client, verified = _verifying_client(monkeypatch, fails=True)
    start, outcomes = Barrier(8), []

    def caller():
        start.wait()
        try:
            client._pinned()
        except VaultUnavailable as exc:
            outcomes.append((exc.code, exc.forwarded, exc.reason))

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda _: caller(), range(8)))
    assert outcomes == [("vault_unverified", False, "base_owner")] * 8
    assert len(verified) == 1
    # A later caller verifies afresh.
    with pytest.raises(VaultUnavailable):
        client._pinned()
    assert len(verified) == 2


def test_waiters_take_an_unexpected_verification_failure(monkeypatch):
    client, verified = _verifying_client(monkeypatch)
    monkeypatch.setattr(vault_client.trust, "tls_context",
                        lambda pem: (_ for _ in ()).throw(RuntimeError("unexpected")))
    start, outcomes = Barrier(6), []

    def caller():
        start.wait()
        try:
            client._pinned()
        except VaultUnavailable as exc:
            outcomes.append(exc.code)
        except RuntimeError:
            outcomes.append("unexpected")

    with ThreadPoolExecutor(6) as pool:
        list(pool.map(lambda _: caller(), range(6)))
    assert sorted(outcomes) == ["unexpected"] + ["vault_unverified"] * 5
    assert len(verified) == 1
