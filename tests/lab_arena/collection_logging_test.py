"""A miner key whose OpenRouter workspace stores prompts funds no more work and earns nothing for the run."""
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from lab_arena import collection_intake as intake, collection_logging as logging_check, credentials as cr, store
from lab_arena.broker import ProviderResponse
from lead_order_vault import privacy
from tests.lab_arena import collection_provider_capture_before_receipt_test as paid
from tests.lab_arena.test_lab_arena_credentials import (
    MANAGEMENT_KEY, MINER_HOTKEY, RUNTIME_KEY, SUBMISSION_ID, FakeKms,
)

WORKSPACE = "11111111-2222-4333-8444-555555555555"
RUNTIME_HASH = hashlib.sha256(RUNTIME_KEY.encode()).hexdigest()
# OpenRouter's answers to the stored-content read, recorded December 1 2026.
STORED = (200, {"data": {"input": {"messages": [{"role": "user", "content": "hi"}]}, "output": {"choices": []}}})
NOT_STORED = (404, {"error": {"message": "Content not available for this generation", "code": 404}})
NOT_WRITTEN = (404, {"error": {"message": "Generation gen-exact-capture-test not found", "code": 404}})
JOB = "0b5f0f0e-1111-4222-8333-444444444444"
SHA = "sha256:" + "a" * 64
BANNED = "collection_logging_banned_hotkeys_v1"


class Clock:
    def __init__(self):
        self.now, self.slept = 0.0, []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def watch(*, strict=False, report=None):
    clock, reported = Clock(), []
    made = logging_check.Watch(report or (lambda request, generation: reported.append((request, generation))), strict=strict, clock=clock, sleep=clock.sleep)
    return made, clock, reported


def answers(*verdicts):
    """A read that gives each verdict in turn, then keeps giving the last."""
    left = list(verdicts)
    calls = []

    def read():
        calls.append(1)
        return left.pop(0) if len(left) > 1 else left[0]
    read.calls = calls
    return read


# -- the watch ----------------------------------------------------------------------


def test_a_stored_call_is_reported_once_and_ends_every_later_call():
    made, clock, reported = watch()
    stored, later = answers(privacy.STORED), answers(privacy.CLEAN)
    made.add("generate-1", "gen-1", stored)
    made.sweep()  # OpenRouter has not written the record yet, so nothing is read.
    assert not stored.calls
    clock.now += logging_check.RECORD_SECONDS
    made.add("generate-2", "gen-2", later)
    with pytest.raises(logging_check.PromptStored):
        made.sweep()
    assert reported == [("generate-1", "gen-1")]
    # A caller that swallowed the first refusal is refused again, without another read or report.
    for check in (made.sweep, made.settle, made.settle):
        with pytest.raises(logging_check.PromptStored):
            check()
    assert reported == [("generate-1", "gen-1")] and len(stored.calls) == 1 and not later.calls


def test_a_finding_that_could_not_be_recorded_still_ends_the_run_and_is_reported_again():
    attempts, recorded = [], []

    def report(request_id, generation_id):
        assert generation_id == "gen-1"
        attempts.append(request_id)
        if len(attempts) < 3:
            raise store.ArenaStoreError("rpc failed")
        recorded.append(request_id)
    made, clock, _ = watch(report=report)
    made.add("generate-1", "gen-1", answers(privacy.STORED))
    clock.now += logging_check.RECORD_SECONDS
    # The database is down for the read and for the first finish. The run is refused each time.
    for index, check in enumerate((made.sweep, made.settle, made.settle, made.settle)):
        with pytest.raises(logging_check.FindingUnavailable if index < 2 else logging_check.PromptStored):
            check()
    assert attempts == ["generate-1"] * 3 and recorded == ["generate-1"]


def test_a_run_whose_calls_were_not_stored_settles_after_waiting_for_the_newest_record():
    made, clock, reported = watch(strict=True)
    old, new = answers(privacy.CLEAN), answers(privacy.PENDING, privacy.PENDING, privacy.CLEAN)
    made.add("generate-1", "gen-1", old)
    clock.now += 60
    made.add("generate-2", "gen-2", new)
    made.settle()
    assert len(old.calls) == 1 and len(new.calls) == 3 and not reported and made.unchecked == 0
    assert clock.slept == [logging_check.RECORD_SECONDS, logging_check.RETRY_SECONDS, logging_check.RETRY_SECONDS]
    made.settle()  # Nothing is left to read.
    assert len(new.calls) == 3


@pytest.mark.parametrize("verdict,reads", [
    (privacy.UNKNOWN, logging_check.UNKNOWN_READS),  # OpenRouter answered with something else each time
    (privacy.PENDING, 5),  # final read would start at the settlement deadline
])
def test_a_call_openrouter_will_not_answer_for_is_counted_and_only_strict_mode_stops_the_run(verdict, reads):
    for strict in (False, True):
        made, clock, reported = watch(strict=strict)
        read = answers(verdict)
        made.add("generate-1", "gen-1", read)
        if strict:
            for _ in range(2):  # A retried acceptance is refused again.
                with pytest.raises(logging_check.PromptCheckUnavailable):
                    made.settle()
        else:
            made.settle()
        assert made.unchecked == 1 and len(read.calls) == reads and not reported
        assert clock.now <= logging_check.SETTLE_SECONDS


def test_a_slow_openrouter_holds_one_call_for_a_bounded_time():
    made, clock, _ = watch()

    def slow():
        clock.now += logging_check.READ_TIMEOUT_SECONDS
        return privacy.UNKNOWN
    for index in range(50):
        made.add(f"generate-{index}", f"gen-{index}", slow)
    clock.now += logging_check.RECORD_SECONDS
    started = clock.now
    made.sweep()
    assert clock.now - started <= logging_check.SWEEP_SECONDS + logging_check.READ_TIMEOUT_SECONDS
    made.settle()
    assert made.unchecked == 50


@pytest.mark.parametrize("verdict", [privacy.CLEAN, privacy.STORED])
def test_local_contention_cannot_exhaust_provider_reads(verdict):
    from lab_arena import collection_vault
    import base64

    made, clock, reported = watch(strict=True)
    gates, sent = [], []

    def gate(seconds, *, read):
        from contextlib import nullcontext
        assert read
        gates.append(seconds)
        if len(gates) <= 4:
            clock.now += seconds
            raise TimeoutError
        return nullcontext(seconds)

    def exchange(document, scope, timeout):
        sent.append((document["method"], scope["original_receipt"]))
        body = json.dumps({"content_verdict": verdict}).encode()
        return {"status": 200 if verdict == privacy.STORED else 404, "body_b64": base64.b64encode(body)}

    request = collection_vault.StandingRequest(
        SimpleNamespace(standing_call=exchange), "job", "lease", "generate-1", gate=gate)
    request.receipt = {"document": {}}
    transport = collection_vault.VaultTransport(request)
    made.add("generate-1", "gen-1", lambda: logging_check.stored_content(
        transport, "test-key", "gen-1", sealed=True))
    if verdict == privacy.STORED:
        with pytest.raises(logging_check.PromptStored):
            made.settle()
        assert reported == [("generate-1", "gen-1")]
    else:
        made.settle()
    assert sent == [("GET", request.receipt)] and made.unchecked == 0


@pytest.mark.parametrize("forwarded", [False, True, None])
def test_only_known_local_waits_are_deferred_and_settlement_stays_bounded(forwarded):
    from lab_arena.lead_orders.vault_client import VaultTransportError

    made, clock, _ = watch(strict=True)
    calls = []

    class Busy:
        def send(self, **request):
            calls.append(clock.now)
            clock.now += 1
            raise VaultTransportError("standing_vault_queue_timeout", forwarded=forwarded)

    made.add("generate-1", "gen-1", lambda: logging_check.stored_content(
        Busy(), "test-key", "gen-1", sealed=True))
    with pytest.raises(logging_check.PromptCheckUnavailable):
        made.settle()
    assert made.unchecked == 1
    if forwarded is False:
        assert len(calls) > logging_check.UNKNOWN_READS
        assert calls[-1] < logging_check.SETTLE_SECONDS
        assert made.unchecked_reasons == {"deadline_local_queue": 1}
    else:
        assert len(calls) == logging_check.UNKNOWN_READS
        assert made.unchecked_reasons == {"unknown": 1}


def test_busy_read_does_not_skip_a_later_stored_call_in_the_same_sweep():
    made, clock, reported = watch()
    made.add("first", "gen-1", answers(logging_check._BUSY))
    made.add("second", "gen-2", answers(privacy.STORED))
    clock.now += logging_check.RECORD_SECONDS
    with pytest.raises(logging_check.PromptStored):
        made.sweep()
    assert reported == [("second", "gen-2")]


def test_deferred_reads_cannot_starve_an_untried_stored_call():
    made, clock, reported = watch()
    attempts = []

    def busy():
        attempts.append(clock.now)
        clock.now += 1
        return logging_check._BUSY

    for i in range(int(logging_check.SWEEP_SECONDS)):
        made.add(str(i), "gen-" + str(i), busy)
    made.add("last", "gen-last", answers(privacy.STORED))
    clock.now += logging_check.RECORD_SECONDS
    made.sweep()  # All of this sweep's time went to local admission.
    clock.now += 1  # The retries are ready too.
    with pytest.raises(logging_check.PromptStored):
        made.sweep()
    assert reported == [("last", "gen-last")]
    assert len(attempts) == int(logging_check.SWEEP_SECONDS)


@pytest.mark.parametrize("first_answer", [privacy.PENDING, privacy.UNKNOWN])
def test_skipped_reads_do_not_displace_a_provider_retry(first_answer):
    made, clock, reported = watch()
    retry = answers(first_answer, privacy.STORED)

    def busy():
        clock.now += 1
        return logging_check._BUSY

    def slow():
        clock.now += logging_check.READ_TIMEOUT_SECONDS
        return privacy.CLEAN

    made.add("busy", "gen-busy", busy)
    made.add("retry", "gen-retry", retry)
    for i in range(5):
        made.add(str(i), "gen-" + str(i), slow)
    clock.now += logging_check.RECORD_SECONDS
    made.sweep()  # One slow response uses up the rest of this sweep.
    # The four skipped reads together take longer than settlement allows.
    with pytest.raises(logging_check.PromptStored):
        made.settle()
    assert reported == [("retry", "gen-retry")]
    assert len(retry.calls) == 2


def test_deadline_counts_unstarted_pending_and_unattributed_checks_once():
    made, clock, _ = watch()
    made.add("no-id", None, None)
    made.add("pending", "gen-1", answers(privacy.PENDING))

    def slow():
        clock.now += logging_check.READ_TIMEOUT_SECONDS
        return privacy.CLEAN

    for n in range(4):
        made.add(str(n), "gen-" + str(n + 2), slow)
    made.settle()
    made.settle()
    assert made.unchecked == 3
    assert made.unchecked_reasons == {"deadline_not_started": 1, "deadline_pending": 1, "unattributed": 1}


def test_finishing_run_waits_for_parallel_stored_prompt_read():
    made, clock, reported = watch()
    reading, release, finishing = threading.Event(), threading.Event(), threading.Event()

    def pending_read():
        reading.set()
        assert release.wait(3)
        return privacy.STORED

    def finish():
        finishing.set()
        made.settle()

    made.add("generate-1", "gen-1", pending_read)
    clock.now += logging_check.RECORD_SECONDS
    with ThreadPoolExecutor(max_workers=2) as pool:
        sweep = pool.submit(made.sweep)
        assert reading.wait(3)
        settlement = pool.submit(finish)
        assert finishing.wait(3)
        release.set()
        for future in (sweep, settlement):
            with pytest.raises(logging_check.PromptStored):
                future.result(timeout=3)
    assert reported == [("generate-1", "gen-1")]


def test_the_read_asks_openrouter_with_the_key_that_made_the_call():
    sent = []

    class Transport:
        def __init__(self, status, document):
            self.answer = ProviderResponse(status, {}, json.dumps(document).encode())

        def send(self, **request):
            sent.append(request)
            return self.answer

    assert logging_check.stored_content(Transport(*STORED), "test-key", "gen-1.a:b") == privacy.STORED
    assert logging_check.stored_content(Transport(*NOT_STORED), "test-key", "gen-1") == privacy.CLEAN
    assert logging_check.stored_content(Transport(*NOT_WRITTEN), "test-key", "gen-exact-capture-test") == privacy.PENDING
    assert sent[0]["max_response_bytes"] == 1024 * 1024
    assert sent[0]["method"] == "GET" and sent[0]["body"] == b""
    assert sent[0]["url"] == "https://openrouter.ai/api/v1/generation/content?id=gen-1.a%3Ab"
    assert sent[0]["headers"] == {"authorization": "Bearer test-key"}

    class Broken:
        def send(self, **request):
            raise RuntimeError("connection reset")

    assert logging_check.stored_content(Broken(), "test-key", "gen-1") == privacy.UNKNOWN
    assert logging_check.stored_content(Transport(200, ["not", "an", "object"]), "test-key", "gen-1") == privacy.UNKNOWN


def test_the_setting_is_one_of_three_modes(monkeypatch):
    monkeypatch.delenv(logging_check.SETTING, raising=False)
    assert logging_check.mode() == logging_check.PROOF
    monkeypatch.setenv(logging_check.SETTING, "strict")
    assert logging_check.mode() == logging_check.STRICT
    monkeypatch.setenv(logging_check.SETTING, "on")
    with pytest.raises(ValueError):
        logging_check.mode()


# -- enrollment ---------------------------------------------------------------------


def probe(workspace=None, destinations=None, key=None, managed=None):
    workspace = {"is_observability_io_logging_enabled": False, "is_observability_broadcast_enabled": True,
                 "is_data_discount_logging_enabled": False, **(workspace or {})}
    asked = []

    def http_get(url, bearer_token, timeout_seconds):
        asked.append((url, bearer_token))
        if url == cr.OPENROUTER_CURRENT_KEY_URL:
            return {"data": {"is_management_key": False, "disabled": False, "limit_remaining": 12.5,
                             "workspace_id": WORKSPACE, **(key or {})}}
        if url == cr.OPENROUTER_KEY_URL.format(key_hash=RUNTIME_HASH):
            return {"data": {"hash": RUNTIME_HASH, "disabled": False, "workspace_id": WORKSPACE, **(managed or {})}}
        if url == privacy.WORKSPACE_URL.format(workspace_id=WORKSPACE):
            return {"data": {"id": WORKSPACE, **workspace}}
        assert url == privacy.DESTINATIONS_URL.format(workspace_id=WORKSPACE)
        return destinations if destinations is not None else {"data": [], "total_count": 0}
    http_get.asked = asked
    return http_get


def enroll(http_get):
    kms = FakeKms()
    manager = cr.CredentialManager(kms_key_id="alias/key", kms_client=kms, http_get=http_get)
    sealed = manager.validate_openrouter_funding(
        {"openrouter_api_key": RUNTIME_KEY, "openrouter_management_key": MANAGEMENT_KEY},
        submission_id=SUBMISSION_ID, miner_hotkey=MINER_HOTKEY,
    )
    return sealed, kms


def test_a_funding_key_is_enrolled_only_from_a_workspace_that_keeps_nothing(monkeypatch):
    monkeypatch.delenv(logging_check.SETTING, raising=False)
    http_get = probe()
    sealed, kms = enroll(http_get)
    assert sealed and len(kms.encrypt_calls) == 1
    # The workspace and its destinations are read with the management key, never the runtime key.
    assert [token for _, token in http_get.asked] == [RUNTIME_KEY, MANAGEMENT_KEY, MANAGEMENT_KEY, MANAGEMENT_KEY]


@pytest.mark.parametrize("answers,code,retryable", [
    ({"workspace": {"is_observability_io_logging_enabled": True}}, privacy.LOGGING_ENABLED, False),
    ({"workspace": {"is_data_discount_logging_enabled": True}}, privacy.DATA_SHARING_ENABLED, False),
    ({"destinations": {"data": [{"id": "dst_1", "enabled": False}], "total_count": 1}},
     privacy.TRACE_DESTINATION_PRESENT, False),
    # Answers that prove nothing ask the miner to try again; they never enroll the key.
    ({"workspace": {"is_observability_io_logging_enabled": None}}, "credential_validation_unavailable", True),
    ({"destinations": {"data": "none"}}, "credential_validation_unavailable", True),
    ({"key": {"workspace_id": None}}, "credential_validation_unavailable", True),
    ({"managed": {"workspace_id": "99999999-2222-4333-8444-555555555555"}}, "credential_validation_unavailable", True),
])
def test_a_workspace_that_stores_or_forwards_prompts_is_refused_before_the_key_is_kept(
        monkeypatch, answers, code, retryable):
    monkeypatch.delenv(logging_check.SETTING, raising=False)
    kms = FakeKms()
    manager = cr.CredentialManager(kms_key_id="alias/key", kms_client=kms, http_get=probe(**answers))
    with pytest.raises(cr.CredentialError) as refused:
        manager.validate_openrouter_funding(
            {"openrouter_api_key": RUNTIME_KEY, "openrouter_management_key": MANAGEMENT_KEY},
            submission_id=SUBMISSION_ID, miner_hotkey=MINER_HOTKEY,
        )
    assert refused.value.code == code and refused.value.retryable is retryable and not kms.encrypt_calls


def test_switching_the_check_off_restores_the_two_ownership_probes(monkeypatch):
    monkeypatch.setenv(logging_check.SETTING, "off")
    http_get = probe(workspace={"is_observability_io_logging_enabled": True})
    sealed, _ = enroll(http_get)
    assert sealed and len(http_get.asked) == 2


# -- the intake ---------------------------------------------------------------------


class Ledger:
    """The intake's database: records each RPC and answers the two this control adds."""

    def __init__(self, *, barred=False, missing=None, report_fails=False):
        self.calls, self.barred, self.missing, self.report_fails = [], barred, missing, report_fails

    def rpc(self, name, params):
        self.calls.append((name, params))
        if name == self.missing:
            error = store.ArenaStoreError("rpc failed")
            error.store_error = {"operation": "rpc", "resource": name, "code": "PGRST202"}
            raise error
        if name == "collection_register_v1" and self.barred:
            return {"error": "collection_logging_barred"}
        if name == "collection_report_logging_v1" and self.report_fails:
            raise store.ArenaStoreError("rpc failed")
        if name == "collection_report_logging_v1":
            return {"status": "revoked", "registration_id": JOB}
        return {"status": "ok", "job_id": params.get("p_job")}

    def names(self):
        return [name for name, _ in self.calls]


def service(ledger, monkeypatch, check=None):
    monkeypatch.setattr(logging_check, "call_checks_active", lambda: True)
    if check is None:
        monkeypatch.delenv(logging_check.SETTING, raising=False)
    else:
        monkeypatch.setenv(logging_check.SETTING, check)
    return intake.CollectionIntake(ledger, SimpleNamespace(), "live")


def stored_run(made, ledger):
    """A run whose first miner-key call OpenRouter stored, with the record already written."""
    held = made.logging_watch({"job_id": JOB, "lease_token": "lease"})
    held._clock = lambda: 0.0
    held.add("generate-1", "gen-1", answers(privacy.STORED))
    held._clock = lambda: 1000.0
    return held


def test_a_run_with_a_stored_prompt_is_never_accepted_and_the_grant_is_revoked(monkeypatch):
    ledger = Ledger()
    made = service(ledger, monkeypatch)
    stored_run(made, ledger)
    # The worker retries an accepted completion that raised while the row still reads running.
    for _ in range(2):
        with pytest.raises(logging_check.PromptStored):
            made.complete(JOB, "lease", "accepted", {}, SHA, 7)
    assert ledger.calls == [("collection_report_logging_v1", {
        "p_job": JOB, "p_lease": store.hash_lease_token("lease"), "p_request": "generate-1", "p_generation": "gen-1"})]
    # The run is then closed as failed, which earns nothing, and its watch is dropped.
    made.complete(JOB, "lease", "failed", {}, None, 7)
    assert ledger.names() == ["collection_report_logging_v1", "collection_finish_v1"]
    assert ledger.calls[-1][1]["p_status"] == "failed" and not made._logging_watches


def test_a_run_that_already_failed_still_reports_its_stored_prompt(monkeypatch):
    ledger = Ledger(report_fails=True)
    made = service(ledger, monkeypatch)
    stored_run(made, ledger)
    with pytest.raises(logging_check.FindingUnavailable):
        made.complete(JOB, "lease", "rejected", {}, SHA, 7)
    assert ledger.names() == ["collection_report_logging_v1"]
    ledger.report_fails = False
    made.complete(JOB, "lease", "rejected", {}, SHA, 7)
    assert ledger.names()[1:] == ["collection_report_logging_v1", "collection_finish_v1"]


def test_a_clean_run_is_accepted_and_one_watch_serves_the_whole_run(monkeypatch):
    ledger = Ledger()
    made = service(ledger, monkeypatch)
    job = {"job_id": JOB, "lease_token": "lease"}
    held = made.logging_watch(job)
    assert made.logging_watch(dict(job)) is held
    held._clock = lambda: 0.0
    held.add("generate-1", "gen-1", answers(privacy.CLEAN))
    held._clock = lambda: 1000.0
    made.complete(JOB, "lease", "accepted", {}, SHA, 7)
    assert ledger.names() == ["collection_finish_v1"] and not made._logging_watches


def test_the_check_can_be_switched_off(monkeypatch):
    made = service(Ledger(), monkeypatch, "off")
    assert made.logging_watch({"job_id": JOB, "lease_token": "lease"}) is None


def test_pre_activation_dispatch_and_completion_get_no_logging_penalty(monkeypatch):
    from datetime import datetime

    worker = intake.CollectionIntake(Ledger(), SimpleNamespace(), "live")
    job = {"job_id": JOB, "lease_token": "lease"}
    boundary = datetime.fromisoformat(logging_check.ENFORCE_FROM).timestamp()
    monkeypatch.setenv(logging_check.SETTING, "strict")
    monkeypatch.setattr(logging_check.time, "time", lambda: boundary - 0.001)
    # A long-lived worker in strict mode must not penalize unknown responses during notice.
    assert worker.logging_watch(job) is None
    assert worker.complete(JOB, "lease", "accepted", {}, SHA, 7)["status"] == "ok"
    monkeypatch.setattr(logging_check.time, "time", lambda: boundary)
    assert worker.logging_watch(job) is not None


def test_db_grace_answer_for_a_late_receipt_does_not_hide_a_later_violation():
    reports = []

    def report(request, generation):
        reports.append((request, generation))
        return "cleared" if request == "old" else "revoked"

    made, _, _ = watch(strict=True, report=report)
    made.add("old", "gen-old", answers(privacy.STORED))
    made.add("new", "gen-new", answers(privacy.STORED))
    with pytest.raises(logging_check.PromptStored):
        made.settle()
    assert reports == [("old", "gen-old"), ("new", "gen-new")]


def test_signup_maps_atomic_ledger_bar_to_forbidden(monkeypatch):
    from tests.lab_arena.collection_intake_test import manager, registration
    ledger = Ledger(barred=True)
    worker = intake.CollectionIntake(ledger, manager(), "live")
    signed, keys = registration("R")
    with pytest.raises(intake.IntakeError) as refusal:
        worker.register(signed, signed["hotkey"], keys)
    assert refusal.value.code == "collection_logging_barred" and refusal.value.status == 403
    assert ledger.names() == ["collection_register_v1"]


def test_delayed_finding_cleared_by_operator_does_not_repeat_penalty():
    made, clock, _ = watch(report=lambda request, generation: "cleared")
    made.add("generate-1", "gen-1", answers(privacy.STORED))
    made.settle()
    made.sweep()
    assert made.unchecked == 0


# -- the broker ---------------------------------------------------------------------


class Funded(paid.Credentials):
    """The broker's intake: the run's key and its stored-prompt watch."""

    def __init__(self, held):
        self.held = held

    def logging_watch(self, job):
        assert job["job_id"] == "run"
        return self.held


class Upstream:
    def __init__(self, content):
        self.content, self.sent = content, []

    def send(self, **request):
        self.sent.append((request["method"], request["url"], request["headers"].get("authorization")))
        if request["method"] == "GET":
            status, document = self.content
            return ProviderResponse(status, {}, json.dumps(document).encode())
        return paid.response()


def broker(content, events):
    made, clock, reported = watch()
    held = paid.make_broker(paid.Database(events=events), events=events)
    held.intake, held.transport = Funded(made), Upstream(content)
    return held, clock, reported


@pytest.mark.parametrize("eligible", [False, True])
def test_reservation_cutover_binds_strict_watch_after_route_wait(monkeypatch, eligible):
    events = []
    monitor, _, _ = watch(strict=True)
    held, _, _ = broker(STORED, events)
    after_grace = False

    def current_watch(job, *, reservation_active=None):
        return monitor if (after_grace if reservation_active is None else reservation_active) else None

    original_rpc = held._rpc
    reservations = []
    def rpc(name, request, **kwargs):
        if name != "collection_reserve_call_v1":
            return original_rpc(name, request, **kwargs)
        reservations.append((request, kwargs))
        if eligible and len(reservations) == 1:
            return {"status": "route_backoff", "retry_after_seconds": 1}
        # DB time can still be before cutoff even if this reply arrives later.
        nonlocal after_grace
        after_grace = True
        return {"status": "reserved", "logging_enforced": eligible}

    def advance(seconds):
        nonlocal after_grace
        assert seconds == 1
        after_grace = True

    from lab_arena import collection_broker
    monkeypatch.setattr(collection_broker.time, "sleep", advance)
    held._rpc = rpc
    held.intake.logging_watch = current_watch
    raw = json.loads(paid.response().body)
    raw.pop("id")  # A 200 response without an attributable generation is unchecked.
    held.transport = paid.Transport(ProviderResponse(200, {}, json.dumps(raw).encode()))
    paid.call(held)
    if eligible:
        with pytest.raises(logging_check.PromptCheckUnavailable):
            monitor.settle()
    else:
        monitor.settle()
    assert monitor.unchecked == int(eligible)
    assert len(reservations) == (2 if eligible else 1) and reservations[0] == reservations[-1]


def test_every_miner_key_call_is_read_and_a_stored_one_stops_the_next_before_it_is_paid_for():
    events = []
    held, clock, reported = broker(STORED, events)
    paid.call(held)
    assert events == ["reserve", "receipt", "usage"] and len(held.transport.sent) == 1
    clock.now += logging_check.RECORD_SECONDS
    with pytest.raises(logging_check.PromptStored):
        paid.call(held)
    # The second call was never reserved or sent; the first one's content was read with the same key.
    assert events == ["reserve", "receipt", "usage"] and reported == [("generate-2", "gen-exact-capture-test")]
    assert held.transport.sent[1] == (
        "GET", "https://openrouter.ai/api/v1/generation/content?id=gen-exact-capture-test", "Bearer test-key")
    assert len(held.transport.sent) == 2


def test_a_call_that_was_not_stored_lets_the_run_go_on():
    events = []
    held, clock, reported = broker(NOT_STORED, events)
    paid.call(held)
    clock.now += logging_check.RECORD_SECONDS
    paid.call(held)
    assert events == ["reserve", "receipt", "usage"] * 2 and not reported
    assert [method for method, _, _ in held.transport.sent] == ["POST", "GET", "POST"]


@pytest.mark.parametrize("fault", ["missing", "conflict", "wrong_model", "credential", "synthetic"])
def test_unbound_success_is_counted_but_never_reported(fault):
    events = []
    held, clock, reported = broker(NOT_STORED, events)
    original = paid.response()
    body = json.loads(original.body)
    headers = {}
    if fault == "missing":
        body.pop("id")
    elif fault == "conflict":
        headers["x-generation-id"] = "gen-wrong"
    elif fault == "wrong_model":
        body["model"] = "other-model"
    elif fault == "credential":
        body["choices"][0]["message"]["content"] = "test-key"
    held.transport = paid.Transport(ProviderResponse(
        200, headers, json.dumps(body).encode(), internal_provenance="synthetic" if fault == "synthetic" else None))
    if fault in ("wrong_model", "credential"):
        from lab_arena.collection_broker import CollectionCallError
        with pytest.raises(CollectionCallError):
            paid.call(held)
    else:
        paid.call(held)
    monitor = held.intake.logging_watch(held.job)
    monitor.settle()
    assert monitor.unchecked == 1 and not reported
    assert events[:2] == ["reserve", "receipt"]


def test_interrupted_generation_is_checked_after_billing_receipt(tmp_path):
    from lab_arena.service import LocalObjectStore
    from lab_arena.broker import ProviderTransportError
    from lab_arena.collection_broker import CollectionCallError

    events = []
    held, clock, reported = broker(STORED, events)
    held.objects = LocalObjectStore(tmp_path)
    original_send = held.transport.send
    generation = "gen-interrupted"
    def interrupted(**request):
        if request["method"] == "POST":
            raise ProviderTransportError("ReadTimeout", openrouter_generation_id=generation, observed_status=200)
        return original_send(**request)
    held.transport.send = interrupted
    with pytest.raises(CollectionCallError):
        paid.call(held)
    assert events == ["reserve", "receipt"]
    with pytest.raises(logging_check.PromptStored):
        held.intake.logging_watch(held.job).settle()
    assert reported == [("generate-2", generation)]


@pytest.mark.parametrize("has_id,cost,unchecked", [(True, 0.01, 1), (True, 0, 0), (False, 0, 0)])
def test_non_success_provider_receipt_does_not_blame_miner(has_id, cost, unchecked):
    from lab_arena.collection_broker import CollectionCallError

    events = []
    held, _, reported = broker(STORED, events)
    body = {"error": {"code": 403, "message": "Provider refusal"}, "usage": {"cost": cost}}
    if has_id:
        body["id"] = "gen-provider-refusal"
    held.transport = paid.Transport(ProviderResponse(403, {}, json.dumps(body).encode()))
    with pytest.raises(CollectionCallError):
        paid.call(held)
    monitor = held.intake.logging_watch(held.job)
    monitor.settle()
    assert monitor.unchecked == unchecked and not reported
    assert events == ["reserve", "receipt"]


def test_ban_list_is_inactive_during_notice_and_refreshes_after_cutoff(monkeypatch):
    from datetime import datetime

    boundary = datetime.fromisoformat(logging_check.ENFORCE_FROM).timestamp()
    answers = [[MINER_HOTKEY], ["5other"]]

    def rpc(function, params):
        assert (function, params) == (BANNED, {})
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    arena = store.ArenaStore(SimpleNamespace(rpc=rpc))
    clock = Clock()
    banned = logging_check.BannedHotkeys(arena.collection_logging_banned_hotkeys, clock=lambda: clock.now)
    monkeypatch.setattr(logging_check.time, "time", lambda: boundary - 0.001)
    assert banned() == frozenset() and len(answers) == 2
    monkeypatch.setattr(logging_check.time, "time", lambda: boundary)
    assert banned() == {MINER_HOTKEY} and banned() == {MINER_HOTKEY}
    clock.now = 31.0
    assert banned() == {"5other"}


def _undefined(code, function):
    """The store error each transport raises for a missing function (psycopg keeps the cause)."""
    class UndefinedFunction(Exception):
        diag = SimpleNamespace(message_primary="function public.%s() does not exist" % function)

    error = store.ArenaStoreError("missing", operation="rpc", resource=BANNED, code=code)
    error.__cause__ = UndefinedFunction()
    return error


@pytest.mark.parametrize("code", ["PGRST202", "42883"])
def test_migration_817_still_missing_after_the_effective_time_reads_as_no_ban_list(monkeypatch, code):
    """The effective time starts miner penalties. It sets no deadline for applying 817."""
    from datetime import datetime

    boundary = datetime.fromisoformat(logging_check.ENFORCE_FROM).timestamp()
    installed, reads = False, []

    def rpc(function, params):
        assert (function, params) == (BANNED, {})
        reads.append(function)
        if not installed:
            raise _undefined(code, BANNED)
        return [MINER_HOTKEY]

    arena = store.ArenaStore(SimpleNamespace(rpc=rpc))
    clock = Clock()
    banned = logging_check.BannedHotkeys(arena.collection_logging_banned_hotkeys, clock=lambda: clock.now)
    monkeypatch.setattr(logging_check.time, "time", lambda: boundary - 0.001)
    assert banned() == frozenset() and not reads
    # Still not applied hours after the effective time: the database has no ban list yet.
    monkeypatch.setattr(logging_check.time, "time", lambda: boundary + 6 * 3600)
    assert banned() == frozenset() and len(reads) == 1
    installed = True
    clock.now = 31.0
    assert banned() == {MINER_HOTKEY}


def test_a_function_missing_inside_the_installed_ban_list_is_an_error():
    def rpc(function, params):
        raise _undefined("42883", "collection_open_logging_findings_v1")

    with pytest.raises(store.ArenaStoreError):
        store.ArenaStore(SimpleNamespace(rpc=rpc)).collection_logging_banned_hotkeys()


@pytest.mark.parametrize("answer", [store.ArenaStoreError("down", operation="rpc", resource=BANNED, code="57014"),
    {"hotkeys": []}, [""], None])
def test_a_ban_list_that_cannot_be_read_is_an_error_not_an_empty_list(answer):
    def rpc(function, params):
        if isinstance(answer, Exception):
            raise answer
        return answer

    with pytest.raises(store.ArenaStoreError):
        store.ArenaStore(SimpleNamespace(rpc=rpc)).collection_logging_banned_hotkeys()
