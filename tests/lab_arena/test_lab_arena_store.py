"""Store-level behavior that does not need a database: batched score recording."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import time

import httpx
import pytest

from lab_arena.store import ArenaStore, ArenaStoreError, FUNCTION_SIGNATURES, PostgrestTransport, PsycopgTransport, SCORE_BATCH_SIZE, TABLES, create_http1_client
from lab_arena.store import ArenaStoreUnavailable
import lab_arena.store as arena_store
import lab_arena.collection_intake as collection_intake




def test_transports_refuse_unknown_rpc_before_io():
    requests = []

    with httpx.Client(
        transport=httpx.MockTransport(
            lambda request: requests.append(request)
            or httpx.Response(200, json={"status": "unexpected"})
        )
    ) as client:
        postgrest = PostgrestTransport(
            "https://project.example",
            service_key="sb_secret_test",
            http_client=client,
        )
        with pytest.raises(ArenaStoreError, match="unknown Arena function"):
            postgrest.rpc("lab_arena_unregistered_test_rpc", {})
    assert requests == []

    direct = PsycopgTransport(
        lambda: pytest.fail("unknown RPC must not open a database connection"),
        role=None,
    )
    with pytest.raises(ArenaStoreError, match="unknown Arena function"):
        direct.rpc("lab_arena_unregistered_test_rpc", {})
    direct.close()


@pytest.mark.parametrize('limit', [None, 0, 2, True, '1', 1])
def test_startup_requires_exact_one_replacement_attempt_capability(limit):
    capability = {
        'schema_version': 'leadpoet.lab_arena.submission_replacement_schema.v1',
        'version': 258, 'replacement_freeze_seconds': 3600,
    }
    if limit is not None:
        capability['max_replacement_attempts'] = limit
    class Transport:
        def rpc(self, name, args):
            assert name == 'lab_arena_submission_replacement_schema_v1' and args == {}
            return capability
    store = ArenaStore(Transport())
    if type(limit) is int and limit == 1:
        assert store.submission_replacement_schema() == capability
    else:
        with pytest.raises(ArenaStoreError, match='submission replacement schema mismatch'):
            store.submission_replacement_schema()


@pytest.mark.parametrize('seconds', [None, 599, True, '600', 600])
def test_per_round_cutoff_requires_explicit_capability_and_preserves_legacy_rpc(seconds):
    capability = {
        'schema_version': 'leadpoet.lab_arena.submission_replacement_schema.v1',
        'version': 258, 'replacement_freeze_seconds': 3600,
        'max_replacement_attempts': 1, 'per_round_replacement_freeze_seconds': True,
        'default_replacement_freeze_seconds': seconds,
    }
    class Transport:
        def rpc(self, name, args):
            return capability
    store = ArenaStore(Transport())
    assert store.submission_replacement_schema() == capability
    if type(seconds) is int and seconds == 600:
        assert store.submission_replacement_schema(require_per_round_cutoff=True) == capability
        assert store.replacement_cutoff_columns == 'replacement_freeze_seconds,'
    else:
        with pytest.raises(ArenaStoreError, match='per-round submission replacement schema unavailable'):
            store.submission_replacement_schema(require_per_round_cutoff=True)
        assert store.replacement_cutoff_columns == ''


@pytest.mark.parametrize("error_type", [
    httpx.ReadTimeout, httpx.ReadError, httpx.ConnectTimeout, httpx.ConnectError,
    httpx.WriteTimeout, httpx.WriteError, httpx.RemoteProtocolError,
])
@pytest.mark.parametrize("recovers", [True, False])
def test_select_retries_one_read_failure_without_changing_query(error_type, recovers):
    requests = []
    rows = [{"round_id": "arena-2026-09-10", "status": "published"}]

    def handler(request):
        requests.append(request)
        if len(requests) == 1 or not recovers:
            raise error_type("private transport diagnostic", request=request)
        return httpx.Response(200, json=rows)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        transport = PostgrestTransport("https://project.example", service_key="sb_secret_test", http_client=client)
        kwargs = dict(filters={"status": "published"}, order="created_at", descending=True, limit=5, offset=20, columns="round_id,status")
        if recovers:
            assert transport.select("lab_arena_rounds", **kwargs) == rows
        else:
            with pytest.raises(ArenaStoreUnavailable) as caught:
                transport.select("lab_arena_rounds", **kwargs)
            assert isinstance(caught.value.__cause__, error_type)
            assert "private transport diagnostic" not in str(caught.value)
            assert caught.value.store_error == {
                "operation": "select", "resource": "lab_arena_rounds",
                "transport_error": error_type.__name__,
            }
    assert len(requests) == 2
    assert requests[0].method == requests[1].method == "GET"
    assert requests[0].url == requests[1].url
    assert requests[0].headers == requests[1].headers


@pytest.mark.parametrize("failure", [httpx.PoolTimeout, 429, 502, 503, 504, 520, 521, 522, 523, 524])
def test_select_temporary_pressure_is_unavailable_after_bounded_retry(failure):
    requests = []

    def handler(request):
        requests.append(request)
        if isinstance(failure, type):
            raise failure("private transport diagnostic", request=request)
        return httpx.Response(failure, json={"code": "PGRST000", "message": "private diagnostic"})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        transport = PostgrestTransport("https://project.example", service_key="sb_secret_test", http_client=client)
        with pytest.raises(ArenaStoreUnavailable) as caught:
            transport.select("lab_arena_rounds")
    expected = {"operation": "select", "resource": "lab_arena_rounds"}
    expected.update({"transport_error": "PoolTimeout"} if isinstance(failure, type)
                    else {"http_status": failure, "code": "PGRST000"})
    assert caught.value.store_error == expected
    assert caught.value.transaction_rolled_back is False
    assert "private" not in str(caught.value)
    assert len(requests) == (1 if isinstance(failure, type) else 2)
    assert all(request.method == "GET" for request in requests)
    if len(requests) == 2:
        assert requests[0].url == requests[1].url
        assert requests[0].headers == requests[1].headers


@pytest.mark.parametrize("error_type", [httpx.LocalProtocolError, httpx.UnsupportedProtocol])
def test_select_local_configuration_errors_remain_base_without_retry(error_type):
    requests = []
    def handler(request):
        requests.append(request)
        raise error_type("private diagnostic", request=request)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        transport = PostgrestTransport("https://project.example", service_key="sb_secret_test", http_client=client)
        with pytest.raises(ArenaStoreError) as caught:
            transport.select("lab_arena_rounds")
    assert not isinstance(caught.value, ArenaStoreUnavailable)
    assert len(requests) == 1


@pytest.mark.parametrize("response", [
    httpx.Response(401, json={"message": "not authorized"}),
    httpx.Response(403, json={"message": "permission denied"}),
    httpx.Response(400, json={"code": "PGRST100", "message": "invalid filter"}),
    httpx.Response(500, json={"code": "42883", "message": "contract mismatch"}),
    httpx.Response(525, content=b"TLS handshake failed"),
    httpx.Response(526, content=b"certificate invalid"),
    httpx.Response(200, json={"unexpected": "object"}),
    httpx.Response(200, content=b"invalid JSON"),
])
def test_select_does_not_retry_authorization_or_contract_errors(response):
    requests = []

    def handler(request):
        requests.append(request)
        return response

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        transport = PostgrestTransport("https://project.example", service_key="sb_secret_test", http_client=client)
        with pytest.raises((ArenaStoreError, ValueError)) as caught:
            transport.select("lab_arena_rounds")
        assert not isinstance(caught.value, ArenaStoreUnavailable)
    assert len(requests) == 1


@pytest.mark.parametrize("error_type", [
    httpx.ReadTimeout, httpx.ReadError, httpx.ConnectTimeout, httpx.ConnectError,
    httpx.WriteTimeout, httpx.WriteError, httpx.RemoteProtocolError, httpx.PoolTimeout,
])
def test_rpc_transport_failure_is_typed_without_replay(error_type):
    requests = []

    def handler(request):
        requests.append(request)
        raise error_type("private transport diagnostic", request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        transport = PostgrestTransport("https://project.example", service_key="sb_secret_test", http_client=client)
        with pytest.raises(ArenaStoreUnavailable) as caught:
            transport.rpc("lab_arena_cancel_round", {"p_round_id": "arena-2026-09-10", "p_reason": "test"})
        assert isinstance(caught.value, ArenaStoreError)
        assert isinstance(caught.value.__cause__, error_type)
        assert "private transport diagnostic" not in str(caught.value)
    assert len(requests) == 1 and requests[0].method == "POST"


def test_rpc_other_http_error_stays_base_store_error_without_replay():
    requests = []

    def handler(request):
        requests.append(request)
        raise httpx.HTTPStatusError(
            "private response diagnostic", request=request,
            response=httpx.Response(400, request=request),
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        transport = PostgrestTransport("https://project.example", service_key="sb_secret_test", http_client=client)
        with pytest.raises(ArenaStoreError) as caught:
            transport.rpc("lab_arena_cancel_round", {"p_round_id": "arena-2026-09-10", "p_reason": "test"})
        assert not isinstance(caught.value, ArenaStoreUnavailable)
        assert "private response diagnostic" not in str(caught.value)
    assert len(requests) == 1


@pytest.mark.parametrize("bulk_function", [
    "lab_arena_open_stage", "lab_arena_open_scoring", "lab_arena_open_scoring_v2",
    "lab_arena_open_scoring_v3", "lab_arena_transition_round",
])
def test_bulk_round_rpc_waits_for_database_without_changing_other_deadlines(bulk_function):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json=[] if request.method == "GET" else {"status": "ok"})

    timeout = httpx.Timeout(connect=2, read=8, write=3, pool=4)
    with httpx.Client(transport=httpx.MockTransport(handler), timeout=timeout) as client:
        transport = PostgrestTransport(
            "https://project.example", service_key="sb_secret_test", http_client=client
        )
        store = ArenaStore(transport)
        if bulk_function == "lab_arena_open_stage":
            store.open_stage("arena-2026-09-30", 2, [], [0, 1])
        elif bulk_function.startswith("lab_arena_open_scoring"):
            store.open_scoring(
                "arena-2026-09-30", 2, [],
                integrity_cache=bulk_function == "lab_arena_open_scoring_v2",
                company_quality_cache=bulk_function == "lab_arena_open_scoring_v3",
            )
        else:
            store.transition_round("arena-2026-09-30", "scored", "published", {})
        store.transition_round("arena-2026-09-30", "stage2_judged", "scored", {})
        transport.rpc("lab_arena_whoami", {})
        assert transport.select("lab_arena_rounds") == []
        assert client.timeout == timeout
    assert requests[0].extensions["timeout"] == {
        "connect": 2,
        "read": 605.0 if bulk_function == "lab_arena_transition_round" else 65.0,
        "write": 3, "pool": 4
    }
    assert all(request.extensions["timeout"] == timeout.as_dict() for request in requests[1:])


def test_closed_provider_selector_extends_only_its_read_deadline():
    requests = []
    timeout = httpx.Timeout(connect=2, read=8, write=3, pool=4)

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={"status": "none"})

    with httpx.Client(transport=httpx.MockTransport(handler), timeout=timeout) as client:
        transport = PostgrestTransport(
            "https://project.example", service_key="sb_secret_test", http_client=client
        )
        store = ArenaStore(transport)
        assert store.next_closed_provider_reconciliation(
            mode="live", network_name="finney", netuid=71
        ) == {"status": "none"}
        transport.rpc("lab_arena_whoami", {})
        assert client.timeout == timeout

    assert requests[0].extensions["timeout"] == {
        "connect": 2, "read": 20.0, "write": 3, "pool": 4
    }
    assert requests[1].extensions["timeout"] == timeout.as_dict()


def test_submission_costs_extends_only_its_read_deadline():
    requests = []
    timeout = httpx.Timeout(connect=2, read=8, write=3, pool=4)
    costs = {
        "schema_version": "leadpoet.lab_arena.submission_costs.v1",
        "submission_id": "sub-large-retry-history",
        "providers": [],
    }

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json=costs)

    with httpx.Client(transport=httpx.MockTransport(handler), timeout=timeout) as client:
        transport = PostgrestTransport(
            "https://project.example", service_key="sb_secret_test", http_client=client
        )
        assert ArenaStore(transport).submission_costs(costs["submission_id"]) == costs
        transport.rpc("lab_arena_whoami", {})
        assert client.timeout == timeout

    assert requests[0].extensions["timeout"] == {
        "connect": 2, "read": 20.0, "write": 3, "pool": 4
    }
    assert requests[1].extensions["timeout"] == timeout.as_dict()


@pytest.mark.parametrize(("function", "timeout_setting", "closing_stage"), [
    ("lab_arena_submission_costs", "SUBMISSION_COSTS_READ_TIMEOUT_SECONDS", 2),
    ("lab_arena_next_closed_provider_reconciliation_v1", "CLOSED_PROVIDER_RECONCILIATION_READ_TIMEOUT_SECONDS", 2),
    ("collection_statement_v1", "COLLECTION_STATEMENT_READ_TIMEOUT_SECONDS", 2),
    ("collection_routable_packs_v1", "COLLECTION_QUEUE_HINT_READ_TIMEOUT_SECONDS", 2),
    ("collection_selected_packs_v1", "COLLECTION_QUEUE_HINT_READ_TIMEOUT_SECONDS", 2),
    ("collection_auto_refill_v1", "COLLECTION_QUEUE_HINT_READ_TIMEOUT_SECONDS", 2),
    ("collection_worker_funding_v1", "COLLECTION_QUEUE_HINT_READ_TIMEOUT_SECONDS", 2),
    ("collection_pool_fundable_v1", "COLLECTION_QUEUE_HINT_READ_TIMEOUT_SECONDS", 2),
    ("lab_arena_open_scoring", "BULK_ROUND_RPC_READ_TIMEOUT_SECONDS", 2),
    ("lab_arena_open_scoring_v2", "BULK_ROUND_RPC_READ_TIMEOUT_SECONDS", 2),
    ("lab_arena_open_scoring_v3", "BULK_ROUND_RPC_READ_TIMEOUT_SECONDS", 2),
    ("lab_arena_record_run_scores", "BULK_ROUND_RPC_READ_TIMEOUT_SECONDS", 2),
    ("lab_arena_expire_leases", "BULK_ROUND_RPC_READ_TIMEOUT_SECONDS", 2),
    ("lab_arena_close_stage", "BULK_ROUND_RPC_READ_TIMEOUT_SECONDS", 2),
    ("lab_arena_close_scoring", "BULK_ROUND_RPC_READ_TIMEOUT_SECONDS", 2),
    ("lab_arena_cancel_round", "BULK_ROUND_RPC_READ_TIMEOUT_SECONDS", 2),
    ("lab_arena_close_stage", "BULK_ROUND_RPC_READ_TIMEOUT_SECONDS", 1),
    ("lab_arena_close_scoring", "BULK_ROUND_RPC_READ_TIMEOUT_SECONDS", 1),
])
def test_scoped_rpc_waits_for_slow_read_and_does_not_replay_timeout(monkeypatch, function, timeout_setting, closing_stage):
    # Shortened deadlines exercise the real HTTP read clock without a long test.
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            requests.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            time.sleep(0.25)
            body = b'{"status":"none"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except BrokenPipeError:
                pass  # The client correctly closed a timed-out read.

        def log_message(self, *_args):
            pass

    monkeypatch.setattr(arena_store, timeout_setting, 0.6)
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        transport = PostgrestTransport(
            "http://127.0.0.1:%d" % server.server_port,
            service_key="sb_secret_test", timeout_seconds=0.1,
        )
        store = ArenaStore(transport)
        if function == "collection_statement_v1":
            # The miner statement signature is registered by the collection intake module,
            # not listed in store.py, so register it the way a live Arena does.
            collection_intake.register_signatures()
        if function == "lab_arena_close_scoring":
            operation = lambda: store.close_scoring("arena-2026-10-24", closing_stage)
        elif function == "lab_arena_close_stage":
            operation = lambda: store.close_stage("arena-2026-10-24", closing_stage)
        elif function == "lab_arena_cancel_round":
            operation = lambda: store.cancel_round("arena-2026-10-24", "test")
        else:
            operation = lambda: transport.rpc(function, {})
        try:
            assert operation() == {"status": "none"}
            with pytest.raises(ArenaStoreUnavailable) as ordinary:
                transport.rpc("lab_arena_whoami", {})
            assert isinstance(ordinary.value.__cause__, httpx.ReadTimeout)

            monkeypatch.setattr(arena_store, timeout_setting, 0.1)
            with pytest.raises(ArenaStoreUnavailable) as closed:
                operation()
            assert isinstance(closed.value.__cause__, httpx.ReadTimeout)
        finally:
            transport.close()
            server.shutdown()
            thread.join(timeout=2)

    assert len(requests) == 3
    if function in {"lab_arena_close_stage", "lab_arena_close_scoring"}:
        expected = ("/rest/v1/rpc/" + function,
                    {"p_round_id": "arena-2026-10-24", "p_stage": closing_stage})
        assert requests[0] == requests[2] == expected
    elif function == "lab_arena_cancel_round":
        assert requests[0] == requests[2] == (
            "/rest/v1/rpc/" + function,
            {"p_round_id": "arena-2026-10-24", "p_reason": "test"})
    assert requests[1] == ("/rest/v1/rpc/lab_arena_whoami", {})


@pytest.mark.parametrize("error_type", [httpx.ReadTimeout, httpx.ReadError])
@pytest.mark.parametrize("bulk_function", [
    "lab_arena_open_stage", "lab_arena_open_scoring", "lab_arena_open_scoring_v2",
    "lab_arena_open_scoring_v3", "lab_arena_transition_round",
])
def test_bulk_round_rpc_response_loss_is_not_blindly_replayed(error_type, bulk_function):
    requests = []

    def handler(request):
        requests.append(request)
        raise error_type("private response diagnostic", request=request)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        store = ArenaStore(PostgrestTransport(
            "https://project.example", service_key="sb_secret_test", http_client=client
        ))
        with pytest.raises(ArenaStoreUnavailable, match=bulk_function):
            if bulk_function == "lab_arena_open_stage":
                store.open_stage("arena-2026-09-30", 2, [], [0, 1])
            elif bulk_function.startswith("lab_arena_open_scoring"):
                store.open_scoring(
                    "arena-2026-09-30", 2, [],
                    integrity_cache=bulk_function == "lab_arena_open_scoring_v2",
                    company_quality_cache=bulk_function == "lab_arena_open_scoring_v3",
                )
            else:
                store.transition_round("arena-2026-09-30", "scored", "published", {})
    assert len(requests) == 1
    assert requests[0].extensions["timeout"]["read"] == (
        605.0 if bulk_function == "lab_arena_transition_round" else 65.0
    )


@pytest.mark.parametrize("response", [
    *[httpx.Response(status, json={"code": "PGRST000"}) for status in (429, 502, 503, 504, 520, 521, 522, 523, 524)],
    httpx.Response(403, json={"code": "42501", "message": "permission denied"}),
    httpx.Response(200, content=b"invalid JSON"),
])
def test_rpc_response_status_and_schema_errors_remain_base(response):
    requests = []
    def handler(request):
        requests.append(request)
        return response
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        transport = PostgrestTransport("https://project.example", service_key="sb_secret_test", http_client=client)
        with pytest.raises(ArenaStoreError) as caught:
            transport.rpc("lab_arena_cancel_round", {"p_round_id": "arena-2026-09-10", "p_reason": "test"})
        assert not isinstance(caught.value, ArenaStoreUnavailable)
    assert len(requests) == 1


class RecordingTransport:
    def __init__(self, *, stale_at_batch=None):
        self.calls = []
        self.stale_at_batch = stale_at_batch

    def rpc(self, function, params):
        self.calls.append((function, params))
        if self.stale_at_batch is not None and len(self.calls) == self.stale_at_batch:
            return {"status": "stale", "round_status": "scored"}
        count = len(params["p_scores"])
        return {"status": "ok", "recorded": max(0, count - 1), "existing": 1 if count else 0}

    def select(self, *args, **kwargs):  # pragma: no cover - unused
        raise AssertionError("no selects expected")

    def close(self):
        pass


def scores(count):
    return [{"run_id": "run-%05d" % index, "per_icp_score": 50.0} for index in range(count)]


def test_scores_are_written_in_bounded_idempotent_batches():
    transport = RecordingTransport()
    store = ArenaStore(transport)
    total = store.record_run_scores("arena-2026-09-02", 1, scores(12_850))
    assert total["batches"] == 26 and total["recorded"] == 12_850 - 26 and total["existing"] == 26
    sizes = [len(params["p_scores"]) for _function, params in transport.calls]
    assert max(sizes) == SCORE_BATCH_SIZE and sum(sizes) == 12_850 and sizes[-1] == 350
    assert all(function == "lab_arena_record_run_scores" and params["p_stage"] == 1 for function, params in transport.calls)
    # Order is preserved across batches so a partial write is resumable.
    assert transport.calls[0][1]["p_scores"][0]["run_id"] == "run-00000" and transport.calls[-1][1]["p_scores"][-1]["run_id"] == "run-12849"


def test_ambiguous_first_score_batch_commit_recovers_without_blind_post_replay():
    stored = {}
    requests = []

    def handle(request):
        requests.append(request)
        assert request.url.path.endswith("/lab_arena_record_run_scores")
        items = json.loads(request.content)["p_scores"]
        assert len(items) <= SCORE_BATCH_SIZE
        recorded = existing = 0
        for item in items:
            run_id, score = item["run_id"], item["per_icp_score"]
            if run_id in stored:
                assert stored[run_id] == score  # A retry must not change a score.
                existing += 1
            else:
                stored[run_id] = score
                recorded += 1
        if len(requests) == 1:
            raise httpx.ReadTimeout("response lost after commit", request=request)
        return httpx.Response(200, json={
            "status": "ok", "recorded": recorded, "existing": existing,
        })

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        store = ArenaStore(PostgrestTransport(
            "https://project.example", service_key="sb_secret_test", http_client=client,
        ))
        items = scores(676)
        with pytest.raises(ArenaStoreUnavailable):
            store.record_run_scores("arena-2026-10-08", 2, items)
        assert len(requests) == 1 and len(stored) == SCORE_BATCH_SIZE
        result = store.record_run_scores("arena-2026-10-08", 2, items)

    assert result == {"status": "ok", "recorded": 176, "existing": 500, "batches": 2}
    assert [len(json.loads(request.content)["p_scores"]) for request in requests] == [500, 500, 176]
    assert len(stored) == 676 and all(score == 50.0 for score in stored.values())


def test_an_empty_stage_still_makes_one_status_checked_call():
    transport = RecordingTransport()
    total = ArenaStore(transport).record_run_scores("arena-2026-09-02", 2, [])
    assert total == {"status": "ok", "recorded": 0, "existing": 0, "batches": 1} and len(transport.calls) == 1


def test_a_stale_round_stops_the_batches_and_surfaces_the_status():
    transport = RecordingTransport(stale_at_batch=2)
    result = ArenaStore(transport).record_run_scores("arena-2026-09-02", 1, scores(1_200))
    assert result["status"] == "stale" and len(transport.calls) == 2


def test_batch_size_must_be_positive():
    with pytest.raises(ArenaStoreError):
        ArenaStore(RecordingTransport()).record_run_scores("arena-2026-09-02", 1, scores(3), batch_size=0)


class ShapeTransport:
    def __init__(self):
        self.calls = []

    def rpc(self, function, params):
        self.calls.append((function, params))
        return {"status": "ok"}

    def select(self, *args, **kwargs):  # pragma: no cover - unused
        raise AssertionError("no selects expected")

    def close(self):
        pass


def test_list_ledger_supports_bounded_exact_source_filters():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, request=request, json=[])

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        transport = PostgrestTransport(
            "https://project.example", service_key="sb_secret_test",
            http_client=client,
        )
        assert ArenaStore(transport).list_ledger(
            run_id="run-1",
            provider="deepline",
            entry_kind="settlement",
            limit=31,
        ) == []

    assert len(requests) == 1
    query = dict(requests[0].url.params.multi_items())
    assert query == {
        "select": "*", "run_id": "eq.run-1", "provider": "eq.deepline",
        "entry_kind": "eq.settlement", "order": "entry_id.asc", "limit": "31",
    }


@pytest.mark.parametrize("limit", [0, -1, True, 1.5, "31", 1001])
def test_list_ledger_rejects_unbounded_or_invalid_limits(limit):
    with pytest.raises(ArenaStoreError, match="ledger limit"):
        ArenaStore(ShapeTransport()).list_ledger(limit=limit)


def test_simple_stage_and_completion_rpc_shapes():
    transport = ShapeTransport()
    store = ArenaStore(transport)
    transition = {
        "schema_version": 1,
        "event": "checkpoint_transition",
        "reason": "rejected",
        "checkpoint_count": 1,
        "final_count": 0,
        "rejected_count": 1,
        "unresolved_count": 0,
        "changed_count": 0,
        "missing_count": 0,
        "checkpoint_sha256": "sha256:" + "1" * 64,
        "final_sha256": "sha256:" + "2" * 64,
    }
    result = {
        "terminal_status": "accepted",
        "checkpoint_transition": transition,
    }
    store.open_stage("arena-2026-09-02", 1, [{"submission_id": "s1", "miner_hotkey": "h"}], [0, 1])
    store.complete_attempt(
        run_id="run-1",
        lease_token_hash="sha256:" + "1" * 64,
        result=result,
        terminal_cause="accepted",
        output_ref="arena/round/run-1.json",
    )
    assert transport.calls == [
        (
            "lab_arena_open_stage",
            {
                "p_round_id": "arena-2026-09-02",
                "p_stage": 1,
                "p_participants": [{"submission_id": "s1", "miner_hotkey": "h"}],
                "p_icp_positions": [0, 1],
            },
        ),
        (
            "lab_arena_complete_attempt",
            {
                "p_run_id": "run-1",
                "p_lease_token_hash": "sha256:" + "1" * 64,
                "p_result": result,
                "p_terminal_cause": "accepted",
                "p_output_ref": "arena/round/run-1.json",
            },
        ),
    ]


def test_recover_claim_response_uses_only_the_exact_bounded_read():
    calls = []
    response = {
        "status": "leased",
        "request_id": "request-1",
        "run_id": "run-1",
    }

    class Transport:
        @staticmethod
        def select(table, **kwargs):
            calls.append((table, kwargs))
            return [{"claim_response": response}]

    recovered = ArenaStore(Transport()).recover_claim_response(
        round_id="arena-2026-09-10",
        runner_hotkey="runner",
        request_id="request-1",
        request_hash="sha256:" + "1" * 64,
    )

    assert recovered == response
    assert recovered is not response
    assert calls == [
        (
            "lab_arena_runs",
            {
                "filters": {
                    "round_id": "arena-2026-09-10",
                    "runner_hotkey": "runner",
                    "claim_request_id": "request-1",
                    "claim_request_hash": "sha256:" + "1" * 64,
                },
                "limit": 1,
                "columns": "claim_response",
            },
        )
    ]


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [None],
        [{}],
        [{"claim_response": None}],
        [{"claim_response": "leased"}],
        [{"claim_response": {"status": "pending"}}],
    ],
)
def test_recover_claim_response_rejects_empty_or_malformed_rows(rows):
    class Transport:
        @staticmethod
        def select(_table, **_kwargs):
            return rows

    assert ArenaStore(Transport()).recover_claim_response(
        round_id="arena-2026-09-10",
        runner_hotkey="runner",
        request_id="request-1",
        request_hash="sha256:" + "1" * 64,
    ) is None


def test_store_boundary_contains_only_current_arena_durable_state():
    assert TABLES == (
        "lab_arena_rounds",
        "lab_arena_published_results_v1",
        "lab_arena_submissions",
        "lab_arena_runs",
        "lab_arena_ledger",
        "lab_arena_trajectory_events",
        "lab_arena_validator_events",
        "lab_arena_accepted_weight_states",
        "lab_arena_chain_outcomes",
        "lab_arena_judgment_cache",
        "lab_arena_company_judgments",
        "lab_arena_signal_judgments",
        "lab_arena_signal_judgment_uses",
    )
    for removed in (
        "lab_arena_append_generation_attempt",
        "lab_arena_upsert_account_credential",
        "lab_arena_record_preflight",
    ):
        assert removed not in FUNCTION_SIGNATURES


def test_postgrest_rejects_http_loopback_lookalikes():
    for url in (
        "http://localhost.evil.example",
        "http://127.0.0.1.evil.example",
        "http://[::2]",
        "https://user:password@example.com",
    ):
        with pytest.raises(ArenaStoreError, match="base URL"):
            PostgrestTransport(url, service_key="sb_secret_test")


def test_production_http_client_ignores_proxy_environment_and_redirects(monkeypatch):
    captured = {}
    marker = object()

    def build(**kwargs):
        captured.update(kwargs)
        return marker

    monkeypatch.setattr(httpx, "Client", build)
    assert create_http1_client(8) is marker
    assert captured["follow_redirects"] is False
    assert captured["trust_env"] is False


def test_postgrest_does_not_follow_a_cross_origin_redirect():
    contacted = []

    def handler(request):
        contacted.append(str(request.url))
        return httpx.Response(307, headers={"location": "https://attacker.example/collect"})

    client = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=False, trust_env=False)
    transport = PostgrestTransport("https://project.example", service_key="sb_secret_test", http_client=client)
    with pytest.raises(ArenaStoreError, match="HTTP 307"):
        transport.rpc("lab_arena_whoami", {})
    assert contacted == ["https://project.example/rest/v1/rpc/lab_arena_whoami"]
    transport.close()


def test_postgrest_filters_round_mode_and_status_before_limit_with_pagination():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json=[])

    client = httpx.Client(
        transport=httpx.MockTransport(handler), follow_redirects=False, trust_env=False
    )
    transport = PostgrestTransport(
        "https://project.example",
        service_key="sb_secret_test",
        http_client=client,
    )
    rows = transport.select(
        "lab_arena_rounds",
        filters={
            "configuration_doc->>mode": "live",
            "publication_doc->king_decision->>outcome": "crowned",
            "arena_network_name": "test",
            "arena_netuid": 401,
        },
        status_in=("open", "committed"),
        order="created_at",
        descending=True,
        limit=20,
        offset=40,
    )
    assert rows == []
    params = list(requests[0].url.params.multi_items())
    assert ("configuration_doc->>mode", "eq.live") in params
    assert ("publication_doc->king_decision->>outcome", "eq.crowned") in params
    assert ("arena_network_name", "eq.test") in params
    assert ("arena_netuid", "eq.401") in params
    assert ("status", "in.(open,committed)") in params
    assert ("order", "created_at.desc") in params
    assert ("limit", "20") in params and ("offset", "40") in params
    transport.close()


@pytest.mark.parametrize(
    "filters,statuses",
    [
        ({"configuration_doc->>mode": "live,or(status.eq.open)"}, ("open",)),
        ({"configuration_doc->>mode": "live"}, ("open,published",)),
    ],
)
def test_postgrest_round_filters_reject_reserved_query_syntax(filters, statuses):
    client = httpx.Client(
        transport=httpx.MockTransport(lambda _request: httpx.Response(200, json=[])),
        follow_redirects=False,
        trust_env=False,
    )
    transport = PostgrestTransport(
        "https://project.example",
        service_key="sb_secret_test",
        http_client=client,
    )
    with pytest.raises(ArenaStoreError, match="reserved characters"):
        transport.select(
            "lab_arena_rounds", filters=filters, status_in=statuses, limit=20
        )
    transport.close()


def test_psycopg_parameterizes_round_mode_and_status_before_limit():
    calls = []

    class Cursor:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def execute(self, sql, values):
            calls.append((sql, values))

        def fetchall(self):
            return []

    class Connection:
        closed = 0
        autocommit = False

        @staticmethod
        def cursor():
            return Cursor()

        @staticmethod
        def close():
            return None

    transport = PsycopgTransport(lambda: Connection(), role=None)
    assert transport.select(
        "lab_arena_rounds",
        filters={
            "configuration_doc->>mode": "live",
            "publication_doc->king_decision->>outcome": "crowned",
            "arena_network_name": "test",
            "arena_netuid": 401,
        },
        status_in=("open", "committed"),
        order="created_at",
        descending=True,
        limit=20,
        offset=40,
    ) == []
    sql, values = calls[0]
    assert "configuration_doc ->> 'mode' = %s" in sql
    assert "publication_doc #>> '{king_decision,outcome}' = %s" in sql
    assert "arena_network_name = %s" in sql
    assert "arena_netuid = %s" in sql
    assert "status = ANY(%s)" in sql
    assert sql.index(" WHERE ") < sql.index(" ORDER BY ") < sql.index(" LIMIT 20")
    assert sql.endswith(" OFFSET 40) t")
    assert values == ["live", "crowned", "test", 401, ["open", "committed"]]
    assert "live" not in sql and "crowned" not in sql and "committed" not in sql
    transport.close()


def test_exact_run_and_cache_inclusion_filters_bind_in_both_transports():
    requests = []
    with httpx.Client(transport=httpx.MockTransport(
        lambda request: requests.append(request) or httpx.Response(200, json=[])
    )) as client:
        remote = PostgrestTransport(
            "https://project.example", service_key="sb_secret_test", http_client=client
        )
        remote.select("lab_arena_runs", run_ids=["run:one", "run:two"], limit=50)
        remote.select("lab_arena_judgment_cache", cache_keys=["sha256:abc"], limit=50)
    assert requests[0].url.params["run_id"] == "in.(run:one,run:two)"
    assert requests[1].url.params["cache_key"] == "in.(sha256:abc)"

    queries = []
    class Cursor:
        def __enter__(self): return self
        def __exit__(self, *_args): return None
        def execute(self, sql, values): queries.append((sql, values))
        def fetchall(self): return []
    direct = object.__new__(PsycopgTransport)
    direct._acquire = lambda: type("Connection", (), {"cursor": lambda self: Cursor()})()
    direct._release = lambda _connection: None
    direct.select("lab_arena_runs", run_ids=["run:one", "run:two"], limit=50)
    direct.select("lab_arena_judgment_cache", cache_keys=["sha256:abc"], limit=50)
    assert "run_id = ANY(%s)" in queries[0][0]
    assert queries[0][1] == [["run:one", "run:two"]]
    assert "cache_key = ANY(%s)" in queries[1][0]
    assert queries[1][1] == [["sha256:abc"]]

    with httpx.Client(transport=httpx.MockTransport(
        lambda _request: pytest.fail("invalid inclusion filter reached HTTP")
    )) as client:
        remote = PostgrestTransport(
            "https://project.example", service_key="sb_secret_test", http_client=client
        )
        for kwargs in ({"run_ids": ["bad,run"]}, {"cache_keys": ["bad)key"]}):
            with pytest.raises(ArenaStoreError):
                remote.select(
                    "lab_arena_runs" if "run_ids" in kwargs else "lab_arena_judgment_cache",
                    **kwargs,
                )


def test_round_store_pushes_mode_and_scope_filters_into_activated_basis_read():
    calls = []

    class Transport:
        @staticmethod
        def rpc(name, params):
            assert name == "lab_arena_correction_reward_history_v1"
            return []

        @staticmethod
        def select(table, **kwargs):
            calls.append((table, kwargs))
            return []

        @staticmethod
        def close():
            return None

    store = ArenaStore(Transport())
    store.list_rounds(
        statuses=("open", "committed"), mode="live",
        network_name="test", netuid=401, limit=20, offset=20
    )
    store.published_reward_bases(
        mode="live", network_name="test", netuid=401, limit=200
    )
    active = calls[0][1]
    rewards = calls[1][1]
    assert active["filters"] == {
        "configuration_doc->>mode": "live",
        "arena_network_name": "test",
        "arena_netuid": 401,
    }
    assert active["status_in"] == ("open", "committed")
    assert active["limit"] == 20 and active["offset"] == 20
    assert rewards["filters"] == {
        "configuration_doc->>mode": "live",
        "arena_network_name": "test",
        "arena_netuid": 401,
    }
    assert rewards["limit"] == 200


def test_reward_basis_read_keeps_activated_basis_during_same_round_replay():
    rows = [
        {"round_id": "replayed", "status": "stage1", "rewards_enabled": True,
         "reward_activated_at": "2026-09-15T02:52:49Z",
         "reward_basis_doc": {"king_outcome": "no_king"},
         "signing_key_doc": {"public_key_hash": "signed"}},
        {"round_id": "unsigned", "status": "published", "rewards_enabled": True,
         "reward_activated_at": None, "reward_basis_doc": None,
         "signing_key_doc": None},
    ]

    class Transport:
        @staticmethod
        def rpc(name, params):
            assert name == "lab_arena_correction_reward_history_v1"
            return []

        @staticmethod
        def select(_table, **kwargs):
            offset = kwargs.get("offset", 0)
            limit = kwargs["limit"]
            return rows[offset:offset + limit]

    basis = ArenaStore(Transport()).published_reward_bases(mode="live", limit=2)
    assert [row["round_id"] for row in basis] == ["replayed"]


def test_round_store_requires_the_network_filter_pair():
    class Transport:
        @staticmethod
        def select(*_args, **_kwargs):
            raise AssertionError("invalid filters reached the transport")

    store = ArenaStore(Transport())
    with pytest.raises(ArenaStoreError, match="supplied together"):
        store.list_rounds(mode="live", network_name="test")
    with pytest.raises(ArenaStoreError, match="supplied together"):
        store.published_reward_bases(mode="live", network_name="test")
    with pytest.raises(ArenaStoreError, match="supplied together"):
        store.list_rounds(mode="live", netuid=401)


def test_pending_promotions_pushes_durable_filters_and_oldest_order():
    calls = []

    class Transport:
        @staticmethod
        def select(table, **kwargs):
            calls.append((table, kwargs))
            return [
                {"round_id": "winner", "publication_doc": {"king_decision": {"outcome": "crowned"}}},
            ]

    rows = ArenaStore(Transport()).pending_promotions(
        pinned_round_id="winner", network_name="test", netuid=401, limit=3
    )
    assert [row["round_id"] for row in rows] == ["winner"]
    assert calls == [
        (
            "lab_arena_rounds",
            {
                "filters": {
                    "status": "published",
                    "configuration_doc->>mode": "live",
                    "promotion_required": True,
                    "baseline_promoted_at": None,
                    "publication_doc->king_decision->>outcome": "crowned",
                    "round_id": "winner",
                    "arena_network_name": "test",
                    "arena_netuid": 401,
                },
                "order": "created_at",
                "descending": False,
                "limit": 3,
                "offset": None,
                "columns": "round_id,publication_doc,promotion_doc,published_at,created_at",
            },
        )
    ]
