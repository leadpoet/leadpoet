"""The broker records a completed reply's reported tokens for the capture summary, never failing the call over it."""
from lab_arena import store
from lab_arena.collection_broker import CollectionBroker


class _Broker:
    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def _rpc(self, name, request_id, **params):
        self.calls.append((name, request_id, params))
        if self.fail:
            raise RuntimeError("function collection_record_call_usage_v1 does not exist")


def _record(body, fail=False):
    broker = _Broker(fail)
    CollectionBroker._record_usage(broker, "req-1", body)
    return broker.calls


def test_records_reported_completion_and_reasoning_tokens():
    body = {"usage": {"completion_tokens": 300, "completion_tokens_details": {"reasoning_tokens": 120}}}
    assert _record(body) == [("collection_record_call_usage_v1", "req-1",
                              {"p_completion_tokens": 300, "p_reasoning_tokens": 120})]


def test_unreported_reasoning_stays_unknown_not_zero():
    assert _record({"usage": {"completion_tokens": 300}})[0][2] == {"p_completion_tokens": 300, "p_reasoning_tokens": None}
    assert _record({"usage": {"completion_tokens_details": {"reasoning_tokens": -1}}}) == []
    assert _record({}) == []


def test_a_failed_record_leaves_the_settled_call_alone():
    assert len(_record({"usage": {"completion_tokens": 1}}, fail=True)) == 1


def test_reads_responses_api_usage():
    body = {"object": "response", "usage": {"input_tokens": 900, "output_tokens": 250,
                                            "output_tokens_details": {"reasoning_tokens": 180}}}
    assert _record(body)[0][2] == {"p_completion_tokens": 250, "p_reasoning_tokens": 180}


def test_the_store_accepts_the_usage_function_with_the_broker_arguments():
    # The real store refuses an unregistered function, which the broker would swallow as unknown usage.
    names = [name for name, _ in store.FUNCTION_SIGNATURES["collection_record_call_usage_v1"]]
    assert names == ["p_job", "p_lease", "p_request", "p_completion_tokens", "p_reasoning_tokens"]
    _, request_id, params = _record({"usage": {"completion_tokens": 1}})[0]
    assert {"p_job", "p_lease", "p_request", *params} == set(names)
