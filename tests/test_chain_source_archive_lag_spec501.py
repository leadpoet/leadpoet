"""Replay real Finney snapshot reads while the archive trailed the live head.

After Finney runtime 501 the official archive endpoint load-balanced across
nodes that trailed the live finalized head by hundreds of blocks. They answer
null, or a JSON-RPC unknown-block error, for blocks they have not imported, and
every validator weight cycle failed. The fixture records every read-only RPC
answer, including those archive misses, for the current SN71 epoch and for the
just-finished epoch that weight signing normally reads.
"""

import json
from pathlib import Path

import pytest

from lab_arena.chain_source import ValidatorChainSourceV2, ValidatorChainSourceV2Error
from leadpoet_canonical.chain_source_v2 import ChainSourceV2Error


FIXTURE = Path(__file__).parent / "fixtures" / "chain_source_spec501_archive_lag.json"
JSON_RPC_ERROR = "chain RPC returned an authenticated error"


def _fixture():
    return json.loads(FIXTURE.read_bytes())


def _json_rpc_error():
    try:
        raise ChainSourceV2Error(JSON_RPC_ERROR)
    except ChainSourceV2Error as cause:
        try:
            raise ValidatorChainSourceV2Error("host chain RPC request failed") from cause
        except ValidatorChainSourceV2Error as wrapped:
            return wrapped


def _source(fixture, read, *, overrides=None):
    answers = {}
    for call in read["calls"]:
        key = (call["rpc"], call["method"], json.dumps(call["params"]))
        answers.setdefault(key, call)
    answers.update(overrides or {})
    seen = []

    def adapter(kind):
        def call(*, method, params, request_id):
            key = (kind, method, json.dumps(list(params)))
            seen.append(key)
            if key not in answers:
                raise AssertionError("unrecorded RPC %r" % (key,))
            if answers[key].get("json_rpc_error"):
                raise _json_rpc_error()
            return answers[key]["result"]

        return call

    source = ValidatorChainSourceV2(
        rpc_call=adapter("live"),
        archive_rpc_call=adapter("archive"),
        finalization_sleep=lambda _seconds: None,
        epoch_authority_supplier=lambda: {
            "mode": "stateful_v1",
            "cutover_manifest": dict(fixture["cutover_manifest"]),
        },
    )
    return source, seen


@pytest.mark.parametrize("index", [0, 1])
def test_recorded_reads_include_real_archive_misses(index):
    read = _fixture()["reads"][index]
    misses = [
        call for call in read["calls"]
        if call["rpc"] == "archive"
        and (call.get("json_rpc_error") or call.get("result", 0) is None)
    ]
    assert misses
    assert any(call["method"] == "chain_getBlockHash" for call in misses)


@pytest.mark.parametrize("index", [0, 1])
def test_snapshot_reads_blocks_the_archive_lacks_from_the_live_node(index):
    fixture = _fixture()
    read = fixture["reads"][index]
    source, seen = _source(fixture, read)
    snapshot = source.read_finalized_snapshot(
        netuid=fixture["netuid"], epoch_id=read["settlement_epoch_id"]
    )
    assert int(snapshot["header"]["block"]) == read["snapshot_block"]
    assert snapshot["epoch_authority"]["settlement_epoch_id"] == read["settlement_epoch_id"]
    assert snapshot["epoch_boundary"]["last_epoch_block"] == read["boundary_block"]
    assert any(rpc == "live" and method == "chain_getBlockHash" for rpc, method, _ in seen)


def test_just_finished_epoch_reads_its_predecessor_block_from_the_live_node():
    fixture = _fixture()
    read = fixture["reads"][1]
    source, seen = _source(fixture, read)
    source.read_finalized_snapshot(netuid=fixture["netuid"], epoch_id=read["settlement_epoch_id"])
    target = json.dumps([read["snapshot_block"]])
    assert ("archive", "chain_getBlockHash", target) in seen
    assert ("live", "chain_getBlockHash", target) in seen


def test_a_block_neither_node_has_still_fails_closed():
    fixture = _fixture()
    read = fixture["reads"][1]
    target = json.dumps([read["snapshot_block"]])
    source, _seen = _source(fixture, read, overrides={
        ("live", "chain_getBlockHash", target): {"result": None},
    })
    with pytest.raises(ChainSourceV2Error, match="settlement predecessor block hash"):
        source.read_finalized_snapshot(
            netuid=fixture["netuid"], epoch_id=read["settlement_epoch_id"]
        )


def _pair(archive, live):
    calls = []

    def adapter(kind, behavior):
        def call(**kwargs):
            calls.append(kind)
            if isinstance(behavior, BaseException):
                raise behavior
            return behavior

        return call

    source = ValidatorChainSourceV2(
        rpc_call=adapter("live", live), archive_rpc_call=adapter("archive", archive),
        epoch_authority_supplier=lambda: None,
    )
    return source, calls


def test_archive_null_block_read_uses_the_live_node():
    source, calls = _pair(None, "0x" + "ab" * 32)
    assert source._archive_call(method="chain_getBlockHash", params=[1], request_id=1) == "0x" + "ab" * 32
    assert calls == ["archive", "live"]


def test_archive_null_storage_is_a_real_answer():
    source, calls = _pair(None, "0x01")
    assert source._archive_call(method="state_getStorage", params=["0x00", "0x" + "ab" * 32], request_id=1) is None
    assert calls == ["archive"]


def test_archive_transport_failure_is_not_retried_on_the_live_node():
    source, calls = _pair(ValidatorChainSourceV2Error("host chain RPC returned an HTTP error"), "0x01")
    with pytest.raises(ValidatorChainSourceV2Error, match="HTTP error"):
        source._archive_call(method="state_getStorage", params=["0x00", "0x" + "ab" * 32], request_id=1)
    assert calls == ["archive"]


def test_archive_unknown_block_error_falls_back_and_keeps_the_live_failure():
    live_error = _json_rpc_error()
    source, calls = _pair(_json_rpc_error(), live_error)
    with pytest.raises(ValidatorChainSourceV2Error) as caught:
        source._archive_call(method="state_getStorage", params=["0x00", "0x" + "ab" * 32], request_id=1)
    assert caught.value is live_error
    assert calls == ["archive", "live"]
