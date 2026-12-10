"""Replay a real Finney finalized snapshot read while the archive trailed the head.

After Finney runtime 501 the official archive endpoint fell hundreds of
blocks behind the live finalized head. It answered ``chain_getBlockHash`` for
the current SN71 epoch boundary with ``null`` and the validator stopped. The
fixture records every read-only RPC answer from that read.
"""

import json
from pathlib import Path

import pytest

from lab_arena.chain_source import ValidatorChainSourceV2
from leadpoet_canonical.chain_source_v2 import ChainSourceV2Error


FIXTURE = Path(__file__).parent / "fixtures" / "chain_source_spec501_archive_lag.json"


def _replay(fixture, *, overrides=None):
    answers = {}
    for call in fixture["calls"]:
        key = (call["rpc"], call["method"], json.dumps(call["params"]))
        answers.setdefault(key, call["result"])
    for key, value in (overrides or {}).items():
        answers[key] = value
    seen = []

    def adapter(kind):
        def call(*, method, params, request_id):
            key = (kind, method, json.dumps(list(params)))
            seen.append(key)
            if key not in answers:
                raise AssertionError("unrecorded RPC %r" % (key,))
            return answers[key]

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


def test_recorded_boundary_was_unknown_to_the_archive():
    fixture = json.loads(FIXTURE.read_bytes())
    boundary = fixture["boundary_block"]
    archive_hash = [
        call["result"] for call in fixture["calls"]
        if call["rpc"] == "archive" and call["method"] == "chain_getBlockHash"
        and call["params"] == [boundary]
    ]
    assert archive_hash == [None]
    assert fixture["boundary_block"] < fixture["finalized_block"]


def test_snapshot_reads_the_boundary_from_the_live_node_when_the_archive_trails():
    fixture = json.loads(FIXTURE.read_bytes())
    source, seen = _replay(fixture)
    snapshot = source.read_finalized_snapshot(
        netuid=fixture["netuid"], epoch_id=fixture["settlement_epoch_id"]
    )
    authority = snapshot["epoch_authority"]
    boundary = snapshot["epoch_boundary"]
    assert int(snapshot["header"]["block"]) == fixture["finalized_block"]
    assert authority["settlement_epoch_id"] == fixture["settlement_epoch_id"]
    assert authority["last_epoch_block"] == fixture["boundary_block"]
    assert boundary["last_epoch_block"] == fixture["boundary_block"]
    assert boundary["subnet_epoch_index"] == authority["subnet_epoch_index"]
    # The hint found the boundary directly; the head-anchored search that
    # probed blocks the archive did not have is not needed.
    probed = {
        json.loads(params)[0] for rpc, method, params in seen
        if method == "chain_getBlockHash" and rpc == "archive"
    }
    assert fixture["boundary_block"] in probed
    assert fixture["boundary_block"] - 1 in probed
    assert ("live", "chain_getBlockHash", json.dumps([fixture["boundary_block"]])) in seen


def test_a_trailing_archive_never_supplies_a_hash_the_live_node_lacks():
    fixture = json.loads(FIXTURE.read_bytes())
    boundary = fixture["boundary_block"]
    answers = {
        ("live", "chain_getBlockHash", json.dumps([boundary])): None,
    }
    source, _seen = _replay(fixture, overrides=answers)
    with pytest.raises(ChainSourceV2Error, match="subnet epoch search block hash"):
        source.read_finalized_snapshot(
            netuid=fixture["netuid"], epoch_id=fixture["settlement_epoch_id"]
        )
