from hashlib import sha256
import json

import pytest

from scripts.collection_ranked_prospecting import cli, plan, preview


def test_approved_priority_scopes_are_disjoint_and_cover_the_same_campaigns():
    manifest, batch, all_slots = plan()
    canary, first = preview("canary")
    remaining, later = preview("remainder")
    assert canary["slots"] + remaining["slots"] == all_slots
    assert {r[0] for r in all_slots} == {batch}
    assert [r[1] for r in all_slots] == list(range(72))
    assert (first["selected_slots"], later["selected_slots"]) == (2, 70)
    assert first["maximum_inference_microusd"] == 11_660_000
    assert later["maximum_inference_microusd"] == 408_100_000
    assert first["maximum_inference_microusd"] + later["maximum_inference_microusd"] == 419_760_000
    assert manifest["use"] == "evaluation_only" and manifest["split"] == "development"
    assert len({r["market"] for r in manifest["cases"]}) == 14
    for i in range(36):
        a, b = all_slots[2*i:2*i+2]
        assert a[2] == b[2] == f"RP-s{i+1}"
        assert [a[3], b[3]] == ["anthropic/claude-sonnet-5.5", "anthropic/claude-opus-5.5"]
        assert a[4] == b[4] == 1


def test_operator_preview_writes_native_receipt_once(tmp_path, capsys):
    receipt_path = tmp_path / "private" / "canary.json"
    argv = ["plan", "--scope", "canary", "--receipt", str(receipt_path)]
    assert cli(argv) == 0
    output = json.loads(capsys.readouterr().out)
    raw = receipt_path.read_bytes()
    assert raw.endswith(b"\n")
    assert json.loads(raw) == preview("canary")[0]
    assert sha256(raw).hexdigest() == output["scope_sha256"]
    with pytest.raises(ValueError, match="overwrite"):
        cli(argv)
    assert receipt_path.read_bytes() == raw
