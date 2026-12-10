"""Withdrawing staged offers never removes an input that a remaining offer still reaches."""

from hashlib import sha256
import json

import pytest

from scripts import withdraw_staged_offers as withdraw


def digest(name):
    return sha256(name.encode()).hexdigest()


def batch(name):
    return "pool-" + digest(name)


@pytest.fixture
def paid(tmp_path):
    root = tmp_path / "paid"
    (root / "offers").mkdir(parents=True)
    (root / "experiment-inputs" / "ranked-prospecting").mkdir(parents=True)

    def offer(name, **refs):
        doc = {"split_sha256": "sha256:" + refs.pop("split"),
               "cases": [{"scenario_id": "P7-s1", "source_sha256": "sha256:" + s} for s in refs.pop("sources", [])],
               **{key: "sha256:" + value for key, value in refs.items()}}
        (root / "offers" / (batch(name) + ".json")).write_text(json.dumps(doc))

    def put(name, doc=None):
        (root / "experiment-inputs" / (digest(name) + ".json")).write_text(json.dumps(doc or {"name": name}))

    for name in ("split", "own-source", "shared-source", "provenance", "nested-source", "own-split"):
        put(name)
    put("provenance", {"sources": ["sha256:" + digest("nested-source")]})
    return root, offer


def test_shared_and_transitively_reachable_inputs_stay_and_exclusive_inputs_move(paid, tmp_path):
    root, offer = paid
    offer("live", split=digest("split"), sources=[digest("shared-source")], provenance_sha256=digest("provenance"))
    offer("withdrawn", split=digest("split"),
          sources=[digest("own-source"), digest("shared-source"), digest("nested-source")])
    offer("withdrawn-2", split=digest("own-split"))
    preview = withdraw.plan(root, [batch("withdrawn"), batch("withdrawn-2")])
    assert preview["inputs"] == sorted([digest("own-source"), digest("own-split")])
    assert preview["shared_inputs_kept"] == sorted([digest("split"), digest("shared-source"), digest("nested-source")])
    assert (root / "offers" / (batch("withdrawn") + ".json")).exists(), "a preview must not move anything"

    target = tmp_path / "withdrawn-1"
    result = withdraw.apply(root, [batch("withdrawn"), batch("withdrawn-2")], target)
    assert result["inputs"] == preview["inputs"]
    assert sorted(p.name for p in (root / "offers").iterdir()) == [batch("live") + ".json"]
    for kept in ("split", "shared-source", "nested-source", "provenance"):
        assert (root / "experiment-inputs" / (digest(kept) + ".json")).exists()
    for moved in ("own-source", "own-split"):
        assert (target / "inputs" / (digest(moved) + ".json")).exists()
        assert not (root / "experiment-inputs" / (digest(moved) + ".json")).exists()
    assert (root / "experiment-inputs" / "ranked-prospecting").is_dir()
    assert json.loads((target / "withdrawal.json").read_text())["offers"] == sorted([batch("withdrawn"), batch("withdrawn-2")])


def test_an_offer_staged_between_moves_keeps_its_input(paid, tmp_path, monkeypatch):
    root, offer = paid
    offer("withdrawn", split=digest("own-split"))
    scan = withdraw.reachable
    calls = []

    def stage_then_scan(manifests, inputs):
        calls.append(len(calls))
        if len(calls) == 3:  # the check after the withdrawn manifests moved
            offer("late", split=digest("own-split"))
            manifests = list((root / "offers").glob("*.json"))
        return scan(manifests, inputs)

    monkeypatch.setattr(withdraw, "reachable", stage_then_scan)
    assert withdraw.plan(root, [batch("withdrawn")])["inputs"] == [digest("own-split")]
    calls.clear()
    result = withdraw.apply(root, [batch("withdrawn")], tmp_path / "withdrawn")
    assert len(calls) == 3
    assert result["inputs"] == [] and result["shared_inputs_kept"] == [digest("own-split")]
    assert (root / "experiment-inputs" / (digest("own-split") + ".json")).exists()


def test_exported_unknown_and_malformed_offers_are_refused(paid, tmp_path):
    root, offer = paid
    offer("ran", split=digest("own-split"))
    offer("staged", split=digest("split"))
    exports = tmp_path / "exports"
    (exports / "snapshots").mkdir(parents=True)
    (exports / "snapshots" / "abc.json").write_text(json.dumps({"offers": {batch("ran"): {"P7-s1": {}}, batch("staged"): {}}}))
    (exports / "current.json").write_text(json.dumps({"snapshot": "abc"}))
    with pytest.raises(ValueError, match="exported work"):
        withdraw.plan(root, [batch("ran"), batch("staged")], exports)
    assert withdraw.plan(root, [batch("staged")], exports)["offers"] == [batch("staged")]
    with pytest.raises(ValueError, match="not found"):
        withdraw.plan(root, [batch("missing")])
    with pytest.raises(ValueError, match="pool-<sha256>"):
        withdraw.plan(root, ["../offers/x"])
    assert withdraw.main(["--paid", str(root), "--exports", str(exports), batch("ran")]) == 2
    assert (root / "offers" / (batch("ran") + ".json")).exists()
