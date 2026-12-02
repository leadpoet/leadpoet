import pytest

from scripts.collection_frontier_priority import choose
from lab_arena.collection_intake import STANDING_ROUTES
from scripts.collection_program_schedule import RECOMMENDED_CAPS_MICROUSD as CAPS

QWEN = "qwen/qwen3.8-27b"
KIMI = "moonshotai/kimi-k3.1-pro"


def pack(model, *, family="P8", variant="brief", ordinal=410):
    band = {"base": 1, "brief": 2, "review": 3}[variant]
    scenario = f"{family}-s{band*10000000+ordinal}"
    pattern = [[model, CAPS[model], STANDING_ROUTES[model].tag, n] for n in (1, 2)]
    return {"collection": "C1" if variant == "base" else "C2", "family": family,
            "variant": variant, "cases": [scenario], "pattern": pattern}


def test_mixes_teachers_and_preserves_complete_repeat_groups():
    packs = {"a": pack(QWEN), "b": pack(KIMI), "c": pack(QWEN, ordinal=411)}
    rows = [(b, i, 2, CAPS[d["pattern"][0][0]]) for b, d in packs.items() for i in (0, 1)]
    picks, previous = choose(packs, rows, set(), 4)
    assert previous == 0
    assert sorted(x["model"] for x in picks) == sorted([QWEN, QWEN, KIMI, KIMI])
    assert len({x["b"] for x in picks}) == 2
    assert not choose(packs, rows, set(), 1)[0]


def test_current_rank_holds_and_original_caps():
    p = {"a": pack(QWEN), "b": pack(KIMI)}
    rows = [("a", 0, 0, CAPS[QWEN]), ("a", 1, 2, CAPS[QWEN]),
            ("b", 0, 2, CAPS[KIMI]), ("b", 1, 2, 1)]
    picks, previous = choose(p, rows, {(KIMI, STANDING_ROUTES[KIMI].tag)}, 2)
    assert previous == 1 and [(r["b"],r["i"])for r in picks] == [("a",1)]
    assert not choose(p, [(b,i,0,cap)for b,i,_,cap in rows], set(), 3)[0]


def test_frozen_train_split_and_provider_route():
    p = {"a": pack(QWEN, ordinal=201)}
    with pytest.raises(ValueError, match="case"):
        choose(p, [("a",0,1,CAPS[QWEN])], set(), 2)
    p = {"a": pack(QWEN)}
    p["a"]["pattern"][0][2] = "unapproved/fallback"
    assert not choose(p, [("a",0,1,CAPS[QWEN])], set(), 2)[0]


def test_frontier_refusal_preserves_the_already_committed_student_wave(monkeypatch, tmp_path):
    from scripts import collection_frontier_priority, collection_student_priority

    rows = [{"b": "already-published", "i": 3}]
    monkeypatch.setattr(collection_student_priority, "_visit", lambda *a, **kw: {"rows": rows, "promoted": 1})

    def bad_pin(*args, **kwargs):
        raise ValueError("catalogue digest differs")

    monkeypatch.setattr(collection_frontier_priority, "visit", bad_pin)
    out = collection_student_priority.visit(None, tmp_path, "", apply=True,
        frontier_catalogue=tmp_path, frontier_digest="invalid")
    assert out["rows"] == rows and out["promoted"] == 1
    assert out["frontier"] == {"status": "refused", "error": "ValueError"}
