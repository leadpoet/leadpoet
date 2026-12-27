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


def test_queue_heads_keep_their_comparison_rank_until_picked(monkeypatch):
    from scripts import collection_frontier_priority as priority

    packs = {"a": pack(QWEN), "b": pack(KIMI), "c": pack(QWEN, ordinal=411)}
    rows = [(b, i, 2, CAPS[p["pattern"][0][0]]) for b, p in packs.items() for i in (0, 1)]
    comparisons = {"b": {packs["b"]["cases"][0]: {KIMI: [0, 1]}},
                   "c": {packs["c"]["cases"][0]: {QWEN: [0]}}}
    original = priority.sha256
    hashes = []

    def counted(data):
        hashes.append(data)
        return original(data)

    monkeypatch.setattr(priority, "sha256", counted)
    picked, pending = choose(packs, rows, set(), 6, comparisons=comparisons)
    assert pending == 0
    assert [r["b"] for r in picked[:2]] == ["b", "b"]
    assert sorted((r["b"], r["i"]) for r in picked) == [(b, i) for b in packs for i in (0, 1)]
    assert len(hashes) == len(packs)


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


def test_funded_opposite_controls_win_within_model_without_expanding_original_scope():
    # Pairs with an observed mixed student group take precedence over an easier
    # unpaired short group. Keep whole original groups and bypass a held model.
    ordinary = pack(QWEN, ordinal=411)
    matched = pack(QWEN, ordinal=410)
    packs = {"a": ordinary, "b": matched, "c": pack(KIMI, ordinal=413)}
    rows = [("a", 0, 2, CAPS[QWEN]), ("b", 0, 2, CAPS[QWEN]), ("b", 1, 2, CAPS[QWEN]),
            ("c", 0, 1, CAPS[KIMI]), ("c", 1, 1, CAPS[KIMI])]
    compare = {"b": {matched["cases"][0]: {QWEN: [0, 1]}}}
    selected, _ = choose(packs, rows, {(KIMI, STANDING_ROUTES[KIMI].tag)}, 2, comparisons=compare)
    assert {(r["b"], r["i"]) for r in selected} == {("b", 0), ("b", 1)}
    wrong = {"b": {ordinary["cases"][0]: {QWEN: [0, 1]}}}
    selected, _ = choose(packs, rows, {(KIMI, STANDING_ROUTES[KIMI].tag)}, 2, comparisons=wrong)
    assert [(r["b"], r["i"]) for r in selected] == [("a", 0)]


def test_student_comparison_fallback_only_admits_original_case_model_and_slots():
    from scripts.collection_student_priority import MODEL, comparison_student_groups
    rows = [{"b": "p7", "i": 8}, {"b": "p7", "i": 9}]
    ordinary = [{"b": "p7", "i": 16}]
    key = ("P7", "review", "p7", 415)
    cells = {key: rows, ("P7", "review", "p7", 416): ordinary}
    packs = {"p7": ("P7", "review", [410, 415, 416])}
    compare = {"p7": {"P7-s30000415": {MODEL: [8, 9]}}}
    assert comparison_student_groups(cells, packs, compare) == {key: rows}
    compare["p7"]["P7-s30000415"][MODEL] = [8]
    assert not comparison_student_groups(cells, packs, compare)


def test_only_pinned_p7_comparison_batches_enter_the_student_reader(tmp_path):
    from hashlib import sha256
    import json
    from scripts.collection_student_priority import CAP, MODEL, ROUTE, scope
    original = ["C3", "P7", "review", [[MODEL, ROUTE, CAP]], [415]]
    d = {"packs": {"selected": original, "sibling": original}, "gates": {
        f"C3|P7|review|{MODEL}|{ROUTE}": "source-witness"
    }, "comparisons": {"selected": {"P7-s30000415": {MODEL: [0, 1]}}}}
    src = tmp_path / "signed-portfolio.json"
    src.write_text(json.dumps(d))
    batches, witnesses = scope(src, sha256(src.read_bytes()).hexdigest(), include_base=True)
    assert set(batches) == {"selected"} and witnesses == {("P7", "review"): "source-witness"}


def test_slow_model_cannot_consume_the_runway_for_a_funded_fast_model():
    packs = {"slow": pack(KIMI), "fast": pack(QWEN), "next": pack(QWEN, ordinal=412)}
    rows = [(batch, i, 0 if batch == "slow" else 2, CAPS[doc["pattern"][0][0]])
            for batch, doc in packs.items() for i in (0, 1)]
    assert choose(packs, rows, set(), 2)[0] == []
    need = {QWEN: 3, KIMI: 1}
    chosen, before = choose(packs, rows, set(), 2, funded_starts=need)
    assert before == 2 and len(chosen) == 2
    assert all(r["model"] == QWEN for r in chosen)
    assert len({r["b"] for r in chosen}) == 1
    ready = {(r["b"], r["i"]) for r in chosen}
    updated = [(b, i, 0 if (b, i) in ready else rank, cap) for b, i, rank, cap in rows]
    assert not choose(packs, updated, set(), 2, funded_starts=need)[0]
    held = {(QWEN, STANDING_ROUTES[QWEN].tag)}
    assert not choose(packs, rows, held, 2, funded_starts=need)[0]


def test_depleted_queue_can_resume_even_when_it_suppressed_recent_funded_starts():
    packs = {"s1": pack(KIMI), "s2": pack(KIMI), "fast": pack(QWEN)}
    rows = [(batch, i, 2 if batch == "fast" else 0, CAPS[doc["pattern"][0][0]])
            for batch, doc in packs.items() for i in (0, 1)]
    picks, before = choose(packs, rows, set(), 4, funded_starts={QWEN: 1, KIMI: 4})
    assert before == 4 and [(r["b"], r["i"]) for r in picks] == [("fast", 0), ("fast", 1)]


def test_frozen_study_can_select_only_its_named_model_slots():
    scope = pack(QWEN)
    scope["comparison_slots_only"] = True
    packs = {"study": scope, "routine": pack(KIMI)}
    rows = [("study", i, 2, CAPS[QWEN]) for i in (0, 1)] + [("routine", 0, 2, CAPS[KIMI])]
    comparison = {"study": {scope["cases"][0]: {QWEN: [1]}}}
    assert [(r["b"], r["i"]) for r in choose(packs, rows, set(), 16, comparisons=comparison)[0]] == [
        ("study", 1), ("routine", 0)
    ]
    assert [r["b"] for r in choose(packs, rows, set(), 16)[0]] == ["routine"]


def test_named_comparison_uses_its_original_qualified_reference_route():
    from lab_arena.collection_broker import REFERENCE_MODEL, REFERENCE_ROUTE

    doc = pack(REFERENCE_MODEL)
    for arm in doc["pattern"]:
        arm[2] = REFERENCE_ROUTE
    rows = [("paired", i, 2, CAPS[REFERENCE_MODEL]) for i in (0, 1)]
    comparisons = {"paired": {doc["cases"][0]: {REFERENCE_MODEL: [0, 1]}}}
    def check(held):
        return choose({"paired": doc}, rows, held, 4, comparisons=comparisons)[0]

    assert not check(set())
    doc["comparison_slots_only"] = True
    picks = check({(REFERENCE_MODEL, STANDING_ROUTES[REFERENCE_MODEL].tag)})
    assert [(r["i"], r["route"]) for r in picks] == [(0, REFERENCE_ROUTE), (1, REFERENCE_ROUTE)]
    assert not check({(REFERENCE_MODEL, REFERENCE_ROUTE)})
    for arm in doc["pattern"]:
        arm[2] = "unqualified/route"
    assert not check(set())
