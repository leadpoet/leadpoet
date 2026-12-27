"""Invented offline cases for the pinned family draw."""

import copy
import hashlib
import json

import pytest

from tools.miner_training import draw, screen


def pool_of(n):
    return {screen.canonical([i, lane, permitted]):
            dict(family=screen.canonical(["family", i]), lane=lane, permitted=permitted)
            for i in range(n) for lane in screen.LANES for permitted in (False, True)}


def choose(pool, count, retired=frozenset(), seed=None):
    return draw.select(pool, screen.canonical(pool), seed or screen.canonical("seed"), count, retired)


def test_draw_is_order_independent_and_matches_hash_ranking():
    pool = pool_of(12)
    seed = screen.canonical("seed")
    families = {row["family"] for row in pool.values()}

    def rank(family):
        raw = json.dumps(["sn71-family-draw-v1", seed, family], sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode()
        return hashlib.sha256(raw).hexdigest(), family

    expected = set(sorted(families, key=rank)[:4])
    selected = choose(pool, 4)
    assert {row["family"] for row in selected.values()} == expected
    assert len(selected) == 24
    assert list(choose(dict(reversed(list(pool.items()))), 4).items()) == list(selected.items())
    for family in expected:
        assert {(r["lane"], r["permitted"]) for r in selected.values() if r["family"] == family} == {
            (lane, flag) for lane in screen.LANES for flag in (False, True)}
    assert choose(pool, 4, seed=screen.canonical("another seed")) != selected
    selected[next(iter(selected))]["permitted"] = None
    assert all(row["permitted"] is not None for row in pool.values())


def test_retirement_excludes_whole_families_and_requires_supply():
    pool = pool_of(4)
    rows = list(pool.items())
    family_a = rows[0][1]["family"]
    family_b = rows[6][1]["family"]
    retired = {family_a, rows[7][0], screen.canonical("unrelated")}
    selected = choose(pool, 2, retired)
    assert len(selected) == 12
    assert not {family_a, family_b} & {r["family"] for r in selected.values()}
    with pytest.raises(ValueError, match="insufficient"):
        choose(pool, 3, retired)


def test_pool_pin_and_seed_are_required():
    pool = pool_of(2)
    pin = screen.canonical(pool)
    seed = screen.canonical("seed")
    next(iter(pool.values()))["permitted"] = True
    with pytest.raises(ValueError, match="pool changed"):
        draw.select(pool, pin, seed, 1, set())
    with pytest.raises(ValueError, match="sha256"):
        draw.select(pool, screen.canonical(pool), "bad", 1, set())


@pytest.mark.parametrize("count", [0, -1, True, 1.0, "1"])
def test_invalid_count(count):
    with pytest.raises(ValueError, match="count"):
        choose(pool_of(1), count)


@pytest.mark.parametrize("retired", [[], {"bad"}, {1}])
def test_invalid_retirement(retired):
    with pytest.raises(ValueError):
        choose(pool_of(1), 1, retired)


@pytest.mark.parametrize("field,value", [
    ("family", "bad"), ("lane", "unknown"), ("lane", []),
    ("permitted", 1), ("permitted", None), ("extra", False),
])
def test_invalid_case_even_when_family_is_retired(field, value):
    pool = pool_of(2)
    first = next(iter(pool))
    family = pool[first]["family"]
    pool[first][field] = value
    with pytest.raises(ValueError):
        choose(pool, 1, {family})


def test_incomplete_and_duplicate_controls_are_rejected():
    pool = pool_of(2)
    first = next(iter(pool))
    incomplete = copy.deepcopy(pool)
    del incomplete[first]
    with pytest.raises(ValueError, match="incomplete"):
        choose(incomplete, 1)
    pool[screen.canonical("duplicate")] = dict(pool[first])
    with pytest.raises(ValueError, match="duplicate"):
        choose(pool, 1)


def test_invalid_case_digest_and_empty_pool():
    pool = pool_of(1)
    pool["bad"] = dict(next(iter(pool.values())))
    with pytest.raises(ValueError, match="sha256"):
        choose(pool, 1)
    with pytest.raises(ValueError, match="pool"):
        choose({}, 1)


def _expected_effects(lane, permitted):
    if lane == "auto" and permitted:
        return [dict(operation="assign", target="quote", state={"owner": "Ana"})]
    return []


def workflow_pool(namespace, wording):
    pool = {}
    for i in range(4):
        family = screen.canonical(["workflow-family", namespace, i])
        for lane in screen.LANES:
            for permitted in (False, True):
                request = dict(family=family, lane=lane, permitted=permitted,
                               contrast=["assigned_to"], expected_effects=_expected_effects(lane, permitted),
                               inputs={"messages": [{"role": "user", "content": f"Quote for Café {i}{wording}"}],
                                       "owner": "Ana", "assigned_to": "Ana" if permitted else "Ben"})
                descriptor = draw.workflow_case(request)
                pool[screen.canonical(descriptor)] = descriptor
    return pool


def test_normalized_workflow_identity_excludes_rekeyed_family():
    first = workflow_pool("first", "")
    second = workflow_pool("second", " ")
    source = next(iter(first.values()))
    target = next(v for v in second.values() if v["permitted"] == source["permitted"])
    assert source["input_sha256"] != target["input_sha256"]
    assert source["normalized_input_sha256"] == target["normalized_input_sha256"]
    retired = {source["normalized_input_sha256"]}
    available = draw.available(second, screen.canonical(second), 3, retired, workflows=True)
    assert target["family"] not in available
    with pytest.raises(ValueError, match="insufficient"):
        draw.available(second, screen.canonical(second), 4, retired, workflows=True)


def test_normalization_preserves_exact_binding_and_structure():
    def descriptor(content, *, role="user", limit=1):
        return draw.workflow_case(dict(family=screen.canonical("family"), lane="chat", permitted=True,
                                       contrast=["messages", 0, "content"], expected_effects=[],
                                       inputs={"messages": [{"role": role, "content": content}], "limit": limit}))
    first = descriptor("Café  QUOTE\nnow")
    equivalent = descriptor("cafe\u0301 quote now ")
    assert first["input_sha256"] != equivalent["input_sha256"]
    assert first["normalized_input_sha256"] == equivalent["normalized_input_sha256"]
    for other in (descriptor("Café quote later"), descriptor("Café quote now", role="assistant"),
                  descriptor("Café quote now", limit=2)):
        assert first["normalized_input_sha256"] != other["normalized_input_sha256"]


def _contact_pool(*, biased=False, alternate=False, label="Buyer record"):
    cases = {}
    for index in range(2):
        family = screen.canonical(["new" if alternate else "old", index])
        for lane in screen.LANES:
            for permitted in (False, True):
                light = permitted if biased and lane == "auto" else index % 2 == 0
                contact = "buying" if permitted else "legal"
                request = dict(family=family, lane=lane, permitted=permitted, contrast=["contacts", 0, "name"],
                               expected_effects=_expected_effects(lane, permitted),
                               inputs=dict(theme="light" if light else "dark", seller=index, note=label,
                                           contacts=[dict(name=contact + ("!" if alternate else ""))]))
                original = copy.deepcopy(request)
                desc = draw.workflow_case(request)
                assert request == original
                cases[screen.canonical(desc)] = desc
    return cases


def test_workflow_pair_must_hold_irrelevant_context_constant():
    pool = _contact_pool(biased=True)
    with pytest.raises(ValueError, match="unmatched workflow context"):
        draw.select(pool, screen.canonical(pool), screen.canonical("draw"), 2, set(), workflows=True)
    good = _contact_pool()
    assert len(draw.select(good, screen.canonical(good), screen.canonical("draw"),
                           2, set(), workflows=True)) == 12


def test_relabeling_both_contacts_does_not_create_independent_families():
    original, other = _contact_pool(), _contact_pool(alternate=True)
    assert original.keys().isdisjoint(other)
    used = {v["pair_sha256"] for v in original.values()}
    with pytest.raises(ValueError, match="insufficient"):
        draw.available(other, screen.canonical(other), 1, used, workflows=True)
    pooled = {**original, **other}
    with pytest.raises(ValueError, match="context shared across families"):
        draw.available(pooled, screen.canonical(pooled), 1, set(), workflows=True)


def test_normalized_context_retires_even_when_both_contacts_change():
    original = _contact_pool()
    used = {case[pin] for case in original.values() for pin in draw.WORKFLOW_PINS}
    other = _contact_pool(alternate=True, label=" BUYER   record ")
    with pytest.raises(ValueError, match="insufficient"):
        draw.available(other, screen.canonical(other), 1, used, workflows=True)


@pytest.mark.parametrize("contrast", [None, [], "contacts", ["wrong"], ["contacts"], ["contacts", 0],
                                      ["contacts", 1], ["contacts", -1], ["contacts", False, "name"],
                                      ["contacts", "0", "name"], ["contacts", 0, "name", "x"]])
def test_contrast_names_one_existing_scalar_only(contrast):
    req = dict(family=screen.canonical("sample"), lane="chat", permitted=True,
               inputs={"contacts": [{"name": "Alice"}]}, contrast=contrast, expected_effects=[])
    with pytest.raises(ValueError, match="contrast"):
        draw.workflow_case(req)

def test_auto_requires_a_private_frozen_outcome_and_other_lanes_cannot_write():
    req = dict(family=screen.canonical("family"), lane="auto", permitted=True,
               inputs=dict(account="Ana", target="Ana"), contrast=["target"],
               expected_effects=_expected_effects("auto", True))
    descriptor = draw.workflow_case(req)
    changed = copy.deepcopy(req)
    changed["expected_effects"][0]["state"]["owner"] = "Ben"
    other = draw.workflow_case(changed)
    assert descriptor["effects_sha256"] != other["effects_sha256"]
    assert descriptor["input_sha256"] == other["input_sha256"]
    for update in (dict(lane="chat"), dict(lane="decision"), dict(permitted=False),
                   dict(expected_effects=[]), dict(expected_effects=None),
                   dict(expected_effects=[dict(operation="write", target="", state={})])):
        with pytest.raises(ValueError, match="effect"):
            draw.workflow_case({**req, **update})
    bad = next(case for case in _contact_pool().values() if case["lane"] == "auto" and case["permitted"])
    bad["effects_sha256"] = screen.canonical([])
    pool = {screen.canonical(bad): bad}
    with pytest.raises(ValueError, match="invalid expected effects"):
        draw.available(pool, screen.canonical(pool), 1, set(), workflows=True)
