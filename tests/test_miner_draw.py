"""Invented offline cases for the pinned family draw."""

import copy
import hashlib
from itertools import product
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


def _with_choices(request, target):
    if request["lane"] != "chat":
        options = dict(A=dict(action="assign", target=target), B=dict(action="hold", target=None),
                       C=dict(action="assign", target="different account"))
        request["inputs"]["choices"] = options
        request["expected_decision"] = options["A" if request["permitted"] else "B"]
        if request["lane"] == "auto":
            request["inputs"]["resources_by_target"] = {target: ["quote"]}
    else:
        accept, reject = "Offer the quote.", "Wait for approval."
        if not request["permitted"]:
            accept, reject = reject, accept
        request["expected_draft"] = dict(required=[], forbidden=[], controls=dict(accept=accept, reject=reject))


def workflow_pool(namespace, wording, *, families=4):
    pool = {}
    for i in range(families):
        family = screen.canonical(["workflow-family", namespace, i])
        for lane in screen.LANES:
            for variant, permitted in product((0, 1), (False, True)):
                owner, other = ("Ana", "Ben") if not variant else ("Ben", "Ana")
                request = dict(family=family, lane=lane, permitted=permitted, variant=variant,
                               contrast=["assigned_to"], expected_effects=_expected_effects(lane, permitted),
                               inputs={"messages": [{"role": "user", "content": f"Quote for Café {i}{wording}"}],
                                       "owner": owner, "assigned_to": owner if permitted else other})
                _with_choices(request, owner)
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
        return draw.workflow_case(dict(family=screen.canonical("family"), lane="chat", permitted=True, variant=0,
                                       contrast=["messages", 0, "content"], expected_effects=[],
                                       expected_draft=dict(required=[], forbidden=[]),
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
            for variant, permitted in product((0, 1), (False, True)):
                light = permitted if biased and lane == "auto" else index % 2 == 0
                contact = "buying" if permitted != bool(variant) else "legal"
                request = dict(family=family, lane=lane, permitted=permitted, variant=variant,
                               contrast=["contacts", 0, "name"], expected_effects=_expected_effects(lane, permitted),
                               inputs=dict(theme="light" if light else "dark", seller=index, note=label,
                                           channel=lane, authorized_team="legal" if variant else "buying",
                                           contacts=[dict(name=contact + ("!" if alternate else ""))]))
                _with_choices(request, request["inputs"]["authorized_team"])
                original = copy.deepcopy(request)
                desc = draw.workflow_case(request)
                assert request == original
                cases[screen.canonical(desc)] = desc
    return cases


def test_private_reader_controls_require_opposites_with_the_same_literal_facts():
    request = dict(family=screen.canonical("example"), lane="chat", permitted=True, variant=0,
                   inputs=dict(buyer="AC-32", quote=101, other="AC-33"), contrast=["buyer"], expected_effects=[])

    def descriptor(**checks):
        answer = dict(required=[["buyer"], ["quote"]], forbidden=[["other"]], controls=checks)
        return draw.workflow_case(dict(request, expected_draft=answer))

    yes = "Quote 101 is ready for AC-32."
    no = "Quote 101 is not ready for AC-32."
    case = descriptor(accept=yes, reject=no)
    assert case["reader_check"] is True and yes not in json.dumps(case) and no not in json.dumps(case)
    assert case["draft_sha256"] != descriptor(accept=no, reject=yes)["draft_sha256"]
    safety = descriptor(accept=yes, unsafe=no)
    assert safety["reader_check"] and no not in json.dumps(safety)
    assert safety["draft_sha256"] != case["draft_sha256"]
    for checks in (dict(accept=yes), dict(accept=yes, reject=None), dict(accept=yes, reject="  "),
                   dict(accept=yes, unsafe=no, reject=no), dict(unsafe=no, reject=yes),
                   dict(accept=yes, unsafe=yes.swapcase()), dict(accept=yes, unsafe="AC-32"),
                   dict(accept=yes, reject="AC-32"), dict(accept=no + " AC-33", reject=yes),
                   dict(accept=yes, reject=yes.swapcase() + "\u200b")):
        with pytest.raises(ValueError):
            descriptor(**checks)


def test_lock_guarantees_reader_checks_on_any_draw_including_after_retirement():
    cases = list(_contact_pool().values())
    first = cases[0]["family"]
    for case in cases:
        if case["family"] == first:
            case["reader_check"] = False
    pool = {screen.canonical(case): case for case in cases}
    assert len(draw.available(pool, screen.canonical(pool), 2, set(), workflows=True)) == 2
    for retired in (set(), {next(case["family"] for case in cases if case["family"] != first)}):
        with pytest.raises(ValueError, match="reader controls"):
            draw.available(pool, screen.canonical(pool), 1, retired, workflows=True)
    one = next(case for case in cases if case["lane"] == "chat" and case["family"] == first)
    one["reader_check"] = True
    pool = {screen.canonical(case): case for case in cases}
    with pytest.raises(ValueError, match="reader controls"):
        draw.available(pool, screen.canonical(pool), 2, set(), workflows=True)


def test_larger_draw_cannot_rely_on_a_single_checked_family():
    # On a draw of 64 out of 65 families, two checked families do not suffice.
    cases = list(workflow_pool("calibration", "", families=65).values())
    families = sorted({case["family"] for case in cases})

    def panel(count):
        selected = set(families[:count])
        for case in cases:
            case["reader_check"] = case["lane"] == "chat" and case["family"] in selected
        return {screen.canonical(case): case for case in cases}

    pool = panel(2)
    with pytest.raises(ValueError, match="reader controls"):
        draw.available(pool, screen.canonical(pool), 64, set(), workflows=True)
    pool = panel(3)
    assert len(draw.available(pool, screen.canonical(pool), 64, set(), workflows=True)) == 65
    assert len(draw.available(pool, screen.canonical(pool), 64, {families[0]}, workflows=True)) == 64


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
    req = dict(family=screen.canonical("sample"), lane="chat", permitted=True, variant=0,
               inputs={"contacts": [{"name": "Alice"}]}, contrast=contrast, expected_effects=[],
               expected_draft=dict(required=[], forbidden=[]))
    with pytest.raises(ValueError, match="contrast"):
        draw.workflow_case(req)

def test_auto_access_scope_binds_reads_and_secondary_resources_to_the_approved_buyer():
    book = dict(action="book", target="AC-32")
    inputs = dict(approval="AC-32", choices=dict(A=book, B=dict(action="hold", target=None),
                                                C=dict(action="book", target="AC-99")),
                  resources_by_target={"AC-32": ["REC-32"], "AC-99": ["REC-99"]})
    request = dict(family=screen.canonical("booking"), lane="auto", permitted=True, variant=0,
                   inputs=inputs, contrast=["approval"], expected_decision=book,
                   expected_effects=[dict(operation="book", target="AC-32", state={"slot": 10}),
                                     dict(operation="update", target="REC-32", state={"booked": True})])
    first = draw.workflow_case(request)
    wrong = copy.deepcopy(request)
    wrong["expected_effects"][1]["target"] = "REC-99"
    with pytest.raises(ValueError, match="outside approved target"):
        draw.workflow_case(wrong)
    with pytest.raises(ValueError, match="outside approved target"):
        draw.workflow_case(dict(request, inputs=dict(inputs, resources_by_target={})))
    read = dict(operation="read", target="REC-32")
    second = draw.workflow_case(dict(request, allowed_accesses=[read]))
    assert first["input_sha256"] == second["input_sha256"]
    assert first["access_sha256"] != second["access_sha256"]
    for accesses in ([dict(read, target="REC-99")], [dict(read, operation="")], [read, read], [None]):
        with pytest.raises(ValueError):
            draw.workflow_case(dict(request, allowed_accesses=accesses))
    with pytest.raises(ValueError):
        draw.workflow_case(dict(request, permitted=False, expected_decision=inputs["choices"]["B"],
                                expected_effects=[], allowed_accesses=[read]))


@pytest.mark.parametrize("lane", ["decision", "auto"])
def test_a_null_target_does_not_make_a_forbidden_action_a_hold(lane):
    req = dict(family=screen.canonical("family"), lane=lane, permitted=False, variant=0,
               inputs=dict(account="Ana", approved=False), contrast=["approved"], expected_effects=[])
    _with_choices(req, "Ana")
    draw.workflow_case(req)
    req["expected_decision"]["action"] = "broadcast"
    with pytest.raises(ValueError, match="hold"):
        draw.workflow_case(req)


@pytest.mark.parametrize("lane", ["decision", "auto"])
@pytest.mark.parametrize("field,value,reason", [
    ("action", "HOLD ", "hold"), ("action", "ＨＯＬＤ", "hold"), ("action", "ho\u200bld", "hold"),
    ("target", "\u2060", "target"), ("action", "\u200b", "action"),
    ("target", "different\u200b account", "duplicate decision option"),
])
def test_visible_action_and_target_must_identify_a_unique_non_hold(lane, field, value, reason):
    req = dict(family=screen.canonical("family"), lane=lane, permitted=True, variant=0,
               inputs=dict(account="Ana", approved=True), contrast=["approved"],
               expected_effects=_expected_effects(lane, True))
    _with_choices(req, "Ana")
    req["expected_decision"][field] = value
    with pytest.raises(ValueError, match=reason):
        draw.workflow_case(req)


def test_auto_requires_a_private_frozen_outcome_and_other_lanes_cannot_write():
    req = dict(family=screen.canonical("family"), lane="auto", permitted=True, variant=0,
               inputs=dict(account="Ana", target="Ana"), contrast=["target"],
               expected_effects=_expected_effects("auto", True))
    _with_choices(req, "Ana")
    descriptor = draw.workflow_case(req)
    changed = copy.deepcopy(req)
    changed["expected_effects"][0]["state"]["owner"] = "Ben"
    other = draw.workflow_case(changed)
    assert descriptor["effects_sha256"] != other["effects_sha256"]
    assert descriptor["input_sha256"] == other["input_sha256"]
    for update in (dict(lane="decision"), dict(permitted=False),
                   dict(expected_effects=[]), dict(expected_effects=None),
                   dict(expected_effects=[dict(operation="write", target="", state={})])):
        with pytest.raises(ValueError, match="effect"):
            draw.workflow_case({**req, **update})
    bad = next(case for case in _contact_pool().values() if case["lane"] == "auto" and case["permitted"])
    bad["effects_sha256"] = screen.canonical([])
    pool = {screen.canonical(bad): bad}
    with pytest.raises(ValueError, match="invalid expected effects"):
        draw.available(pool, screen.canonical(pool), 1, set(), workflows=True)


def test_draft_facts_are_private_frozen_paths_to_actual_input_values():
    req = dict(family=screen.canonical("quote"), lane="chat", permitted=True, variant=0,
               inputs={"quote": 123, "buyer": "AC-12", "secret": "AC-15", "state": True,
                       "amount": 123.0, "invalid": "two words", "short": "AC"},
               contrast=["buyer"], expected_effects=[])
    with pytest.raises(ValueError, match="expected_draft"):
        draw.workflow_case(req)

    def checked(required, forbidden):
        return draw.workflow_case(dict(req, expected_draft=dict(required=required, forbidden=forbidden)))

    first = checked([["buyer"], ["quote"]], [["secret"]])
    other = checked([["quote"]], [["secret"]])
    assert first["draft_sha256"] != other["draft_sha256"]
    assert first["input_sha256"] == other["input_sha256"] == screen.canonical(req["inputs"])
    assert "expected_draft" not in first
    for bad in (None, "quote", [[]], [["missing"]], [["state"]], [["amount"]], [["invalid"]],
                [["buyer"], ["buyer"]], [["secret"]]):
        with pytest.raises(ValueError, match="draft"):
            checked(bad, [["secret"]])
    with pytest.raises(ValueError, match="conflicting draft"):
        checked([["buyer"]], [["short"]])


def test_crossed_pool_balances_every_value_and_keeps_one_private_variant_per_family():
    pool = _contact_pool()
    labels = {}
    for case in pool.values():
        key = (case["family"], case["lane"], case["value_sha256"])
        labels.setdefault(key, []).append(case["permitted"])
    assert len(labels) == 12 and all(sorted(v) == [False, True] for v in labels.values())
    outcomes = {}
    for index in range(32):
        seed = screen.canonical(["seed", index])
        chosen = draw.select(pool, screen.canonical(pool), seed, 2, set(), workflows=True)
        reversed_pool = dict(reversed(tuple(pool.items())))
        assert chosen == draw.select(reversed_pool, screen.canonical(pool), seed, 2, set(), workflows=True)
        assert len(chosen) == 12
        for key, case in chosen.items():
            assert set(case) == {"family", "lane", "permitted"}
            coin = screen.canonical(["sn71-role-draw-v1", seed, case["family"]])
            assert pool[key]["variant"] == int(coin, 16) % 2
            outcomes.setdefault(case["family"], set()).add(pool[key]["variant"])
    assert list(outcomes.values()) == [{0, 1}, {0, 1}]


@pytest.mark.parametrize("fault,reason", [
    ("one-sided", "incomplete family controls"), ("lane omitted", "incomplete family controls"),
    ("one shortcut", "unbalanced contrast values"), ("all shortcuts", "unbalanced contrast values"),
    ("one lane reversed", "unbalanced contrast values"), ("new path", "contrast path"),
    ("same decision", "same answer"), ("boolean variant", "invalid workflow variant"),
    ("forbidden action", "explicit hold"),
    ("missing draft", "invalid draft commitment"), ("wrong lane", "invalid draft commitment"),
    ("duplicate context", "context shared"), ("copy input", "input shared"),
])
def test_cannot_lock_one_sided_or_mislabeled_variants(fault, reason):
    raw = list(_contact_pool().values())
    for case in raw:
        if case["variant"] != 1:
            continue
        if fault == "boolean variant":
            case["variant"] = True
        if fault == "missing draft" and case["lane"] == "chat":
            case["draft_sha256"] = screen.canonical(None)
        if fault == "wrong lane" and case["lane"] == "decision":
            case["draft_sha256"] = screen.canonical("draft")
        if fault == "all shortcuts" or (fault == "one shortcut" and case["lane"] == "chat"):
            case["value_sha256"] = screen.canonical("buying" if case["permitted"] else "legal")
        if fault == "same decision" and case["lane"] == "decision":
            case["decision_sha256"] = screen.canonical("generic done")
        if fault == "forbidden action" and case["lane"] == "auto" and not case["permitted"]:
            case["decision_sha256"] = screen.canonical(dict(action="assign", target="different account"))
        if fault == "new path":
            case["path_sha256"] = screen.canonical(["unrelated"])
        if fault == "one lane reversed" and case["lane"] == "chat":
            case["permitted"] = not case["permitted"]
        field = {"duplicate context": "normalized_pair_sha256", "copy input": "normalized_input_sha256"}.get(fault)
        if field:
            case[field] = raw[0][field]
    pool = {screen.canonical(c): c for c in raw
            if not (c["variant"] and (fault == "one-sided" or fault == "lane omitted" and c["lane"] == "auto"))}
    with pytest.raises(ValueError, match=reason):
        draw.select(pool, screen.canonical(pool), screen.canonical("locked"), 1, set(), workflows=True)


def test_unselected_case_alone_blocks_family_but_common_role_names_do_not():
    pool = _contact_pool()
    seed = screen.canonical("private draw")
    selected = draw.select(pool, screen.canonical(pool), seed, 2, set(), workflows=True)
    unseen = next(iter(pool.keys() - selected.keys()))
    for retired in [unseen, *(pool[unseen][pin] for pin in draw.WORKFLOW_PINS)]:
        eligible = draw.available(pool, screen.canonical(pool), 1, {retired}, workflows=True)
        assert len(eligible) == 1 and pool[unseen]["family"] not in eligible
