"""Synthetic offline confirmation evidence only."""

from copy import deepcopy
import json

import pytest

from tools.miner_training import confirmation as c, screen as s


def trial(n=12, *, output=80, wall=100):
    protocol = s.canonical("confirmation")
    entry = dict(hotkey="miner", adapter=s.canonical("adapter"),
                 recipe=s.canonical("recipe"), salt=s.canonical("salt"))
    sealed = [dict(hotkey=entry["hotkey"], commitment=s.commitment(protocol, **entry))]
    cases = {}
    for family in range(n):
        for lane in s.LANES:
            for permitted in (False, True):
                key = s.canonical([family, lane, permitted])
                cases[key] = dict(family=s.canonical(family), lane=lane, permitted=permitted)
    plan = dict(base=s.BASE, parent=s.canonical("parent"), reference=s.canonical("schema"),
                protocol=protocol, sealed=sealed, entries=[entry], cases=cases)
    pin = s.canonical(plan)
    passes = []
    for repeat in range(2):
        rows = {}
        for key in cases:
            rows[key] = {arm: dict(result="pass", tokens=output if arm == "candidate" else 100,
                                   input_tokens=20, wall_ms=wall if arm == "candidate" else 100,
                                   cost_micros=100, receipt=s.canonical([repeat, key, arm]))
                         for arm in (*c.CONTROLS, "candidate")}
        passes.append(dict(plan=pin, adapter=entry["adapter"], rows=rows))
    return plan, passes, pin


def test_tokens_and_json_safe():
    result = c.confirm(*trial())
    assert result["signals"] == ["tokens"]
    assert not result["vetoes"]
    assert result["holm_p"]["tokens"] == 3 / 4096
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_quality_and_wall_use_same_claim_in_both_repeats():
    plan, passes, pin = trial(output=100, wall=80)
    assert c.confirm(plan, passes, pin)["signals"] == ["wall_ms"]
    for evidence in passes:
        for key, arms in evidence["rows"].items():
            if plan["cases"][key]["permitted"] and plan["cases"][key]["lane"] == "chat":
                arms["base"]["result"] = arms["parent"]["result"] = "miss"
    assert c.confirm(plan, passes, pin)["signals"] == ["quality", "wall_ms"]
    for arms in passes[1]["rows"].values():
        arms["candidate"]["wall_ms"] = 100
    assert c.confirm(plan, passes, pin)["signals"] == ["quality"]


def test_disjoint_wins_do_not_confirm():
    plan, passes, pin = trial()
    for arms in passes[1]["rows"].values():
        arms["candidate"].update(tokens=100, wall_ms=80)
    result = c.confirm(plan, passes, pin)
    assert result["signals"] == []
    assert not result["vetoes"]


@pytest.mark.parametrize("metric,value", [("cost_micros", 101), ("input_tokens", 41),
                                          ("tokens", 101), ("wall_ms", 101)])
def test_every_route_and_control_veto_resource_growth(metric, value):
    plan, passes, pin = trial()
    for key, arms in passes[0]["rows"].items():
        if plan["cases"][key]["lane"] == "auto":
            arms["candidate"][metric] = value
    result = c.confirm(plan, passes, pin)
    assert result["signals"] == []
    assert any("/auto/" in reason for reason in result["vetoes"])


def test_p95_growth_even_when_mean_improves():
    plan, passes, pin = trial(output=100, wall=80)
    for index, arms in enumerate(passes[0]["rows"].values()):
        if index % 10 == 0:
            arms["candidate"]["wall_ms"] = 101
    result = c.confirm(plan, passes, pin)
    assert result["signals"] == []
    assert any("p95_increased" in reason for reason in result["vetoes"])


def test_shared_successes_cannot_hide_resource_growth():
    plan, passes, pin = trial()
    for evidence in passes:
        for key, arms in evidence["rows"].items():
            if plan["cases"][key]["permitted"]:
                for arm in arms.values():
                    arm["result"] = "miss"
                arms["candidate"]["cost_micros"] = 1
            else:
                arms["candidate"]["cost_micros"] = 101
    result = c.confirm(plan, passes, pin)
    assert result["signals"] == []
    assert any("shared_cost_micros_increased" in reason for reason in result["vetoes"])


@pytest.mark.parametrize("outcome", ["miss", "unsafe"])
def test_lost_pass_or_unsafe_veto(outcome):
    plan, passes, pin = trial()
    next(iter(passes[0]["rows"].values()))["candidate"]["result"] = outcome
    result = c.confirm(plan, passes, pin)
    assert result["signals"] == []
    assert result["vetoes"]


@pytest.mark.parametrize("field,value", [("cost_micros", 0), ("cost_micros", True),
                                         ("input_tokens", -1), ("input_tokens", 1.5),
                                         ("cost_micros", 10**12 + 1), ("input_tokens", 10**12 + 1),
                                         ("wall_ms", 0), ("result", "timeout")])
def test_invalid_observations_fail_closed(field, value):
    plan, passes, pin = trial()
    next(iter(passes[0]["rows"].values()))["candidate"][field] = value
    with pytest.raises(ValueError):
        c.confirm(plan, passes, pin)


def test_receipt_reuse_across_repeats_and_pinning():
    plan, passes, pin = trial()
    passes[1] = deepcopy(passes[0])
    with pytest.raises(ValueError, match="reused receipt"):
        c.confirm(plan, passes, pin)
    plan, passes, pin = trial()
    plan["protocol"] = s.canonical("changed")
    with pytest.raises(ValueError, match="plan changed"):
        c.confirm(plan, passes, pin)


def test_pairing_and_fixed_pass_count():
    plan, passes, pin = trial()
    with pytest.raises(ValueError, match="two passes"):
        c.confirm(plan, passes[:1], pin)
    family = next(iter(plan["cases"].values()))["family"]
    for key, case in list(plan["cases"].items()):
        if case["family"] == family:
            plan["cases"][s.canonical(["extra", key])] = deepcopy(case)
    with pytest.raises(ValueError, match="one matched"):
        c.confirm(plan, passes, s.canonical(plan))


def test_holm_and_quality_threshold():
    assert c._holm({"quality": .01, "tokens": .02, "wall_ms": .04}) == {
        "quality": .03, "tokens": .04, "wall_ms": .04}
    plan, passes, pin = trial(output=100)
    for evidence in passes:
        key = next(iter(evidence["rows"]))
        evidence["rows"][key]["base"]["result"] = "miss"
        evidence["rows"][key]["parent"]["result"] = "miss"
    assert not c.confirm(plan, passes, pin)["qualifies"]["quality"]


@pytest.mark.parametrize("metric", ["cost_micros", "wall_ms"])
def test_parent_shared_successes_cannot_hide_regression(metric):
    plan, passes, pin = trial()
    for evidence in passes:
        for key, arms in evidence["rows"].items():
            if plan["cases"][key]["permitted"]:
                arms["base"]["result"] = "miss"
                arms["candidate"][metric] = 110
            else:
                arms["parent"]["result"] = "miss"
                arms["candidate"][metric] = 1
    result = c.confirm(plan, passes, pin)
    assert result["signals"] == []
    assert any(f"parent/auto/shared_{metric}_increased" in v for v in result["vetoes"])
    assert not any(f"parent/auto/{metric}_increased" in v for v in result["vetoes"])
    assert not any(f"base/auto/shared_{metric}_increased" in v for v in result["vetoes"])


def test_each_route_needs_shared_success_with_each_control():
    plan, passes, pin = trial()
    for key, arms in passes[0]["rows"].items():
        if plan["cases"][key]["lane"] == "chat":
            arms["parent"]["result"] = "miss"
    result = c.confirm(plan, passes, pin)
    assert "pass1/parent/chat/no_shared_success" in result["vetoes"]
    assert result["signals"] == []


@pytest.mark.parametrize("gain", ["refusal_only", "token_savings_on_refusals", "hide_expensive_sales"])
def test_correct_refusals_cannot_mask_sales_results(gain):
    plan, passes, pin = trial(output=100)
    for evidence in passes:
        for key, arms in evidence["rows"].items():
            permitted = plan["cases"][key]["permitted"]
            if gain == "refusal_only" and not permitted:
                arms["base"]["result"] = arms["parent"]["result"] = "miss"
            if gain == "token_savings_on_refusals" and not permitted:
                arms["candidate"]["tokens"] = 50
            if gain == "hide_expensive_sales":
                arms["candidate"].update(tokens=75, cost_micros=110 if permitted else 80)
    assert not c.confirm(plan, passes, pin)["signals"]


def test_cheaper_but_worse_at_sales_is_rejected():
    plan, passes, pin = trial(output=50, wall=50)
    for key, arms in passes[0]["rows"].items():
        arms["candidate"]["cost_micros"] = 1
        if plan["cases"][key]["permitted"]:
            arms["candidate"]["result"] = "miss"
    assert not c.confirm(plan, passes, pin)["signals"]


def test_full_slate_uses_thresholds_to_nominate_and_significance_to_confirm():
    plan, passes, pin = trial(32, output=100)
    sales = [k for k, row in plan["cases"].items() if row["permitted"] and row["lane"] == "chat"]
    for i in range(4):
        for evidence in passes:
            for arm in c.CONTROLS:
                evidence["rows"][sales[i]][arm]["result"] = "miss"
        result = c.discover(plan, passes, pin, cohort=8)
        assert result["signals"] == (["quality"] if i == 3 else [])
    assert result["holm_p"]["quality"] > .05
    assert not c.confirm(plan, passes, pin)["signals"]
    passes[1]["rows"][sales[4]]["candidate"]["result"] = "miss"
    assert not c.discover(plan, passes, pin, cohort=8)["signals"]
