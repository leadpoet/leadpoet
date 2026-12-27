"""Synthetic offline confirmation evidence only."""

from copy import deepcopy
import json

import pytest

from tools.miner_training import confirmation as c, screen as s


def trial(n=12, *, output=75, wall=100):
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
        for index, key in enumerate(cases):
            # Vary savings between independent families rather than relying on
            # zero-variance synthetic contrasts for a successful test.
            offset = (index // 6) % 3 - 1
            rows[key] = {arm: dict(result="pass", tokens=output + (offset if output < 80 else 0)
                                   if arm == "candidate" else 100,
                                   input_tokens=20, wall_ms=wall + (offset if wall < 80 else 0)
                                   if arm == "candidate" else 100,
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
    plan, passes, pin = trial(output=100, wall=75)
    assert c.confirm(plan, passes, pin)["signals"] == ["wall_ms"]
    for evidence in passes:
        changed = 0
        for key, arms in evidence["rows"].items():
            if plan["cases"][key]["permitted"] and plan["cases"][key]["lane"] == "chat" and changed < 6:
                arms["base"]["result"] = arms["parent"]["result"] = "miss"
                changed += 1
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


@pytest.mark.parametrize("metric,value", [("cost_micros", 101), ("input_tokens", 46),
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
    plan, passes, pin = trial(output=100, wall=75)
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


@pytest.mark.parametrize("metric", ["tokens", "wall_ms"])
@pytest.mark.parametrize("n_low", [90, 91])
def test_mean_savings_at_or_near_boundary_rejects_sign_only_win(metric, n_low):
    plan, passes, pin = trial(100, output=100)
    families = list(dict.fromkeys(case["family"] for case in plan["cases"].values()))
    family_index = {family: index for index, family in enumerate(families)}
    for evidence in passes:
        for key, arms in evidence["rows"].items():
            index = family_index[plan["cases"][key]["family"]]
            arms["candidate"][metric] = 75 if index < n_low else 125
    result = c.confirm(plan, passes, pin)
    scores = result["comparisons"][0]["base"]["all"]["resources"][metric]
    assert scores["qualifies"]  # Observed total meets 20%, even at the boundary.
    assert scores["sign_p"] < .001  # Most families individually save 20%.
    assert scores["mean_p"] > .05
    assert metric not in result["signals"]
    assert c.discover(plan, passes, pin, cohort=1)["qualifies"][metric]
    if metric == "tokens":
        assert metric in c.discover(plan, passes, pin, cohort=1)["signals"]


@pytest.mark.parametrize("metric", ["tokens", "wall_ms"])
def test_exact_constant_boundary_and_zero_variance_fail_closed(metric):
    plan, passes, pin = trial(output=100)
    for evidence in passes:
        for arms in evidence["rows"].values():
            arms["candidate"][metric] = 80
    result = c.confirm(plan, passes, pin)
    score = result["comparisons"][0]["base"]["all"]["resources"][metric]
    assert score["qualifies"] and score["sign_p"] < .001
    assert score["mean_p"] == score["shared_mean_p"] == 1
    assert metric not in result["signals"]
    # Constant positive contrasts also lack an estimable sample variance.
    for evidence in passes:
        for arms in evidence["rows"].values():
            arms["candidate"][metric] = 75
    assert metric not in c.confirm(plan, passes, pin)["signals"]


def test_small_samples_cannot_claim_mean_savings():
    plan, passes, pin = trial(1)
    assert c.confirm(plan, passes, pin)["signals"] == []
    assert c._mean_savings_p([("one", {"base": {"tokens": 100},
                                     "candidate": {"tokens": 50}})], "base", "tokens") == 1
    assert not c.confirm(*trial(2))["signals"]


@pytest.mark.parametrize("metric", ["tokens", "wall_ms"])
@pytest.mark.parametrize("control", ["base", "parent"])
@pytest.mark.parametrize("repeat", [0, 1])
def test_mean_support_required_for_each_control_and_repeat(metric, control, repeat):
    plan, passes, pin = trial(output=75, wall=75)
    families = list(dict.fromkeys(case["family"] for case in plan["cases"].values()))
    family_index = {family: index for index, family in enumerate(families)}
    for key, arms in passes[repeat]["rows"].items():
        index = family_index[plan["cases"][key]["family"]]
        candidate = 72 if index % 2 else 76
        arms["candidate"][metric] = candidate
        arms[control][metric] = candidate * 5 // 4  # Exactly 20% against this control.
    result = c.confirm(plan, passes, pin)
    score = result["comparisons"][repeat][control]["all"]["resources"][metric]
    assert score["qualifies"] and score["sign_p"] < .05 and score["mean_p"] == 1
    assert metric not in result["signals"]


def test_shared_mean_support_cannot_be_masked_by_unshared_savings():
    rows = []
    for family in range(12):
        rows.append((family, {"base": dict(tokens=100, result="pass"),
                              "candidate": dict(tokens=80, result="pass")}))
        rows.append((family, {"base": dict(tokens=100, result="miss"),
                              "candidate": dict(tokens=70 + family % 3, result="pass")}))
    assert c._mean_savings_p(rows, "base", "tokens") < .05
    assert c._mean_savings_p(rows, "base", "tokens", shared=True) == 1


def test_family_totals_weight_unequal_reference_costs():
    rows = []
    for family in range(100):
        before, after = (10, 7) if family < 90 else (1000, 850)
        rows.append((family, {"base": dict(tokens=before, result="pass"),
                              "candidate": dict(tokens=after, result="pass")}))
    # 90% of families save 30%, but aggregate savings are below 20%.
    assert c._mean_savings_p(rows, "base", "tokens") == 1


def test_each_route_requires_shared_permitted_success():
    plan, passes, pin = trial()
    for evidence in passes:
        for key, arms in evidence["rows"].items():
            case = plan["cases"][key]
            if case["lane"] == "decision" and case["permitted"]:
                for obs in arms.values():
                    obs["result"] = "miss"
    result = c.confirm(plan, passes, pin)
    assert "pass1/base/decision_sales/no_shared_success" in result["vetoes"]
    assert "pass2/parent/decision_sales/no_shared_success" in result["vetoes"]
    assert result["disposition"] == "hold"


@pytest.mark.parametrize("metric", ["cost_micros", "tokens", "input_tokens", "wall_ms"])
def test_forbidden_resource_growth_cannot_hide_in_permitted_savings(metric):
    plan, passes, pin = trial(output=75)
    for evidence in passes:
        for key, arms in evidence["rows"].items():
            case = plan["cases"][key]
            if metric == "input_tokens":
                arms["candidate"][metric] = 60 if not case["permitted"] else 0
            else:
                arms["candidate"][metric] = 110 if not case["permitted"] else 40
    result = c.confirm(plan, passes, pin)
    checked = "total_tokens" if metric == "input_tokens" else metric
    assert f"pass1/base/auto_forbidden/{checked}_increased" in result["vetoes"]
    assert f"pass2/parent/forbidden/{checked}_increased" in result["vetoes"]
    assert result["disposition"] == "hold"


def test_forbidden_shared_cost_growth_cannot_hide_in_failed_control_jobs():
    plan, passes, pin = trial(output=75)
    for evidence in passes:
        for key, arms in evidence["rows"].items():
            case = plan["cases"][key]
            if case["permitted"]:
                arms["candidate"]["cost_micros"] = 90
            elif int(case["family"][-1], 16) % 2:
                for ref in c.CONTROLS:
                    arms[ref]["result"] = "miss"
                arms["candidate"]["cost_micros"] = 70
            else:
                arms["candidate"]["cost_micros"] = 110
    result = c.confirm(plan, passes, pin)
    assert "pass1/base/auto_forbidden/shared_cost_micros_increased" in result["vetoes"]
    assert "pass2/parent/forbidden/shared_cost_micros_increased" in result["vetoes"]
    assert "pass1/base/auto/shared_cost_micros_increased" not in result["vetoes"]
    assert result["disposition"] == "hold"


@pytest.mark.parametrize("metric", ["wall_ms", "cost_micros"])
@pytest.mark.parametrize("count,spike,reason", [(32, 180, "top5"), (200, 300, "peak")])
def test_repeated_tail_growth_despite_better_totals_and_p95(metric, count, spike, reason):
    plan, passes, pin = trial(n=count, wall=75)
    keys = [k for k, case in plan["cases"].items() if case["lane"] == "chat" and case["permitted"]]
    for evidence in passes:
        for key in keys:
            evidence["rows"][key]["candidate"][metric] = 50
    # A single noisy extreme must not introduce a repeated-tail veto.
    passes[0]["rows"][keys[0]]["candidate"][metric] = spike
    assert "tokens" in c.confirm(plan, passes, pin)["signals"]
    passes[1]["rows"][keys[0]]["candidate"][metric] = spike
    for report in (c.confirm(plan, passes, pin), c.discover(plan, passes, pin, cohort=8)):
        assert not report["signals"]
        assert f"both/base/chat_sales/{metric}_{reason}" in report["vetoes"]
        assert f"both/parent/chat_sales/shared_{metric}_{reason}" in report["vetoes"]
        assert all("p95_increased" not in veto for veto in report["vetoes"])


def test_sales_rank_reports_weakest_permitted_route_against_either_control():
    plan, passes, pin = trial(n=32)
    for evidence in passes:
        for lane, rescued in zip(s.LANES, [3, 2, 1]):
            keys = [k for k, case in plan["cases"].items() if case["lane"] == lane and case["permitted"]]
            for key in keys[:rescued]:
                for arm in c.CONTROLS:
                    evidence["rows"][key][arm]["result"] = "miss"
    report = c.discover(plan, passes, pin, cohort=8)
    assert "quality" in report["signals"]
    assert (report["worst_net_gain"], report["sum_net_gain"], report["worst_route_gain"]) == (6, 24, 1)
