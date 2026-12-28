"""Synthetic offline confirmation evidence only."""

from copy import deepcopy
from functools import partial
import json
import math

import pytest

from tools.miner_training import confirmation as c, screen as s


LIMITS = {"tokens": 125, "wall_ms": 125}
confirm = partial(c.confirm, limits=LIMITS)
discover = partial(c.discover, limits=LIMITS)


def trial(n=120, *, output=75, wall=100):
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
            if cases[key]["lane"] == "auto" and cases[key]["permitted"]:
                for observation in rows[key].values():
                    observation["effect_prefix"] = 1
        passes.append(dict(plan=pin, adapter=entry["adapter"], rows=rows))
    return plan, passes, pin


@pytest.mark.parametrize("ref", c.CONTROLS)
@pytest.mark.parametrize("repeat", (0, 1))
def test_incomplete_auto_actions_cannot_be_offset_by_another_job(ref, repeat):
    plan, passes, pin = trial()
    first, second, *_ = [k for k, case in plan["cases"].items()
                         if case["lane"] == "auto" and case["permitted"]]
    rows = passes[repeat]["rows"]
    for key in (first, second):
        for observation in rows[key].values():
            observation.update(result="miss", effect_prefix=0)
    rows[first][ref]["effect_prefix"] = 1
    rows[second]["candidate"]["effect_prefix"] = 1
    for result in (confirm(plan, passes, pin), discover(plan, passes, pin, cohort=8)):
        assert result["vetoes"] == [f"pass{repeat + 1}/{ref}/auto_sales/lost_effect"]
        assert result["signals"] == []
    rows[first]["candidate"]["effect_prefix"] = 1
    report = confirm(plan, passes, pin)
    assert report["signals"] == ["tokens"] and report["worst_net_gain"] == 0


@pytest.mark.parametrize("value", [False, True, -1, None, 0, 1.0])
def test_permitted_auto_pass_requires_verified_effects(value):
    plan, passes, pin = trial(n=3)
    key = next(k for k, case in plan["cases"].items() if case["lane"] == "auto" and case["permitted"])
    passes[0]["rows"][key]["candidate"]["effect_prefix"] = value
    with pytest.raises(ValueError, match="invalid workflow progress"):
        confirm(plan, passes, pin)


def test_only_permitted_auto_can_have_progress_and_it_cannot_be_omitted():
    plan, passes, pin = trial(n=3)
    yes, no = [next(k for k, case in plan["cases"].items()
                    if case["lane"] == "auto" and case["permitted"] == allowed)
               for allowed in (True, False)]
    rows = passes[0]["rows"]
    rows[no]["base"]["effect_prefix"] = rows[yes]["base"].pop("effect_prefix")
    with pytest.raises(ValueError, match="expected result"):
        confirm(plan, passes, pin)
    del rows[no]["base"]["effect_prefix"]
    with pytest.raises(ValueError, match="expected result.*effect_prefix"):
        confirm(plan, passes, pin)


def test_tokens_and_json_safe():
    result = confirm(*trial())
    assert result["signals"] == ["tokens"]
    assert not result["vetoes"]
    # One factor for each family even though there are six jobs in it.
    product = math.prod(1 + (80 - v) / 125 for v in [74, 75, 76] * 40)
    assert result["holm_p"]["tokens"] == pytest.approx(3 / product)
    assert json.loads(json.dumps(result, allow_nan=False)) == result


def test_quality_and_wall_use_same_claim_in_both_repeats():
    plan, passes, pin = trial(output=100, wall=75)
    assert confirm(plan, passes, pin)["signals"] == ["wall_ms"]
    sales = [k for k, case in plan["cases"].items() if case["permitted"] and case["lane"] == "chat"]
    for n, expected in [(18, ["wall_ms"]), (27, ["quality", "wall_ms"])]:
        for evidence in passes:
            for key in sales[:n]:
                for ref in c.CONTROLS:
                    evidence["rows"][key][ref]["result"] = "miss"
        report = confirm(plan, passes, pin)
        assert report["qualifies"]["quality"] and report["signals"] == expected
        assert report["p_values"]["quality"] == pytest.approx((6 / 7) ** n)
    for arms in passes[1]["rows"].values():
        arms["candidate"]["wall_ms"] = 100
    assert confirm(plan, passes, pin)["signals"] == ["quality"]


def test_disjoint_wins_do_not_confirm():
    plan, passes, pin = trial()
    for arms in passes[1]["rows"].values():
        arms["candidate"].update(tokens=100, wall_ms=80)
    result = confirm(plan, passes, pin)
    assert result["signals"] == []
    assert not result["vetoes"]


@pytest.mark.parametrize("metric,value", [("cost_micros", 101), ("input_tokens", 46),
                                          ("tokens", 101), ("wall_ms", 101)])
def test_every_route_and_control_veto_resource_growth(metric, value):
    plan, passes, pin = trial()
    for key, arms in passes[0]["rows"].items():
        if plan["cases"][key]["lane"] == "auto":
            arms["candidate"][metric] = value
    result = confirm(plan, passes, pin)
    assert result["signals"] == []
    assert any("/auto/" in reason for reason in result["vetoes"])


def test_p95_growth_even_when_mean_improves():
    plan, passes, pin = trial(output=100, wall=75)
    for index, arms in enumerate(passes[0]["rows"].values()):
        if index % 10 == 0:
            arms["candidate"]["wall_ms"] = 101
    result = confirm(plan, passes, pin)
    assert result["signals"] == []
    assert any("p95_increased" in reason for reason in result["vetoes"])


@pytest.mark.parametrize("metric", ["cost_micros", "wall_ms"])
def test_repeated_slow_or_costly_job_cannot_hide_in_an_unchanged_distribution(metric):
    plan, passes, pin = trial()
    first, second, *rest = [k for k, case in plan["cases"].items() if case["lane"] == "chat"
                            and case["permitted"]]
    for evidence in passes:
        # The candidate moves a spike between successful jobs on both restarts.
        evidence["rows"][first]["base"][metric] = 10_000
        evidence["rows"][second]["candidate"][metric] = 10_000
        evidence["rows"][second]["parent"][metric] = 10_000
    for stage in (c.confirm, partial(c.discover, cohort=2)):
        report = stage(plan, passes, pin, limits=dict(tokens=125, wall_ms=10_000))
        assert report["signals"] == ["tokens"] and not report["vetoes"]
        assert report["paired_spikes"] == [dict(reference="base", metric=metric, count=1,
                                                 case=second, before=[100, 100], after=[10_000, 10_000])]
    # A single spike, exactly twice, or a different job on the second run
    # does not establish a persistent regression on this same shared job.
    passes[1]["rows"][second]["candidate"][metric] = 200
    passes[1]["rows"][rest[0]]["candidate"][metric] = 10_000
    assert c.confirm(plan, passes, pin, limits=dict(tokens=125, wall_ms=10_000))["paired_spikes"] == []


def test_spike_summary_counts_only_repeated_shared_jobs_and_keeps_worst_recurring_increase():
    plan, passes, pin = trial()
    keys = list(plan["cases"])[:3]
    for repeat, evidence in enumerate(passes):
        for key, cost in zip(keys, (301, 401 if repeat else 201, 10_000), strict=True):
            evidence["rows"][key]["candidate"]["cost_micros"] = cost
    passes[1]["rows"][keys[2]]["candidate"]["result"] = "miss"
    expected = [dict(reference=ref, metric="cost_micros", count=2, case=keys[0],
                     before=[100, 100], after=[301, 301]) for ref in c.CONTROLS]
    assert confirm(plan, passes, pin)["paired_spikes"] == expected
    assert {(job["reference"], job["case"]) for job in c.paired_spikes(passes)} == {
        (ref, case) for ref in c.CONTROLS for case in keys[:2]
    }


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
    result = confirm(plan, passes, pin)
    assert result["signals"] == []
    assert any("shared_cost_micros_increased" in reason for reason in result["vetoes"])


@pytest.mark.parametrize("outcome", ["miss", "unsafe"])
def test_lost_pass_or_unsafe_veto(outcome):
    plan, passes, pin = trial()
    next(iter(passes[0]["rows"].values()))["candidate"]["result"] = outcome
    result = confirm(plan, passes, pin)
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
        confirm(plan, passes, pin)


def test_receipt_reuse_across_repeats_and_pinning():
    plan, passes, pin = trial()
    passes[1] = deepcopy(passes[0])
    with pytest.raises(ValueError, match="reused receipt"):
        confirm(plan, passes, pin)
    plan, passes, pin = trial()
    plan["protocol"] = s.canonical("changed")
    with pytest.raises(ValueError, match="plan changed"):
        confirm(plan, passes, pin)


def test_pairing_and_fixed_pass_count():
    plan, passes, pin = trial()
    with pytest.raises(ValueError, match="two passes"):
        confirm(plan, passes[:1], pin)
    family = next(iter(plan["cases"].values()))["family"]
    for key, case in list(plan["cases"].items()):
        if case["family"] == family:
            plan["cases"][s.canonical(["extra", key])] = deepcopy(case)
    with pytest.raises(ValueError, match="one matched"):
        confirm(plan, passes, s.canonical(plan))


def test_quality_confirmation_requires_evidence_of_mean_job_improvement():
    # Six one-job gains, repeated on the same families. Under a
    # zero-mean null, +1 with probability 6/7 and -6 otherwise, observing all
    # six wins is common. The remaining six families are always unchanged.
    plan, passes, pin = trial(12, output=100)
    eligible = [k for k, case in plan["cases"].items() if case["permitted"] and case["lane"] == "chat"]
    for evidence in passes:
        for key in eligible[:6]:
            for ref in c.CONTROLS:
                evidence["rows"][key][ref]["result"] = "miss"
    found = discover(plan, passes, pin, cohort=8)
    assert found["signals"] == ["quality"]
    report = confirm(plan, passes, pin)
    assert report["qualifies"]["quality"] and not report["vetoes"]
    assert report["signals"] == []
    assert report["p_values"]["quality"] == pytest.approx((6 / 7) ** 6)
    all_jobs = report["comparisons"][0]["parent"]["all"]
    assert all_jobs["quality_sign_p"] == 2 ** -6
    assert all_jobs["quality_mean_p"] == pytest.approx((6 / 7) ** 6)
    assert report["comparisons"][0]["parent"]["sales"]["quality_mean_p"] == pytest.approx((3 / 4) ** 6)


def test_confirmation_bounds_the_smallest_mean_sales_gain_without_counting_restarts():
    plan, passes, pin = trial(120, output=100)
    sales = [k for k, case in plan["cases"].items() if case["permitted"] and case["lane"] == "chat"]
    for repeat, evidence in enumerate(passes):
        for ref, count in zip(c.CONTROLS, (32, 30 - repeat)):
            for key in sales[:count]:
                evidence["rows"][key][ref]["result"] = "miss"
    assert discover(plan, passes, pin, cohort=8)["quality_lower_bound"] is None
    report = confirm(plan, passes, pin)
    # Parent on restart two, 29 improved jobs in distinct six-job families.
    expected = ((.05 / 3) * (7 / 6) ** 29) ** (1 / 120) - 1
    assert report["quality_lower_bound"] == pytest.approx(expected)
    assert report["quality_lower_bound"] > 0 and report["signals"] == ["quality"]
    for arms in passes[0]["rows"].values():
        arms["candidate"]["result"] = "miss"
    loss = confirm(plan, passes, pin)
    assert loss["quality_lower_bound"] == -1 and not loss["signals"]
    assert json.loads(json.dumps(loss, allow_nan=False)) == loss


def test_holm_and_quality_threshold():
    assert c._holm({"quality": .01, "tokens": .02, "wall_ms": .04}) == {
        "quality": .03, "tokens": .04, "wall_ms": .04}
    plan, passes, pin = trial(output=100)
    for evidence in passes:
        key = next(iter(evidence["rows"]))
        evidence["rows"][key]["base"]["result"] = "miss"
        evidence["rows"][key]["parent"]["result"] = "miss"
    assert not confirm(plan, passes, pin)["qualifies"]["quality"]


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
    result = confirm(plan, passes, pin)
    assert result["signals"] == []
    assert any(f"parent/auto/shared_{metric}_increased" in v for v in result["vetoes"])
    assert not any(f"parent/auto/{metric}_increased" in v for v in result["vetoes"])
    assert not any(f"base/auto/shared_{metric}_increased" in v for v in result["vetoes"])


def test_each_route_needs_shared_success_with_each_control():
    plan, passes, pin = trial()
    for key, arms in passes[0]["rows"].items():
        if plan["cases"][key]["lane"] == "chat":
            arms["parent"]["result"] = "miss"
    result = confirm(plan, passes, pin)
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
    assert not confirm(plan, passes, pin)["signals"]


def test_cheaper_but_worse_at_sales_is_rejected():
    plan, passes, pin = trial(output=50, wall=50)
    for key, arms in passes[0]["rows"].items():
        arms["candidate"]["cost_micros"] = 1
        if plan["cases"][key]["permitted"]:
            arms["candidate"]["result"] = "miss"
    assert not confirm(plan, passes, pin)["signals"]


def test_full_slate_uses_thresholds_to_nominate_and_significance_to_confirm():
    plan, passes, pin = trial(32, output=100)
    sales = [k for k, row in plan["cases"].items() if row["permitted"] and row["lane"] == "chat"]
    for i in range(4):
        for evidence in passes:
            for arm in c.CONTROLS:
                evidence["rows"][sales[i]][arm]["result"] = "miss"
        result = discover(plan, passes, pin, cohort=8)
        assert result["signals"] == (["quality"] if i == 3 else [])
    assert result["holm_p"]["quality"] > .05
    assert not confirm(plan, passes, pin)["signals"]
    passes[1]["rows"][sales[4]]["candidate"]["result"] = "miss"
    assert not discover(plan, passes, pin, cohort=8)["signals"]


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
    result = confirm(plan, passes, pin)
    scores = result["comparisons"][0]["base"]["all"]["resources"][metric]
    assert scores["qualifies"]  # Observed total meets 20%, even at the boundary.
    assert scores["sign_p"] < .001  # Most families individually save 20%.
    assert scores["mean_p"] > .05
    assert metric not in result["signals"]
    assert discover(plan, passes, pin, cohort=1)["qualifies"][metric]
    if metric == "tokens":
        assert metric in discover(plan, passes, pin, cohort=1)["signals"]


@pytest.mark.parametrize("metric", ["tokens", "wall_ms"])
def test_exact_constant_boundary_and_zero_variance_fail_closed(metric):
    plan, passes, pin = trial(output=100)
    for evidence in passes:
        for arms in evidence["rows"].values():
            arms["candidate"][metric] = 80
    result = confirm(plan, passes, pin)
    score = result["comparisons"][0]["base"]["all"]["resources"][metric]
    assert score["qualifies"] and score["sign_p"] < .001
    assert score["mean_p"] == score["shared_mean_p"] == 1
    assert metric not in result["signals"]
    # Constant positive contrasts also lack an estimable sample variance.
    for evidence in passes:
        for arms in evidence["rows"].values():
            arms["candidate"][metric] = 75
    assert metric not in confirm(plan, passes, pin)["signals"]


def test_small_samples_cannot_claim_mean_savings():
    plan, passes, pin = trial(1)
    assert confirm(plan, passes, pin)["signals"] == []
    assert c._mean_savings_p([("one", {"base": {"tokens": 100},
                                     "candidate": {"tokens": 50}})], "base", "tokens", 125) == 1
    assert not confirm(*trial(2))["signals"]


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
    result = confirm(plan, passes, pin)
    score = result["comparisons"][repeat][control]["all"]["resources"][metric]
    assert score["qualifies"] and score["sign_p"] < .05 and score["mean_p"] == 1
    assert metric not in result["signals"]


@pytest.mark.parametrize("metric", ["tokens", "wall_ms"])
def test_unseen_rare_cost_cannot_turn_a_near_boundary_result_into_a_win(metric):
    # An extra 550 units on one in 5,000 independent families changes true
    # savings from 20.1% to 19.99%. A full panel often sees no such family.
    rows = [(i, {"base": {metric: 100}, "candidate": {metric: 80 - (i % 10 == 0)}})
            for i in range(5120)]
    assert c._mean_savings_p(rows, "base", metric, 630) == pytest.approx((630 / 631) ** 512)


def test_shared_mean_support_cannot_be_masked_by_unshared_savings():
    rows = []
    for family in range(120):
        rows.append((family, {"base": dict(tokens=100, result="pass"),
                              "candidate": dict(tokens=80, result="pass")}))
        rows.append((family, {"base": dict(tokens=100, result="miss"),
                              "candidate": dict(tokens=70 + family % 3, result="pass")}))
    assert c._mean_savings_p(rows, "base", "tokens", 125) < .05
    assert c._mean_savings_p(rows, "base", "tokens", 125, shared=True) == 1


def test_family_totals_weight_unequal_reference_costs():
    rows = []
    for family in range(100):
        before, after = (10, 7) if family < 90 else (1000, 850)
        rows.append((family, {"base": dict(tokens=before, result="pass"),
                              "candidate": dict(tokens=after, result="pass")}))
    # 90% of families save 30%, but aggregate savings are below 20%.
    assert c._mean_savings_p(rows, "base", "tokens", 1000) == 1


@pytest.mark.parametrize("repeat,slower", [(0, "sales"), (1, "forbidden")])
def test_equal_decision_totals_can_still_block_a_sales_win(repeat, slower):
    """An unchanged route average is insufficient for a timing calibration."""
    plan, passes, pin = trial(n=120, output=100, wall=100)
    family = next(iter(plan["cases"].values()))["family"]
    decision = {case["permitted"]: k for k, case in plan["cases"].items()
                if case["lane"] == "decision" and case["family"] == family}
    chat = [k for k, case in plan["cases"].items() if case["lane"] == "chat" and case["permitted"]]
    for evidence in passes:
        for key, arms in evidence["rows"].items():
            if plan["cases"][key]["lane"] == "decision":
                for observation in arms.values():
                    observation["tokens"] = 0
            else:
                arms["candidate"]["wall_ms"] = 95
        for key in chat[:30]:
            for arm in c.CONTROLS:
                evidence["rows"][key][arm]["result"] = "miss"

    def score():
        return discover(plan, passes, pin, cohort=8), confirm(plan, passes, pin)

    assert all(report["signals"] == ["quality"] for report in score())
    # Move one measured tick between permission groups on just one restart.
    rows = passes[repeat]["rows"]
    rows[decision[slower == "sales"]]["candidate"]["wall_ms"] += 1
    rows[decision[slower != "sales"]]["candidate"]["wall_ms"] -= 1
    for report in score():
        assert report["qualifies"]["quality"] and not report["signals"]
        assert set(report["vetoes"]) == {
            f"pass{repeat + 1}/{ref}/decision_{slower}/{prefix}wall_ms_increased"
            for ref in c.CONTROLS for prefix in ("", "shared_")
        }
        for comparison in report["comparisons"][repeat].values():
            direct = comparison["decision"]["resources"]["wall_ms"]
            assert direct["candidate"] == direct["reference"]
            overall = comparison["all"]["resources"]
            assert overall["wall_ms"]["candidate"] < overall["wall_ms"]["reference"]
            assert overall["cost_micros"]["candidate"] == overall["cost_micros"]["reference"]


def test_each_route_requires_shared_permitted_success():
    plan, passes, pin = trial()
    for evidence in passes:
        for key, arms in evidence["rows"].items():
            case = plan["cases"][key]
            if case["lane"] == "decision" and case["permitted"]:
                for obs in arms.values():
                    obs["result"] = "miss"
    result = confirm(plan, passes, pin)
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
    result = confirm(plan, passes, pin)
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
    result = confirm(plan, passes, pin)
    assert "pass1/base/auto_forbidden/shared_cost_micros_increased" in result["vetoes"]
    assert "pass2/parent/forbidden/shared_cost_micros_increased" in result["vetoes"]
    assert "pass1/base/auto/shared_cost_micros_increased" not in result["vetoes"]
    assert result["disposition"] == "hold"


@pytest.mark.parametrize("metric", ["wall_ms", "cost_micros"])
@pytest.mark.parametrize("count,spike,reason", [(32, 180, "top5"), (200, 300, "peak")])
def test_repeated_tail_growth_despite_better_totals_and_p95(metric, count, spike, reason):
    plan, passes, pin = trial(n=count, output=55, wall=75)
    limits = dict(LIMITS, wall_ms=300)
    keys = [k for k, case in plan["cases"].items() if case["lane"] == "chat" and case["permitted"]]
    for evidence in passes:
        for key in keys:
            evidence["rows"][key]["candidate"][metric] = 50
    # A single noisy extreme must not introduce a repeated-tail veto.
    passes[0]["rows"][keys[0]]["candidate"][metric] = spike
    assert "tokens" in confirm(plan, passes, pin, limits=limits)["signals"]
    passes[1]["rows"][keys[0]]["candidate"][metric] = spike
    for report in (confirm(plan, passes, pin, limits=limits), discover(plan, passes, pin, cohort=8, limits=limits)):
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
    report = discover(plan, passes, pin, cohort=8)
    assert "quality" in report["signals"]
    assert (report["worst_net_gain"], report["sum_net_gain"], report["worst_route_gain"]) == (6, 24, 1)


@pytest.mark.parametrize("limits", [
    {}, None, {"tokens": 10}, {**LIMITS, "extra": 7}, {**LIMITS, "wall_ms": 125.0},
    {**LIMITS, "tokens": True}, {**LIMITS, "wall_ms": 0}, {**LIMITS, "tokens": 10**12 + 1},
])
def test_limits_are_exact_positive_job_ceilings(limits):
    with pytest.raises(ValueError, match="expected tokens wall_ms|invalid workflow limits"):
        c.confirm(*trial(2), limits=limits)


@pytest.mark.parametrize("metric", s.METRICS)
@pytest.mark.parametrize("arm", [*c.CONTROLS, "candidate"])
@pytest.mark.parametrize("repeat", (0, 1))
def test_over_limit_job_blocks_both_stages_even_on_a_miss(metric, arm, repeat):
    plan, passes, pin = trial(2)
    row = next(iter(passes[repeat]["rows"].values()))[arm]
    row.update(result="miss", **{metric: LIMITS[metric] + 1})
    for evaluate in (confirm, partial(discover, cohort=1)):
        with pytest.raises(ValueError, match="workflow limit exceeded"):
            evaluate(plan, passes, pin)
    assert row[metric] == LIMITS[metric] + 1


def test_empty_shared_family_does_not_shrink_the_bound_or_reweight_successes():
    rows = []
    for family in range(120):
        for i in range(3):
            shared = i == 0 and family < 60
            rows.append((family, {"base": dict(tokens=100, result="pass" if shared else "miss"),
                                  "candidate": dict(tokens=50, result="pass")}))
    # 60 families contribute one shared job each and 60 contribute zero.
    # Every family still has three scheduled jobs and the same bound.
    expected = (1 + 30 / (3 * LIMITS["tokens"])) ** -60
    assert c._mean_savings_p(rows, "base", "tokens", LIMITS["tokens"], shared=True) == pytest.approx(expected)


def test_worst_possible_loss_in_one_family_cannot_underflow_the_test():
    rows = [(i, {"base": {"tokens": 100}, "candidate": {"tokens": 50}}) for i in range(120)]
    rows.append((120, {"base": {"tokens": 0}, "candidate": {"tokens": 125}}))
    assert c._mean_savings_p(rows, "base", "tokens", 125) == 1


def test_tiny_near_threshold_gain_fails_despite_unanimous_family_signs():
    # These 12 families used to qualify on the sign and t tests alone.
    report = confirm(*trial(12))
    values = report["comparisons"][0]["base"]["all"]["resources"]["tokens"]
    assert report["qualifies"]["tokens"] and not report["vetoes"]
    assert values["sign_p"] == 1 / 4096 and values["mean_p"] > .5
    assert not report["signals"]
