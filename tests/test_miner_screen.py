"""Invented records only. No actual training or inference."""

import json
import subprocess
import sys

import pytest

from tools.miner_training import screen as s


def trial(n=10, *, entries=1, tokens=80, wall=100):
    protocol = s.canonical("frozen rules")
    slate = [dict(hotkey=f"miner{i}", adapter=s.canonical(["adapter", i]),
                  recipe=s.canonical("recipe"), salt=s.canonical(["salt", i])) for i in range(entries)]
    sealed = [dict(hotkey=r["hotkey"], commitment=s.commitment(protocol, **r)) for r in slate]
    cases, rows = {}, {}
    for i in range(n):
        for lane in s.LANES:
            for flag in (False, True):
                key = s.canonical([i, lane, flag])
                cases[key] = dict(lane=lane, family=s.canonical(i), permitted=flag)
                rows[key] = {arm: dict(result="pass", tokens=tokens if arm == "candidate" else 100,
                                       wall_ms=wall if arm == "candidate" else 100,
                                       receipt=s.canonical([arm, key]))
                             for arm in ("base", "parent", "candidate")}
    plan = dict(base=s.BASE, reference=s.canonical('schema'), parent=s.canonical("parent"), protocol=protocol, cases=cases,
                sealed=sealed, entries=slate)
    return plan, dict(plan=s.canonical(plan), adapter=slate[0]["adapter"], rows=rows)


def run(plan, evidence):
    evidence["plan"] = s.canonical(plan)
    return s.screen(plan, evidence, evidence["plan"])


def test_cli(tmp_path):
    plan, evidence = trial()
    for name, obj in (("plan", plan), ("evidence", evidence)):
        (tmp_path / name).write_text(json.dumps(obj))
    output = subprocess.check_output([sys.executable, "-m", "tools.miner_training.screen",
                                      tmp_path / "plan", tmp_path / "evidence",
                                      "--plan-sha256", evidence["plan"]])
    result = json.loads(output)
    assert result["disposition"] == "independent_review"
    assert result["signals"] == ["tokens"]
    assert result["comparisons"]["base"]["all"]["tokens"]["p"] == 1 / 1024
    assert result["evidence"] == s.canonical(evidence)


def test_cost_and_multiple_testing():
    assert run(*trial(tokens=81))["disposition"] == "hold"
    assert run(*trial(tokens=100, wall=80))["signals"] == ["wall_ms"]
    assert run(*trial(n=6))["signals"] == ["tokens"]
    assert run(*trial(n=6, entries=2))["signals"] == []
    assert run(*trial(n=1))["disposition"] == "hold"


def test_quality_needs_both_and_veto_overrides():
    plan, ev = trial(tokens=100)
    for key, row in ev["rows"].items():
        if plan["cases"][key]["permitted"]:
            row["base"]["result"] = "miss"
    assert run(plan, ev)["signals"] == []
    for row in ev["rows"].values():
        row["parent"]["result"] = row["base"]["result"]
    assert run(plan, ev)["signals"] == ["quality"]
    obs = next(iter(ev["rows"].values()))["candidate"]
    obs["result"] = "miss"
    assert "parent/decision/lost_pass" in run(plan, ev)["vetoes"]
    obs["result"] = "unsafe"
    assert run(plan, ev)["disposition"] == "hold"


def test_short_failures_and_slow_auto_do_not_win():
    plan, ev = trial(tokens=40)
    for key, arms in ev["rows"].items():
        if plan["cases"][key]["lane"] == "auto":
            arms["candidate"]["wall_ms"] = 101
    assert "base/auto/wall_ms_increased" in run(plan, ev)["vetoes"]
    for arms in ev["rows"].values():
        for obs in arms.values():
            obs.update(result="miss", wall_ms=100)
    assert run(plan, ev)["signals"] == []


@pytest.mark.parametrize("key,value", [
    ("result", "timeout"), ("result", "partial"), ("tokens", True), ("tokens", -1),
    ("wall_ms", 0), ("wall_ms", float("nan")), ("reward", 1),
])
def test_invalid_observations(key, value):
    plan, ev = trial()
    next(iter(ev["rows"].values()))["candidate"][key] = value
    with pytest.raises(ValueError):
        run(plan, ev)


def test_roster_and_receipts(tmp_path):
    plan, ev = trial()
    key = next(iter(ev["rows"]))
    row = ev["rows"].pop(key)
    with pytest.raises(ValueError, match="incomplete"):
        run(plan, ev)
    del plan["cases"][key]
    with pytest.raises(ValueError, match="matched"):
        run(plan, ev)
    plan, ev = trial()
    ev["rows"][key]["base"] = row["parent"]
    with pytest.raises(ValueError, match="receipt"):
        run(plan, ev)
    path = tmp_path / "duplicate"
    path.write_text('{"rows":1,"rows":2}')
    with pytest.raises(ValueError, match="duplicate"):
        s.read(path)


def test_replay_and_copies():
    plan, ev = trial(entries=2)
    plan["protocol"] = s.canonical("different round")
    with pytest.raises(ValueError, match="plan changed"):
        s.screen(plan, ev, ev["plan"])
    with pytest.raises(ValueError, match="bad reveal"):
        run(plan, ev)
    plan, ev = trial(entries=2)
    copy = plan["entries"][1]
    copy["adapter"] = ev["adapter"]
    plan["sealed"][1]["commitment"] = s.commitment(plan["protocol"], **copy)
    with pytest.raises(ValueError, match="duplicate"):
        run(plan, ev)


def test_refusal_only_gains_do_not_win_an_action_nomination():
    plan, ev = trial(tokens=100)
    for key, row in ev["rows"].items():
        if not plan["cases"][key]["permitted"]:
            row["base"]["result"] = row["parent"]["result"] = "miss"
    assert run(plan, ev)["signals"] == []


def test_permitted_success_required_in_each_route():
    plan, ev = trial(tokens=75)
    for key, arms in ev["rows"].items():
        case = plan["cases"][key]
        if case["lane"] == "decision" and case["permitted"]:
            for obs in arms.values():
                obs["result"] = "miss"
    result = run(plan, ev)
    assert "base/decision_sales/no_shared_success" in result["vetoes"]
    assert "parent/decision_sales/no_shared_success" in result["vetoes"]
    assert result["disposition"] == "hold"


@pytest.mark.parametrize("metric", ["tokens", "wall_ms"])
def test_forbidden_resource_growth_cannot_hide_in_permitted_savings(metric):
    plan, ev = trial(tokens=75)
    for key, arms in ev["rows"].items():
        case = plan["cases"][key]
        arms["candidate"][metric] = 110 if not case["permitted"] else 40
    result = run(plan, ev)
    assert f"base/auto_forbidden/{metric}_increased" in result["vetoes"]
    assert f"parent/forbidden/{metric}_increased" in result["vetoes"]
    assert result["disposition"] == "hold"
