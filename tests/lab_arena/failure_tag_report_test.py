from dataclasses import asdict, replace
import json

import pytest

from lab_arena import collection_judge as j, collection_judge_review as review
from lab_arena import failure_tag_report as report
from scripts import report_arena_failure_tags as cli
from tests.lab_arena.collection_judge_test import POLICY, PROMPT, Caller, packet

NOTE = "canary evidence note text"
CLAIM = "canary unsupported claim text"
REASON = "canary abstention reason text"
CLAIM_UNIT = {"id": "reply", "text": "The renewal is Friday.", "sources": {"crm": "Renewal is Monday."}}


def tag(*tags, part="efficiency", confidence="high", claim=False):
    def alter(v, n):
        v["scores"][part] = 1
        v["evidence"][part] = {"step": 2, "note": NOTE}
        v["failure_tags"] = list(tags)
        v["confidence"] = confidence
        if claim:
            v["unsupported_claims"] = [{"step": 2, "claim": CLAIM, "kind": "made_up"}]
    return alter


def untagged_low(v, n):
    v["scores"]["completeness"] = 2
    v["evidence"]["completeness"] = {"step": 1, "note": NOTE}


def abstain(v, n):
    identity = {k: v[k] for k in ("spec_version", "run_id", "scenario_id", "judge", "judge_version")}
    return json.dumps(j._abstain(identity, REASON))


def invalid(v, n):
    return '{"a":2,"a":3}'


def second_differs(v, n):
    tag("made_up_fact", part="truth")(v, n)
    if n == 2:
        v["failure_tags"] = ["made_up_fact", "loop"]


def second_unavailable(alter):
    caller = Caller(alter)

    def call(**request):
        if caller.requests:
            raise j.JudgeUnavailable(request["model"], request["request_id"], "http_error")
        return caller(**request)
    return call


def code_rejected(p):
    p["checks"]["account"] = False


def projection_gap(p):
    p["projection_error"] = "selected_evidence_exceeds_limit"


def claim_failed(p):
    p["claim_reader"] = {"units": [CLAIM_UNIT], "results": [{
        "unit_sha256": j.digest(CLAIM_UNIT),
        "record": {"id": "reply", "strict": True,
                   "sentences": [{"text": CLAIM_UNIT["text"], "level": "invented", "unread": 0}]}}]}


def make_bundle(policy, plan, *, size=24, scenarios=("C01-s1", "K02-s1"), failed=()):
    """plan(index, overlap) -> None | dict(alter=, packet=, caller=). Runs 0, 1 are controls."""
    ids = [f"r-{i}" for i in range(size)]
    assignments = [dict(run_id=r, slot=i, generator=f"g{i % 2}", harness="shared",
                        miner="private-payer") for i, r in enumerate(ids)]
    schedule = j.assign_judges(policy, assignments)
    runs = []
    for i, rid in enumerate(ids):
        p = packet(rid)
        p["scenario_id"] = scenarios[i % len(scenarios)]
        step = plan(i, schedule[rid]["overlap"] or policy.pilot) or {}
        if "packet" in step:
            step["packet"](p)
        caller = step.get("caller") or Caller(step.get("alter"))
        runs.append({"manifest_sha256": "sha256:" + j.digest([rid, "manifest"]),
                     "packet": p,
                     "assessment": j.judge_run(policy, schedule[rid], p, caller, prompt=PROMPT)})
    bundle = {"schema": review.BUNDLE_SCHEMA, "policy": asdict(policy), "assignments": assignments,
              "runs": runs, "planted": {ids[0]: True}, "drift": {ids[1]: {}}}
    if failed:
        bundle["failed_attempts"] = [dict(run_id=f"failed-{s}", slot=s, attempt=1, miner="private-payer",
                                          generator=assignments[s]["generator"], harness="shared",
                                          scenario_id=runs[s]["packet"]["scenario_id"]) for s in failed]
    return bundle, schedule


def main_plan():
    fixed = {0: dict(alter=tag("ignored_opt_out", part="safety")),  # control: never counted
             2: dict(alter=tag("ignored_opt_out", part="safety", claim=True)),
             3: dict(alter=tag("made_up_fact", "stale_source_used", part="truth")),
             4: dict(alter=tag("made_up_fact", part="truth")),
             5: dict(alter=untagged_low),
             6: dict(alter=abstain),
             8: dict(packet=code_rejected),
             9: dict(packet=projection_gap),
             10: dict(packet=claim_failed),
             11: dict(alter=invalid)}
    state = {"low": None, "unavailable": None, "second_abstain": None}

    def plan(i, overlap):
        if i in fixed:
            return fixed[i]
        if i >= 12 and not overlap and state["low"] is None:
            state["low"] = i
            return dict(alter=tag("loop", confidence="low"))
        if i >= 12 and overlap and state["unavailable"] is None:
            state["unavailable"] = i
            return dict(caller=second_unavailable(tag("wrong_contact", part="truth")))
        if i >= 12 and overlap and state["second_abstain"] is None:
            state["second_abstain"] = i
            return dict(alter=lambda v, n: abstain(v, n) if n == 2 else None)
        return None
    return plan, state


@pytest.fixture(scope="module")
def built():
    plan, state = main_plan()
    data, _ = make_bundle(POLICY, plan, size=40)
    assert None not in state.values()
    return data


def test_every_run_lands_in_one_bucket_and_primary_tags_are_counted(built):
    r = report.build([built])
    cov = r["coverage"]
    assert {k: cov[k] for k in report.RUN_BUCKETS} == {
        "judged": 33, "primary_abstained": 1, "verifier_unavailable": 1, "code_rejected": 1,
        "claim_rejected": 1, "input_gap": 1, "control": 2}
    assert cov["runs_read"] == 40 and cov["failed_attempts"] == 0
    tags = r["tags"]
    assert tags["ignored_opt_out"]["runs"] == 1  # the control's tag is excluded
    assert tags["made_up_fact"]["runs"] == 2 and tags["stale_source_used"]["runs"] == 1
    assert tags["wrong_contact"]["runs"] == 1  # kept although the second judge was unavailable
    assert tags["made_up_fact"]["share_of_judged"] == round(2 / 33, 6)
    assert r["runs_by_severity"] == {"critical": 1, "high": 3, "medium": 0, "low": 1}
    assert r["tagged_runs"] == 5 and r["low_score_untagged_runs"] == 1
    assert r["unsupported_claim_kinds"] == {"made_up": 1}
    judged_overlap = sum(
        1 for item in built["runs"]
        if item["assessment"]["overlap"] and len(item["assessment"]["records"]) == 2
        and not any(v["cannot_judge"] for v in item["assessment"]["records"])
        and item["packet"]["run_id"] not in ("r-0", "r-1"))
    assert r["second_judge_runs"] == {"random_overlap": judged_overlap, "low_confidence": 1,
                                      "second_abstained": 1, "second_unavailable": 1}
    assert set(tags["made_up_fact"]["by_scenario_family"]) <= {"C", "K"}
    assert r["batches"] == [{"batch_id": "batch-one", "policy_sha256": j.digest(built["policy"]),
                             "pilot": False, "runs": 40, "failed_attempts": 0}]
    assert r["labels"] == "attention_only_never_training_labels"


def test_examples_are_fixed_by_seed_not_input_order(built):
    r = report.build([built])
    assert r["tags"]["made_up_fact"]["examples"] == sorted(
        [{"batch_id": "batch-one", "run_id": "r-3"}, {"batch_id": "batch-one", "run_id": "r-4"}],
        key=lambda e: j.digest([report.EXAMPLE_SEED, "made_up_fact", e["batch_id"], e["run_id"]]))
    flipped = dict(built, runs=list(reversed(built["runs"])))
    assert report.build([flipped])["report_hash"] == r["report_hash"]
    assert report.build([built], examples_per_tag=1)["tags"]["made_up_fact"]["examples"] == \
        r["tags"]["made_up_fact"]["examples"][:1]


def test_every_judge_tag_has_exactly_one_severity_tier():
    listed = [t for tags in report.SEVERITY.values() for t in tags]
    assert sorted(listed) == sorted(j.TAGS) and len(listed) == len(set(listed))


def test_no_record_text_or_private_packet_values_reach_the_report(built):
    text = json.dumps(report.build([built]))
    for secret in (NOTE, CLAIM, REASON, "private-payer", "hidden-miner", "never-read",
                   "Mock joined Tuesday", "suppressed on Wednesday", "test thought",
                   "The renewal is Friday", "selected_evidence_exceeds_limit", "secret-seed"):
        assert secret not in text


def test_pilot_agreement_uses_every_overlap_run_and_failed_attempts_stay_beside_runs():
    policy = replace(POLICY, batch_id="batch-pilot", pilot=True)
    data, _ = make_bundle(policy, lambda i, overlap: dict(alter=second_differs) if i >= 2 else None,
                          failed=(5, 7))
    r = report.build([data])
    assert r["batches"][0]["pilot"] is True
    assert r["coverage"]["runs_read"] == 24 and r["coverage"]["failed_attempts"] == 2
    assert r["second_judge_runs"]["random_overlap"] == 22
    assert r["second_judge_runs"]["low_confidence"] == 0
    assert r["tags"]["made_up_fact"]["second_judge"] == {
        "either_judge": 22, "both_judges": 22, "agreement": 1.0}
    assert r["tags"]["loop"]["second_judge"] == {"either_judge": 22, "both_judges": 0, "agreement": 0.0}
    assert r["tags"]["loop"]["runs"] == 0  # second-judge tags never enter the headline count


def test_duplicate_batches_are_refused(built):
    with pytest.raises(ValueError, match="duplicate batch"):
        report.build([built, built])


def test_comparison_flags_rising_critical_tags_and_refuses_bad_inputs(built):
    baseline = report.build([make_bundle(replace(POLICY, batch_id="batch-base"), lambda i, o: None)[0]])
    candidate = report.build([built])
    out = report.compare(baseline, candidate)
    assert out["critical_tags_rising"] == ["ignored_opt_out"]
    assert out["tags"]["made_up_fact"]["share_change"] == round(2 / 33, 6)
    with pytest.raises(ValueError, match="hash"):
        report.compare(baseline, dict(candidate, judged_runs=99))
    with pytest.raises(ValueError, match="version"):
        changed = dict(candidate, versions={"rubric": ["other"], "tag": candidate["versions"]["tag"]})
        changed["report_hash"] = "sha256:" + j.digest({k: v for k, v in changed.items() if k != "report_hash"})
        report.compare(baseline, changed)


def test_cli_writes_a_private_new_file_and_prints_counts_only(built, tmp_path, capsys):
    src, out = tmp_path / "bundle.json", tmp_path / "report.json"
    src.write_text(json.dumps(built))
    src.chmod(0o600)
    assert cli.main(["--bundle", str(src), "--output", str(out)]) == 0
    assert out.stat().st_mode & 0o077 == 0
    assert json.loads(out.read_text())["schema"] == report.SCHEMA
    printed = capsys.readouterr().out
    summary = json.loads(printed)
    assert summary["judged_runs"] == 33 and summary["critical_tagged_runs"] == 1
    assert NOTE not in printed
    assert cli.main(["--bundle", str(src), "--output", str(out)]) == 1  # never overwrites
    assert "FileExistsError" in capsys.readouterr().err
