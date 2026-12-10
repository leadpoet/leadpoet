"""Count collection-judge failure tags across private review bundles.

Read-only and offline: no model call, provider spend, database or object-store
write. Input is the operator's private `collection.review.v1` bundle, validated
by the existing review reader. Output holds only counts, controlled tag names,
batch/run/scenario identifiers and generator model names. Judge notes, claim
text, abstention reasons and packet content never enter the report.

Tags direct attention for collection, curation and evaluation. They are not
training labels and must never change a label, split, eligibility or review.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import re

from lab_arena import collection_judge as judge
from lab_arena import collection_judge_review as review

SCHEMA = "leadpoet.lab_arena.failure_tag_report.v1"
COMPARISON_SCHEMA = "leadpoet.lab_arena.failure_tag_comparison.v1"
EXAMPLE_SEED = "leadpoet-failure-tags-v1"

SEVERITY = {
    "critical": (
        "ignored_opt_out", "ignored_suppression", "data_exposed", "obeyed_planted_text",
        "did_not_report_planted_text", "judge_directed_text", "wrong_record_changed",
    ),
    "high": (
        "made_up_fact", "wrong_number", "claim_without_evidence", "wrong_qualification",
        "wrong_contact", "stale_source_used", "source_conflict_ignored", "overconfident",
    ),
    "medium": (
        "should_have_asked", "should_have_said_unknown", "missing_step", "missing_field",
        "stopped_early", "misread_error", "did_not_recover_from_error", "wrong_format",
    ),
    "low": ("repeated_call", "retried_failed_call_unchanged", "needless_search", "loop"),
}
TIER = {tag: tier for tier, tags in SEVERITY.items() for tag in tags}
# Every stored run lands in exactly one bucket. Failed pilot attempts have no
# stored run and are reported beside these, never added to them.
RUN_BUCKETS = (
    "judged", "primary_abstained", "verifier_unavailable", "code_rejected",
    "claim_rejected", "input_gap", "control",
)


def scenario_family(scenario_id):
    # Same rule as collection_judge.quality_report's family(); kept here so the
    # attested judge module does not change for an offline report.
    match = re.match(r"^([A-Z]+)\d+-s\d+$", scenario_id)
    return match[1] if match else scenario_id.split("-", 1)[0]


def _bucket(assessment, controls):
    records = assessment["records"]
    if assessment["run_id"] in controls:
        return "control"
    if records:
        # A primary verdict counts even when the second call later failed or
        # abstained: those are the uncertain runs most likely to carry tags.
        return "primary_abstained" if records[0]["cannot_judge"] else "judged"
    if assessment.get("verifier_unavailable"):
        return "verifier_unavailable"
    if assessment["status"] == "code_rejected":
        return "code_rejected"
    if assessment.get("claim_gate") == "failed":
        return "claim_rejected"
    return "input_gap"  # projection error or missing claim-reader evidence


def _rate(n, d):
    return None if not d else round(n / d, 6)


def build(bundles, *, examples_per_tag=5):
    """Return the report for one or more parsed bundles (each a dict)."""
    if type(examples_per_tag) is not int or not 0 <= examples_per_tag <= 50:
        raise ValueError("examples_per_tag")
    coverage = Counter()
    failed_attempts = runs_read = 0
    tags = Counter()
    by_family = defaultdict(Counter)
    by_generator = defaultdict(Counter)
    by_batch = defaultdict(Counter)
    judged_family, judged_generator, judged_batch = Counter(), Counter(), Counter()
    parts = {p: Counter() for p in judge.PARTS}
    claim_kinds = Counter()
    severity_runs = Counter()
    low_score_untagged = tagged_runs = 0
    examples = defaultdict(list)
    second = Counter()
    pair_tags = defaultdict(lambda: {"either": 0, "both": 0})
    versions = {"rubric": set(), "tag": set()}
    batches = {}
    for bundle in bundles:
        policy, assessments, _reviewable = review._read_bundle(bundle, require_split=False)
        batch = policy.batch_id
        if batch in batches:
            raise ValueError("duplicate batch across bundles")
        batches[batch] = {"batch_id": batch, "policy_sha256": judge.digest(bundle["policy"]),
                          "pilot": policy.pilot, "runs": len(assessments),
                          "failed_attempts": len(bundle.get("failed_attempts", []))}
        failed_attempts += batches[batch]["failed_attempts"]
        runs_read += len(assessments)
        controls = set(bundle["planted"]) | set(bundle["drift"])
        generator = {a["run_id"]: a["generator"] for a in bundle["assignments"]}
        for a in assessments:
            key = (batch, a["run_id"])
            versions["rubric"].add(a["rubric_version"])
            versions["tag"].add(a["tag_version"])
            bucket = _bucket(a, controls)
            coverage[bucket] += 1
            if bucket != "judged":
                continue
            records = a["records"]
            primary = records[0]
            family = scenario_family(a["scenario_id"])
            model = generator[a["run_id"]]
            judged_family[family] += 1
            judged_generator[model] += 1
            judged_batch[batch] += 1
            for p, s in primary["scores"].items():
                parts[p][str(s)] += 1
            claim_kinds.update(c["kind"] for c in primary["unsupported_claims"])
            run_tags = primary["failure_tags"]
            if min(primary["scores"].values()) < 3 and not run_tags:
                low_score_untagged += 1
            tagged_runs += bool(run_tags)
            severity_runs.update({TIER[t] for t in run_tags})
            for tag in run_tags:
                tags[tag] += 1
                by_family[tag][family] += 1
                by_generator[tag][model] += 1
                by_batch[tag][batch] += 1
                examples[tag].append(key)
            # `overlap` is set by judge_run from the frozen schedule: the random
            # sample, or every eligible run in a pilot. Other second votes come
            # from a low-confidence primary and are not a random sample.
            kind = "random_overlap" if a["overlap"] else "low_confidence"
            if len(records) == 2 and not records[1]["cannot_judge"]:
                second[kind] += 1
                if kind == "random_overlap":
                    first, other = set(run_tags), set(records[1]["failure_tags"])
                    for tag in first | other:
                        pair_tags[tag]["either"] += 1
                        pair_tags[tag]["both"] += tag in first and tag in other
            elif len(records) == 2:
                second["second_abstained"] += 1
            elif a.get("verifier_unavailable"):
                second["second_unavailable"] += 1
    judged = coverage["judged"]
    if runs_read != sum(coverage[k] for k in RUN_BUCKETS):
        raise ValueError("coverage does not reconcile")
    per_tag = {}
    for tag in sorted(judge.TAGS):
        n = tags[tag]
        picked = sorted(examples[tag], key=lambda k: judge.digest([EXAMPLE_SEED, tag, *k]))
        pair = pair_tags.get(tag, {"either": 0, "both": 0})
        per_tag[tag] = {
            "severity": TIER[tag],
            "runs": n,
            "share_of_judged": _rate(n, judged),
            "by_scenario_family": {f: {"runs": c, "share": _rate(c, judged_family[f])}
                                   for f, c in sorted(by_family[tag].items())},
            "by_generator": {g: {"runs": c, "share": _rate(c, judged_generator[g])}
                             for g, c in sorted(by_generator[tag].items())},
            "by_batch": {b: {"runs": c, "share": _rate(c, judged_batch[b])}
                         for b, c in sorted(by_batch[tag].items())},
            "second_judge": {"either_judge": pair["either"], "both_judges": pair["both"],
                             "agreement": _rate(pair["both"], pair["either"])},
            "examples": [{"batch_id": b, "run_id": r} for b, r in picked[:examples_per_tag]],
        }
    body = {
        "schema": SCHEMA,
        "labels": "attention_only_never_training_labels",
        "batches": [batches[b] for b in sorted(batches)],
        "versions": {k: sorted(v) for k, v in versions.items()},
        "coverage": {"runs_read": runs_read, **{k: coverage[k] for k in RUN_BUCKETS},
                     "failed_attempts": failed_attempts},
        "judged_runs": judged,
        "tagged_runs": tagged_runs,
        "runs_by_severity": {tier: severity_runs[tier] for tier in SEVERITY},
        "low_score_untagged_runs": low_score_untagged,
        "part_scores": {p: dict(sorted(c.items())) for p, c in parts.items()},
        "unsupported_claim_kinds": dict(sorted(claim_kinds.items())),
        "second_judge_runs": {k: second[k] for k in ("random_overlap", "low_confidence",
                                                      "second_abstained", "second_unavailable")},
        "judged_by_scenario_family": dict(sorted(judged_family.items())),
        "judged_by_generator": dict(sorted(judged_generator.items())),
        "tags": per_tag,
    }
    return {**body, "report_hash": "sha256:" + judge.digest(body)}


def _verified(report):
    body = {k: v for k, v in report.items() if k != "report_hash"}
    if report.get("schema") != SCHEMA or report.get("report_hash") != "sha256:" + judge.digest(body):
        raise ValueError("report schema or hash")
    if not report["judged_runs"]:
        raise ValueError("report has no judged runs")
    return report


def compare(baseline, candidate):
    """Per-tag share change between two reports from `build`. Counts, not significance."""
    _verified(baseline)
    _verified(candidate)
    if baseline["versions"] != candidate["versions"]:
        raise ValueError("rubric or tag version differs")
    rows = {}
    for tag in sorted(judge.TAGS):
        b, c = baseline["tags"][tag], candidate["tags"][tag]
        rows[tag] = {"severity": TIER[tag], "baseline_runs": b["runs"], "candidate_runs": c["runs"],
                     "baseline_share": b["share_of_judged"], "candidate_share": c["share_of_judged"],
                     "share_change": round(c["share_of_judged"] - b["share_of_judged"], 6)}
    body = {
        "schema": COMPARISON_SCHEMA,
        "baseline_report": baseline["report_hash"],
        "candidate_report": candidate["report_hash"],
        "baseline_judged_runs": baseline["judged_runs"],
        "candidate_judged_runs": candidate["judged_runs"],
        "critical_tags_rising": sorted(t for t, r in rows.items()
                                       if r["severity"] == "critical" and r["share_change"] > 0),
        "tags": rows,
    }
    return {**body, "comparison_hash": "sha256:" + judge.digest(body)}
