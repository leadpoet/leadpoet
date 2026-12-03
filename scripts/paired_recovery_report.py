"""Compare prespecified retry/correction slots from the immutable private trajectory export.

Run with python -m scripts.paired_recovery_report PLAN.json EXPORT_ROOT SNAPSHOT_SHA256.
The plan is a private, preregistered analysis manifest. No jobs are submitted.

The report measures rescue-generation yield and settled generator cost at matched
exact states. It does not measure training value against ordinary demonstrations
at matched training compute.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from lab_arena.collection_programs import APPROVED_STUDENTS, source_case
from lab_arena.collection_training_eligibility import row_training_exclusion
from scripts.collection_review import read_file
from scripts.freeze_sales_sandbox import packs, validate_pair


ARMS = ("retry", "correction")
FAILURES = {"unsupported_claim", "wrong_decision", "identity", "duplicate", "suppression",
            "early_stop", "tool_error", "other"}
MEASURES = ("rescue-generation yield and settled generator cost at matched exact states; "
            "not training value against ordinary demonstrations at matched training compute")
PREREGISTRATION = ("the plan covers every registered source in each batch it names and repeat_control "
                   "follows repeat order; the export carries no timestamps or plan hash, so the "
                   "choice of batches is operator-declared and not proven to predate outcomes")


def _key(value):
    return json.dumps(value, sort_keys=True)


def report(plan, trajectories, specs):
    design = plan["intervention"]
    if design not in {"same_solver_hint", "expert_continuation", "repeat_control"}:
        raise ValueError("unknown intervention")
    sources = {}
    assignments = {}
    observations = {}
    decisions = set()
    for case in plan["cases"]:
        record = case["source"]
        if record["student_model"].lower() not in APPROVED_STUDENTS:
            raise ValueError("source must be a failure from a registered student model")
        source = record["source_sha256"]
        native_case = source_case(record)
        decision = native_case["decision_sha256"]
        if decision in decisions:
            raise ValueError("duplicate native failed decision")
        decisions.add(decision)
        hint = case.get("corrective_hint")
        if design == "same_solver_hint" and (not isinstance(hint, str) or not hint.strip()):
            raise ValueError("missing preregistered learner-visible correction hint")
        if not re.fullmatch("[0-9a-f]{64}", source) or source in sources:
            raise ValueError("expected one pair per distinct student source")
        if case["failure_type"] not in FAILURES or not record["scenario_id"]:
            raise ValueError("missing source failure classification")
        sources[source] = case
        for arm in ARMS:
            slot = case[arm]
            key = (slot["batch_id"], slot["slot"])
            if type(key[1]) is not int or key[1] < 0 or not key[0] or key in assignments:
                raise ValueError("expected unique native batch/slot assignments")
            assignments[key] = source, arm
    if not sources:
        raise ValueError("no prespecified student failures")
    covered = {}
    for (batch, index), (source, arm) in assignments.items():
        spec = specs.get(batch)
        if spec is None:
            raise ValueError(f"plan names batch {batch!r}, which is not among its frozen experiments")
        case = sources[source]
        if index >= len(spec.slots):
            raise ValueError("registered slot outside the native experiment")
        native_case, native_arm, _ = spec.slots[index]
        bound = source_case(case["source"])
        if "decision_sha256" not in native_case:
            # Earlier experiment manifests bind the full source file without a separate decision hash.
            del bound["decision_sha256"]
        if native_case != bound or native_arm["id"] != case[arm]["arm_id"]:
            raise ValueError("assigned slot differs from the frozen native experiment")
        covered.setdefault(batch, set()).add(_key(native_case))
    for batch, planned in covered.items():
        # The batch manifest fixed its sources before any outcome; a subset would be a post-hoc choice.
        registered = {_key(native_case) for native_case, _, _ in specs[batch].slots}
        if registered - planned:
            raise ValueError(f"plan omits {len(registered - planned)} of {len(registered)} registered "
                             f"sources in batch {batch!r}; cover every source in each batch it names")
    registered_retries = Counter()
    for case in sources.values():
        retry, correction = case["retry"], case["correction"]
        first = specs[retry["batch_id"]].slots[retry["slot"]]
        second = specs[correction["batch_id"]].slots[correction["slot"]]
        if design == "repeat_control":
            if (retry["batch_id"] != correction["batch_id"] or retry["arm_id"] != correction["arm_id"]
                    or first[2] >= second[2]):
                raise ValueError("repeat_control assigns the earlier repeat of one registered arm to retry "
                                 "and a later repeat of the same arm to correction")
        else:
            retry_tokens = first[1].get("budget_retry_tokens")
            if retry_tokens != second[1].get("budget_retry_tokens"):
                raise ValueError("registered later-turn retry allowances differ between paired arms")
            if retry_tokens is not None:
                registered_retries[retry_tokens] += 1
    for row, pair, _ in trajectories:
        key = row["batch_id"], row["slot"]
        if key not in assignments:
            continue
        source, arm = assignments[key]
        case = sources[source]
        expected = case[arm]
        spec = specs[row["batch_id"]]
        _, budget, _ = spec.slots[row["slot"]]
        complete = row.get("verified_complete") is True
        observed_source = row.get("student_source_sha256")
        if ((complete or observed_source is not None) and observed_source != source
                or row["scenario_id"] != case["source"]["scenario_id"]
                or row["settings_sha256"] != spec.settings_hash
                or row["experiment"]["arm"] != expected["arm_id"]):
            raise ValueError("trajectory differs from its assigned source or arm")
        if row.get("verified_complete") is True:
            checkpoint = case["source"]["checkpoint"]
            if row["tools"] != checkpoint["tools"]:
                raise ValueError("visible tools differ from the original student checkpoint")
            prefix = checkpoint["messages"]
            wanted = prefix
            if arm == "correction" and design == "same_solver_hint":
                wanted = [*prefix, {"role": "user", "content": case["corrective_hint"]}]
            messages = row["messages"]
            if messages[:len(wanted)] != wanted or len(messages) <= len(wanted) or messages[len(wanted)].get("role") != "assistant":
                raise ValueError("visible retry/correction context differs from preregistration")
        if not budget or any(type(budget.get(k)) is not int or budget[k] <= 0
                             for k in ("max_tokens", "max_steps", "budget_microusd")):
            raise ValueError("missing original arm allowances")
        signature = (row["model"], row.get("model_revision"), row.get("provider_route"),
                     row["experiment"]["reasoning_effort"], row["builder_commit"],
                     row["harness_commit"], row["split"]["manifest_sha256"],
                     budget["max_steps"], budget["max_tokens"], budget.get("max_run_tokens", budget["max_tokens"]), budget["budget_microusd"])
        if design != "repeat_control" and arm == "retry" and complete:
            student = case["source"]
            revision = student.get("student_model_revision")
            if (row["model"].lower() != student["student_model"].lower()
                    or revision and row["model_revision"] != revision):
                raise ValueError("retry model or revision differs from the original student")
        if row["model"] != budget["model"]:
            raise ValueError("model differs from assigned arm")
        if row.get("verified_complete") is True and not all(signature):
            raise ValueError("missing paired execution identity")
        if (source, arm) in observations:
            raise ValueError("ambiguous multiple trajectories for a registered slot")
        passed = row.get("verified_task_pass") if row.get("verified_complete") is True else None
        if passed is not None and type(passed) is not bool:
            raise ValueError("invalid native verdict")
        cost = row.get("miner_cost_microusd")
        if row.get("billing_status") == "pending":
            cost = None
        if cost is not None and (type(cost) is not int or cost < 0):
            raise ValueError("invalid settled generator cost")
        usable = False
        if passed is True and arm == "correction" and pair is not None and not row_training_exclusion(row):
            usable = validate_pair(row, pair) == "student"
        observations[source, arm] = signature, passed, cost, usable

    by_failure = {}
    net = 0
    paired = 0
    total_cost = dict.fromkeys(ARMS, 0)
    outcomes = {arm: Counter() for arm in ARMS}
    for source, case in sources.items():
        counts = by_failure.setdefault(case["failure_type"], Counter())
        counts["assigned_sources"] += 1
        matched = []
        signatures = []
        for arm in ARMS:
            sample = observations.get((source, arm))
            if sample is None:
                outcomes[arm]["missing"] += 1
                total_cost[arm] = None
                continue
            signature, passed, cost, usable = sample
            signatures.append(signature)
            outcomes[arm][{True: "passed", False: "failed", None: "incomplete"}[passed]] += 1
            if usable:
                counts["verified_student_pairs"] += 1
            if total_cost[arm] is not None:
                total_cost[arm] = None if cost is None else total_cost[arm] + cost
            if passed is not None:
                matched.append(passed)
        if len(matched) == 2:
            left, right = signatures
            if left[3:] != right[3:] or (design != "expert_continuation" and left[:3] != right[:3]):
                raise ValueError("paired solver, environment or allowances differ")
            if design == "expert_continuation" and left[0].lower() == right[0].lower():
                raise ValueError("expert comparison needs the original student on retry and a distinct expert")
            delta = int(matched[1]) - int(matched[0])
            counts[{1: "correction_only", -1: "retry_only", 0: "ties"}[delta]] += 1
            paired += 1
            net += delta
    result = {"measures": MEASURES, "preregistration": PREREGISTRATION, "intervention": design,
              "assigned_sources": len(sources), "verified_pairs_of_runs": paired,
              "settled_generator_microusd": total_cost}
    if registered_retries:
        result["registered_later_turn_retries"] = [
            {"max_tokens": tokens, "assigned_sources": count}
            for tokens, count in sorted(registered_retries.items())
        ]
    if paired != len(sources):
        # Dropped runs can be outcome-dependent, so a partial cohort reports counts and no net figure.
        return dict(result, status="incomplete",
                    missing={arm: outcomes[arm]["missing"] for arm in ARMS},
                    incomplete={arm: outcomes[arm]["incomplete"] for arm in ARMS})
    spend = total_cost["correction"]
    return dict(result, status="complete", outcomes=outcomes, by_failure_type=by_failure,
                net_rescues_on_verified_pairs=net,
                net_rescues_per_correction_generator_dollar=(
                    net * 1_000_000 / spend
                    if design != "repeat_control" and spend and total_cost["retry"] is not None else None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("export_root", type=Path)
    parser.add_argument("snapshot_sha256")
    args = parser.parse_args()
    raw = read_file(args.plan)
    from lab_arena.collection_experiment import load_experiment

    plan = json.loads(raw)
    specs = {}
    for inputs in plan["experiments"]:
        directory = args.plan.parent
        manifest = json.loads(read_file(directory / inputs["manifest"]))
        prompt = json.loads(read_file(directory / inputs["prompt"]))
        spec = load_experiment(manifest, prompt, for_archive=True)
        if spec.batch_id in specs:
            raise ValueError("duplicate frozen experiment")
        specs[spec.batch_id] = spec
    for case in plan["cases"]:
        case["source"] = json.loads(read_file(args.plan.parent / case["source_file"]))
    result = report(plan, packs(args.export_root, args.snapshot_sha256, batches=specs), specs)
    print(json.dumps(dict(result, plan_sha256=sha256(raw).hexdigest(),
                          snapshot_sha256=args.snapshot_sha256), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
