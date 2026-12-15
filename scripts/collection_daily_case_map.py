"""Publish a private daily count of native outcomes from one immutable export snapshot."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

from scripts.collection_review import read_file
from scripts.freeze_sales_sandbox import (
    MATCHED_ARMS,
    correction_fingerprint,
    distinct_corrections,
    make_arms,
    packs,
    packs_from_index,
    read_export_index,
    report_observation,
    validate_pair,
)


def released_counts(root, snapshot, exclusion_reasons=None, metrics=None):
    """Count a standalone snapshot without keeping its index for membership reconciliation."""
    return _count_released(packs(root, snapshot), exclusion_reasons, metrics)


def _count_released(rows, exclusion_reasons, metrics):
    counts = defaultdict(Counter)
    seen = set()
    candidates = {}
    corrections = {}
    fingerprints = {}
    capture = metrics["capture"] if metrics is not None else None
    for row, pair, _ in rows:
        o, reason = report_observation(row, capture=capture)
        if o.run in seen:
            raise ValueError("duplicate trajectory in daily snapshot")
        seen.add(o.run)
        outcome = {True: "pass", False: "fail", None: "incomplete"}[o.passed]
        if reason:
            if exclusion_reasons is not None:
                exclusion_reasons[reason] += 1
            outcome = "excluded"
        else:
            # Keep every C3 repeat for group validation, even if it has no loss targets.
            # Other A1–A14 inputs are base C1 teacher passes and correction pairs.
            if o.collection == "C3" or pair is not None or o.is_base_teacher:
                candidates[o.run] = o
            if pair is not None:
                corrections[o.run] = validate_pair(row, pair)
                fingerprints[o.run] = correction_fingerprint(pair, 0, row["tools"])
        if metrics is not None:
            key = (o.family, o.variant, o.model)
            if outcome in ("pass", "fail") and o.origin == "v3":
                metrics["patterns"][key].add(o.pattern)
            tokens = row.get("tokens") or {}
            capture["known_reasoning_tokens"] += tokens.get("known_reasoning_tokens", 0)
            capture["unknown_reasoning_usage_calls"] += tokens.get("unknown_reasoning_tokens_calls", 0)
            capture["rows_without_usage_summary"] += "known_reasoning_tokens" not in tokens
        counts[o.family, o.variant, o.collection, o.case, o.model][outcome] += 1
    arms = make_arms(candidates.values(), corrections, (), "P9", "P10")
    for arm in ("A8", "A9"):
        arms[arm] = distinct_corrections(arms[arm], fingerprints)
    by_source = defaultdict(Counter)
    for arm, examples in arms.items():
        for example in examples:
            # Attribute contrastive examples to their chosen source and groups
            # to their one student, matching the materializer's example count.
            if "group" in example:
                run = example["group"][0][0]
            else:
                run = example.get("run") or example.get("chosen") or example["pair"]
            o = candidates[run]
            by_source[o.family, o.variant, o.model][arm] += 1
    return counts, {arm: len(examples) for arm, examples in arms.items()}, by_source


def report(root, manifest_dir, db, snapshot):
    exclusion_reasons = Counter()
    metrics = {"patterns": defaultdict(set), "capture": Counter()}
    index = read_export_index(root, snapshot, member_ids_only=True)
    counts, recipes, by_source = _count_released(packs_from_index(root, index), exclusion_reasons, metrics)
    registered = 0
    released = 0
    pending_billing = Counter()
    for batch, cases in index["offers"].items():
        missing = {}
        for case, group in cases.items():
            ids = set(group["members"])
            ready = set(group.get("released", []))
            held = group.get("held", {})
            if not (ready | held.keys()) <= ids or ready & held.keys():
                raise ValueError("case map membership mismatch")
            registered += len(ids)
            released += len(ready)
            # Billing is independent of release. A partially captured run may
            # have an outcome already, and a hold takes precedence in totals.
            pending = group.get("pending_billing", {})
            pending_billing.update(pending.values())
            for job in ids - ready:
                missing[job] = (case, "held" if job in held else pending.get(job, "pending_export"))
        if not missing:
            continue
        jobs = db.rpc("collection_batch_jobs_v1", {"p_batch": batch})
        manifest = manifest_dir / "offers" / (batch + ".json")
        raw = json.loads(
            read_file(manifest if manifest.exists() else manifest_dir / "batch.json")
        )
        program = raw.get("program") or {}
        for job in jobs:
            if job["job_id"] not in missing:
                continue
            case, status = missing.pop(job["job_id"])
            if case != job["scenario_id"] or job["batch_id"] != batch:
                raise ValueError("unreleased job differs from immutable index")
            counts[
                case.split("-s")[0],
                program.get("variant", "base"),
                program.get("collection", "unclassified"),
                case,
                job["model"],
            ][status] += 1
        if missing:
            raise ValueError("unreleased job missing from ledger")
    # Coverage and per-case output no longer need the full roster.
    del index
    totals = Counter()
    for group in counts.values():
        totals.update(group)
    if (
        sum(totals.values()) != registered
        or sum(totals[k] for k in ("pass", "fail", "incomplete", "excluded"))
        != released
    ):
        raise ValueError("case map totals differ from immutable membership")
    scenarios = defaultdict(set)
    outcomes = defaultdict(Counter)
    for (family, variant, _, case, model), values in counts.items():
        scenarios[family, variant, model].add(case)
        outcomes[family, variant, model].update(values)
    coverage = [
        dict(
            sandbox=family,
            presentation=variant,
            model=model,
            distinct_scenarios=len(cases),
            observed_v3_patterns=sorted(metrics["patterns"][family, variant, model]),
            outcomes=dict(outcomes[family, variant, model]),
            arm_recipe_examples=dict(by_source.get((family, variant, model), {})),
        )
        for (family, variant, model), cases in sorted(scenarios.items())
    ]
    columns = ("sandbox", "presentation", "collection", "scenario", "model")
    return {
        "snapshot": snapshot,
        "observed_utc": datetime.now(timezone.utc).isoformat(),
        "totals": dict(totals),
        "pending_billing": dict(pending_billing),
        "training_exclusions": dict(exclusion_reasons),
        "registered": registered,
        "coverage": coverage,
        "capture": dict(metrics["capture"]),
        "arm_recipe_examples": recipes,
        "arm_recipe_scope": {
            "source": "released_gateway_trajectories",
            "comparison": ["P9", "P10"],
            "comparison_arms": list(MATCHED_ARMS),
            "other_arms": "all_eligible_sandboxes",
            "includes_signed_student_inputs": False,
            "includes_signed_restatements": False,
            "materialized_counts": "delivery.json:comparisons[comparison].counts",
        },
        "released": released,
        "cases": [dict(zip(columns, key), **c) for key, c in sorted(counts.items())],
    }


def publish_private_map(objects, result):
    payload = (json.dumps(result, sort_keys=True, separators=(",", ":")) + "\n").encode()
    day = result["observed_utc"][:10]
    ref = f"collection/case-maps/{day}/{sha256(payload).hexdigest()}.json"
    objects.put(ref, payload)
    return ref


def main():
    from lab_arena.collection_programs import configure_registry_reader
    from lab_arena.store import PostgrestTransport
    from scripts.lab_arena_restart_claim_guard import _read_scoped_environment

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--collection-root", type=Path, required=True)
    p.add_argument("--environment-file", type=Path, required=True)
    p.add_argument("--publish-private-map", action="store_true")
    p.add_argument("--refresh-training-downloads", action="store_true",
                   help="Refresh both student downloads from this report's exact snapshot")
    args = p.parse_args()
    env = _read_scoped_environment(args.environment_file)
    configure_registry_reader(env)
    db = PostgrestTransport(
        env["LAB_ARENA_SUPABASE_URL"],
        service_key=env["LAB_ARENA_SERVICE_KEY"],
        timeout_seconds=15,
    )
    root = args.collection_root / "watch" / "exports"
    snapshot = json.loads(read_file(root / "current.json"))["snapshot"]
    result = report(root, args.collection_root / "pilot" / "paid", db, snapshot)
    directory = args.collection_root / "watch" / "case-maps"
    directory.mkdir(mode=0o700, exist_ok=True)
    day = result["observed_utc"][:10]
    with tempfile.TemporaryDirectory(dir=directory) as private:
        staged = Path(private) / "report.json"
        staged.write_text(json.dumps(result, separators=(",", ":")) + "\n")
        staged.chmod(0o600)
        os.replace(staged, directory / (day + ".json"))
    summary = {k: v for k, v in result.items() if k not in ("cases", "coverage")}
    if args.publish_private_map:
        from lab_arena.service import S3ObjectStore

        objects = S3ObjectStore(env["LAB_ARENA_BUCKET"], prefix=env.get("LAB_ARENA_OBJECT_PREFIX", ""))
        summary["private_report_ref"] = publish_private_map(objects, result)
    print(json.dumps(summary), flush=True)
    if args.refresh_training_downloads:
        # The export pointer can advance while the case map is built.
        from scripts.collection_training_delivery import publish_downloads

        publish_downloads(args.collection_root, env, snapshot=snapshot)


if __name__ == "__main__":
    main()
