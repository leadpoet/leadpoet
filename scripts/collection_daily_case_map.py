"""Publish a private daily count of native outcomes from one immutable export snapshot."""

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from hashlib import sha256
from itertools import chain, islice
import json
import multiprocessing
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


# The private runner also serves live collection. Limit both CPU use and queued results.
_SCAN_WORKERS = 3
_ROWS_PER_SCAN = 1024


def _observations(rows, capture):
    """Validate while the full trajectory and its correction are available."""
    for row, pair, _ in rows:
        observation, reason = report_observation(row, capture=capture)
        correction = fingerprint = None
        if not reason and pair is not None:
            correction = validate_pair(row, pair)
            fingerprint = correction_fingerprint(pair, 0, row["tools"])
        if capture is not None:
            tokens = row.get("tokens") or {}
            capture["known_reasoning_tokens"] += tokens.get("known_reasoning_tokens", 0)
            capture["unknown_reasoning_usage_calls"] += tokens.get("unknown_reasoning_tokens_calls", 0)
            capture["rows_without_usage_summary"] += "known_reasoning_tokens" not in tokens
        yield observation, reason, correction, fingerprint


def _scan_part(root, offers):
    """Return facts and counters only. Transcripts and tool payloads stay in the reader."""
    capture = Counter()
    rows = packs_from_index(root, {"offers": offers})
    return list(_observations(rows, capture)), capture


def _scan_parts(offers):
    """Group adjacent batches by released rows, never splitting an archive."""
    part = {}
    size = 0
    for batch in sorted(offers):
        cases = offers[batch]
        part[batch] = cases
        # Empty batches still need identity checks and take space in the work queue.
        size += max(1, sum(len(group.get("released", ())) for group in cases.values()))
        if size >= _ROWS_PER_SCAN:
            yield part
            part = {}
            size = 0
    if part:
        yield part


def _ordered_observations(pool, root, parts, capture):
    # Executor.map on Python 3.11 would submit the entire snapshot. Keep two
    # parts per reader in flight and consume results in the serial scan order.
    jobs = (pool.submit(_scan_part, root, part) for part in parts)
    pending = deque(islice(jobs, 2 * _SCAN_WORKERS))
    while pending:
        observations, totals = pending.popleft().result()
        pending.extend(islice(jobs, 1))
        capture.update(totals)
        yield from observations


def _count_index(root, index, exclusion_reasons, metrics):
    parts = _scan_parts(index["offers"])
    first = list(islice(parts, _SCAN_WORKERS))
    if len(first) < _SCAN_WORKERS:
        return _count_released(packs_from_index(root, index), exclusion_reasons, metrics)

    # Spawn clean readers without inheriting the ledger client or the full index.
    with ProcessPoolExecutor(_SCAN_WORKERS, mp_context=multiprocessing.get_context("spawn")) as pool:
        observations = _ordered_observations(pool, root, chain(first, parts), metrics["capture"])
        return _aggregate(observations, exclusion_reasons, metrics)


def _count_released(rows, exclusion_reasons, metrics):
    capture = metrics["capture"] if metrics is not None else None
    return _aggregate(_observations(rows, capture), exclusion_reasons, metrics)


def _aggregate(observations, exclusion_reasons, metrics):
    """Run uniqueness checks, preference matching and repeat validation across all batches."""
    counts = defaultdict(Counter)
    seen = set()
    candidates = {}
    corrections = {}
    fingerprints = {}
    for o, reason, correction, fingerprint in observations:
        if o.run in seen:
            raise ValueError("duplicate trajectory in daily snapshot")
        seen.add(o.run)
        if reason:
            if exclusion_reasons is not None:
                exclusion_reasons[reason] += 1
            outcome = "excluded"
        else:
            outcome = {True: "pass", False: "fail", None: "incomplete"}[o.passed]
            # Keep every C3 repeat for group validation, even if it has no loss targets.
            if o.collection == "C3" or correction is not None or o.is_base_teacher:
                candidates[o.run] = o
            if correction is not None:
                corrections[o.run] = correction
                fingerprints[o.run] = fingerprint
            if metrics is not None and o.passed is not None and o.origin == "v3":
                metrics["patterns"][o.family, o.variant, o.model].add(o.pattern)
        counts[o.family, o.variant, o.collection, o.case, o.model][outcome] += 1
    recipes, by_source = _recipe_counts(candidates, corrections, fingerprints)
    return counts, recipes, by_source


def _recipe_counts(candidates, corrections, fingerprints):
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
    return {arm: len(examples) for arm, examples in arms.items()}, by_source


def report(root, manifest_dir, db, snapshot):
    exclusion_reasons = Counter()
    metrics = {"patterns": defaultdict(set), "capture": Counter()}
    index = read_export_index(root, snapshot, member_ids_only=True)
    counts, recipes, by_source = _count_index(root, index, exclusion_reasons, metrics)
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


def publish_private_map(objects, result, exports):
    from scripts.collection_snapshot_retention import archive

    # Hourly maps outlive their local references. Retention may never see a
    # reference older than its grace period, so verify the source before the map.
    snapshot = result["snapshot"]
    archive(objects, exports / "snapshots" / (snapshot + ".json"), snapshot)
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
    summary = {k: v for k, v in result.items() if k not in ("cases", "coverage")}
    with tempfile.TemporaryDirectory(dir=directory) as private:
        staged = Path(private) / "report.json"
        staged.write_text(json.dumps(result, separators=(",", ":")) + "\n")
        staged.chmod(0o600)
        if args.publish_private_map:
            from scripts.collection_snapshot_retention import object_store_factory

            objects = object_store_factory(env)()
            summary["private_report_ref"] = publish_private_map(objects, result, root)
        os.replace(staged, directory / (day + ".json"))
    print(json.dumps(summary), flush=True)
    if args.refresh_training_downloads:
        # The export pointer can advance while the case map is built.
        from scripts.collection_training_delivery import publish_downloads

        publish_downloads(args.collection_root, env, snapshot=snapshot)


if __name__ == "__main__":
    main()
