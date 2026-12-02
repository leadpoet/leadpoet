"""One prospective P10 within-model effort comparison, restricted to pass-rate evaluation."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
from zipfile import ZipFile

from lab_arena import collection_programs as pg
from lab_arena.collection_experiment import load_experiment, source_revisions
from lab_arena.collection_intake import STANDING_ROUTES
from lab_arena.collection_pool import POOL_PAYMENT_RULE
from lab_arena.collection_training_eligibility import row_training_exclusion
from scripts.collection_review import read_file

SCHEMA = "collection.frontier-effort-comparison.v1"


def reject_prior_purchase(raw, previous):
    sid = raw["cases"][0]["scenario_id"]
    for old in previous:
        if old == raw:
            continue  # Retrying the same content-addressed publication is safe.
        scenarios = set(old.get("scenario_ids", ())) | {
            c["scenario_id"] for c in old.get("cases", ())
        }
        if (
            (old.get("program") or {}).get("collection") == pg.FRONTIER_EFFORT
            or sid in scenarios
            and (
                "arms" not in old
                or any(a["reasoning_effort"] == "high" for a in old["arms"])
            )
        ):
            raise ValueError(
                "a frontier diagnostic or prior high-effort purchase already exists"
            )


def verify(proof, high, prompt, root=None):
    from scripts.freeze_sales_sandbox import read_export_index

    if (
        not isinstance(proof, dict)
        or set(proof) != {"schema", "snapshot", "batch", "parent", "interrupted"}
        or proof["schema"] != SCHEMA
    ):
        raise ValueError("invalid frontier effort source")
    parent = proof["parent"]
    spec = load_experiment(parent, prompt)
    sid = high["cases"][0]["scenario_id"]
    if (
        spec.batch_id != proof["batch"]
        or high["program"]["collection"] != pg.FRONTIER_EFFORT
        or high["program"]["selection_sha256"] != pg._hash(proof)
        or parent["program"]
        != pg.program(
            "C1", "P10", "base", registry_sha256=high["program"]["registry_sha256"]
        )
        or parent.get("followups") != ["C4", "C5"]
        or "route_parent" in parent
        or {a["repeats"] for a in parent["arms"]} != {8}
        or high["cases"] != [{"scenario_id": sid}]
        or high["cases"][0] not in parent["cases"]
        or any(
            high[k] != parent[k]
            for k in ("split_sha256", "capture_version", "terms_sha256")
        )
        or source_revisions(high) != source_revisions(parent)
    ):
        raise ValueError("changed frontier comparison parent or protocol")
    models = pg.FRONTIER_EFFORT_MODELS
    arms = [
        dict(a, reasoning_effort="high") for a in parent["arms"] if a["model"] in models
    ]
    if (
        high["arms"] != arms
        or high["routes"] != {m: parent["routes"][m] for m in models}
        or high["max_slots"] != 16
        or high["budget_microusd"] != sum(a["budget_microusd"] * 8 for a in arms)
    ):
        raise ValueError("frontier models, routes and limits must match the low runs")
    if root is None:
        root = Path(
            os.getenv(
                "LAB_ARENA_COLLECTION_EXPORT_DIRECTORY",
                Path.home() / ".local/share/leadpoet/collection/watch/exports",
            )
        )
    group = read_export_index(root, proof["snapshot"])["offers"][spec.batch_id][sid]
    name = group["dataset_sha256"].removeprefix("sha256:") + ".zip"
    if not pg.SHA.fullmatch(group["dataset_sha256"]) or group["file"] != name:
        raise ValueError("invalid frozen frontier archive")
    blob = read_file(root / spec.batch_id / name, maximum=256 << 20)
    if sha256(blob).hexdigest() != group["archive_sha256"]:
        raise ValueError("frontier source archive changed")
    controls = {m: {} for m in models}
    interrupted = False
    with ZipFile(BytesIO(blob)) as archive:
        if (
            json.loads(archive.read("metadata.json"))["dataset_sha256"]
            != group["dataset_sha256"]
        ):
            raise ValueError("frontier dataset identity changed")
        for rid in group["released"]:
            row = json.loads(archive.read("trajectories/" + rid + ".jsonl"))
            model = row["model"]
            if model not in models and rid != proof["interrupted"]:
                continue
            slot = row["slot"]
            if type(slot) is not int or not 0 <= slot < len(spec.slots):
                raise ValueError("invalid original frontier slot")
            case, arm, repeat = spec.slots[slot]
            member = group["members"][rid]
            if (
                rid in group.get("held", {})
                or member["state"] != "settled"
                or row.get("capture_hold")
                or row_training_exclusion(row)
                or not pg.SHA.fullmatch(str(row.get("manifest_sha256")))
                or (
                    row["batch_id"],
                    row["run_id"],
                    row["scenario_id"],
                    case["scenario_id"],
                )
                != (spec.batch_id, rid, sid, sid)
                or model != arm["model"]
                or row["experiment"]["repeat"] != repeat
                or row["attempt"] != 1
                or row["experiment"]["program"] != parent["program"]
                or row["experiment"]["reasoning_effort"] != "low"
                or row["settings_sha256"] != spec.settings_hash
                or row["provider_route"] != parent["routes"][model]
                or row["model_revision"] != STANDING_ROUTES[model].revision
                or (row["harness_commit"], row["builder_commit"])
                != source_revisions(parent)
                or row["verification_method"] != POOL_PAYMENT_RULE
                or member["job_status"] != row["job_status"]
            ):
                raise ValueError("invalid released frontier source identity")
            if rid == proof["interrupted"]:
                # A rejected output-limited original is terminal. A recoverable storage
                # failure or a mere unissued slot cannot disqualify the six-model panel.
                if not (
                    model not in models
                    and row["job_status"] == "rejected"
                    and row["finish_reason"] == "output_limit"
                    and row["verified_complete"] is False
                    and row["payment_eligible"] is False
                    and row["checks"]["answered"] is False
                    and row["earned_target_microusd"] == 0
                ):
                    raise ValueError(
                        "no immutable terminal interruption in the original panel"
                    )
                interrupted = True
                continue
            cost, rate = row["miner_cost_microusd"], row["reward_rate_bps"]
            if (
                row["job_status"] != "accepted"
                or row["verified_complete"] is not True
                or row["payment_eligible"] is not True
                or row["partial"]
                or type(row["verified_task_pass"]) is not bool
                or not row.get("native_grade")
                or type(cost) is not int
                or cost <= 0
                or type(rate) is not int
                or rate <= 0
                or row["earned_target_microusd"] != (cost * rate + 9999) // 10000
                or repeat in controls[model]
            ):
                raise ValueError(
                    "frontier low run lacks an original verified grade and settled cost"
                )
            controls[model][repeat] = row["verified_task_pass"]
    if not interrupted or not all(
        set(r) == set(range(1, 9)) and 2 <= sum(r.values()) <= 6
        for r in controls.values()
    ):
        raise ValueError(
            "frontier comparison needs eight original lows per teacher, 25-75% passing, and the interrupted sibling"
        )
    return {m: sum(draws.values()) for m, draws in controls.items()}


def cli(argv):
    from scripts.collection_program_schedule import _pack, publish

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "inputs", "exports", "prompt"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("batch", "scenario", "snapshot", "interrupted"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--publish", action="store_true")
    a = parser.parse_args(argv)
    if not pg.SHA.fullmatch(
        "sha256:" + a.batch.removeprefix("pool-")
    ) or not a.batch.startswith("pool-"):
        parser.error("expected an immutable source batch")
    prompt = json.loads(read_file(a.prompt))
    parent = json.loads(read_file(a.directory / (a.batch + ".json")))
    proof = dict(
        schema=SCHEMA,
        snapshot=a.snapshot,
        batch=a.batch,
        parent=parent,
        interrupted=a.interrupted,
    )
    source = pg._hash(proof)
    old = [arm for arm in parent["arms"] if arm["model"] in pg.FRONTIER_EFFORT_MODELS]
    high = _pack(
        pg.program(pg.FRONTIER_EFFORT, "P10", "base", selection=source),
        [{"scenario_id": a.scenario}],
        [arm["model"] for arm in old],
        {arm["model"]: arm["budget_microusd"] for arm in old},
        reference_route=parent["routes"][pg.FAR],
        repeats=8,
    )
    high["arms"] = [dict(arm, reasoning_effort="high") for arm in old]
    spec = load_experiment(high, prompt)
    reject_prior_purchase(
        high, (json.loads(read_file(path)) for path in a.directory.glob("*.json"))
    )
    low_passed = verify(proof, high, prompt, a.exports)
    if a.publish:
        publish([high], prompt, a.directory, (a.inputs, {source: proof}))
    print(
        json.dumps(
            {
                "batch": spec.batch_id,
                "published": a.publish,
                "low_passes_out_of_8": low_passed,
                "high_slots": len(spec.slots),
                "maximum_microusd": high["budget_microusd"],
            }
        )
    )
    return 0
