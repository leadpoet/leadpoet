"""The frontier diagnostic must not become a six-model purchase or training target."""

import pytest
from lab_arena import collection_experiment as xp, collection_programs as pg
from scripts.collection_program_schedule import _pack, RECOMMENDED_CAPS_MICROUSD as CAPS
from tests.lab_arena.collection_judge_test import PROMPT


from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from zipfile import ZipFile

from lab_arena import collection_frontier_effort as effort
from lab_arena.collection_intake import STANDING_ROUTES
from lab_arena.collection_pool import POOL_PAYMENT_RULE
from scripts import freeze_sales_sandbox as freeze
from scripts.collection_review import write_new


from tests.lab_arena.collection_pool_worker_test import pool_fixture, simulation
from lab_arena.collection_experiment_export import write_dataset


def test_single_case_frontier_diagnostic_has_separate_masked_identity():
    models = (pg.FAR, "mistralai/mistral-large-4-0")
    case = [{"scenario_id": "P10-s10000530"}]
    proof = "sha256:" + "a" * 64
    raw = _pack(
        pg.program("frontier_effort", "P10", "base", selection=proof),
        case,
        models,
        CAPS,
        repeats=8,
    )
    assert len(xp.load_experiment(raw, PROMPT).slots) == 16
    assert raw["program"]["use"] == "pass_rate_only"
    assert all(a["reasoning_effort"] == "high" for a in raw["arms"])
    with pytest.raises(ValueError):
        xp.load_experiment(
            dict(raw, program=pg.program("C5", "P10", "base", selection=proof)), PROMPT
        )


def source(tmp_path, mutation=None, *, mistral_budget_fallback=False):
    family, case = "P10", {"scenario_id": "P10-s10000530"}
    original = _pack(
        pg.program("C1", family, "base"), [case], pg.TEACHERS, CAPS, repeats=8,
        mistral_budget_fallback=mistral_budget_fallback,
    )
    original["followups"] = ["C4", "C5"]
    parent = xp.load_experiment(original, PROMPT)
    models = pg.FRONTIER_EFFORT_MODELS
    rows = []
    for slot, (control, arm, repeat) in enumerate(parent.slots):
        model = arm["model"]
        sibling = model == pg.CLOSE and repeat == 7
        if not sibling and model not in models:
            continue
        rid = f"00000000-0000-0000-0000-{slot:012d}"
        rows.append(
            dict(
                run_id=rid,
                batch_id=parent.batch_id,
                scenario_id=control["scenario_id"],
                slot=slot,
                attempt=1,
                model=model,
                model_revision=STANDING_ROUTES[model].revision,
                provider_route=original["routes"][model],
                experiment=dict(
                    program=original["program"], reasoning_effort="low", repeat=repeat
                ),
                settings_sha256=parent.settings_hash,
                manifest_sha256="sha256:" + "f" * 64,
                harness_commit=xp.source_revisions(original)[0],
                builder_commit=xp.source_revisions(original)[1],
                verification_method=POOL_PAYMENT_RULE,
                job_status="rejected" if sibling else "accepted",
                finish_reason="output_limit" if sibling else "answered",
                verified_complete=not sibling,
                payment_eligible=not sibling,
                checks={"answered": not sibling},
                earned_target_microusd=0 if sibling else 15,
                partial=False,
                miner_cost_microusd=10,
                reward_rate_bps=15000,
                verified_task_pass=None if sibling else repeat <= 3,
                native_grade={"score": 0.5},
            )
        )
    if mutation:
        mutation(rows)
    witness = next(r["run_id"] for r in rows if r["model"] == pg.CLOSE)
    dataset = "a" * 64
    binary = BytesIO()
    with ZipFile(binary, "w") as z:
        z.writestr("metadata.json", json.dumps({"dataset_sha256": "sha256:" + dataset}))
        for r in rows:
            z.writestr("trajectories/" + r["run_id"] + ".jsonl", json.dumps(r))
    f = tmp_path / parent.batch_id / (dataset + ".zip")
    f.parent.mkdir(exist_ok=True)
    f.write_bytes(binary.getvalue())
    f.chmod(0o600)
    group = dict(
        dataset_sha256="sha256:" + dataset,
        file=f.name,
        archive_sha256=sha256(f.read_bytes()).hexdigest(),
        released=[r["run_id"] for r in rows],
        members={
            r["run_id"]: {"state": "settled", "job_status": r["job_status"]}
            for r in rows
        },
    )
    doc = json.dumps(
        dict(
            schema="collection.private-export-index.v1",
            offers={parent.batch_id: {case["scenario_id"]: group}},
        )
    ).encode()
    snap = sha256(doc).hexdigest()
    d = tmp_path / "snapshots"
    d.mkdir(exist_ok=True)
    idx = d / (snap + ".json")
    idx.write_bytes(doc)
    idx.chmod(0o600)
    proof = dict(
        schema=effort.SCHEMA,
        snapshot=snap,
        batch=parent.batch_id,
        parent=original,
        interrupted=witness,
    )
    high = _pack(
        pg.program(pg.FRONTIER_EFFORT, family, "base", selection=pg._hash(proof)),
        [case],
        models,
        CAPS,
        repeats=8,
    )
    high["arms"] = [
        dict(a, reasoning_effort="high")
        for a in original["arms"]
        if a["model"] in models
    ]
    return proof, high


@pytest.mark.parametrize("mistral_budget_fallback", [False, True])
def test_hash_bound_within_model_panel_and_purchase_collisions(tmp_path, mistral_budget_fallback):
    proof, high = source(tmp_path, mistral_budget_fallback=mistral_budget_fallback)
    xp.load_experiment(high, PROMPT)
    assert effort.verify(proof, high, PROMPT, tmp_path) == dict.fromkeys(
        pg.FRONTIER_EFFORT_MODELS, 3
    )
    effort.reject_prior_purchase(high, [proof["parent"], high])
    if mistral_budget_fallback:
        changed = deepcopy(high)
        next(a for a in changed["arms"] if a["model"] == pg.MISTRAL_LARGE).pop("budget_retry_tokens")
        with pytest.raises(ValueError, match="limits must match"):
            effort.verify(proof, changed, PROMPT, tmp_path)
    for other in (
        dict(high, id="another-offer"),
        {"scenario_ids": [high["cases"][0]["scenario_id"]]},
        dict(high, program={"collection": "C5"}),
    ):
        with pytest.raises(ValueError, match="already exists"):
            effort.reject_prior_purchase(high, [other])
    for field in ("max_steps", "max_tokens", "max_run_tokens", "budget_microusd"):
        change = deepcopy(high)
        change["arms"][0][field] += 1
        with pytest.raises(ValueError):
            effort.verify(proof, change, PROMPT, tmp_path)
    change = deepcopy(high)
    change["routes"][pg.FAR] = "another/route"
    with pytest.raises(ValueError):
        effort.verify(proof, change, PROMPT, tmp_path)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda rows: rows.pop(0),
        lambda rows: rows[0].update(model_revision="unknown"),
        lambda rows: rows[0].update(earned_target_microusd=14),
        lambda rows: rows[0].update(partial=True),
        lambda rows: rows[0].update(job_status="running"),
        lambda rows: rows[0].update(capture_hold="unavailable"),
        lambda rows: rows[0]["experiment"].update(repeat=7),
        lambda rows: next(r for r in rows if r["model"] == pg.CLOSE).update(
            job_status="failed"
        ),
        lambda rows: next(r for r in rows if r["model"] == pg.CLOSE).update(
            finish_reason="answered"
        ),
        lambda rows: [
            r.update(verified_task_pass=True) for r in rows if r["model"] == pg.FAR
        ],
    ],
)
def test_refuses_unmatched_unsettled_or_recoverable_controls(tmp_path, mutation):
    proof, high = source(tmp_path, mutation)
    with pytest.raises(ValueError):
        effort.verify(proof, high, PROMPT, tmp_path)


def test_frontier_rows_never_become_training_pairs_or_groups():
    model = pg.FAR
    observations = [
        freeze.Observation(
            str(i),
            model,
            "P10-s10000530",
            "P10",
            "base",
            10,
            pg.FRONTIER_EFFORT,
            "v3",
            "expert",
            i,
            "group",
            "context",
            "builder",
            "split",
            i <= 4,
            False,
            True,
            1.0 if i <= 4 else 0.0,
            "high",
            "deepinfra/fp8",
            STANDING_ROUTES[model].revision,
            None,
        )
        for i in range(1, 9)
    ]
    assert all(
        not rows
        for rows in freeze.make_arms(observations, {}, {}, "P10", "P9").values()
    )
    assert all(not rows for rows in freeze.make_subnet_arms(observations, {}).values())


@pytest.mark.parametrize("family", ["P10"])
@pytest.mark.parametrize("pool_fixture", ["v3"], indirect=True)
def test_funded_diagnostic_uses_native_harness_and_masks_export(
    pool_fixture, family, tmp_path, monkeypatch
):
    proof, high = source(tmp_path)
    write_new(
        pool_fixture.inputs / (high["program"]["selection_sha256"][7:] + ".json"), proof
    )
    monkeypatch.setenv("LAB_ARENA_COLLECTION_EXPORT_DIRECTORY", str(tmp_path))
    producer = pool_fixture.sources[1]
    ref = producer.perfect(producer.build(family, 10000530))
    actions = (
        list(ref["calls"])
        + [
            ("write_file", {"path": k, "content": v})
            for k, v in ref.get("files", {}).items()
        ]
        + [ref["answer"]]
    )
    spec = simulation(pool_fixture, high, [actions, actions])
    out = tmp_path / "high.zip"
    stats = write_dataset(
        spec,
        pool_fixture.db,
        pool_fixture.objects,
        out,
        full_trajectories=True,
        prompt=PROMPT,
    )
    assert stats["preference_pairs"] == 0 and stats.get("correction_pairs", 0) == 0
    with ZipFile(out) as z:
        for job in pool_fixture.jobs:
            row = json.loads(z.read("trajectories/" + job["job_id"] + ".jsonl"))
            assert (
                row["verified_complete"]
                and row["payment_eligible"]
                and row["earned_target_microusd"] > 0
            )
            assert row["label_turns"] == row["no_loss_turns"] and row["label_turns"]
            observed = freeze.observation(row, 200)
            assert (
                observed.collection == pg.FRONTIER_EFFORT and observed.effort == "high"
            )
