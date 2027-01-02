"""Growing approved training packs remain readable across retries and offer changes."""

from hashlib import sha256
import configparser
import json
import time
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from scripts import collection_export_snapshots as snapshots


FIRST = "dv-" + "a" * 64
SECOND = "dv-" + "b" * 64


def roster_page(read, batches, known):
    """Emulate collection_export_rosters_v2: rows only when the roster digest changed."""
    page = {}
    for batch, digest in zip(batches, known):
        jobs, consents = read(batch)
        current = sha256(json.dumps([jobs, consents], sort_keys=True).encode()).hexdigest()
        page[batch] = ({"roster_sha256": current} if current == digest
                       else {"roster_sha256": current, "jobs": jobs, "consents": consents})
    return page


# A released training row: an open model's output with zero reported reasoning tokens.
OFF = {"model": "qwen/qwen3.8-27b", "tokens": {"reasoning_tokens": 0}}


def private(path, doc):
    path.parent.mkdir(mode=0o700, exist_ok=True, parents=True)
    path.write_text(json.dumps(doc))
    path.chmod(0o600)


@pytest.fixture
def lab(tmp_path, monkeypatch):
    root = tmp_path / "pilot"
    out = tmp_path / "exports"
    private(root / "prompt.json", {"policy": "fixed"})
    private(root / "paid/batch.json", {"id": FIRST, "split_manifest": {}})
    jobs = {FIRST: [], SECOND: []}
    original = {}
    missing = set()
    denied = set()
    registry = {}
    held = set()
    reads = []
    builds = []

    def add(batch, rid, case="P7-s1", status="accepted", unsettled=0):
        jobs[batch].append(
            {
                "job_id": rid,
                "slot": len(jobs[batch]),
                "batch_id": batch,
                "scenario_id": case,
                "status": status,
                "artifact_sha256": "original-" + rid,
            }
        )
        original[rid] = {"job_id": rid, "unresolved": unsettled, "generator_calls": 1}

    def roster(batch):
        return list(jobs[batch]), [dict(original[r["job_id"]]) for r in jobs[batch]]

    def rpc(name, args):
        if name == "collection_export_rosters_v1":
            return {b: dict(zip(("jobs", "consents"), roster(b))) for b in args["p_batches"]}
        if name == "collection_export_rosters_v2":
            return roster_page(roster, args["p_batches"], args["p_known"])
        if name == "collection_registered_sandbox_v1":
            return registry.get(args["p_family"])
        if name == "collection_offer_schedule_v1":
            key = args["p_offer"]
            reads.append(key)
            return {} if key in denied else {"pilot_evidence": {"id": key}}
        key = args["p_batch"]
        if name == "collection_batch_jobs_v1":
            return list(jobs[key])
        assert name == "collection_training_consents_v1"
        return [original[r["job_id"]] for r in jobs[key]]

    def build(raw, prompt, db, objects, path, *, only_jobs, publish):
        assert not publish
        assert (
            db.rpc("collection_offer_schedule_v1", {"p_offer": raw["id"]})["pilot_evidence"]["id"]
            == raw["id"]
        )
        builds.append(sorted(only_jobs))
        if missing & only_jobs:
            raise FileNotFoundError("missing immutable artifact")
        rows = {j["job_id"]: j for j in jobs[raw["id"]]}
        digest = sha256(json.dumps([(i, i in held) for i in sorted(only_jobs)]).encode()).hexdigest()
        pairs = int({rows[i]["status"] for i in only_jobs} >= {"accepted", "rejected"})
        meta = dict(rows=len(only_jobs), preference_pairs=pairs, dataset_sha256="sha256:" + digest)
        with ZipFile(path, "x") as archive:
            for i in sorted(only_jobs):
                row = dict(
                    OFF,
                    run_id=i,
                    scenario_id=rows[i]["scenario_id"],
                    messages=[] if i in held else [{"role": "assistant"}],
                )
                if i in held:
                    row["capture_hold"] = "quarantine"
                archive.writestr("trajectories/" + i + ".jsonl", json.dumps(row))
            archive.writestr("metadata.json", json.dumps(meta))
        path.chmod(0o600)
        return meta

    monkeypatch.setattr(snapshots, "load_batch", lambda raw, _: SimpleNamespace(batch_id=raw["id"]))

    def verify(raw, policy, approval):
        assert raw["id"] == policy.batch_id == approval["id"]

    monkeypatch.setattr(snapshots, "verify_live_panel", verify)
    monkeypatch.setattr(snapshots, "write_exports", build)
    monkeypatch.setattr(snapshots, "store_artifact", lambda *args: None)

    def tick(prev=None):
        return snapshots.observe(root, out, SimpleNamespace(rpc=rpc), None, prev, max_groups=20)

    def index():
        link = json.loads((out / "current.json").read_bytes())["snapshot"]
        blob = (out / "snapshots" / (link + ".json")).read_bytes()
        assert sha256(blob).hexdigest() == link
        return json.loads(blob)["offers"]

    return SimpleNamespace(**locals())


def test_single_inkling_correction_without_repeat_preferences_is_counted_and_backfilled(lab, monkeypatch):
    from lab_arena.collection_programs import INKLING_STUDENT
    case = {"scenario_id": "P7-s1", "decision_sha256": "sha256:" + "a" * 64,
            "source_sha256": "sha256:" + "b" * 64}
    private(lab.root / "paid/batch.json", {"id": FIRST, "split_manifest": {}, "cases": [case],
                                           "program": {"collection": "C4"}})
    lab.add(FIRST, "repair")

    def build(raw, prompt, db, objects, path, **kwargs):
        meta = lab.build(raw, prompt, db, objects, path, **kwargs)
        assert meta["preference_pairs"] == 0
        with ZipFile(path, "a") as archive:
            archive.writestr("pairs/repair.jsonl", json.dumps(dict(case, run_id="repair", student_model=INKLING_STUDENT)))
        return meta

    monkeypatch.setattr(snapshots, "write_exports", build)
    state = lab.tick()
    assert state["distinct_usable_inkling_mistakes"] == 1
    offers = lab.index()
    group = offers[FIRST]["P7-s1"]
    assert group.pop("inkling_pair_runs") == ["repair"]
    group.pop("inkling_decision_sha256")
    snapshots._save(lab.out, {"schema": "collection.private-export-index.v1", "offers": offers})
    assert lab.tick()["distinct_usable_inkling_mistakes"] == 1
    assert lab.index()[FIRST]["P7-s1"]["inkling_pair_runs"] == ["repair"]


def test_historical_pair_index_catches_up_in_bounded_passes_with_new_work(lab, monkeypatch):
    from lab_arena.collection_programs import INKLING_STUDENT

    cases = {f"P8-s{i}": {"scenario_id": f"P8-s{i}", "decision_sha256": f"sha256:{i:064x}",
                           "source_sha256": f"sha256:{i+10:064x}"} for i in range(4)}
    private(lab.root / "paid/batch.json", {"id": FIRST, "split_manifest": {}, "cases": list(cases.values()),
                                           "program": {"collection": "C4"}})

    def build(raw, prompt, db, objects, path, **kwargs):
        meta = lab.build(raw, prompt, db, objects, path, **kwargs)
        rid, = kwargs["only_jobs"]
        with ZipFile(path, "a") as archive:
            pair = dict(cases[rid], run_id=rid, student_model=INKLING_STUDENT)
            archive.writestr(f"pairs/{rid}.jsonl", json.dumps(pair))
        return meta

    monkeypatch.setattr(snapshots, "write_exports", build)
    monkeypatch.setattr(snapshots, "PAIR_BACKFILL_LIMIT", 2)
    for sid in list(cases)[:3]:
        lab.add(FIRST, sid, case=sid)
    lab.tick()
    offers = lab.index()
    for group in offers[FIRST].values():
        group.pop("inkling_pair_runs")
        group.pop("inkling_decision_sha256")
    snapshots._save(lab.out, {"schema": "collection.private-export-index.v1", "offers": offers})
    lab.add(FIRST, "P8-s3", case="P8-s3")
    with monkeypatch.context() as clock:
        clock.setattr(snapshots, "PAIR_BACKFILL_SECONDS", 0)
        state = lab.tick()
    assert state["correction_archives_unchecked"] == 3
    assert state["distinct_usable_inkling_mistakes"] == 1
    assert lab.index()[FIRST]["P8-s3"]["inkling_pair_runs"] == ["P8-s3"]
    expired = snapshots.observe(lab.root, lab.out, SimpleNamespace(rpc=lab.rpc), None, state,
                                max_groups=0, deadline=time.monotonic() - 1)
    assert expired["correction_archives_unchecked"] == 3
    state = lab.tick(expired)
    assert state["correction_archives_unchecked"] == 1
    assert state["distinct_usable_inkling_mistakes"] == 3
    state = lab.tick(state)
    assert state["correction_archives_unchecked"] == 0
    assert state["distinct_usable_inkling_mistakes"] == 4
    assert len(lab.builds) == 4


def test_icp_evaluation_evidence_stays_out_of_training_snapshot(lab):
    from lead_order_vault import icp_fit

    batch = icp_fit.batch_id()
    private(lab.root / "paid/offers" / (batch + ".json"), icp_fit.manifest())
    lab.jobs[batch] = []
    lab.add(batch, "verified-jev-decision", case="ICP-s1", status="accepted")
    lab.add(FIRST, "ordinary-training-job", status="running")
    state = lab.tick()
    assert state["pending"] == 1 and state["released"] == 0
    assert set(lab.index()) == {FIRST}
    assert batch not in lab.reads


def test_staggered_registry_release_keeps_verified_siblings_available(lab, monkeypatch):
    from lab_arena import collection_programs
    from scripts.collection_participation_watch import notices

    batch = "pool-" + "e" * 64
    future_digest = "sha256:" + "f" * 64
    raw = {
        "payment_rule": snapshots.POOL_PAYMENT_RULE,
        "program": {"sandbox": "P9", "registry_sha256": future_digest},
    }
    private(lab.root / "paid/offers" / (batch + ".json"), raw)
    lab.jobs[batch] = []
    lab.add(FIRST, "funded")
    monkeypatch.setattr(
        snapshots, "load_experiment", lambda doc, _, *, for_archive, **_kw: collection_programs.program_entry(doc["program"])
    )
    with pytest.raises(ValueError, match="unknown sandbox registry digest"):
        lab.tick()

    lab.registry["P9"] = {"kind": "train", "registry_sha256": future_digest}
    state = lab.tick()
    assert state["awaiting_registry_reader"] == 1
    assert state["released"] == 1 and set(lab.index()) == {FIRST}
    assert lab.index()[FIRST]["P7-s1"]["released"] == ["funded"]

    lab.add(batch, "newly-funded", status="running")
    lab.add(FIRST, "funded-2")
    state = lab.tick(state)
    assert state["awaiting_registry_jobs"] == 1 and state["released"] == 2
    assert notices({"exports": state})["collection jobs awaiting a compatible export reader"] == 1
    assert batch not in lab.index()

    older_reader = snapshots.load_experiment
    monkeypatch.setattr(snapshots, "load_experiment", lambda *_, for_archive, **_kw: SimpleNamespace(batch_id=batch))
    updated = lab.tick(state)
    assert "awaiting_registry_jobs" not in updated and "awaiting_registry_reader" not in updated
    assert lab.index()[batch]["P7-s1"]["members"]["newly-funded"]["state"] == "running"

    monkeypatch.setattr(snapshots, "load_experiment", older_reader)
    with pytest.raises(ValueError, match="unknown sandbox registry digest"):
        lab.tick(updated)
    assert json.loads((lab.out / "current.json").read_bytes())["snapshot"] == updated["snapshot"]


def test_unfinished_sibling_does_not_rebuild_verified_rows(lab):
    lab.add(FIRST, "released")
    first = lab.tick()
    original = lab.index()[FIRST]["P7-s1"]["archive_sha256"]
    lab.add(FIRST, "next", status="running")
    second = lab.tick(first)
    assert second["pending"] == 1 and second["released"] == 1
    assert lab.builds == [["released"]]
    assert lab.index()[FIRST]["P7-s1"]["archive_sha256"] == original
    lab.jobs[FIRST][1]["status"] = "accepted"
    assert lab.tick(second)["released"] == 2
    assert lab.builds[-1] == ["next", "released"]


def test_unchanged_tick_refreshes_the_current_index_time(lab):
    import os

    lab.add(FIRST, "released")
    first = lab.tick()
    link = json.loads((lab.out / "current.json").read_bytes())["snapshot"]
    path = lab.out / "snapshots" / (link + ".json")
    old = time.time() - 30 * 3600
    os.utime(path, (old, old))
    lab.tick(first)
    # Snapshot retention reads this time as when the index was last current.
    assert json.loads((lab.out / "current.json").read_bytes())["snapshot"] == link
    assert time.time() - path.stat().st_mtime < 3600


def test_growth_keeps_prior_zip_and_scenario_preference(lab):
    lab.add(FIRST, "a")
    s = lab.tick()
    first = lab.index()[FIRST]["P7-s1"]
    prior_file = lab.out / FIRST / first["file"]
    original_bytes = prior_file.read_bytes()
    assert s["registered"] == s["released"] == 1 and s["held"] == 0
    builds = len(lab.builds)
    assert lab.tick(s)["snapshot"] == s["snapshot"] and len(lab.builds) == builds
    lab.add(FIRST, "b", status="rejected")
    lab.add(FIRST, "c", case="P7-s2", status="running")
    lab.add(FIRST, "d", case="P7-s2", unsettled=1)
    s2 = lab.tick(s)
    assert (s2["registered"], s2["released"], s2["pending"]) == (4, 2, 2)
    latest = lab.index()[FIRST]["P7-s1"]
    assert latest["preference_pairs"] == 1 and latest["file"] != first["file"]
    assert prior_file.read_bytes() == original_bytes
    lab.original["d"]["unresolved"] = 0
    assert lab.tick(s2)["released"] == 3


def test_missing_upload_and_quarantine_do_not_hide_siblings_or_leak(lab):
    for i in ("a", "b", "c"):
        lab.add(FIRST, i, status="failed" if i == "c" else "accepted")
    lab.missing.add("a")
    lab.held.add("c")
    s = lab.tick()
    group = lab.index()[FIRST]["P7-s1"]
    assert s["held"] == 2 and group["released"] == ["b"]
    assert group["held"] == {"a": "missing_artifact", "c": "quarantine"}
    with ZipFile(lab.out / FIRST / group["file"]) as z:
        assert "trajectories/a.jsonl" not in z.namelist()
        assert json.loads(z.read("trajectories/c.jsonl"))["messages"] == []
    lab.missing.clear()
    assert lab.tick(s)["released"] == 2
    assert lab.index()[FIRST]["P7-s1"]["held"] == {"c": "quarantine"}


@pytest.mark.parametrize("original_status", ["accepted", "running", "held"])
@pytest.mark.parametrize("change", ["drop", "move", "replace"])
def test_export_never_forgets_one_job_in_a_surviving_scenario(lab, original_status, change):
    lab.add(FIRST, "sibling")
    lab.add(FIRST, "original", status="running" if original_status == "running" else "accepted")
    if original_status == "held":
        lab.missing.add("original")
    before = lab.tick()
    prior = lab.index()
    pointer = (lab.out / "current.json").read_bytes()
    original = lab.jobs[FIRST].pop()
    if change == "move":
        lab.jobs[FIRST].append(dict(original, scenario_id="P7-s2"))
    elif change == "replace":
        lab.add(FIRST, "replacement")
    with pytest.raises(ValueError, match="previously registered work disappeared"):
        lab.tick(before)
    assert (lab.out / "current.json").read_bytes() == pointer and lab.index() == prior
    lab.jobs[FIRST][1:] = [original]
    assert lab.tick(before)["snapshot"] == before["snapshot"]


def test_new_offer_reads_jobs_and_funding_at_one_instant(lab):
    lab.add(FIRST, "original", status="running")
    lab.original["original"]["unresolved"] = 1

    def rpc(name, args):
        if name == "collection_batch_jobs_v1":
            rows = [dict(row) for row in lab.rpc(name, args)]
            lab.jobs[FIRST][0]["status"] = "accepted"
            lab.original["original"]["unresolved"] = 0
            return rows
        return lab.rpc(name, args)

    before = snapshots.judge.digest([lab.jobs[FIRST][0], lab.original["original"]])
    state = snapshots.observe(lab.root, lab.out, SimpleNamespace(rpc=rpc), None)
    member = lab.index()[FIRST]["P7-s1"]["members"]["original"]
    assert member["job_status"] == "running" and member["evidence_sha256"] == before
    lab.jobs[FIRST][0]["status"] = "accepted"
    lab.original["original"]["unresolved"] = 0
    assert lab.tick(state)["released"] == 1


@pytest.mark.parametrize("change", ["duplicate", "unmatched"])
def test_export_rejects_jobs_and_grants_without_a_one_to_one_match(lab, change):
    lab.add(FIRST, "original", status="running")
    before = lab.tick()

    def rpc(name, args):
        page = lab.rpc(name, args)
        if name == "collection_export_rosters_v1":
            if change == "duplicate":
                page[FIRST]["jobs"].append(dict(lab.jobs[FIRST][0], scenario_id="P7-s2"))
            else:
                page[FIRST]["consents"].append({"job_id": "unseen"})
        return page

    with pytest.raises(ValueError, match="job funding"):
        snapshots.observe(lab.root, lab.out, SimpleNamespace(rpc=rpc), None, before)
    assert json.loads((lab.out / "current.json").read_bytes())["snapshot"] == before["snapshot"]


def test_later_offer_keeps_the_original_approval_and_denies_an_unknown_offer(lab):
    lab.add(FIRST, "a")
    s = lab.tick()
    private(lab.root / "paid/offers" / (SECOND + ".json"), {"id": SECOND, "split_manifest": {}})
    lab.add(SECOND, "b", "P8-s12")
    s2 = lab.tick(s)
    assert set(lab.index()) == {FIRST, SECOND} and s2["released"] == 2
    assert set(lab.reads) == {FIRST, SECOND}
    lab.denied.add(FIRST)
    with pytest.raises(ValueError, match="missing historical"):
        lab.tick(s2)
    assert json.loads((lab.out / "current.json").read_bytes())["snapshot"] == s2["snapshot"]


@pytest.mark.parametrize("operation", ["next_tick", "repeat_publication"])
def test_exporter_rereads_indexes_in_the_trainer_size_range(lab, monkeypatch, operation):
    from os import fstat
    from scripts import collection_review
    from scripts.freeze_sales_sandbox import read_export_index

    initial = lab.tick()
    digest = initial["snapshot"]
    path = lab.out / "snapshots" / (digest + ".json")
    inode = path.stat().st_ino

    def large_index(fd):
        info = fstat(fd)
        if info.st_ino != inode:
            return info
        # Exercise the real file-size check without allocating 129 MiB in every CI run.
        return SimpleNamespace(st_size=129 << 20, st_uid=info.st_uid, st_mode=info.st_mode)

    monkeypatch.setattr(collection_review.os, "fstat", large_index)
    # The larger allowance belongs only to the authenticated export index.
    with pytest.raises(ValueError, match="too large"):
        collection_review.read_file(path)
    data = read_export_index(lab.out, digest)
    if operation == "next_tick":
        assert lab.tick(initial)["snapshot"] == digest
    else:
        assert snapshots._save(lab.out, data) == digest


def test_oversize_publication_keeps_the_last_readable_pointer(lab, monkeypatch):
    initial = lab.tick()
    digest = initial["snapshot"]
    current_size = (lab.out / "snapshots" / (digest + ".json")).stat().st_size
    monkeypatch.setattr(snapshots.export_index, "MAX_INDEX_BYTES", current_size)
    lab.add(FIRST, "new-paid-draw")
    with pytest.raises(ValueError, match="index exceeds"):
        lab.tick(initial)
    assert json.loads((lab.out / "current.json").read_bytes()) == {"snapshot": digest}


def test_exported_sales_memo_replays_sources_and_keeps_revision_separate(tmp_path, monkeypatch):
    import os
    from lab_arena import collection_intake, collection_judge, collection_trajectories
    from lab_arena.collection_broker import VERSIONS
    from lab_arena.collection_workflow import (
        COMPARISON_CAPTURE,
        CORRECTION_CHAMPION_REV,
        SALES_EVIDENCE_POET_REV,
        SALES_EVIDENCE_RULE,
        workflow_sources,
    )
    from lab_arena.service import LocalObjectStore
    from scripts import collection_batch
    from tests.lab_arena.collection_judge_test import PROMPT
    from tests.lab_arena.collection_sales_evidence_test import execute, script, bad_write

    agent = os.getenv("COLLECTION_TEST_AGENT_REPO")
    poet = os.getenv("COLLECTION_TEST_POET_REPO")
    if not agent or not poet:
        pytest.skip("requires the pinned public harness and approved synthetic evidence source")
    objects = LocalObjectStore(tmp_path)
    model = collection_intake.MODELS[1]
    with workflow_sources(
        agent, poet, corrections=True, builder_revision=SALES_EVIDENCE_POET_REV
    ) as sources:
        task, reference, steps = script(sources[1])
        # The model first posts an unsupported citation, then observes and fixes it.
        job, manifest, checked, outcomes, _, policy = execute(
            sources,
            objects,
            steps[:-2] + [bad_write(reference), steps[-2], steps[-1]],
            mode="live",
        )
        raw = dict(
            mode="live",
            name="test-sales",
            seed="fixed",
            scenario_ids=[job["scenario_id"]],
            capture_version=COMPARISON_CAPTURE,
            payment_rule=SALES_EVIDENCE_RULE,
            terms_sha256=collection_intake.PAID_WORKFLOW_TERMS_HASH,
            control_slots={},
            drift_slots={},
            budgets_microusd={model: 100000},
            fixed_quotes_microusd={model: 5000},
            split_manifest=sources[1].training_partition("P8"),
            routes={
                m: (
                    collection_intake.GENERATOR_ROUTES[m].tag
                    if m in collection_intake.GENERATOR_ROUTES
                    else "test"
                )
                for m in VERSIONS
            },
        )
    approved = dict(
        schema=collection_intake.VERIFIED_TASK_PRICE_SCHEMA,
        payment_rule=SALES_EVIDENCE_RULE,
        live_batch_id=policy.batch_id,
        terms_sha256=raw["terms_sha256"],
        routes={model: raw["routes"][model]},
        prices={"P8": raw["fixed_quotes_microusd"]},
        budgets={"P8": raw["budgets_microusd"]},
        capture_version=COMPARISON_CAPTURE,
        split_manifest_sha256=collection_judge.digest(raw["split_manifest"]),
        judge_prompt_sha256=policy.prompt_sha256,
        harness_commit=CORRECTION_CHAMPION_REV,
        builder_commit=SALES_EVIDENCE_POET_REV,
    )
    job.update(slot=0, attempt=1, status=outcomes[0][0][2])

    def rpc(name, params):
        if name == "collection_offer_schedule_v1":
            assert params["p_offer"] == policy.batch_id
            return {"pilot_evidence": approved}
        assert name == "collection_batch_jobs_v1"
        return [job]

    def grants(*args, **kwargs):
        return {
            job["job_id"]: dict(
                unresolved=0,
                miner_cost_microusd=checked["cost_microusd"],
                generator_calls=checked["calls"],
            )
        }

    monkeypatch.setattr(collection_batch, "load_batch", lambda *args: policy)
    monkeypatch.setattr(collection_trajectories, "verified_grants", grants)
    zip_path = tmp_path / "approved.zip"
    meta = collection_batch.write_exports(
        raw, PROMPT, SimpleNamespace(rpc=rpc), objects, zip_path, only_jobs={job["job_id"]}
    )
    with ZipFile(zip_path) as z:
        row = json.loads(z.read(f'trajectories/{job["job_id"]}.jsonl'))
    assert meta["preference_pairs"] == 0 and row["verified_task_pass"]
    assert row["sales_evidence"]["first_failed_decision"]["checkpoint_sha256"]
    assert row["sales_evidence"]["observed_repair"]["kind"] == "observed_revision"
    assert row["sales_evidence"]["opened_sources"] == checked["opened_sources"]
    assert all(row["sales_evidence"]["field_evidence"]["citation_checks"].values())
    assert not any(key in row for key in ("reference_answer", "initial_state", "documents"))


def test_watcher_exports_standing_experiments_without_legacy_offer_approval(lab, monkeypatch):
    """Pool discovery goes through native experiment release and publicly approved training partition."""
    from lab_arena import collection_workflow
    batch = "pool-" + "e" * 64
    raw = {"id": "safety", "payment_rule": snapshots.POOL_PAYMENT_RULE, "split_sha256": "sha256:" + "b" * 64}
    private(lab.root / "paid/offers" / (batch + ".json"), raw)
    spec = SimpleNamespace(raw=raw, batch_id=batch)
    monkeypatch.setattr(snapshots, "load_experiment", lambda doc, prompt, *, for_archive, **_kw: spec if doc == raw else None)
    built = []
    def dataset(experiment, db, objs, output, *, only_jobs, full_trajectories, publish, prompt, _prior_source_free_row=None):
        assert experiment == spec and full_trajectories and not publish
        built.append(sorted(only_jobs))
        result = dict(rows=len(only_jobs), preference_pairs=0,
                      dataset_sha256="sha256:" + sha256(json.dumps(sorted(only_jobs)).encode()).hexdigest())
        with ZipFile(output, "x") as archive:
            archive.writestr("metadata.json", json.dumps(result))
            for run in only_jobs:
                archive.writestr(f"trajectories/{run}.jsonl",
                                 json.dumps({**OFF, "run_id":run, "scenario_id":"P9-s1","messages":[]}))
        output.chmod(0o600)
        return result
    monkeypatch.setattr(snapshots, "write_dataset", dataset)
    monkeypatch.setattr(collection_workflow, "read_artifact", lambda *_: {"split": "registered"})
    lab.jobs[batch] = []
    lab.add(batch, "good", case="P9-s1")
    lab.add(batch, "pending", case="P9-s1", unsettled=1)
    first = lab.tick()
    assert (first["released"], first["pending"]) == (1, 1) and built == [["good"]]
    assert batch not in lab.reads
    lab.original["pending"]["unresolved"] = 0
    last = lab.tick(first)
    assert (last["released"], last["pending"]) == (2, 0)
    assert lab.index()[batch]["P9-s1"]["released"] == ["good", "pending"]


def test_new_paid_case_precedes_rebuilding_a_valid_old_archive(lab):
    lab.add(FIRST, "old", case="P7-s1")
    old = lab.tick()
    prior = lab.index()
    prior[FIRST]["P7-s1"].pop("export_version")
    snapshots._save(lab.out, {"schema": "collection.private-export-index.v1", "offers": prior})
    lab.add(FIRST, "new", case="P7-s2")
    snapshots.observe(lab.root, lab.out, SimpleNamespace(rpc=lab.rpc), None, {**old,"last_group":""}, max_groups=1)
    assert lab.builds[-1] == ["new"]


def test_funded_tick_can_export_three_groups_and_resume_after_its_alarm(lab, monkeypatch):
    for index in range(4):
        lab.add(FIRST, f"run{index}", case=f"P8-s{index+1}")
    original = snapshots._pack
    attempts = []

    def limited(*args):
        attempts.append(args[5])
        if len(attempts) == 3:
            raise snapshots.ExportWindowExpired()
        return original(*args)

    monkeypatch.setattr(snapshots, "_pack", limited)
    db = SimpleNamespace(rpc=lab.rpc)
    first = snapshots.observe(lab.root, lab.out, db, None)
    assert first["released"] == 2 and first["pending"] == 2
    assert first["last_group"] == FIRST + "/P8-s2"
    assert lab.index()[FIRST]["P8-s3"]["queued"]
    assert lab.index()[FIRST]["P8-s1"]["released"] == ["run0"]
    next_tick = snapshots.observe(lab.root, lab.out, db, None, first)
    assert next_tick["released"] == 4 and next_tick["pending"] == 0
    assert attempts == ["P8-s1", "P8-s2", "P8-s3", "P8-s3", "P8-s4"]


def test_a_first_group_timeout_remains_visible(lab, monkeypatch):
    lab.add(FIRST, "run")
    def fail(*args):
        raise snapshots.ExportWindowExpired()
    monkeypatch.setattr(snapshots, "_pack", fail)
    with pytest.raises(snapshots.ExportWindowExpired):
        snapshots.observe(lab.root, lab.out, SimpleNamespace(rpc=lab.rpc), None)


def test_a_slow_zip_leaves_the_next_group_queued(lab, monkeypatch):
    lab.add(FIRST, "first", case="P8-s1")
    lab.add(FIRST, "second", case="P8-s2")
    times = iter([0, 15, 15])
    monkeypatch.setattr(snapshots, "time", SimpleNamespace(monotonic=lambda: next(times)))
    result = snapshots.observe(lab.root, lab.out, SimpleNamespace(rpc=lab.rpc), None, deadline=27)
    assert result["released"] == result["pending"] == 1
    assert lab.index()[FIRST]["P8-s2"]["queued"]


def test_funded_tick_does_not_hide_backend_timeouts(lab, monkeypatch):
    lab.add(FIRST, "first", case="P8-s1")
    lab.add(FIRST, "second", case="P8-s2")
    original = snapshots._pack

    def unavailable(*args):
        if args[5] == "P8-s2":
            raise TimeoutError("object storage timeout")
        return original(*args)

    monkeypatch.setattr(snapshots, "_pack", unavailable)
    with pytest.raises(TimeoutError, match="object storage timeout"):
        snapshots.observe(lab.root, lab.out, SimpleNamespace(rpc=lab.rpc), None)


def test_unreleased_bill_change_keeps_funded_siblings_visible_during_queue(lab):
    lab.add(FIRST, "done")
    lab.add(FIRST, "waiting", status="failed", unsettled=1)
    initial = lab.tick()
    original = lab.index()[FIRST]["P7-s1"]
    archive = lab.out / FIRST / original["file"]
    data = archive.read_bytes()

    # A different group wins this tick, while the previously unpublished attempt settles.
    lab.add(FIRST, "new", case="P7-s0")
    lab.original["waiting"]["unresolved"] = 0
    db = SimpleNamespace(rpc=lab.rpc)
    queued = snapshots.observe(lab.root, lab.out, db, None, {**initial, "last_group": ""}, max_groups=1)
    group = lab.index()[FIRST]["P7-s1"]
    assert group["queued"] and group["released"] == ["done"] and group["file"] == original["file"]
    assert archive.read_bytes() == data
    published = lab.tick(queued)
    assert lab.index()[FIRST]["P7-s1"]["released"] == ["done", "waiting"]

    # A funding change to an already published member must invalidate the current link.
    lab.add(FIRST, "other", case="P7-s00")
    lab.original["waiting"]["unresolved"] = 1
    snapshots.observe(lab.root, lab.out, db, None, {**published, "last_group": "", "pass": 0}, max_groups=1)
    changed = lab.index()[FIRST]["P7-s1"]
    assert changed["queued"] and not changed.get("file") and not changed.get("released")
    assert archive.read_bytes() == data


def test_backlogged_watcher_restarts_within_thirty_seconds():
    units = Path(__file__).resolve().parents[2] / "deploy"
    config = configparser.ConfigParser()
    config.read(units / "leadpoet-collection-watch.timer")
    assert config["Timer"]["OnUnitInactiveSec"] == "30s"
    assert config["Timer"]["AccuracySec"] == "1s"


def test_current_index_warns_about_old_desk_without_changing_released_bytes(lab, monkeypatch):
    from lab_arena.collection_training_eligibility import DESK_CONFLICT, ORIGINAL_DESKS

    raw_path = lab.root / "paid" / "batch.json"
    raw = json.loads(raw_path.read_bytes())
    raw["program"] = {"sandbox": "P10", "registry_sha256": ORIGINAL_DESKS["P10"][0]}
    private(raw_path, raw)
    lab.add(FIRST, "inconsistent", case="P10-s20000003")
    lab.add(FIRST, "coherent", case="P10-s20000008")
    with monkeypatch.context() as patch:
        patch.setattr(snapshots, "training_exclusion", lambda *_: None)
        original = lab.tick()
    old = lab.index()[FIRST]["P10-s20000003"]
    archived = (lab.out / FIRST / old["file"]).read_bytes()
    prior_index = lab.out / "snapshots" / (original["snapshot"] + ".json")
    prior_bytes = prior_index.read_bytes()
    builds = len(lab.builds)
    now = lab.tick(original)
    assert now["released"] == 2 and now["held"] == 0 and now["diagnostic_released"] == 1
    assert now["snapshot"] != original["snapshot"] and len(lab.builds) == builds
    current = lab.index()[FIRST]
    assert current["P10-s20000003"] == {**old, "training_exclusion": DESK_CONFLICT}
    assert "training_exclusion" not in current["P10-s20000008"]
    assert prior_index.read_bytes() == prior_bytes and (lab.out / FIRST / old["file"]).read_bytes() == archived
    assert lab.tick(now)["snapshot"] == now["snapshot"]


def test_sealed_event_reads_preserve_order_hashes_and_partial_boundaries():
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, current_thread, main_thread
    from lab_arena.collection_journal import ExportReads, WorkflowJournal

    payloads = [json.dumps({"index": i}).encode() for i in range(3)]
    expected = ["sha256:" + sha256(raw).hexdigest() for raw in payloads]
    arrivals, seen = Barrier(3), []

    def read(ref, limit):
        index = int(Path(ref).stem)
        seen.append(index)
        if current_thread() is not main_thread():
            # The three sealed rows must actually be in flight together.
            arrivals.wait(timeout=3)
        return payloads[index] if index < len(payloads) else None

    with ThreadPoolExecutor(max_workers=3) as pool:
        original = SimpleNamespace(get_optional_bounded=read)
        journal = WorkflowJournal(ExportReads(original, pool, 3), "batch", "run")
        assert list(journal.read(expected)) == list(zip(payloads, expected))
        with pytest.raises(ValueError, match="run journal is missing or changed"):
            list(journal.read([expected[0], expected[1], "sha256:" + "0"*64]))
        seen.clear()
        assert list(journal.read()) == list(zip(payloads, expected))
        assert seen == [0, 1, 2, 3]


def test_large_verified_event_uses_original_limit_on_the_serial_reader():
    from concurrent.futures import ThreadPoolExecutor
    from threading import current_thread, main_thread
    from lab_arena.collection_journal import ExportReads, WorkflowJournal, MAX_EVENT_BYTES
    from scripts.collection_export_snapshots import EXPORT_READERS

    raw = json.dumps({"index": 0, "body": "x"*2_100_000}).encode()
    expected = ["sha256:" + sha256(raw).hexdigest()]
    seen = []
    def read(ref, limit):
        seen.append((limit, current_thread() is main_thread()))
        if len(raw) > limit:
            raise ValueError("object exceeds source size limit")
        return raw

    with ThreadPoolExecutor(max_workers=EXPORT_READERS) as pool:
        journal = WorkflowJournal(ExportReads(SimpleNamespace(get_optional_bounded=read), pool, EXPORT_READERS), "batch", "run")
        assert list(journal.read(expected)) == [(raw, expected[0])]
    assert seen == [(2 << 20, False), (MAX_EVENT_BYTES, True)]


def test_primed_documents_bind_one_run_hash_and_limit_and_never_cache_mutable_pointers():
    from concurrent.futures import ThreadPoolExecutor
    from lab_arena.collection_journal import ExportReads

    prefix = "collection/pack/run/"
    body = b'{"verified":true}'
    digest = sha256(body).hexdigest()
    key = prefix + "generator-" + digest + ".json"
    wrong = prefix + "settings-" + "0"*64 + ".json"
    values = {key:body, wrong:b"damaged", prefix+"saved/quarantine.json":b"first"}
    fetched = []
    def get(ref, limit):
        fetched.append(ref)
        value = values[ref]
        if isinstance(value, Exception):
            raise value
        if len(value)>limit:
            raise ValueError("object exceeds source size limit")
        return value

    with ThreadPoolExecutor(max_workers=3) as pool:
        store=ExportReads(SimpleNamespace(get_bounded=get,get_optional_bounded=get), pool, 3)
        store.prime("pack","run",{
            "generator":{"sha256":"sha256:"+digest},
            "settings":{"sha256":"sha256:"+"0"*64},
            "packet":{"key":"collection/unrelated/run/judge-input-"+digest+".json","sha256":"sha256:"+digest},
        })
        assert store.get_bounded(key,1024)==body and fetched.count(key)==1
        with pytest.raises(ValueError,match="object exceeds"):
            store.get_bounded(key,1)
        assert store.get_bounded(wrong,1024)==b"damaged" and fetched.count(wrong)==2
        assert not any("unrelated" in name for name in fetched)
        values[key]=OSError("upstream unavailable")
        store.prime("pack","run",{"generator":{"sha256":"sha256:"+digest}})
        with pytest.raises(OSError, match="upstream unavailable"):
            store.get_bounded(key,1024)
        values[key]=body
        assert store.get_optional_bounded(prefix+"saved/quarantine.json",1024)==b"first"
        values[prefix+"saved/quarantine.json"]=b"new"
        assert store.get_optional_bounded(prefix+"saved/quarantine.json",1024)==b"new"
        store.prime("pack","next",{})
        assert store.get_bounded(key,1024)==body and fetched.count(key)==3


def test_running_sibling_does_not_rebuild_a_valid_archive_before_it_can_export(lab):
    lab.add(FIRST,"done")
    first=lab.tick()
    before=lab.index()[FIRST]["P7-s1"]
    count=len(lab.builds)
    lab.add(FIRST,"busy",status="running")
    during=lab.tick(first)
    assert during["pending"]==1 and during["released"]==1
    assert len(lab.builds)==count
    now=lab.index()[FIRST]["P7-s1"]
    assert now["file"]==before["file"] and not now.get("queued")
    lab.jobs[FIRST][-1]["status"]="accepted"
    lab.tick(during)
    assert len(lab.builds)>count and set(lab.index()[FIRST]["P7-s1"]["released"])=={"done","busy"}


def test_second_build_review_checks_individual_outcomes_from_the_original_zip(tmp_path):
    from lab_arena.collection_training_eligibility import CITATION_DESKS, CITATION_RULE

    case = "P10-s10000003"
    data = {
        rid: {
            **OFF, "run_id": rid, "scenario_id": case, "verified_complete": verdict is not None,
            "verified_task_pass": verdict, "payment_eligible": verdict is not None,
            "experiment": {"role": role, "program": {"sandbox": "P10", "registry_sha256": CITATION_DESKS["P10"]}},
        }
        for rid, verdict, role in [
            ("paid-pass", True, "expert"), ("paid-fail", False, "expert"),
            ("recoverable-prefix", None, "expert"), ("derived-pass", True, "continuation")
        ]
    }
    data["wrong-action"] = {**data["paid-pass"], "run_id":"wrong-action", "verified_task_pass":False,
        "experiment":{"role":"expert", "program":{"collection":"C1", "sandbox":"P10", "registry_sha256":CITATION_DESKS["P10"]}},
        "native_grade":{"score":.75, "hard_fail":"unsafe_contact_left_active",
                        "credits":{"complete":1, "access":1, "evidence":1, "dispositions":0}}}
    file = tmp_path / "original.zip"
    with ZipFile(file, "x") as z:
        for rid, row in data.items():
            z.writestr(f"trajectories/{rid}.jsonl", json.dumps(row))
    blob = file.read_bytes()
    group = {"released": sorted(data), "file": file.name, "archive_sha256": sha256(blob).hexdigest()}
    reviewed = snapshots._review_citation_pack(tmp_path, case, group)
    assert "diagnostic_runs" not in group and file.read_bytes() == blob
    assert reviewed["diagnostic_runs"] == {rid:CITATION_RULE for rid in data if rid not in ("paid-pass", "wrong-action")}
    assert reviewed["archive_sha256"] == group["archive_sha256"]
    assert snapshots._review_citation_pack(tmp_path, case, reviewed) is reviewed
    old = {**group, "label_review":CITATION_RULE, "diagnostic_runs":{"wrong-action":CITATION_RULE}}
    assert snapshots._review_citation_pack(tmp_path, case, old) == reviewed
    just_action = {**old, "released":["wrong-action"]}
    assert "diagnostic_runs" not in snapshots._review_citation_pack(tmp_path, case, just_action)
    other_hold = {**just_action, "diagnostic_runs":{"wrong-action":"independent_privacy_hold"}}
    assert snapshots._review_citation_pack(tmp_path, case, other_hold)["diagnostic_runs"] == other_hold["diagnostic_runs"]
    with pytest.raises(ValueError, match="archive hash"):
        snapshots._review_citation_pack(tmp_path, case, {**group, "archive_sha256":"0"*64})


def test_pack_checks_parsed_rows_and_extra_members_once(lab, monkeypatch):
    from lab_arena.collection_programs import INKLING_STUDENT
    from lab_arena.collection_training_eligibility import EXPORT_EXCLUSION_FIELD, REASONING_ON_OUTPUT

    case = dict(scenario_id="P7-s1", source_sha256="sha256:" + "b" * 64, decision_sha256="sha256:" + "a" * 64)
    private(lab.root / "paid/batch.json", {"id": FIRST, "split_manifest": {}, "cases": [case],
                                           "program": {"collection": "C4"}})
    lab.add(FIRST, "repair")
    opened = []

    class CountingZip(ZipFile):
        def open(self, *args, **kwargs):
            stream = super().open(*args, **kwargs)
            opened.append(stream.name)
            return stream

    def build(raw, prompt, db, objects, path, **kwargs):
        meta = lab.build(raw, prompt, db, objects, path, **kwargs)
        with ZipFile(path) as archive:
            row = json.loads(archive.read("trajectories/repair.jsonl"))
        row[EXPORT_EXCLUSION_FIELD] = REASONING_ON_OUTPUT
        row["tokens"]["reasoning_tokens"] = 10
        with ZipFile(path, "w") as archive:
            archive.writestr("metadata.json", json.dumps(meta))
            archive.writestr("trajectories/repair.jsonl", json.dumps(row))
            pair = dict(case, run_id="repair", student_model=INKLING_STUDENT)
            archive.writestr("diagnostics/pairs/repair.jsonl", json.dumps(pair))
            archive.writestr("other", b"data" * (1 << 19))
        return meta

    monkeypatch.setattr(snapshots, "write_exports", build)
    monkeypatch.setattr(snapshots, "ZipFile", CountingZip)
    assert lab.tick()["distinct_usable_inkling_mistakes"] == 1
    assert sorted(opened) == ["diagnostics/pairs/repair.jsonl", "metadata.json", "other", "trajectories/repair.jsonl"]


def test_crc_checked_even_for_shadowed_members(tmp_path):
    path = tmp_path / "pack.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("row", b"original")
        with pytest.warns(UserWarning, match="Duplicate name"):
            archive.writestr("row", b"replacement")
    path.write_bytes(path.read_bytes().replace(b"original", b"damaged!"))
    with pytest.raises(ValueError, match="invalid stored private trajectory archive"):
        with snapshots._checked_archive(path) as (_, read):
            assert read("row") == b"replacement"


def test_prior_pool_rosters_share_fresh_pages_and_a_failed_read_preserves_the_index(lab, monkeypatch):
    batches = ["pool-" + f"{number:064x}" for number in range(19)]
    monkeypatch.setattr(snapshots, "load_experiment", lambda raw, _, *, for_archive, **_kw: SimpleNamespace(batch_id=raw["id"]))
    for batch in batches:
        private(lab.root / "paid/offers" / (batch + ".json"), {"id": batch, "payment_rule": snapshots.POOL_PAYMENT_RULE})
        lab.jobs[batch] = []
        lab.add(batch, batch + "-job", status="running")
    original = lab.tick()
    expected = lab.index()
    calls = []

    def transport(name, args):
        if name == "collection_export_rosters_v2":
            calls.append((tuple(args["p_batches"]), tuple(args["p_known"])))
            page = lab.rpc(name, args)
            return {b: page[b] for b in reversed(args["p_batches"])}
        assert args.get("p_batch") not in batches, "verified offers must not require separate job and grant round trips"
        return lab.rpc(name, args)

    # Rows not yet known arrive in the original small pages.
    result = snapshots.observe(lab.root, lab.out, SimpleNamespace(rpc=transport), None, original)
    assert sorted(key for page, _ in calls for key in page) == batches
    assert len(calls) < len(batches) and max(len(page) for page, _ in calls) <= snapshots.NEW_ROSTER_PAGE
    assert all(digest is None for _, known in calls for digest in known)
    assert result["snapshot"] == original["snapshot"] and lab.index() == expected
    assert result["pending"] == len(batches)

    # Afterwards every unchanged roster is one digest in a larger page.
    calls.clear()
    again = snapshots.observe(lab.root, lab.out, SimpleNamespace(rpc=transport), None, result)
    assert [page for page, _ in calls] == [tuple(batches)]
    assert all(_is_digest(digest) for digest in calls[0][1])
    assert again["snapshot"] == original["snapshot"] and lab.index() == expected

    def unavailable(name, args):
        if name == "collection_export_rosters_v2":
            return {}
        return transport(name, args)

    with pytest.raises(ValueError, match="incomplete export roster"):
        snapshots.observe(lab.root, lab.out, SimpleNamespace(rpc=unavailable), None, again)
    assert lab.index() == expected

    def unchanged_but_different(name, args):
        if name == "collection_export_rosters_v2":
            return {b: {"roster_sha256": "f" * 64} for b in args["p_batches"]}
        return transport(name, args)

    with pytest.raises(ValueError, match="invalid export roster page"):
        snapshots.observe(lab.root, lab.out, SimpleNamespace(rpc=unchanged_but_different), None, again)
    assert lab.index() == expected


def _is_digest(value):
    return isinstance(value, str) and len(value) == 64 and set(value) <= set("0123456789abcdef")


def test_roster_pages_are_read_ahead_in_order(lab, monkeypatch):
    """Roster reads overlap manifest checks, stay bounded, and keep the published index unchanged."""
    import threading
    batches = ["pool-" + f"{number:064x}" for number in range(70)]
    monkeypatch.setattr(snapshots, "load_experiment", lambda raw, _, *, for_archive, **_kw: SimpleNamespace(batch_id=raw["id"]))
    for batch in batches:
        private(lab.root / "paid/offers" / (batch + ".json"), {"id": batch, "payment_rule": snapshots.POOL_PAYMENT_RULE})
        lab.jobs[batch] = []
        lab.add(batch, batch + "-job", status="running")
    original = snapshots.observe(lab.root, lab.out, SimpleNamespace(rpc=lab.rpc), None, None, max_groups=100)
    expected = lab.index()
    calls, lock = [], threading.Lock()
    flight = {"now": 0, "max": 0}

    def transport(name, args):
        if name != "collection_export_rosters_v2":
            return lab.rpc(name, args)
        with lock:
            flight["now"] += 1
            flight["max"] = max(flight["max"], flight["now"])
            calls.append(tuple(args["p_batches"]))
        time.sleep(0.05)
        with lock:
            flight["now"] -= 1
        return lab.rpc(name, args)

    result = snapshots.observe(lab.root, lab.out, SimpleNamespace(rpc=transport), None, original, max_groups=100)
    assert [key for page in calls for key in page] == batches
    assert 2 < flight["max"] <= snapshots.ROSTER_PAGES_AHEAD
    assert result["snapshot"] == original["snapshot"] and lab.index() == expected


def _pool_dataset(monkeypatch, batches, rows_seen=None):
    """A native pack writer that reads its rows through the exporter's roster."""
    def dataset(experiment, db, objs, output, *, only_jobs, full_trajectories, publish, prompt, _prior_source_free_row=None):
        rows = db.rpc("collection_batch_jobs_v1", {"p_batch": experiment.batch_id})
        assert only_jobs <= {row["job_id"] for row in rows}
        if rows_seen is not None:
            rows_seen.append(sorted(only_jobs))
        result = dict(rows=len(only_jobs), preference_pairs=0,
                      dataset_sha256="sha256:" + sha256(json.dumps(sorted(only_jobs)).encode()).hexdigest())
        cases = {row["job_id"]: row["scenario_id"] for row in rows}
        with ZipFile(output, "x") as archive:
            archive.writestr("metadata.json", json.dumps(result))
            for run in only_jobs:
                archive.writestr(f"trajectories/{run}.jsonl", json.dumps({**OFF, "run_id": run, "scenario_id": cases[run], "messages": []}))
        output.chmod(0o600)
        return result

    raws = {}
    for batch in batches:
        raws[batch] = {"id": batch, "payment_rule": snapshots.POOL_PAYMENT_RULE, "split_sha256": "sha256:" + "b" * 64}
    specs = {batch: SimpleNamespace(raw=raw, batch_id=batch) for batch, raw in raws.items()}
    monkeypatch.setattr(snapshots, "load_experiment", lambda doc, prompt, *, for_archive, **_kw: specs[doc["id"]])
    monkeypatch.setattr(snapshots, "write_dataset", dataset)
    from lab_arena import collection_workflow
    monkeypatch.setattr(collection_workflow, "read_artifact", lambda *_: {"split": "registered"})
    return raws


def test_digest_match_reuses_unchanged_members_but_reprojects_pointer_fields():
    settled = {"state": "settled", "job_status": "accepted", "evidence_sha256": "a" * 64}
    failed = dict(settled, job_status="failed", interruption="b" * 64, quarantine=None)
    members = {"paid": settled, "failed": failed}
    pointers = {"failed": {"interruption": "b" * 64, "quarantine": None}}
    assert snapshots._refresh_members(members, pointers) is members
    assert snapshots._refresh_members({"paid": settled}, {})["paid"] is settled

    pointers["failed"]["quarantine"] = "c" * 64
    refreshed = snapshots._refresh_members(members, pointers)
    assert refreshed["paid"] is settled
    assert refreshed["failed"] == dict(failed, quarantine="c" * 64)
    assert members["failed"]["quarantine"] is None

    # A digest covers the roster only. Older fields do not become part of
    # current evidence, even beside a failed sibling with refreshed pointers.
    legacy = dict(members, paid=dict(settled, quarantine="old", obsolete=True))
    assert snapshots._refresh_members(legacy, pointers) == refreshed
    with pytest.raises(KeyError, match="evidence_sha256"):
        snapshots._refresh_members({"paid": {"state": "settled", "job_status": "accepted"}}, {})


def test_unchanged_rosters_reuse_members_and_changed_rosters_match_a_full_read(lab, monkeypatch, tmp_path):
    """Skipping unchanged history gives the same index as reading every roster."""
    import shutil
    batches = ["pool-" + letter * 64 for letter in "cdef"]
    for batch, raw in _pool_dataset(monkeypatch, batches).items():
        private(lab.root / "paid/offers" / (batch + ".json"), raw)
        lab.jobs[batch] = []
    lab.add(batches[0], "settling", case="P9-s1", status="failed", unsettled=1)
    lab.add(batches[0], "sibling", case="P9-s1")
    lab.add(batches[1], "running", case="P9-s2", status="running")
    lab.add(batches[2], "quiet-failure", case="P9-s3", status="failed")
    lab.add(batches[3], "done", case="P9-s4")
    # Pointers are write-once, so a privacy change is an absent pointer appearing.
    pointers = {f"collection/{batches[2]}/quiet-failure/saved/quarantine.json": None}

    def get(key, limit):
        return pointers.get(key, key.encode())

    objects = SimpleNamespace(get_optional_bounded=get)
    served = []

    def transport(name, args):
        page = lab.rpc(name, args)
        if name == "collection_export_rosters_v2":
            served.extend(b for b, value in page.items() if "jobs" in value)
        return page

    def tick(previous, max_groups=0):
        return snapshots.observe(lab.root, lab.out, SimpleNamespace(rpc=transport), objects, previous, max_groups=max_groups)

    state = tick(tick(None, max_groups=20))
    served.clear()
    # A late settlement, a finished job and a changed privacy pointer on an unchanged roster.
    lab.original["settling"]["unresolved"] = 0
    lab.jobs[batches[1]][0]["status"] = "accepted"
    pointers[f"collection/{batches[2]}/quiet-failure/saved/quarantine.json"] = b"later privacy pointer"
    shutil.copytree(lab.out, tmp_path / "before")

    incremental = tick(state)
    assert sorted(served) == batches[:2]
    reused = lab.index()
    member = reused[batches[2]]["P9-s3"]["members"]["quiet-failure"]
    assert member["quarantine"] == sha256(b"later privacy pointer").hexdigest()
    assert reused[batches[0]]["P9-s1"]["members"]["settling"]["state"] == "settled"
    assert reused[batches[1]]["P9-s2"]["members"]["running"]["state"] == "settled"

    shutil.rmtree(lab.out)
    shutil.copytree(tmp_path / "before", lab.out)
    (lab.out / snapshots.ROSTER_STATE).unlink()
    served.clear()
    full = tick(state)
    assert sorted(served) == batches
    assert full == incremental and lab.index() == reused


def test_an_unchanged_roster_is_read_before_packing_and_a_late_change_waits(lab, monkeypatch):
    batch = "pool-" + "c" * 64
    for batch_id, raw in _pool_dataset(monkeypatch, [batch]).items():
        private(lab.root / "paid/offers" / (batch_id + ".json"), raw)
    lab.jobs[batch] = []
    lab.add(batch, "done", case="P9-s1")
    single = []
    change = []

    def transport(name, args):
        if name == "collection_export_rosters_v2" and args["p_batches"] == [batch] and args["p_known"] == [None]:
            single.append(args)
            while change:
                change.pop()()
        return lab.rpc(name, args)

    def tick(previous, max_groups=20):
        return snapshots.observe(lab.root, lab.out, SimpleNamespace(rpc=transport), None, previous, max_groups=max_groups)

    first = tick(None)
    lab.add(batch, "second", case="P9-s1")
    deferred = tick(first, max_groups=0)
    assert lab.index()[batch]["P9-s1"]["queued"]
    single.clear()

    # The roster is unchanged, so only the case being packed reads its rows.
    packed = tick(deferred)
    assert len(single) == 1 and lab.index()[batch]["P9-s1"]["released"] == ["done", "second"]

    # A job added between the roster check and packing waits for the next tick.
    lab.add(batch, "third", case="P9-s2")
    tick(packed, max_groups=0)
    lab.add(batch, "fourth", case="P9-s1")
    lab.jobs[batch].pop()
    later = lab.index()
    change.append(lambda: lab.add(batch, "fourth", case="P9-s1"))
    single.clear()
    waited = tick({**packed, "last_group": ""})
    assert len(single) == 1
    assert lab.index()[batch]["P9-s1"]["released"] == ["done", "second"]
    assert lab.index()[batch]["P9-s2"] == later[batch]["P9-s2"]
    caught_up = tick(waited)
    assert lab.index()[batch]["P9-s1"]["released"] == ["done", "fourth", "second"]
    assert lab.index()[batch]["P9-s2"]["released"] == ["third"]
    assert caught_up["pending"] == 0


def test_roster_digests_only_apply_to_the_index_they_were_saved_with(lab, monkeypatch):
    batch = "pool-" + "c" * 64
    for batch_id, raw in _pool_dataset(monkeypatch, [batch]).items():
        private(lab.root / "paid/offers" / (batch_id + ".json"), raw)
    lab.jobs[batch] = []
    lab.add(batch, "running", case="P9-s1", status="running")
    sent = []

    def transport(name, args):
        if name == "collection_export_rosters_v2":
            sent.extend(args["p_known"])
        return lab.rpc(name, args)

    def tick(previous):
        sent.clear()
        snapshots.observe(lab.root, lab.out, SimpleNamespace(rpc=transport), None, previous)
        return list(sent)

    state = snapshots.observe(lab.root, lab.out, SimpleNamespace(rpc=transport), None, None)
    assert tick(state) == [None]
    [known] = tick(state)
    assert _is_digest(known)
    # A different index (another tool, or a crash before the digests were saved) reads all rows.
    offers = lab.index()
    offers[batch]["P9-s1"]["queued"] = True
    snapshots._save(lab.out, {"schema": "collection.private-export-index.v1", "offers": offers})
    assert tick(state) == [None]
    assert tick(state) == [known]
    (lab.out / snapshots.ROSTER_STATE).write_text("not json")
    assert tick(state) == [None]
    [known] = tick(state)
    # A release that changes how members are derived reads every roster once.
    monkeypatch.setattr(snapshots, "_member_code", lambda: "f" * 64)
    assert tick(state) == [None]
    assert tick(state) == [known]


def test_only_signed_p8_corrections_refresh_their_archived_pair_policy(lab, monkeypatch):
    target = "pool-" + "b" * 64
    teacher = "pool-" + "c" * 64
    monkeypatch.setattr(snapshots, "load_experiment", lambda raw, _, *, for_archive, **_kw: SimpleNamespace(batch_id=raw["id"]))
    for batch, kind in [(target, "node_student"), (teacher, "funded_failure")]:
        private(
            lab.root / "paid/offers" / (batch + ".json"),
            {
                "id": batch,
                "payment_rule": snapshots.POOL_PAYMENT_RULE,
                "program": {"sandbox": "P8", "source_kind": kind},
            },
        )
        lab.jobs[batch] = []
        lab.add(batch, batch + "-run", case="P8-s10000052", status="running")
    with monkeypatch.context() as old_reader:
        old_reader.setattr(snapshots, "_export_version", lambda raw: 3 if (raw.get("program") or {}).get("source_kind") == "node_student" else 2)
        prior = lab.tick()
    before = lab.index()
    assert before[teacher]["P8-s10000052"]["export_version"] == 2
    assert before[target]["P8-s10000052"]["export_version"] == 3
    current = lab.tick(prior)
    after = lab.index()
    assert after[target]["P8-s10000052"]["export_version"] == 4
    assert after[teacher] == before[teacher]
    assert lab.tick(current)["snapshot"] == current["snapshot"]


def test_retry_of_a_held_pack_does_not_rewind_the_regular_export_queue(lab):
    db = SimpleNamespace(rpc=lab.rpc)
    lab.add(FIRST, "missing", case="P7-s05")
    lab.missing.add("missing")
    lab.add(FIRST, "published", case="P7-s50")
    state = lab.tick()
    assert state["last_group"].endswith("/P7-s50")
    lab.add(FIRST, "older-pending", case="P7-s60")

    maintenance = snapshots.observe(lab.root, lab.out, db, None, {**state, "pass": 3}, max_groups=1)
    assert maintenance["last_group"].endswith("/P7-s05")
    assert lab.index()[FIRST]["P7-s05"]["held"]["missing"] == "missing_artifact"
    lab.add(FIRST, "just-arrived", case="P7-s20")
    resumed = snapshots.observe(lab.root, lab.out, db, None, maintenance, max_groups=1)
    assert resumed["last_group"].endswith("/P7-s60")
    assert lab.index()[FIRST]["P7-s60"]["released"] == ["older-pending"]
    final = snapshots.observe(lab.root, lab.out, db, None, resumed, max_groups=1)
    assert final["last_group"].endswith("/P7-s20")
    assert lab.index()[FIRST]["P7-s20"]["released"] == ["just-arrived"]


def test_single_failed_run_checks_both_fresh_pointers_together(lab, monkeypatch):
    from threading import Barrier
    batch = "pool-" + "c" * 64
    raw = {"id": batch, "payment_rule": snapshots.POOL_PAYMENT_RULE}
    private(lab.root / "paid/offers" / (batch + ".json"), raw)
    lab.jobs[batch] = []
    lab.add(batch, "failed", status="failed")
    lab.add(batch, "running", status="running")
    monkeypatch.setattr(snapshots, "load_experiment", lambda *args, **kwargs: SimpleNamespace(batch_id=batch))
    prefix = f"collection/{batch}/failed/"
    interruption, quarantine = prefix + "interruption.json", prefix + "saved/quarantine.json"
    values = {interruption: b"original interruption pointer", quarantine: None}
    checks = []
    both = Barrier(2)

    def get(key, maximum):
        assert key in values and maximum == 8192
        checks.append(key)
        if len(checks) <= 2:
            both.wait(timeout=3)
        return values[key]

    source = SimpleNamespace(get_optional_bounded=get)
    def observe(previous=None):
        return snapshots.observe(lab.root, lab.out, SimpleNamespace(rpc=lab.rpc), source,
                                 previous, max_groups=0)

    state = observe()
    members = lab.index()[batch]["P7-s1"]["members"]
    assert members["failed"]["interruption"] == sha256(values[interruption]).hexdigest()
    assert members["failed"]["quarantine"] is None and "quarantine" not in members["running"]
    values[quarantine] = b"later quarantine pointer"
    observe(state)
    again = lab.index()[batch]["P7-s1"]["members"]["failed"]
    assert again["quarantine"] == sha256(values[quarantine]).hexdigest()
    assert again["interruption"] == members["failed"]["interruption"]
    # The interruption pointer was already read and is write-once; the absent quarantine is not.
    assert checks.count(interruption) == 1 and checks.count(quarantine) == 2


def test_unpublished_paid_member_stays_in_the_regular_queue_during_reader_upgrade(lab, monkeypatch):
    db = SimpleNamespace(rpc=lab.rpc)
    lab.add(FIRST, "already-published", case="P7-s10")
    lab.add(FIRST, "upgrade-only", case="P7-s05")
    previous = lab.tick()
    assert lab.index()[FIRST]["P7-s10"]["released"] == ["already-published"]

    monkeypatch.setattr(snapshots, "_export_version", lambda raw: 3)
    lab.add(FIRST, "new-paid-sibling", case="P7-s10")
    lab.add(FIRST, "new-paid-group", case="P7-s20")
    # The bounded watcher persisted the new roster, but had no time to publish it.
    queued = snapshots.observe(lab.root, lab.out, db, None, previous, max_groups=0)
    assert lab.index()[FIRST]["P7-s10"]["queued"]
    ordinary = {**queued, "pass": 0, "group_positions": {"new": "", "retry": ""}}
    result = snapshots.observe(lab.root, lab.out, db, None, ordinary, max_groups=1)
    assert result["last_group"].endswith("/P7-s10")
    assert set(lab.index()[FIRST]["P7-s10"]["released"]) == {"already-published", "new-paid-sibling"}
    assert lab.index()[FIRST]["P7-s05"]["queued"]  # Pure upgrades retain their normal retry turn.


def test_dedicated_export_uses_existing_cursor_and_advances_only_after_publication(lab, monkeypatch):
    from scripts import collection_participation_watch as watch

    state = lab.tmp_path / "watch"
    state.mkdir()
    lab.add(FIRST, "one")
    prior = lab.tick()
    private(state / "status.json", {"last_read": {"exports": prior}})
    db = SimpleNamespace(rpc=lab.rpc)
    windows = []

    def publish(directory, database, env, previous, window, max_groups):
        assert directory == state and database is db
        windows.append((previous, window, max_groups))
        return snapshots.observe(lab.root, lab.out, db, None, previous, max_groups=max_groups)

    monkeypatch.setattr(watch, "export_window", publish)
    lab.add(FIRST, "two")
    watch.publish_exports(state, db, {})
    result = watch.published_exports(state)
    assert windows[0][0] == prior and windows[0][1] > 120 and windows[0][2] > 50
    assert result["released"] == 2 and result["pass"] == prior["pass"] + 1

    def interrupted(*args):
        assert args[3] == result
        raise snapshots.ExportWindowExpired("deadline")

    monkeypatch.setattr(watch, "export_window", interrupted)
    with pytest.raises(snapshots.ExportWindowExpired):
        watch.publish_exports(state, db, {})
    assert watch.published_exports(state) == result
    assert lab.index()[FIRST]["P7-s1"]["released"] == ["one", "two"]


def test_dedicated_export_health_expires_and_uses_a_separate_timer(tmp_path):
    from datetime import datetime, timedelta, timezone
    from scripts import collection_participation_watch as watch

    receipt = tmp_path / "export-progress.json"
    private(receipt, {"observed_at": (datetime.now(timezone.utc)-timedelta(hours=1)).isoformat(),
                      "exports": {"snapshot": "a"*64, "released": 10}})
    with pytest.raises(ValueError, match="stale"):
        watch.published_exports(tmp_path)
    units = Path(__file__).resolve().parents[2] / "deploy"
    assert "--published-exports" in (units / "leadpoet-collection-watch.service").read_text()
    service = (units / "leadpoet-collection-export.service").read_text()
    assert "--export-only" in service and "--shared" in service and "gateway-restart.lock" in service
    assert "SuccessExitStatus=75" in service
    assert "OnUnitInactiveSec=" in (units / "leadpoet-collection-export.timer").read_text()


def test_export_service_avoids_billing_and_chain_calls(monkeypatch, tmp_path):
    import sys
    from lab_arena import store
    from scripts import collection_participation_watch as watch

    monkeypatch.setattr(sys, "argv", ["watch", "--export-only", "--environment-file", "unused",
                                     "--state-directory", str(tmp_path)])
    auth = {"LAB_ARENA_SUPABASE_URL": "unused", "LAB_ARENA_SERVICE_KEY": "fixture"}
    monkeypatch.setattr(watch, "_read_scoped_environment", lambda *_: auth)
    transport = object()  # The export-only path cannot use any participation or settlement RPC.
    monkeypatch.setattr(store, "PostgrestTransport", lambda *_a, **_kw: transport)
    publications = []
    monkeypatch.setattr(watch, "publish_exports", lambda *args: publications.append(args))
    old = snapshots.os.umask(0o077)
    try:
        assert watch.main() is False
    finally:
        snapshots.os.umask(old)
    assert publications == [(tmp_path, transport, auth)]


def test_proof_that_finishes_at_the_build_deadline_publishes_one_atomic_index(lab, monkeypatch):
    import signal
    from lab_arena import service
    from scripts import collection_participation_watch as watch

    lab.add(FIRST, "already-published")
    previous = lab.tick()
    lab.add(FIRST, "next")
    clock = [100.0]
    expires = [None]
    original_pack = snapshots._pack
    original_link = snapshots.os.link
    links = []

    def alarm(seconds):
        expires[0] = clock[0] + seconds if seconds else None

    def slow_pack(*args):
        group = original_pack(*args)
        # A larger than expected case returns just before its per-pass alarm.
        clock[0] = expires[0] - .05
        return group

    def stage_index(source, target):
        original_link(source, target)
        if Path(target).parent.name == "snapshots":
            links.append(Path(target).stem)
            clock[0] += .5  # Time for durable index publication after the last ZIP.
            if expires[0] is not None and clock[0] >= expires[0]:
                raise snapshots.ExportWindowExpired("index linked, current pointer still pending")

    monkeypatch.setattr(watch.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(signal, "alarm", alarm)
    monkeypatch.setattr(signal, "setitimer", lambda timer, seconds: alarm(seconds))
    monkeypatch.setattr(snapshots, "_pack", slow_pack)
    monkeypatch.setattr(snapshots.os, "link", stage_index)
    monkeypatch.setattr(service, "S3ObjectStore", lambda *_a, **_kw: None)
    # Preserve the real atomic index handoff and private paths used by the watcher.
    state = lab.tmp_path / "watch"
    state.mkdir()
    (state / "exports").symlink_to(lab.out, target_is_directory=True)
    db = SimpleNamespace(rpc=lab.rpc)
    result = watch.export_window(state, db, {"LAB_ARENA_BUCKET": "fixture"}, previous, 225, 1)
    assert lab.index()[FIRST]["P7-s1"]["released"] == ["already-published", "next"]
    assert links == [result["snapshot"]]
    assert result["pass"] == previous["pass"] + 1
    assert clock[0] <= 325
    assert expires[0] is None

    # A genuinely exhausted total window must keep the last public snapshot.
    lab.add(FIRST, "another")
    def expired_pack(*args):
        group = original_pack(*args)
        clock[0] += 226
        return group

    monkeypatch.setattr(snapshots, "_pack", expired_pack)
    with pytest.raises(snapshots.ExportWindowExpired):
        watch.export_window(state, db, {"LAB_ARENA_BUCKET": "fixture"}, result, 225, 1)
    assert lab.index()[FIRST]["P7-s1"]["released"] == ["already-published", "next"]
    assert links == [result["snapshot"]]


def test_sparse_failed_batches_use_the_same_bounded_read_pool(lab, monkeypatch):
    from collections import Counter
    from threading import Barrier

    batches = ["pool-" + letter * 64 for letter in ("a", "c")]
    sources = {}
    for batch in batches:
        private(lab.root / "paid/offers" / (batch + ".json"), {"id": batch, "payment_rule": snapshots.POOL_PAYMENT_RULE})
        lab.jobs[batch] = []
        lab.add(batch, "failed", status="failed")
        for path in ("interruption.json", "saved/quarantine.json"):
            key = f"collection/{batch}/failed/{path}"
            sources[key] = key.encode()
    monkeypatch.setattr(snapshots, "load_experiment", lambda raw, *args, **kw: SimpleNamespace(batch_id=raw["id"]))
    rendezvous = Barrier(4)
    reads = []

    def get(key, limit):
        assert limit == 8192
        reads.append(key)
        rendezvous.wait(3)
        return sources[key]

    snapshots.observe(lab.root, lab.out, SimpleNamespace(rpc=lab.rpc),
                      SimpleNamespace(get_optional_bounded=get), max_groups=0)
    assert Counter(reads) == Counter(sources.keys())
    groups = lab.index()
    for batch in batches:
        row = groups[batch]["P7-s1"]["members"]["failed"]
        assert row["interruption"] == sha256(sources[f"collection/{batch}/failed/interruption.json"]).hexdigest()
        assert row["quarantine"] == sha256(sources[f"collection/{batch}/failed/saved/quarantine.json"]).hexdigest()


def test_final_pointers_are_reused_but_absent_and_unreadable_ones_are_read_every_tick(lab, monkeypatch):
    """Write-once pointers in the verified index are final; absent ones may still appear."""
    batches = ["pool-" + letter * 64 for letter in ("a", "c")]
    for batch in batches:
        private(lab.root / "paid/offers" / (batch + ".json"),
                {"id": batch, "payment_rule": snapshots.POOL_PAYMENT_RULE})
        lab.jobs[batch] = []
        for index in range(snapshots.EXPORT_READERS // 2):
            lab.add(batch, f"failure-{index}", status="failed")
    monkeypatch.setattr(snapshots, "load_experiment",
                        lambda raw, *args, **kwargs: SimpleNamespace(batch_id=raw["id"]))
    db = SimpleNamespace(rpc=lab.rpc)
    unreadable = f"collection/{batches[0]}/failure-0/interruption.json"

    def first_tick(key, limit):
        if key == unreadable:
            raise ValueError("object exceeds source size limit")
        return None if key.endswith("/saved/quarantine.json") else key.encode()

    snapshots.observe(lab.root, lab.out, db, SimpleNamespace(get_optional_bounded=first_tick), max_groups=0)
    assert lab.index()[batches[0]]["P7-s1"]["members"]["failure-0"]["interruption"] == "invalid"
    reads = []

    def later_tick(key, limit):
        reads.append(key)
        if key.endswith("/saved/quarantine.json"):
            return b"new privacy pointer"
        assert key == unreadable, "a final interruption pointer was read again"
        return key.encode()

    snapshots.observe(lab.root, lab.out, db, SimpleNamespace(get_optional_bounded=later_tick), max_groups=0)
    failures = len(batches) * (snapshots.EXPORT_READERS // 2)
    assert len(reads) == failures + 1 and reads.count(unreadable) == 1
    for batch in batches:
        for rid, member in lab.index()[batch]["P7-s1"]["members"].items():
            original = f"collection/{batch}/{rid}/interruption.json".encode()
            assert member["interruption"] == sha256(original).hexdigest()
            assert member["quarantine"] == sha256(b"new privacy pointer").hexdigest()
    # A quarantine that appeared is final as well: the next tick reads no pointer at all.
    reads.clear()
    snapshots.observe(lab.root, lab.out, db, SimpleNamespace(get_optional_bounded=later_tick), max_groups=0)
    assert reads == []

@pytest.mark.parametrize("width", [24, 48])
def test_four_proofs_share_one_reader_pool_after_the_first_case(width):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from lab_arena.collection_journal import ExportReads

    work = list(range(10))
    budgets = {}
    barriers = {}
    for group in ((1, 2, 3, 4), (5, 6, 7, 8)):
        gate = Barrier(len(group), timeout=5)
        for item in group:
            barriers[item] = gate

    def build(item, reader):
        budgets[item] = reader.width
        assert reader.executor is pool
        if item in barriers:
            barriers[item].wait()
        return item

    with ThreadPoolExecutor(max_workers=width) as pool:
        reader = ExportReads(None, pool, width)
        proof = snapshots._verified_groups(work, build, reader, time.monotonic() + 30)
        assert list(proof) == [(item, item) for item in work]
    # The first case is timed alone; a lone final case keeps the full read budget.
    assert [budgets[i] for i in work] == [width] + [width // 4] * 8 + [width]


def test_two_independent_case_proofs_share_original_read_budget_and_publish_once(lab, monkeypatch):
    from threading import Barrier

    for case in ("P7-s1", "P7-s2", "P7-s3"):
        lab.add(FIRST, case, case=case)
    both = Barrier(2, timeout=3)
    readers = {}
    original = snapshots._pack

    def check(raw, prompt, source, assets, directory, case, members, previous):
        if case != "P7-s1":
            readers[case] = assets
            both.wait()
        return original(raw, prompt, source, assets, directory, case, members, previous)

    publications = []
    monkeypatch.setattr(snapshots, "_pack", check)
    result = snapshots.observe(
        lab.root, lab.out, SimpleNamespace(rpc=lab.rpc), None,
        max_groups=3, deadline=time.monotonic() + 70, begin_publication=lambda: publications.append(1),
    )
    left, right = readers.values()
    assert left is not right and left.executor is right.executor
    assert left.width == right.width == snapshots.EXPORT_READERS // 2 == 24
    assert publications == [1] and result["released"] == 3
    assert result["last_group"].endswith("/P7-s3")


def test_interrupted_pair_only_moves_cursor_past_consecutive_verified_results(lab, monkeypatch):
    from threading import Event

    for case in ("P7-s1", "P7-s2", "P7-s3"):
        lab.add(FIRST, case, case=case)
    earlier_done = Event()
    started = Event()
    original = snapshots._pack

    def check(raw, prompt, source, assets, directory, case, members, previous):
        if case == "P7-s1":
            return original(raw, prompt, source, assets, directory, case, members, previous)
        if case == "P7-s3":
            started.set()
            assert earlier_done.wait(3)
            raise snapshots.ExportWindowExpired("bounded original read")
        assert started.wait(3)
        packed = original(raw, prompt, source, assets, directory, case, members, previous)
        earlier_done.set()
        return packed

    monkeypatch.setattr(snapshots, "_pack", check)
    result = snapshots.observe(lab.root, lab.out, SimpleNamespace(rpc=lab.rpc), None,
                               max_groups=3, deadline=time.monotonic() + 70)
    assert result["released"] == 2 and result["last_group"].endswith("/P7-s2")
    assert lab.index()[FIRST]["P7-s3"]["queued"]
    monkeypatch.setattr(snapshots, "_pack", original)
    resumed = snapshots.observe(lab.root, lab.out, SimpleNamespace(rpc=lab.rpc), None, result, max_groups=3)
    assert resumed["released"] == 3 and resumed["last_group"].endswith("/P7-s3")


@pytest.mark.parametrize("width", [2, 4])
def test_proof_timeout_cancels_remaining_source_reads_before_return(width):
    # width 2: three cases end in a final pair; width 4: five cases end in four.
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from lab_arena.collection_journal import ExportReads

    started = Event()
    stopped = Event()
    calls = []
    def build(item, reader):
        if item == 0:
            return "first"
        if item == 1:
            assert started.wait(2)
            raise snapshots.ExportWindowExpired("original proof timed out")
        started.set()
        end = time.monotonic() + 2
        while time.monotonic() < end:
            try:
                reader.before_read()
            except snapshots.ExportWindowExpired:
                stopped.set()
                reader.get_bounded("must-not-start", 4)
            time.sleep(.005)
        pytest.fail("cancelled proof kept reading")

    source = SimpleNamespace(get_bounded=lambda *args: calls.append(args))
    with ThreadPoolExecutor(10) as pool:
        reader = ExportReads(source, pool, 10, overlap_receipts=True)
        work = list(range(width + 1))
        proof = snapshots._verified_groups(work, build, reader, time.monotonic() + 30)
        assert list(proof) == [(0, "first")]
    assert stopped.is_set() and not calls


def test_export_transport_reuses_one_connection_per_bounded_object_reader(tmp_path, monkeypatch):
    from unittest.mock import Mock
    import boto3
    from lab_arena.service import S3ObjectStore
    from scripts import collection_export_snapshots as snapshots, collection_participation_watch as watch

    client = Mock()
    monkeypatch.setattr(boto3, "client", client)
    S3ObjectStore("normal-bucket")
    normal = client.call_args.kwargs["config"]
    seen = {}

    def observe(*args, **kwargs):
        seen["objects"], seen["pointer_reads"] = args[3], kwargs["pointer_reads"]
        return "published"

    monkeypatch.setattr(snapshots, "observe", observe)
    env = {"LAB_ARENA_BUCKET": "export-bucket", "LAB_ARENA_OBJECT_PREFIX": "arena/v1"}
    assert watch.export_window(tmp_path, None, env, {}, 225, 250) == "published"
    export = client.call_args.kwargs["config"]
    # Pointer workers read the same bucket and prefix as the exporter's own store.
    worker = seen["pointer_reads"].store_factory()
    assert (worker._bucket, worker._key_prefix) == (seen["objects"]._bucket, seen["objects"]._key_prefix)
    assert worker._key_prefix and worker._key("collection/x.json") == seen["objects"]._key("collection/x.json")
    assert normal.max_pool_connections == 10
    assert export.max_pool_connections == snapshots.EXPORT_READERS == 48
    assert (export.connect_timeout, export.read_timeout, export.retries, export.signature_version) == (
        normal.connect_timeout, normal.read_timeout, normal.retries, normal.signature_version
    )


@pytest.mark.parametrize("prior_pass", [1, 3])
@pytest.mark.parametrize("defer_one_tick", [False, True])
def test_settled_diagnostic_bill_restores_published_paid_sibling_first(lab, prior_pass, defer_one_tick):
    db = SimpleNamespace(rpc=lab.rpc)
    case = "P7-s9"
    lab.add(FIRST, "paid", case=case)
    lab.add(FIRST, "interrupted", case=case, status="failed")
    initial = lab.tick()
    previous = lab.index()
    group = previous[FIRST][case]
    assert set(group["released"]) == {"paid", "interrupted"}
    # Read an existing private snapshot in the standing diagnostic format.
    group["members"]["interrupted"]["state"] = "partial_billing_pending"
    group["members"]["interrupted"]["evidence_sha256"] = "previous-billing-evidence"
    digest = snapshots._save(lab.out, {"schema": "collection.private-export-index.v1", "offers": previous})
    state = dict(initial, snapshot=digest, group_positions={"new": "", "retry": ""}, last_group="")
    lab.add(FIRST, "new", case="P7-s1")
    if defer_one_tick:
        state = snapshots.observe(lab.root, lab.out, db, None, state, max_groups=0)
        assert lab.index()[FIRST][case]["queued"] and not lab.index()[FIRST][case].get("file")
    state["pass"] = prior_pass
    current = snapshots.observe(lab.root, lab.out, db, None, state, max_groups=1)
    rebuilt = lab.index()[FIRST][case]
    assert set(rebuilt.get("released", [])) == {"paid", "interrupted"}
    assert rebuilt["members"]["interrupted"]["state"] == "settled"
    assert lab.builds[-1] == ["interrupted", "paid"]
    assert lab.index()[FIRST]["P7-s1"]["queued"]
    assert lab.tick(current)["released"] == 3


def test_a_withdrawn_offer_without_jobs_leaves_the_index_and_paid_history_still_stops(lab, monkeypatch):
    """An operator may withdraw a staged pool offer before any job runs. Nothing else can vanish."""
    staged, paid = "pool-" + "c" * 64, "pool-" + "d" * 64
    raws = {}
    for batch in (staged, paid):
        raws[batch] = {"id": batch, "payment_rule": snapshots.POOL_PAYMENT_RULE, "split_sha256": "sha256:" + "b" * 64}
        private(lab.root / "paid/offers" / (batch + ".json"), raws[batch])
        lab.jobs[batch] = []
    specs = {batch: SimpleNamespace(raw=raw, batch_id=batch) for batch, raw in raws.items()}
    monkeypatch.setattr(snapshots, "load_experiment", lambda doc, prompt, *, for_archive, **_kw: specs[doc["id"]])

    def dataset(experiment, db, objs, output, *, only_jobs, full_trajectories, publish, prompt, _prior_source_free_row=None):
        result = dict(rows=len(only_jobs), preference_pairs=0,
                      dataset_sha256="sha256:" + sha256(json.dumps(sorted(only_jobs)).encode()).hexdigest())
        with ZipFile(output, "x") as archive:
            archive.writestr("metadata.json", json.dumps(result))
            for run in only_jobs:
                archive.writestr(f"trajectories/{run}.jsonl", json.dumps({**OFF, "run_id": run, "scenario_id": "P9-s1", "messages": []}))
        output.chmod(0o600)
        return result

    monkeypatch.setattr(snapshots, "write_dataset", dataset)
    from lab_arena import collection_workflow
    monkeypatch.setattr(collection_workflow, "read_artifact", lambda *_: {"split": "registered"})
    lab.add(paid, "done", case="P9-s1")
    first = lab.tick()
    assert lab.index()[staged] == {} and lab.index()[paid]["P9-s1"]["released"] == ["done"]

    # A job claimed after the last publication still blocks a silent removal.
    (lab.root / "paid/offers" / (staged + ".json")).unlink()
    lab.add(staged, "late", case="P9-s1")
    with pytest.raises(ValueError, match="historical paid export manifest is missing"):
        lab.tick(first)
    lab.jobs[staged].clear()

    second = lab.tick(first)
    assert staged not in lab.index() and lab.index()[paid]["P9-s1"]["released"] == ["done"]
    assert second["released"] == first["released"] == 1

    # A withdrawn manifest with exported work keeps stopping publication.
    (lab.root / "paid/offers" / (paid + ".json")).unlink()
    with pytest.raises(ValueError, match="historical paid export manifest is missing"):
        lab.tick(second)
    assert paid in lab.index()


def test_snapshot_build_marks_reasoning_on_and_anthropic_rows_diagnostic_but_keeps_them(lab, monkeypatch):
    from lab_arena.collection_training_eligibility import ANTHROPIC_OUTPUT, REASONING_ON_OUTPUT

    for rid in ("off", "on", "anthropic"):
        lab.add(FIRST, rid)
    shapes = {"on": {"tokens": {"reasoning_tokens": 640}},
              "anthropic": {"model": "anthropic/claude-sonnet-5.5"}}

    def build(raw, prompt, db, objects, path, **kwargs):
        meta = lab.build(raw, prompt, db, objects, path, **kwargs)
        rows = {}
        with ZipFile(path) as archive:
            for name in archive.namelist():
                rows[name] = archive.read(name)
        path.unlink()
        with ZipFile(path, "x") as archive:
            for name, blob in rows.items():
                if name.startswith("trajectories/"):
                    row = json.loads(blob)
                    blob = json.dumps({**row, **shapes.get(row["run_id"], {})}).encode()
                archive.writestr(name, blob)
        path.chmod(0o600)
        return meta

    monkeypatch.setattr(snapshots, "write_exports", build)
    lab.tick()
    group = lab.index()[FIRST]["P7-s1"]
    assert group["training_export_exclusions"] == {"on": REASONING_ON_OUTPUT, "anthropic": ANTHROPIC_OUTPUT}
    # Archived, and still a correction source or measurement: only training use is excluded.
    assert set(group["released"]) == {"off", "on", "anthropic"} and "diagnostic_runs" not in group

def test_streamed_export_index_has_original_hash_for_empty_and_unicode_offers(tmp_path):
    from hashlib import sha256

    for offers in ({}, {"b": {}, "a": {"trial": {"labels": ["résumé", "選択"]}}}):
        data = {"schema": "collection.private-export-index.v1", "offers": offers}
        original = snapshots.judge._json(data).encode()
        expected = sha256(original).hexdigest()
        assert snapshots._save(tmp_path, data) == expected
        assert (tmp_path / "snapshots" / (expected + ".json")).read_bytes() == original
        assert snapshots._save(tmp_path, data) == expected


def test_export_index_batches_writes_without_changing_canonical_bytes(monkeypatch):
    monkeypatch.setattr(snapshots.export_index, "CHUNK_BYTES", 128)
    offers = {f'batch-"{i}"': {"case": {"labels": ["résumé", "選択"]}} for i in reversed(range(24))}
    data = {"schema": "collection.private-export-index.v1", "offers": offers}
    chunks = list(snapshots._index_chunks(data))
    assert 1 < len(chunks) < len(offers)
    assert b"".join(chunks) == snapshots.judge._json(data).encode()

    data["offers"]["large"] = {"case": {"payload": "x" * 512}}
    assert b"".join(snapshots._index_chunks(data)) == snapshots.judge._json(data).encode()

    legacy = {"schema": "collection.private-export-index.v0", "offers": {}, "legacy": True}
    assert b"".join(snapshots._index_chunks(legacy)) == snapshots.judge._json(legacy).encode()


def _failed_pool_runs(lab, monkeypatch):
    batches = ["pool-" + letter * 64 for letter in ("a", "c")]
    for batch in batches:
        private(lab.root / "paid/offers" / (batch + ".json"), {"id": batch, "payment_rule": snapshots.POOL_PAYMENT_RULE})
        lab.jobs[batch] = []
        for index in range(3):
            lab.add(batch, f"failure-{index}", status="failed")
    monkeypatch.setattr(snapshots, "load_experiment", lambda raw, *args, **kw: SimpleNamespace(batch_id=raw["id"]))
    return batches


def test_a_separate_pointer_reader_gets_every_absent_pointer_once_and_maps_each_result(lab, monkeypatch):
    batches = _failed_pool_runs(lab, monkeypatch)
    objects = SimpleNamespace(get_optional_bounded=lambda key, limit: pytest.fail("read in-process"))
    calls = []

    def pointer_reads(keys, fallback):
        calls.append(list(keys))
        return [sha256(key.encode()).hexdigest() for key in keys]

    snapshots.observe(lab.root, lab.out, SimpleNamespace(rpc=lab.rpc), objects, max_groups=0,
                      pointer_reads=pointer_reads)
    expected = [f"collection/{batch}/failure-{index}/{path}" for batch in batches for index in range(3)
                for path in ("interruption.json", "saved/quarantine.json")]
    assert len(calls) == 1 and sorted(calls[0]) == sorted(expected) and len(set(calls[0])) == len(expected)
    for batch in batches:
        for rid, member in lab.index()[batch]["P7-s1"]["members"].items():
            for name, path in (("interruption", "interruption.json"), ("quarantine", "saved/quarantine.json")):
                assert member[name] == sha256(f"collection/{batch}/{rid}/{path}".encode()).hexdigest()


def test_an_incomplete_pointer_read_publishes_nothing(lab, monkeypatch):
    batches = _failed_pool_runs(lab, monkeypatch)
    objects = SimpleNamespace(get_optional_bounded=lambda key, limit: None)
    db = SimpleNamespace(rpc=lab.rpc)
    snapshots.observe(lab.root, lab.out, db, objects, max_groups=0)
    before = (lab.out / "current.json").read_bytes()
    lab.add(batches[0], "failure-new", status="failed")
    with pytest.raises(ValueError, match="incomplete failed-run pointer reads"):
        snapshots.observe(lab.root, lab.out, db, objects, max_groups=0,
                          pointer_reads=lambda keys, fallback: fallback(keys)[:-1])
    assert (lab.out / "current.json").read_bytes() == before


def test_held_split_checks_read_members_in_order_and_stop_at_the_first_retry(lab, monkeypatch):
    """Each group's held split pointers are read in member order, stopping like the serial check did."""
    batch = "pool-" + "d" * 64
    raw = {"id": batch, "payment_rule": snapshots.POOL_PAYMENT_RULE}
    private(lab.root / "paid/offers" / (batch + ".json"), raw)
    lab.jobs[batch] = []
    cases = {"P7-s1": ("a", "b"), "P7-s2": ("c", "d"), "P7-s3": ("e", "f")}
    for case, rids in cases.items():
        for rid in rids:
            lab.add(batch, rid, case=case, status="failed")
    monkeypatch.setattr(snapshots, "load_experiment", lambda raw, *args, **kw: SimpleNamespace(batch_id=raw["id"]))
    final = {"interruption": "1" * 64, "quarantine": "2" * 64}
    db, absent = SimpleNamespace(rpc=lab.rpc), SimpleNamespace(get_optional_bounded=lambda key, limit: None)
    snapshots.observe(lab.root, lab.out, db, absent, max_groups=0)
    # Hold every failed run for a missing split in a settled, unqueued group.
    link = json.loads((lab.out / "current.json").read_bytes())["snapshot"]
    data = json.loads((lab.out / "snapshots" / (link + ".json")).read_bytes())
    groups = data["offers"][batch]
    for case, rids in cases.items():
        group = groups[case]
        group.pop("queued", None)
        for rid in rids:
            group["members"][rid].update(final)
        group["export_version"] = snapshots._group_export_version(raw, group["members"])
        group["held"] = dict.fromkeys(rids, "missing_verified_split")
    snapshots._save(lab.out, data)
    split = lambda rid, name: f"collection/{batch}/{rid}/saved/{name}"
    ready = {split(rid, name): b"pointer" for rid in ("a", "d") for name in ("split.json", "split-stamp.json")}
    ready[split("f", "split.json")] = b"pointer"  # only one of the two pointers
    failing = split("b", "split.json")  # after "a" is ready, the serial check never read it
    reads = []

    def get(key, limit):
        reads.append(key)
        if key == failing:
            raise RuntimeError("unreachable read")
        return ready.get(key)

    queued = []

    def capture(work, *_):
        queued.extend(work)
        yield from ()

    monkeypatch.setattr(snapshots, "_verified_groups", capture)
    snapshots.observe(lab.root, lab.out, db, SimpleNamespace(get_optional_bounded=get), max_groups=10)
    assert sorted(case for _, _, case in queued) == ["P7-s1", "P7-s2"]
    assert failing not in reads
    assert reads.count(split("c", "split.json")) == 1 and split("c", "split-stamp.json") not in reads
    assert reads.count(split("e", "split.json")) == 1 and reads.count(split("f", "split-stamp.json")) == 1
