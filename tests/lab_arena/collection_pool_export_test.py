"""Use actual repeated decisions and the original signed grant through the private exporter."""

from hashlib import sha256
import json
from zipfile import ZipFile

import pytest

from lab_arena import collection_judge as judge
from lab_arena.collection_experiment_export import write_dataset
from lab_arena.collection_pool_source import funded_source
from scripts.collection_export_snapshots import observe
from scripts.collection_review import write_new
from tests.lab_arena.collection_judge_test import PROMPT
from tests.lab_arena.collection_pool_worker_test import EXPERT, pool_fixture, pool_raw, scripts_for, simulation
from tests.lab_arena.collection_sales_evidence_test import OriginalReply


def test_pool_siblings_repeats_and_actual_counterfactual_export(pool_fixture, tmp_path, monkeypatch):
    # Training preferences require explicit zero reasoning usage from every reply.
    monkeypatch.setattr(OriginalReply, "reasoning_off", True)
    # Simulate the same deployed reader tree at both snapshot ticks.
    monkeypatch.setattr("scripts.collection_export_snapshots._reader_tree", lambda: "fixture-reader")
    env = pool_fixture
    raw = pool_raw()
    yes, no = scripts_for(env, "P9")
    spec = simulation(env, raw, [yes, no, yes, no])
    root = tmp_path / "private"
    offers = root / "paid" / "offers"
    offers.mkdir(parents=True)
    write_new(root / "prompt.json", PROMPT)
    write_new(offers / (spec.batch_id + ".json"), raw)
    output = tmp_path / "export"
    case = raw["cases"][0]["scenario_id"]

    def tick(prior=None):
        state = observe(root, output, env.db, env.objects, prior)
        index = json.loads((output / "snapshots" / (state["snapshot"] + ".json")).read_bytes())
        group = index["offers"][spec.batch_id][case]
        return state, output / spec.batch_id / group["file"]

    # All four calls were made. Delayed confirmation for just one holds its own row.
    student_job = env.jobs[-1]
    env.grants[student_job["job_id"]]["unresolved"] = 1
    prior, first = tick()
    assert (prior["released"], prior["pending"]) == (3, 1)
    original = first.read_bytes()
    env.grants[student_job["job_id"]]["unresolved"] = 0
    # A newly settled sibling needs native replay. The three unchanged,
    # already released rows still participate in the new archive's preferences.
    from lab_arena import collection_experiment
    calls = []
    replay = collection_experiment.pool_verified_result

    def counted(objects, job, spec):
        calls.append(job["job_id"])
        return replay(objects, job, spec)

    monkeypatch.setattr(collection_experiment, "pool_verified_result", counted)
    state, corpus = tick(prior)
    assert calls == [student_job["job_id"]]
    reference = tmp_path / "cold.zip"
    write_dataset(spec, env.db, env.objects, reference, full_trajectories=True,
                  only_jobs={j["job_id"] for j in env.jobs}, publish=False, prompt=PROMPT)
    with ZipFile(reference) as fresh, ZipFile(corpus) as incremental:
        assert fresh.namelist() == incremental.namelist()
        for name in fresh.namelist():
            assert fresh.read(name) == incremental.read(name)
    assert state["registered"] == state["released"] == 4 and state["pending"] == state["held"] == 0
    assert first != corpus and first.read_bytes() == original
    with ZipFile(corpus) as z:
        refs = [json.loads(s) for s in z.read("preferences.jsonl").splitlines()]
        assert len(refs) == 2
        for pair in refs:
            rows = []
            for side in ("chosen", "rejected"):
                ref = pair[side]
                encoded = z.read(ref["path"])
                assert ref["sha256"] == "sha256:" + sha256(encoded).hexdigest()
                row = json.loads(encoded)
                assert row["verified_complete"] and row["payment_eligible"]
                assert row["earned_target_microusd"] == (5 * row["miner_cost_microusd"] + 3) // 4
                assert row["label_turns"] and row["messages"] and any(m["role"] == "tool" for m in row["messages"])
                rows.append(row)
            good, bad = rows
            assert good["model_revision"] == bad["model_revision"] and good["repeat_group_id"] == bad["repeat_group_id"]
            assert good["experiment"]["repeat"] != bad["experiment"]["repeat"]
            assert good["verified_task_pass"] and bad["verified_task_pass"] is False

    from contextlib import ExitStack
    from scripts.collection_export_snapshots import _prior_source_free_rows
    packed = json.loads((output / "snapshots" / (state["snapshot"] + ".json")).read_bytes())
    prior_group = packed["offers"][spec.batch_id][case]
    members = prior_group["members"]
    changed_id = env.jobs[0]["job_id"]
    changed = {**members, changed_id: {**members[changed_id], "evidence_sha256": "0" * 64}}
    with ExitStack() as stack:
        assert _prior_source_free_rows(stack, corpus.parent, prior_group, members, "new-reader") is None
        prior_row = _prior_source_free_rows(stack, corpus.parent, prior_group, changed, "fixture-reader")
        assert prior_row(changed_id) is None
        assert prior_row(student_job["job_id"])["run_id"] == student_job["job_id"]
        corrupt = {**prior_group, "archive_sha256": "0" * 64}
        assert _prior_source_free_rows(stack, corpus.parent, corrupt, members, "fixture-reader") is None

    # Independently replay the signed student run and resume a different expert at its exact mistake.
    source = funded_source(env.db, env.objects, spec.batch_id, student_job["job_id"], PROMPT)
    source_hash = "sha256:" + judge.digest(source)
    write_new(env.inputs / (source_hash[7:] + ".json"), source)
    correction = pool_raw("P9", EXPERT, 1)
    correction.pop("successor_seeds")
    correction["arms"][0]["role"] = "continuation"
    correction["cases"][0]["source_sha256"] = source_hash
    resumed = simulation(env, correction, [yes[-2:]])
    out = tmp_path / "correction.zip"
    meta = write_dataset(resumed, env.db, env.objects, out, full_trajectories=True, prompt=PROMPT)
    assert meta["correction_pairs"] == meta["trajectory_rows"] == 1
    rid = env.jobs[-1]["job_id"]
    with ZipFile(out) as z:
        pair = json.loads(z.read(f"pairs/{rid}.jsonl"))
        assert pair["context"] == source["checkpoint"]["messages"] and pair["rejected"] == source["rejected"]
        assert pair["chosen"] != pair["rejected"] and pair["final_turn_retained"]
        assert pair["expert_model"] != pair["student_model"]

    # Impose a source-only historical hold after native and financial verification.
    # The verified continuation is kept in diagnostics and cannot supervise a new arm.
    from lab_arena import collection_experiment_export as exporter
    from lab_arena.collection_training_eligibility import DESK_CONFLICT

    seen = []
    def source_only(program, scenario):
        seen.append(scenario)
        return DESK_CONFLICT if len(seen) == 2 else None

    monkeypatch.setattr(exporter, "training_exclusion", source_only)
    diag = tmp_path / "diagnostic.zip"
    held_meta = write_dataset(resumed, env.db, env.objects, diag, full_trajectories=True, prompt=PROMPT)
    assert seen == [case, case]
    assert held_meta["diagnostic_correction_pairs"] == 1 and held_meta.get("correction_pairs", 0) == 0
    with ZipFile(diag) as z, ZipFile(out) as trusted:
        assert f"pairs/{rid}.jsonl" not in z.namelist()
        assert z.read(f"diagnostics/pairs/{rid}.jsonl") == trusted.read(f"pairs/{rid}.jsonl")
        row = json.loads(z.read(f"trajectories/{rid}.jsonl"))
        prior = json.loads(trusted.read(f"trajectories/{rid}.jsonl"))
        assert row == {**prior, "training_exclusion": DESK_CONFLICT, "no_loss_turns": prior["label_turns"]}
    seen.clear()
    with pytest.raises(ValueError, match="eligible|accepted|row|correction|positive"):
        write_dataset(resumed, env.db, env.objects, tmp_path / "no-train.zip", corrections_only=True, prompt=PROMPT)
    assert not (tmp_path / "no-train.zip").exists()


def test_interrupted_pool_prefix_exports_before_its_final_bill(pool_fixture, tmp_path, monkeypatch):
    env = pool_fixture
    raw = pool_raw(repeats=2)
    actions, _ = scripts_for(env, "P9")
    spec = simulation(env, raw, [actions])
    original_call = OriginalReply.model_call

    def disconnect(self, request, params):
        if request == "generate-2":
            raise ConnectionError("provider unavailable")
        return original_call(self, request, params)

    monkeypatch.setattr(OriginalReply, "model_call", disconnect)
    with pytest.raises(RuntimeError, match="experiment interrupted"):
        simulation(env, raw, [actions])
    failed = env.jobs[-1]
    assert failed["status"] == "failed"
    rid = failed["job_id"]
    grant = env.grants[rid]
    grant["unresolved"] = 1
    grant["miner_cost_microusd"] = 10
    grant["generator_calls"] = 1

    root = tmp_path / "private"
    offers = root / "paid" / "offers"
    offers.mkdir(parents=True)
    write_new(root / "prompt.json", PROMPT)
    write_new(offers / (spec.batch_id + ".json"), raw)
    output = tmp_path / "exports"
    case = raw["cases"][0]["scenario_id"]

    def tick(prior=None):
        state = observe(root, output, env.db, env.objects, prior)
        index = json.loads((output / "snapshots" / (state["snapshot"] + ".json")).read_bytes())
        group = index["offers"][spec.batch_id][case]
        assert rid in group["released"]
        path = output / spec.batch_id / group["file"]
        with ZipFile(path) as z:
            row = json.loads(z.read(f"trajectories/{rid}.jsonl"))
            assert not any(name.startswith("pairs/") or name == "preferences.jsonl" for name in z.namelist())
        assert group["members"][rid]["job_status"] == "failed"
        assert row["partial"] and row["verified_task_pass"] is None and not row["verified_complete"]
        assert row["payment_eligible"] is False and row["earned_target_microusd"] == 0
        assert set(row["label_turns"]) == set(row["no_loss_turns"])
        assert row["no_loss_turns"] == [i for i, m in enumerate(row["messages"]) if m["role"] == "assistant"]
        assert any(m.get("reasoning") for m in row["messages"]) and any(m["role"] == "tool" for m in row["messages"])
        return state, path, row

    # A failed execution can finish writing the split pointers after its first
    # export. Replaying siblings while either pointer is absent cannot release it.
    from scripts import collection_export_snapshots as snapshots
    original_get = env.objects.get_optional_bounded
    saved = f"collection/{spec.batch_id}/{rid}/saved/"
    absent = {saved + "split.json", saved + "split-stamp.json"}

    corrupt = set()

    def read_available(key, limit):
        if key in corrupt:
            return b"{}"
        return None if key in absent else original_get(key, limit)

    with monkeypatch.context() as late:
        late.setattr(env.objects, "get_optional_bounded", read_available)
        initial = observe(root, output, env.db, env.objects)
        assert initial["held"] == 1
        original_pack = snapshots._pack
        late.setattr(snapshots, "_pack", lambda *a, **k: pytest.fail("replayed without partition evidence"))
        assert observe(root, output, env.db, env.objects, initial)["snapshot"] == initial["snapshot"]
        absent.remove(saved + "split.json")
        assert observe(root, output, env.db, env.objects, initial)["snapshot"] == initial["snapshot"]
        absent.clear()
        late.setattr(snapshots, "_pack", original_pack)
        corrupt.add(saved + "split-stamp.json")
        damaged = observe(root, output, env.db, env.objects, initial)
        assert damaged["held"] == 1 and damaged["released"] == 1
        corrupt.clear()
        before, old, partial = tick(damaged)
    prior_bytes = old.read_bytes()
    from scripts import collection_export_snapshots as snapshots

    # A pre-upgrade index cannot bind the interruption or rule out a late
    # quarantine. Keep the old bytes intact but hide the group's current link.
    def old_index_without_pointers(state):
        data = json.loads((output / "snapshots" / (state["snapshot"] + ".json")).read_bytes())
        member = data["offers"][spec.batch_id][case]["members"][rid]
        member.pop("interruption")
        member.pop("quarantine")
        snapshots._save(output, data)

    old_index_without_pointers(before)
    backfill = observe(root, output, env.db, env.objects, before, max_groups=0)
    data = json.loads((output / "snapshots" / (backfill["snapshot"] + ".json")).read_bytes())
    queued = data["offers"][spec.batch_id][case]
    assert queued["queued"] and not queued.get("file") and not queued.get("released")
    assert old.read_bytes() == prior_bytes
    before, old, partial = tick(backfill)

    def unexpected_pack(*args, **kwargs):
        pytest.fail("unchanged immutable partial triggered a full archive rebuild")

    with monkeypatch.context() as patch:
        patch.setattr(snapshots, "_pack", unexpected_pack)
        repeated = observe(root, output, env.db, env.objects, {**before, "pass": 3})
        assert repeated["snapshot"] == before["snapshot"]

    assert partial["billing_status"] == "pending" and partial["unresolved_miner_calls"] == 1
    assert partial["miner_cost_microusd"] is None and partial["settled_miner_cost_microusd"] == 10
    with ZipFile(old) as archive:
        meta = json.loads(archive.read("metadata.json"))
        assert meta["unknown_miner_bills"] == 1 and meta["settled_miner_cost_microusd"] >= 10
        assert meta["miner_cost_microusd"] is None and meta["cost_per_kept_row_microusd"] is None
    # Resolving one of multiple open reservations can change the known bill
    # while the job remains partial_billing_pending. Refresh that revision too.
    grant["unresolved"] = 2
    waiting, two_open, two = tick(before)
    assert two["unresolved_miner_calls"] == 2 and two_open != old
    grant["unresolved"] = 1
    grant["miner_cost_microusd"] = 11
    waiting, one_open, one = tick(waiting)
    assert one["settled_miner_cost_microusd"] == 11 and one_open not in (old, two_open)
    grant["unresolved"] = 0
    grant["miner_cost_microusd"] = 12
    after, updated, settled = tick(waiting)
    assert before["snapshot"] != after["snapshot"] and updated != old and old.read_bytes() == prior_bytes
    assert settled["miner_cost_microusd"] == 12 and "unresolved_miner_calls" not in settled
    assert partial["messages"] == settled["messages"]

    # A signed grant alone cannot authorize invented provider output.
    read_original = env.objects.get_bounded

    def missing_wire(key, maximum):
        if key.startswith(f"collection/{spec.batch_id}/{rid}/wire-generate-1-"):
            raise FileNotFoundError(key)
        return read_original(key, maximum)

    monkeypatch.setattr(env.objects, "get_bounded", missing_wire)
    # Each billing change forces a fresh export. Only the first has a verified local copy.
    grant["unresolved"] = 2
    warm, _, cached = tick(after)
    assert cached["messages"] == partial["messages"]
    (tmp_path / "export-object-cache").rename(tmp_path / "evicted-cache")
    grant["unresolved"] = 1
    damaged = observe(root, output, env.db, env.objects, warm)
    snapshot = json.loads((output / "snapshots" / (damaged["snapshot"] + ".json")).read_bytes())
    group = snapshot["offers"][spec.batch_id][case]
    assert rid not in group["released"] and group["held"][rid] == "missing_artifact"

    # A missing upstream object can return without any change to ledger or pointers.
    monkeypatch.setattr(env.objects, "get_bounded", read_original)
    healthy = observe(root, output, env.db, env.objects, {**damaged, "pass": 3})
    assert healthy["released"] == 2 and healthy["held"] == 0

    # An unsealed crash can gain further journal bytes. Keep retrying it.
    read_optional = env.objects.get_optional_bounded
    def no_interruption(key, maximum):
        if key == f"collection/{spec.batch_id}/{rid}/interruption.json":
            return None
        return read_optional(key, maximum)
    with monkeypatch.context() as patch:
        patch.setattr(env.objects, "get_optional_bounded", no_interruption)
        # Start without a verified write-once pointer. It cannot disappear once observed.
        old_index_without_pointers(healthy)
        unsealed = observe(root, output, env.db, env.objects, healthy)
        attempted = []
        rebuild = snapshots._pack
        def counted(*args):
            attempted.append(args[5])
            return rebuild(*args)
        patch.setattr(snapshots, "_pack", counted)
        observe(root, output, env.db, env.objects, {**unsealed, "pass": 3})
        assert attempted == [case]

    # A later privacy marker changes the group's input even when its bill is static.
    from lab_arena.collection_journal import WorkflowJournal
    old_index_without_pointers(healthy)
    WorkflowJournal(env.objects, spec.batch_id, rid).save("quarantine", {"run_id": rid, "stage": "private"})
    waiting = observe(root, output, env.db, env.objects, healthy, max_groups=0)
    data = json.loads((output / "snapshots" / (waiting["snapshot"] + ".json")).read_bytes())
    assert not data["offers"][spec.batch_id][case].get("file")
    stopped = observe(root, output, env.db, env.objects, waiting)
    snapshot = json.loads((output / "snapshots" / (stopped["snapshot"] + ".json")).read_bytes())
    group = snapshot["offers"][spec.batch_id][case]
    assert group["held"] == {rid: "quarantine"} and group["released"] == [env.jobs[0]["job_id"]]
    with ZipFile(output / spec.batch_id / group["file"]) as z:
        assert json.loads(z.read(f"trajectories/{rid}.jsonl"))["messages"] == []
    with monkeypatch.context() as patch:
        patch.setattr(snapshots, "_pack", unexpected_pack)
        repeat = observe(root, output, env.db, env.objects, {**stopped, "pass": 3})
        assert repeat["snapshot"] == stopped["snapshot"] and old.read_bytes() == prior_bytes

def test_assignment_pins_rate_replays_archives_and_preserves_original_grant(pool_fixture, tmp_path):
    from lab_arena import collection_experiment as experiments, contracts
    from lab_arena.collection_intake import SCOPE, scope_id
    from lab_arena.collection_pool import POOL_TERMS_BY_RATE, POOL_TERMS_HASH

    e = pool_fixture
    cash150 = POOL_TERMS_BY_RATE[15000][1]
    assert POOL_TERMS_HASH == "sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1"
    raw = pool_raw(repeats=4)
    good, bad = scripts_for(e, "P9")
    old = simulation(e, raw, [good])
    legacy = e.jobs[0]
    def export(name, ids=None):
        path = tmp_path / (name + ".zip")
        metadata = write_dataset(old, e.db, e.objects, path, full_trajectories=True, only_jobs=ids, prompt=PROMPT)
        with ZipFile(path) as archive:
            rows = {j["job_id"]:archive.read("trajectories/" + j["job_id"] + ".jsonl")
                    for j in e.jobs if ids is None or j["job_id"] in ids}
        return metadata["dataset_sha256"], rows

    old_digest, original = export("before")
    e.assignment_rate = 15000
    assert simulation(e, raw, [bad]).batch_id == old.batch_id
    e.consent = contracts.build_signed_request(
        scope=SCOPE["register"], round_id=scope_id("live"), hotkey=e.key.ss58_address,
        body={**e.consent["body"], "terms_sha256":cash150}, timestamp=2, sign_message=lambda m:e.key.sign(m).hex(),
    )
    simulation(e, raw, [good, bad])
    assert export("after", {legacy["job_id"]}) == (old_digest, original)
    _, encoded = export("mixed")
    for i, job in enumerate(e.jobs):
        _, proof = experiments.pool_verified_result(e.objects, job, old)
        row = json.loads(encoded[job["job_id"]])
        expected = (5 * proof["cost_microusd"] + 3) // 4 if i == 0 else (3 * proof["cost_microusd"] + 1) // 2
        assert row["payment_eligible"] and row["verified_task_pass"] is (i in (0, 2))
        assert row["terms_sha256"] == (POOL_TERMS_HASH if i < 2 else cash150)
        assert row["earned_target_microusd"] == expected == job["price_microusd"]
        if i:
            assert proof["reward_rate_bps"] == row["reward_rate_bps"] == 15000
            assert proof["earned_target_microusd"] == expected
        else:
            assert "reward_rate_bps" not in proof and "reward_rate_bps" not in row
    job = e.jobs[-1]
    original_price = job["price_microusd"]
    for changes in ({"price_microusd":original_price-1},{"reward_rate_bps":12500},{"reward_rate_bps":None},
                    {"reward_rate_bps":True},{"reward_rate_bps":14999}):
        with pytest.raises(ValueError):
            experiments.pool_verified_result(e.objects, {**job, **changes}, old)
    job["reward_rate_bps"] = 12500
    with pytest.raises(ValueError, match="below its signed standing terms"):
        export("downgraded", {job["job_id"]})
    # The old data-use manifest remains fixed even when the gateway signs new grants.
    with pytest.raises(ValueError):
        experiments.load_experiment({**raw,"terms_sha256":cash150}, PROMPT)

@pytest.mark.parametrize("cost,original,uplift", [(0,0,0),(1,2,2),(2,3,3),(3,4,5),(5,7,8),(11,14,17)])
def test_rates_round_up_once_per_job(cost, original, uplift):
    from lab_arena.collection_pool import pool_target_microusd

    assert pool_target_microusd({}, cost) == pool_target_microusd({"reward_rate_bps":12500}, cost) == original
    assert pool_target_microusd({"reward_rate_bps":15000}, cost) == uplift


def test_unknown_assignment_rate_cannot_dispatch_a_generation(pool_fixture):
    env = pool_fixture
    env.assignment_rate = 14999
    good, _ = scripts_for(env, "P9")
    with pytest.raises(RuntimeError, match="experiment interrupted"):
        simulation(env, pool_raw(repeats=1), [good])
    assert env.jobs[0]["status"] == "failed" and env.jobs[0]["price_microusd"] == 0
    assert env.run_costs == {}


def test_replayed_stamp_ref_keeps_original_partition(pool_fixture, tmp_path):
    from lab_arena.collection_workflow import read_artifact, store_artifact

    env = pool_fixture
    yes, _ = scripts_for(env, "P9")
    spec = simulation(env, pool_raw(repeats=1), [yes])
    row = env.jobs[0]
    batch, rid = spec.batch_id, row["job_id"]
    manifest = read_artifact(env.objects, batch, rid, "manifest", {"sha256":row["artifact_sha256"]}, 8<<20)
    stamp = manifest["split_stamp"]
    ref = store_artifact(env.objects,batch,rid,"split-stamp",stamp)
    manifest["split_stamp"] = ref
    row["artifact_sha256"] = store_artifact(env.objects,batch,rid,"manifest",manifest)["sha256"]
    dest=tmp_path/"replayed.zip"
    write_dataset(spec,env.db,env.objects,dest,full_trajectories=True,only_jobs={rid},publish=False,prompt=PROMPT)
    with ZipFile(dest) as z:
        released=json.loads(z.read(f"trajectories/{rid}.jsonl"))
        assert released["split"]==stamp and released["verified_complete"]
    manifest["split_stamp"] = {**ref, "key": "collection/other-run/split-stamp.json"}
    row["artifact_sha256"] = store_artifact(env.objects,batch,rid,"manifest",manifest)["sha256"]
    with pytest.raises(ValueError,match="cross-run"):
        write_dataset(spec,env.db,env.objects,tmp_path/"bad.zip",full_trajectories=True,only_jobs={rid},publish=False,prompt=PROMPT)


def test_export_reuses_only_unchanged_signed_parent_and_rechecks_source_holds(pool_fixture, monkeypatch):
    from copy import deepcopy
    from lab_arena import collection_experiment, collection_pool_source

    env = pool_fixture
    good, bad = scripts_for(env, "P9")
    spec = simulation(env, pool_raw(repeats=2), [good, bad])
    job = env.jobs[-1]
    source = funded_source(env.db, env.objects, spec.batch_id, job["job_id"], PROMPT)
    original = collection_experiment.pool_verified_result
    visits = []

    def replay(*args, **kwargs):
        visits.append(args[1]["job_id"])
        return original(*args, **kwargs)

    monkeypatch.setattr(collection_experiment, "pool_verified_result", replay)
    checked = {}
    def verify(student):
        collection_pool_source.verify_funded_source(env.db, env.objects, student, PROMPT, replay_cache=checked)

    verify(source)
    verify(deepcopy(source))
    assert visits == [job["job_id"]]
    altered = deepcopy(source)
    altered["failure"]["turn"] += 1
    with pytest.raises(ValueError, match="differs from its original"):
        verify(altered)
    grant = env.grants[job["job_id"]]
    grant["unresolved"] = 1
    with pytest.raises(ValueError, match="unconfirmed|evidence differs"):
        verify(source)
    grant["unresolved"] = 0
    env.objects.put(f"collection/{spec.batch_id}/{job['job_id']}/saved/quarantine.json", b"{}")
    with pytest.raises(ValueError, match="quarantined"):
        verify(source)
    assert visits == [job["job_id"]]


@pytest.mark.parametrize("reasoning_off", [True, False])
def test_two_exported_continuations_check_the_same_native_parent_once(pool_fixture, tmp_path, monkeypatch, reasoning_off):
    from lab_arena import collection_experiment

    env = pool_fixture
    good, bad = scripts_for(env, "P9")
    initial = simulation(env, pool_raw(repeats=2), [good, bad])
    original_id = env.jobs[-1]["job_id"]
    source = funded_source(env.db, env.objects, initial.batch_id, original_id, PROMPT)
    digest = "sha256:" + judge.digest(source)
    write_new(env.inputs / (digest[7:] + ".json"), source)
    continuation = pool_raw("P9", EXPERT, 2)
    continuation.pop("successor_seeds")
    continuation["arms"][0]["role"] = "continuation"
    continuation["cases"][0]["source_sha256"] = digest
    monkeypatch.setattr(OriginalReply, "reasoning_off", reasoning_off)
    spec = simulation(env, continuation, [good[-2:], good[-2:]])
    original = collection_experiment.pool_verified_result
    replayed = []

    def count(*args, **kwargs):
        replayed.append(args[1]["job_id"])
        return original(*args, **kwargs)

    monkeypatch.setattr(collection_experiment, "pool_verified_result", count)
    result = write_dataset(spec, env.db, env.objects, tmp_path / "siblings.zip", full_trajectories=True, prompt=PROMPT)
    if reasoning_off:
        assert result["correction_pairs"] == result["trajectory_rows"] == 2
        assert not result.get("diagnostic_correction_pairs")
    else:
        assert result["diagnostic_correction_pairs"] == result["trajectory_rows"] == 2
        assert not result.get("correction_pairs")
    assert replayed.count(original_id) == 1
    assert len(replayed) == 3
