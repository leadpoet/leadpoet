"""Production compiler, real pinned producer/harness, native verifier and private release path."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile
import json, os
import pytest

from lab_arena import collection_programs as v3, collection_experiment as xp
from lab_arena.collection_experiment_export import write_dataset
from scripts.collection_program_schedule import _pack, compile_program
from scripts.collection_review import write_new
from tests.lab_arena.collection_pool_worker_test import pool_fixture, simulation
from tests.lab_arena.collection_judge_test import PROMPT
from tests.lab_arena.collection_sales_evidence_test import OriginalReply
from lab_arena.collection_broker import CollectionBroker


@pytest.mark.parametrize("pool_fixture", ["v3"], indirect=True)
@pytest.mark.parametrize("family", ("P7", "P8", "P9", "P10"))
@pytest.mark.parametrize("band", (1, 2, 3))
def test_all_funded_variants_replay_from_native_wires(
    pool_fixture, tmp_path, family, band
):
    env = pool_fixture
    case = f"{family}-s{band*v3.BAND}"
    models = v3.TEACHERS if band == 1 else (v3.CLOSE, v3.FAR)
    raw = _pack(
        v3.program("C1" if band == 1 else "C2", family, v3.VARIANTS[band]),
        [{"scenario_id": case}],
        models,
        dict.fromkeys(models, 100000),
    )
    producer = env.sources[1]
    task = producer.build(family, band * v3.BAND)
    ref = producer.perfect(task)
    actions = (
        list(ref["calls"])
        + [
            ("write_file", {"path": k, "content": v})
            for k, v in ref.get("files", {}).items()
        ]
        + [ref["answer"]]
    )
    spec = simulation(env, raw, [actions])
    (job,) = env.jobs
    _, native = xp.pool_verified_result(env.objects, job, spec)
    assert native["task_pass"] and native["eligible"]
    out = tmp_path / "data.zip"
    m = write_dataset(
        spec, env.db, env.objects, out, full_trajectories=True, prompt=PROMPT
    )
    with ZipFile(out) as z:
        row = json.loads(z.read("trajectories/" + job["job_id"] + ".jsonl"))
        assert (
            row["experiment"]["program"] == raw["program"]
            and row["experiment"]["ordinal"] == row["experiment"]["case_pattern"] == 0
        )
        assert (
            row["verified_task_pass"]
            and row["label_turns"]
            and m["trajectory_rows"] == 1
        )
        if family == "P8":
            assert row["sales_evidence"]["opened_sources"]


@pytest.mark.parametrize("pool_fixture", ["v3"], indirect=True)
@pytest.mark.parametrize("family", ["P8"])
def test_small_correction_replays_mini_checkpoint_and_exports_verified_pair(pool_fixture, family, tmp_path, monkeypatch):
    from lab_arena.collection_pool_source import funded_source
    from tests.lab_arena.collection_sales_evidence_test import script, bad_write

    env = pool_fixture
    parent = _pack(v3.program("C3", family, "base"), [{"scenario_id": f"P8-s{v3.BAND}"}],
                   (v3.INKLING_STUDENT,), {v3.INKLING_STUDENT: 15000})
    _, ref, correct = script(env.sources[1], seed=v3.BAND)
    failed = correct[:-2] + [bad_write(ref), correct[-1]]
    original = simulation(env, parent, [failed])
    # A legacy cached Mini row might predate privacy markers. Always re-read
    # the authenticated student manifest before projecting training eligibility.
    write_dataset(original, env.db, env.objects, tmp_path / "student.zip",
                  full_trajectories=True, publish=False, prompt=PROMPT,
                  only_jobs={env.jobs[0]["job_id"]},
                  _prior_source_free_row=lambda _: pytest.fail("student cache reused"))
    error = funded_source(env.db, env.objects, original.batch_id, env.jobs[0]["job_id"],
                          PROMPT, classify_grounding=True)
    case = v3.source_case(error)
    write_new(env.inputs / (case["source_sha256"][7:] + ".json"), error)
    raw = _pack(v3.program("C4", family, "base", source_kind="funded_failure"), [case],
                v3.SMALL_C4_PAIR, dict.fromkeys(v3.SMALL_C4_PAIR, 25000))
    # Replay the actual frozen runner messages through the production serializer.
    # The fixture normally replaces that broker with a scripted model.
    from tests.lab_arena.collection_small_teacher_test import catalog
    from lab_arena.collection_prices import endpoint_prices
    from lead_order_vault.provider_inference import training_chat

    turns = []
    original_call = OriginalReply.model_call

    def capture(self, request, params):
        turns.append((request, deepcopy(params)))
        return original_call(self, request, params)

    monkeypatch.setattr(OriginalReply, "model_call", capture)
    monkeypatch.setattr(OriginalReply, "reasoning_off", True)
    recovery = simulation(env, raw, [correct[-2:]])
    tariff = endpoint_prices(recovery.routes, models=[v3.INKLING_SMALL], open_url=catalog())
    adapter = CollectionBroker(None, None, None, env.jobs[-1], tariff, objects=None, routes=recovery.routes)
    validated = []

    def validate(request, provider, url, wire, reserve, **kwargs):
        validated.append(training_chat(wire, request))
        return {"choices": [{"message": {"content": "ok"}}]}

    adapter._call = validate
    for request, params in turns:
        adapter.model_call(request, params)
    assert len(validated) == 2
    assert env.jobs[-1]["model"] == v3.INKLING_SMALL
    output = tmp_path / "correction.zip"
    result = write_dataset(recovery, env.db, env.objects, output, full_trajectories=True, prompt=PROMPT)
    assert result["correction_pairs"] == 1
    with ZipFile(output) as archive:
        pair = json.loads(archive.read("pairs/" + env.jobs[-1]["job_id"] + ".jsonl"))
        assert pair["student_model"] == v3.INKLING_STUDENT
        assert pair["step_checks"]["same_pre_state"] is True


def test_small_teacher_screen_owns_only_one_fresh_mini_source(tmp_path):
    agent = os.getenv("COLLECTION_TEST_AGENT_REPO")
    poet = os.getenv("COLLECTION_TEST_POET_REPO")
    if not agent or not poet:
        pytest.skip("pinned producer checkout unavailable")
    prompt = tmp_path / "prompt.json"
    write_new(prompt, PROMPT)
    args = SimpleNamespace(
        champion_repo=agent, poet_repo=poet, prompt=prompt, directory=tmp_path / "offers",
        inputs=tmp_path / "inputs", student_bundle=None, exports=None, environment_file=None,
        collection="C3", family=["P8"], start_pack=0, pack_count=1, cap_for=[],
        recommended_caps=True, student_model=v3.INKLING_STUDENT, ordinal_start=600,
        ordinal_count=1, followups=True, c4_teachers=",".join(v3.SMALL_C4_PAIR),
    )
    for changes in ({"family": ["P9"]}, {"ordinal_count": 2}, {"all_variants": True},
                    {"followups": False}, {"student_model": v3.QWEN_STUDENT}, {"c4_teachers": "fast"}):
        with pytest.raises(ValueError, match="Paired follow-ups"):
            compile_program(SimpleNamespace(**{**vars(args), **changes}))
    (item,) = compile_program(args)
    assert item["slots"] == 8 and item["max_microusd"] == 120000
    manifest = json.loads((args.directory / (item["batch"] + ".json")).read_bytes())
    assert manifest["followups"] == {"C4": list(v3.SMALL_C4_PAIR)}
    assert manifest["cases"] == [{"scenario_id": "P8-s10000600"}]
    assert compile_program(args) == [item]
    normal = dict(manifest, followups=["C4"])
    assert xp.load_experiment(normal, PROMPT).batch_id != item["batch"]
    with pytest.raises(ValueError, match="equivalent funded slot"):
        compile_program(SimpleNamespace(**{**vars(args), "c4_teachers": None}))


def test_finite_compiler_balances_cases_and_resumes_original_canary(tmp_path):
    agent = os.getenv("COLLECTION_TEST_AGENT_REPO")
    poet = os.getenv("COLLECTION_TEST_POET_REPO")
    if not agent or not poet:
        pytest.skip("pinned producer checkout unavailable")
    prompt = tmp_path / "prompt.json"
    write_new(prompt, PROMPT)
    d = tmp_path / "offers"
    i = tmp_path / "inputs"
    args = SimpleNamespace(
        champion_repo=agent,
        poet_repo=poet,
        prompt=prompt,
        directory=d,
        inputs=i,
        student_bundle=None,
        exports=None,
        environment_file=None,
        collection="C1",
        family=["P9"],
        start_pack=0,
        pack_count=1,
        cap_microusd=95000,
        cap_for=["deepseek/deepseek-v4.1-flash-1017=20000"],
    )
    (canary,) = compile_program(args)
    assert canary["slots"] == 24
    args.pack_count = None
    full = compile_program(args)
    assert (
        full[0] == canary and len(full) == 9 and sum(g["slots"] for g in full) == 4800
    )
    args.collection = "C2"
    variants = compile_program(args)
    assert sum(g["slots"] for g in variants) == 1600
    packs = [json.loads(p.read_bytes()) for p in d.glob("*.json")]
    by = {}
    for p in packs:
        v = p["program"]["variant"]
        by.setdefault(v, []).extend(
            v3.identity(c["scenario_id"])[2] for c in p["cases"]
        )
        if v == "base":
            assert (
                next(a for a in p["arms"] if "flash" in a["model"])["budget_microusd"]
                == 20000
            )
    assert sorted(by["base"]) == list(range(200)) and sorted(by["brief"]) == sorted(
        by["review"]
    ) == list(range(0, 200, 2))
    args.collection = "C1"
    args.cap_microusd += 1
    with pytest.raises(ValueError, match="equivalent funded slot"):
        compile_program(args)
    raw = packs[0]
    bad = deepcopy(raw)
    bad["cases"][0]["scenario_id"] = "P9-s40000000"
    with pytest.raises(ValueError):
        xp.load_experiment(bad, PROMPT)
    with pytest.raises(ValueError, match="exact untuned"):
        v3.hosted_student_route()

    args.pack_count = 1
    args.mistral_budget_fallback = True
    args.collection = "pilot-wedge"
    with pytest.raises(ValueError, match="matched C1/C2 Mistral"):
        compile_program(args)
    args.collection = "C2"
    with pytest.raises(ValueError, match="Mistral draw|matched C1/C2 Mistral"):
        compile_program(args)
    args.teacher_cohort = "remaining"
    (fresh,) = compile_program(args)
    assert compile_program(args) == [fresh]
    saved = json.loads((d / (fresh["batch"] + ".json")).read_bytes())
    assert next(a for a in saved["arms"] if a["model"] == v3.MISTRAL_LARGE)["budget_retry_tokens"] == 6144
    args.start_pack = 1000
    with pytest.raises(ValueError, match="Mistral draw|matched C1/C2 Mistral"):
        compile_program(args)


@pytest.mark.parametrize("pool_fixture", ["v3"], indirect=True)
def test_signed_student_pass_failure_import_and_bulk_correction(
    tmp_path, monkeypatch, pool_fixture
):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from lab_arena.collection_checkpoint import prepare_student_source
    from lab_arena.collection_node_runs import node_registry, verified_node_runs
    from lab_arena.collection_workflow import workflow_sources
    from scripts.collection_program_sources import sign_nodes

    agent = os.getenv("COLLECTION_TEST_AGENT_REPO")
    poet = os.getenv("COLLECTION_TEST_POET_REPO")
    if not agent or not poet:
        pytest.skip("pinned checkout unavailable")
    private = Ed25519PrivateKey.generate()
    pk = tmp_path / "node.pem"
    pub = tmp_path / "trusted.pem"
    pk.write_bytes(
        private.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    pk.chmod(0o600)
    pub.write_bytes(
        private.public_key().public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )
    )
    monkeypatch.setenv("LAB_ARENA_COLLECTION_TRAINER_PUBLIC_KEY_FILE", str(pub))
    inputs = []
    rev = v3.sandbox("P9")["builder"]
    with workflow_sources(agent, poet, corrections=True, builder_revision=rev) as (
        h,
        b,
    ):
        t = b.build("P9", 10000000)
        good = b.perfect(t)
        wrong = deepcopy(good)
        for item in wrong["calls"][-1][1]["plan"]:
            item["disposition"] = "release"
        for rep, plan in enumerate((good, wrong, wrong)):
            finish_reason = "length" if rep == 2 else "stop"
            folder = tmp_path / f"run-{rep}"
            b.branch.fake_source(folder, ("P9", 10000000, b.PLAIN), t, plan)
            _, tools = b.branch.fresh(t, tmp_path / f"initial-{rep}")
            lines = list(
                map(json.loads, (folder / "transcript.jsonl").read_text().splitlines())
            )
            lines[-1]["finish_reason"] = finish_reason
            lines[0]["content"] = b.branch.run_any.SYSTEM.format(
                names=", ".join(t["function"]["name"] for t in tools),
                today=b.branch.run_any.TODAY_TEXT,
            )
            (folder / "transcript.jsonl").write_text(
                "".join(json.dumps(v) + "\n" for v in lines)
            )
            meta = json.loads((folder / "meta.json").read_bytes())
            meta.update(
                model="Qwen/Qwen3.5-4B", local=True, run=rep, last_finish_reason=finish_reason,
                temperature=0.7, max_tokens=8192,
                request_extra={"seed": rep, "chat_template_kwargs": {"enable_thinking": True},
                               **({"reasoning_effort": "high"} if rep == 1 else {})}
            )
            (folder / "meta.json").write_text(json.dumps(meta))
            inputs.append(
                dict(
                    folder=folder.name,
                    producer_run_id=f"node-{rep}",
                    student_model=meta["model"],
                    model_revision=v3.STUDENT_REVISION,
                    repeat=rep,
                )
            )
    idx = tmp_path / "index.json"
    write_new(idx, inputs)
    bundle = tmp_path / "signed"
    prompt = tmp_path / "prompt.json"
    write_new(prompt, PROMPT)
    signed = sign_nodes(
        SimpleNamespace(
            runs=idx,
            family="P9",
            producer="poet-node",
            private_key=pk,
            output=bundle,
            champion_repo=agent,
            poet_repo=poet,
        )
    )
    assert signed["runs"] == 3 and signed["correction_sources"] == 1
    assert node_registry(bundle, pub) == ("P9", v3._hash(v3.sandbox("P9")))
    with workflow_sources(agent, poet, corrections=True, builder_revision=rev) as (
        h,
        b,
    ):
        rows = sorted(
            verified_node_runs(bundle, harness=h, builders=b, public_key=pub),
            key=lambda r: r["run_id"],
        )
        assert (
            [r["verified_task_pass"] for r in rows] == [True, False, None]
            and rows[1]["source_sha256"]
            and rows[1]["first_failed_check"]
        )
        assert rows[1]["state_history"]["states"] and rows[0]["model"] == v3.STUDENT
        from scripts import freeze_sales_sandbox as freeze
        prepared = list(freeze.signed_students([bundle], h, b, pub))
        facts = [freeze.observation(r, 256, node=True) for r, _ in prepared]
        assert len({o.run for o in facts}) == 3
        exact = {row["run_id"]: row for row, _ in prepared}
        default, high, repeated = (exact["node-" + str(i)] for i in range(3))
        assert default["experiment"]["reasoning_effort"] == "unspecified"
        assert high["experiment"]["reasoning_effort"] == "high"
        assert default["native_decoding"] == repeated["native_decoding"]
        assert default["native_decoding"]["max_tokens"] == 8192
        assert default["native_decoding"]["temperature"] == 0.7
        assert default["native_decoding"]["enable_thinking"] is True
        assert default["repeat_group_id"] == repeated["repeat_group_id"]
        assert default["repeat_group_id"] != high["repeat_group_id"]
        protocol = freeze.student_protocol(default)
        assert protocol == freeze.student_protocol(repeated)
        assert protocol != freeze.student_protocol(dict(default, producer="another-node"))
        assert protocol != freeze.student_protocol(dict(
            default, native_decoding=dict(default["native_decoding"], max_tokens=1024)
        ))

        truncated = next(r for r, _ in prepared if r["run_id"] == "node-2")
        assert truncated["source_sha256"] is None and truncated["partial"]
        assert truncated["label_turns"] == truncated["no_loss_turns"]
        with pytest.raises(ValueError, match="incomplete"):
            prepare_student_source(h, b, tmp_path / "run-2", model="Qwen/Qwen3.5-4B")
        assert {o.passed for o in facts} == {False, True, None}
        assert {o.collection for o in facts} == {"C3"}
        assert all(o.origin == "verified_node" and o.role == "student" for o in facts)
        with pytest.raises(ValueError, match="duplicate node repetition"):
            list(freeze.signed_students([bundle, bundle], h, b, pub))
    grouped, _ = freeze.signed_inputs([bundle], [], agent, poet)
    assert freeze.encoded(list(grouped)) == freeze.encoded(prepared)
    target = tmp_path / "offers"
    args = SimpleNamespace(
        collection="C4",
        family=["P9"],
        cap_microusd=100000,
        cap_for=[],
        directory=target,
        inputs=tmp_path / "gateway",
        prompt=prompt,
        student_bundle=bundle,
        exports=None,
        environment_file=None,
        champion_repo=agent,
        poet_repo=poet,
        start_pack=0,
        pack_count=None,
    )
    (one,) = compile_program(args)
    # A second read of the same signed source has no new pack to register.
    with monkeypatch.context() as quiet:
        quiet.setattr("scripts.prepare_collection_experiment.lock_pool_directory",
                      lambda _: pytest.fail("empty student replay entered the paid admission lock"))
        assert compile_program(args) == []
    assert one["slots"] == 4 and one["program"]["source_kind"] == "node_student"
    raw = json.loads((target / (one["batch"] + ".json")).read_bytes())
    spec = xp.load_experiment(raw, PROMPT)
    with workflow_sources(
        agent, poet, corrections=True, builder_revision=rev
    ) as sources:
        result = xp.read_inputs(spec, args.inputs, sources, prompt=PROMPT)
        assert list(result[0]) == [rows[1]["source_sha256"]]
    env = pool_fixture
    env.inputs = args.inputs
    ref = env.sources[1].perfect(env.sources[1].build("P9", v3.BAND))
    monkeypatch.setattr(OriginalReply, "reasoning_off", True)
    resumed = simulation(env, raw, [[ref["calls"][-1], ref["answer"]]])
    out = tmp_path / "node-correction.zip"
    stats = write_dataset(
        resumed, env.db, env.objects, out, full_trajectories=True, prompt=PROMPT
    )
    assert stats["correction_pairs"] == 1 and env.jobs[-1]["price_microusd"] > 0
    with ZipFile(out) as archive:
        pair = json.loads(archive.read("pairs/" + env.jobs[-1]["job_id"] + ".jsonl"))
        source = json.loads(
            (args.inputs / (rows[1]["source_sha256"][7:] + ".json")).read_bytes()
        )
        assert (
            pair["checkpoint_sha256"] == source["checkpoint_sha256"]
            and pair["rejected"] == source["rejected"]
        )
    sig = json.loads((bundle / "nodes.json").read_bytes())
    from scripts.prepare_collection_experiment import sign
    old_index = sign({k: v for k, v in sig.items() if k not in {"registry_sha256", "signature"}}, pk)
    (bundle / "nodes.json").write_text(json.dumps(old_index))
    assert node_registry(bundle, pub) == ("P9", v3._hash(v3.initial_sandbox("P9")))
    with pytest.raises(ValueError, match="signed node registry"):
        list(verified_node_runs(bundle, harness=h, builders=b, public_key=pub))
    sig["producer"] = "substitute"
    (bundle / "nodes.json").write_text(json.dumps(sig))
    with pytest.raises(ValueError, match="signature"):
        list(verified_node_runs(bundle, harness=h, builders=b, public_key=pub))


@pytest.mark.parametrize("pool_fixture", ["v3"], indirect=True)
@pytest.mark.parametrize("repeats,legacy", [(4, True), (8, True), (4, False)])
def test_verified_followups_recover_after_interruption_and_map_only_exports(
    pool_fixture, tmp_path, monkeypatch, repeats, legacy
):
    from scripts import collection_program_schedule as compiler
    from scripts import prepare_collection_experiment as prep
    from scripts.collection_export_snapshots import observe
    from lab_arena.collection_node_runs import (
        restatement_verifier,
        verified_restatements,
        RESTATEMENTS,
    )
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    env = pool_fixture
    folder = tmp_path / "pilot"
    offers = folder / "paid/offers"
    offers.mkdir(parents=True)
    exports = tmp_path / "archives"
    monkeypatch.setenv("LAB_ARENA_COLLECTION_EXPORT_DIRECTORY", str(exports))
    case = "P9-s10000000"
    raw = _pack(
        v3.program("C1", "P9", "base"),
        [{"scenario_id": case}],
        v3.TEACHERS,
        dict.fromkeys(v3.TEACHERS, 100000),
        repeats=repeats,
        mistral_budget_fallback=(repeats == 8),
    )
    raw["followups"] = ["C4", "C5"]
    spec = xp.load_experiment(raw, PROMPT)
    write_new(offers / (spec.batch_id + ".json"), raw)
    write_new(folder / "prompt.json", PROMPT)
    producer = env.sources[1]
    ref = producer.perfect(producer.build("P9", v3.BAND))
    yes = list(ref["calls"]) + [ref["answer"]]
    bad = deepcopy(yes)
    for r in bad[-2][1]["plan"]:
        r["disposition"] = "release"

    def baseline(scripts):
        # Simulate historical all-low draws as well as the current mixed lane.
        # Use the real reader, selection verifier and exporter in both cases.
        with monkeypatch.context() as mp:
            if legacy:
                mp.setattr(v3, "c1_base_reasoning_lane", lambda raw, arm: False)
            simulation(env, raw, scripts)

    # Training targets need explicit zero reasoning usage on every reply.
    monkeypatch.setattr(OriginalReply, "reasoning_off", True)
    baseline(([bad] * 6 + [yes] * 6) * (repeats // 2 - 1) + [bad] * 6)
    observe(folder, exports, env.db, env.objects)
    args = dict(
        directory=offers,
        inputs=env.inputs,
        exports=exports,
        prompt=PROMPT,
        database=env.db,
        objects=env.objects,
    )
    args["reference_route"] = "deepinfra/fp8"
    unfinished = compiler.stage_followups(**args)
    assert all(
        p["program"]["collection"] != "C5" for d in unfinished for p in d["staged"]
    )
    baseline([yes] * 6)
    observe(folder, exports, env.db, env.objects)
    original = prep.store_private_json

    def fail_mark(path, value):
        if "program-followups" in path.parts:
            raise RuntimeError("interrupted after publish")
        return original(path, value)

    with monkeypatch.context() as mp:
        mp.setattr(prep, "store_private_json", fail_mark)
        with pytest.raises(RuntimeError, match="interrupted after publish"):
            compiler.stage_followups(**args)
    staged = {p.stem: json.loads(p.read_bytes()) for p in offers.glob("pool-*.json")}
    resumed = compiler.stage_followups(**args)
    assert resumed and resumed[0]["staged"] == []
    assert compiler.stage_followups(**args) == [] and set(staged) == {
        p.stem for p in offers.glob("pool-*.json")
    }
    c4 = [r for r in staged.values() if r["program"]["collection"] == "C4"]
    assert 1 <= len(c4) <= 7 and all(
        r["max_slots"] == 4 and len(r["arms"]) == 2 for r in c4
    )
    assert all(r["routes"].get(v3.FAR, "deepinfra/fp8") == "deepinfra/fp8" for r in c4)
    sweeps = [r for r in staged.values() if r["program"]["collection"] == "C5"]
    if not legacy:
        assert not sweeps and resumed[0]["observations"] == len(v3.TEACHERS) * repeats
        return
    (c5,) = sweeps
    assert c5["routes"][v3.FAR] == "coreweave/fp8"
    assert {arm["repeats"] for arm in c5["arms"]} == {repeats}
    parent_retries = {a["model"]: a.get("budget_retry_tokens") for a in raw["arms"]}
    assert {a["model"]: a.get("budget_retry_tokens") for a in c5["arms"]} == parent_retries
    if repeats == 8:
        mismatched = deepcopy(c5)
        next(a for a in mismatched["arms"] if a["model"] == v3.MISTRAL_LARGE).pop("budget_retry_tokens")
        proof = json.loads((env.inputs / (c5["program"]["selection_sha256"][7:] + ".json")).read_bytes())
        with pytest.raises(ValueError, match="limits must match"):
            v3.verify_selection(proof, mismatched, prompt=PROMPT)
        # Removing the embedded manifest cannot bypass the actual source retained alongside the inputs.
        with pytest.raises(ValueError, match="limits must match"):
            v3.verify_selection({k:v for k,v in proof.items() if k != "source_manifest"},
                                mismatched, prompt=PROMPT, offers=offers)
        # Changing the high budget makes a different intervention, even when both rows say 6144.
        raised_cap = deepcopy(c5)
        next(a for a in raised_cap["arms"] if a["model"] == v3.MISTRAL_LARGE)["budget_microusd"] += 1
        with pytest.raises(ValueError, match="limits must match"):
            v3.verify_selection(proof, raised_cap, prompt=PROMPT)
        forged_parent = deepcopy(proof)
        forged_parent["source_manifest"]["question"] += " forged"
        with pytest.raises(ValueError, match="source manifest differs"):
            v3.verify_selection(forged_parent, c5, prompt=PROMPT)
    spec5 = simulation(env, c5, [yes, bad])
    out = tmp_path / "map.zip"
    m = write_dataset(
        spec5, env.db, env.objects, out, full_trajectories=True, prompt=PROMPT
    )
    with ZipFile(out) as z:
        assert not m["preference_pairs"] and not m.get("correction_pairs", 0)
        for j in env.jobs[-2:]:
            r = json.loads(z.read("trajectories/" + j["job_id"] + ".jsonl"))
            assert (
                r["experiment"]["reasoning_effort"] == "high"
                and r["experiment"]["program"]["use"] == "pass_rate_only"
            )
            assert r["payment_eligible"] and r["no_loss_turns"] == r["label_turns"]
    c4spec = simulation(env, c4[0], [yes[-2:]])
    destination = tmp_path / "recover.zip"
    md = write_dataset(
        c4spec, env.db, env.objects, destination, full_trajectories=True, prompt=PROMPT
    )
    assert md["correction_pairs"] == 1
    # The pinned independent node verifier rewinds a real released teacher turn.
    idx = json.loads((exports / "current.json").read_bytes())["snapshot"]
    group = json.loads((exports / "snapshots" / (idx + ".json")).read_bytes())[
        "offers"
    ][spec.batch_id][case]
    with ZipFile(exports / spec.batch_id / group["file"]) as z:
        teacher = next(
            r
            for r in (
                json.loads(z.read("trajectories/" + i + ".jsonl"))
                for i in group["released"]
            )
            if r["verified_task_pass"]
        )
    ver = restatement_verifier(producer)
    at = teacher["label_turns"][0]
    source = ver._teacher_state(teacher, at)
    bundle = tmp_path / "restatement"
    records = {}
    key = Ed25519PrivateKey.generate()
    keyfile = tmp_path / "signer.pem"
    keyfile.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    keyfile.chmod(0o600)
    for n in range(8):
        decision = deepcopy(teacher["messages"][at])
        rid = ver.run_id(
            "C6",
            source["checkpoint_sha256"] + "/" + source["teacher_trajectory_sha256"],
            n,
        )
        if n == 2:
            decision["tool_calls"][0]["function"]["name"] = "wrong_tool"
        reply = {
            "id": "fixture-" + rid,
            "model": ver.MODEL,
            "choices": [{"message": decision, "finish_reason": "tool_calls"}],
        }
        record = {
            **source,
            "schema": "poet.student-restatement.v1",
            "student_model": ver.MODEL,
            "model_revision": ver.REVISION,
            "repeat": n,
            "producer_run_id": rid,
            "provider_response": reply,
            "student_action": decision,
        }
        ref = xp._hash(record)
        records[ref] = rid
        prep.store_private_json(bundle / "restatements" / (ref[7:] + ".json"), record)

    def signed_index(m):
        value = prep.sign(
            {
                "schema": RESTATEMENTS,
                "producer": "training-node",
                "records": m,
                "rights": "owned_synthetic_training_and_review",
            },
            keyfile,
        )
        path = bundle / "restatements.json"
        path.write_text(json.dumps(value))
        path.chmod(0o600)

    signed_index(records)
    restored = list(
        verified_restatements(
            bundle,
            builders=producer,
            public_key=key.public_key(),
            teacher_by_id=lambda _: teacher,
        )
    )
    assert len(restored) == 7 and not any(r["repeat"] == 2 for r in restored)
    from scripts import freeze_sales_sandbox as freeze
    targets = list(freeze.signed_restatements([bundle], producer, key.public_key(), lambda _: teacher))
    assert len(targets) == 7 and all(len(r["label_turns"]) == 1 for r in targets)
    assert all(r["messages"][:-1] == teacher["messages"][:r["message_index"]] for r in targets)
    assert all(r["messages"][-1] == r["student_action"] for r in targets)
    signed_index(dict(list(records.items())[:-1]))
    with pytest.raises(ValueError, match="incomplete eight-draw"):
        list(
            verified_restatements(
                bundle,
                builders=producer,
                public_key=key.public_key(),
                teacher_by_id=lambda _: teacher,
            )
        )


def test_registry_verifies_gate_signer_results_and_refuses_evaluation(
    monkeypatch, tmp_path
):
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from scripts.prepare_collection_experiment import sign

    key = Ed25519PrivateKey.generate()
    private = tmp_path / "private"
    public = tmp_path / "pub"
    private.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    private.chmod(0o600)
    public.write_bytes(
        key.public_key().public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )
    )
    entry = deepcopy(v3.sandbox("P9"))
    entry["family"] = "P77"
    item = {"artifact_sha256": "sha256:" + "a" * 64}
    entry["evidence"] = {
        "independent_solver": dict(item, tested=200, matched=200),
        "teacher": dict(item, tested=50, passed=45, misses_reviewed=5),
        "lazy_policies": dict(
            item, failures=["suppress_all", "release_all", "copy_first", "cite_nothing"]
        ),
        "patterns": dict(item, distinct=200),
        "student": dict(item, model=v3.STUDENT, tested=100, passed=23),
        "partition": dict(item, split_sha256=entry["partition"]),
    }
    doc = sign(entry, private)
    assert v3.verify_admission(doc, key.public_key()) == entry
    with pytest.raises(ValueError, match="signature"):
        v3.verify_admission({**doc, "kind": "evaluation"}, key.public_key())
    entry["evidence"]["teacher"]["passes"] = 45
    entry["evidence"]["teacher"]["misses_reviewed"] = 0
    with pytest.raises(ValueError, match="gates"):
        v3.verify_admission(sign(entry, private), key.public_key())
    entry.update(
        family="P88",
        kind="evaluation",
        allowed_variants=["heldout"],
        aliases={"heldout": {}},
        evidence={"partition": {"split_sha256": entry["partition"]}},
    )
    index = tmp_path / "registry"
    index.mkdir()
    write_new(index / "P88.json", sign(entry, private))
    monkeypatch.setenv("LAB_ARENA_SANDBOX_REGISTRY", str(index))
    monkeypatch.setenv("LAB_ARENA_COLLECTION_TRAINER_PUBLIC_KEY_FILE", str(public))
    assert v3.sandbox("P88")["kind"] == "evaluation"
    with pytest.raises(ValueError, match="evaluation"):
        v3.program("C1", "P88", "base")


def test_fresh_correction_can_pin_existing_approved_route_and_turn_limit():
    from scripts import collection_program_schedule as schedule
    from lab_arena.collection_broker import GENERATOR_ROUTES, REFERENCE_MODEL, REFERENCE_ROUTE

    teachers = (v3.CLOSE, v3.FAR)
    caps = dict.fromkeys(teachers, 100000)
    args = (v3.program("C2", "P9", "brief"), [{"scenario_id": "P9-s20000000"}], teachers, caps)
    before = _pack(*args)
    after = _pack(*args, reference_route=GENERATOR_ROUTES[REFERENCE_MODEL].tag, long_turn_models={v3.FAR})
    assert before["routes"][v3.FAR] == REFERENCE_ROUTE and before["arms"][1]["max_tokens"] == 8192
    assert after["routes"][v3.FAR] == GENERATOR_ROUTES[v3.FAR].tag
    assert [a["max_tokens"] for a in after["arms"]] == [8192, 16384]
    assert before["budget_microusd"] == after["budget_microusd"] and before["cases"] == after["cases"]
    assert xp.load_experiment(before, PROMPT).batch_id != xp.load_experiment(after, PROMPT).batch_id
    assert set(schedule.slot_keys(before)) == set(schedule.slot_keys(after))
    with pytest.raises(ValueError):
        xp.load_experiment(_pack(*args, reference_route="unreviewed/upstream"), PROMPT)

def test_followup_service_can_reach_a_later_case_in_its_bounded_tick():
    import shlex
    from scripts.collection_program_schedule import FAST_C4_TEACHERS

    config = Path("deploy/leadpoet-collection-v3-followups.conf").read_text()
    line = next(line for line in config.splitlines() if line.startswith("ExecStopPost="))
    argv = shlex.split(line.split("=", 1)[1])
    assert argv[0:2] == ["-/usr/bin/timeout", "40s"]
    assert argv[argv.index("--max-cases") + 1] == "16"
    assert [argv[i + 1] for i, flag in enumerate(argv) if flag == "--long-turn-model"] == [v3.FAR]
    assert v3.FAR not in FAST_C4_TEACHERS
    assert argv[argv.index("--frontier-family") + 1] == "P10"


@pytest.mark.parametrize("pool_fixture", ["v3-original"], indirect=True)
@pytest.mark.parametrize("family", ("P9", "P10"))
def test_retired_world_replays_exact_archive_but_cannot_fund_new_or_mixed_work(
    pool_fixture, family, tmp_path, monkeypatch
):
    from lab_arena.collection_pool_source import funded_source
    from lab_arena.collection_intake import CollectionIntake, IntakeError

    env = pool_fixture
    sid = family + "-s10000000"
    historical = v3.initial_sandbox(family)
    doc = v3.program("C1", family, "base", registry_sha256=v3._hash(historical))
    raw = _pack(doc, [{"scenario_id": sid}], v3.TEACHERS, dict.fromkeys(v3.TEACHERS, 100000))
    producer = env.sources[1]
    result = producer.perfect(producer.build(family, v3.BAND))
    actions = list(result["calls"]) + [result["answer"]]
    # Produce a real signed/settled fixture using the registry deployed before cutover.
    before = {f: {v3._hash(v3.initial_sandbox(f)): v3.initial_sandbox(f)} for f in v3._builtins()}
    with monkeypatch.context() as mp:
        mp.setattr(v3, "_builtins", lambda: before)
        spec = simulation(env, raw, [actions])
        grant = deepcopy(env.grants)
        original = tmp_path / "before.zip"
        metadata = write_dataset(spec, env.db, env.objects, original, full_trajectories=True, prompt=PROMPT)
    assert v3.sandbox_for_builder(family, historical["builder"]) == historical
    assert v3.is_retired_program(doc) and xp.source_revisions(raw)[1] == historical["builder"]
    assert xp.load_experiment(raw, PROMPT).batch_id == spec.batch_id == "pool-" + spec.settings_hash[7:]
    xp.read_inputs(spec, env.inputs, env.sources, database=env.db, objects=env.objects, prompt=PROMPT)
    with pytest.raises(ValueError, match="retired sandbox registration"):
        simulation(env, raw, [])
    with pytest.raises(IntakeError, match="retired_sandbox_registration"):
        CollectionIntake(env.db, None, "live").claim_pool(spec, producer.source_revision)
    (job,) = env.jobs
    with pytest.raises(ValueError, match="different registered world"):
        funded_source(env.db, env.objects, spec.batch_id, job["job_id"], PROMPT,
                      expected_registry=v3._hash(v3.sandbox(family)))
    assert xp.pool_verified_result(env.objects, job, spec)[1]["eligible"]
    assert grant == env.grants
    archive = tmp_path / "after.zip"
    reproduced = write_dataset(spec, env.db, env.objects, archive, full_trajectories=True, prompt=PROMPT)
    assert reproduced == metadata
    with ZipFile(original) as old, ZipFile(archive) as restored:
        assert restored.namelist() == old.namelist()
        assert all(restored.read(name) == old.read(name) for name in old.namelist())


@pytest.fixture
def citation_catalog(monkeypatch, family):
    from lab_arena.collection_training_eligibility import CITATION_DESKS

    historical = dict(v3._builtins())
    registry = CITATION_DESKS[family]
    historical[family] = {registry: v3.sandbox(family, registry)}
    monkeypatch.setattr(v3, "_builtins", lambda: historical)


@pytest.mark.parametrize("pool_fixture", ["v3"], indirect=True)
@pytest.mark.parametrize("family", ["P9", "P10"])
def test_mask_citation_failure_from_native_wires_and_keep_payment(citation_catalog, pool_fixture, family, tmp_path):
    from lab_arena.collection_training_eligibility import CITATION_RULE

    env = pool_fixture
    case = family + "-s10000000"
    pg = v3.program("C1", family, "base")
    raw = _pack(pg, [{"scenario_id": case}], v3.TEACHERS, dict.fromkeys(v3.TEACHERS, 100000))
    producer = env.sources[1]
    oracle = producer.perfect(producer.build(family, v3.BAND))
    correct = [*oracle["calls"], oracle["answer"]]
    wrong = deepcopy(correct)
    for decision in wrong[-2][1]["plan"]:
        decision["evidence"] = ["Source: " + ref for ref in decision["evidence"]]
    spec = simulation(env, raw, [correct, wrong])
    target = tmp_path / "trajectories.zip"
    meta = write_dataset(spec, env.db, env.objects, target, full_trajectories=True, prompt=PROMPT)
    assert meta["preference_pairs"] == 0
    with ZipFile(target) as archive:
        for job, expected in zip(env.jobs, [True, False], strict=True):
            traj = json.loads(archive.read("trajectories/" + job["job_id"] + ".jsonl"))
            assert traj["verified_task_pass"] is expected
            assert traj["native_grade"]["credits"]["dispositions"] == 1
            assert traj["native_grade"]["credits"]["evidence"] == int(expected)
            assert traj["payment_eligible"] and traj["earned_target_microusd"] == job["price_microusd"] > 0
            assert traj["messages"] and traj["label_turns"]
            if expected:
                assert not traj.get("training_exclusion") and not traj["no_loss_turns"]
            else:
                assert traj["training_exclusion"] == CITATION_RULE
                assert traj["label_turns"] == traj["no_loss_turns"]


def test_affordable_frontier_rescue_is_frozen_only_into_new_funded_c4_draws():
    from scripts.collection_program_schedule import slot_keys
    models = [v3.FAR, "mistralai/mistral-large-4-0"]
    caps = dict.fromkeys(models, 100_000)
    case = {"scenario_id": "P10-s30000000", "source_sha256": "sha256:" + "a"*64, "decision_sha256": "sha256:" + "b"*64}
    doc = v3.program("C4", "P10", "review", source_kind="funded_failure")
    current = _pack(doc, [case], models, caps)
    old = deepcopy(current)
    for arm in old["arms"]:
        assert arm.pop("budget_retry_tokens") == 6144
    assert xp.load_experiment(current, PROMPT).batch_id != xp.load_experiment(old, PROMPT).batch_id
    assert list(slot_keys(current)) == list(slot_keys(old))
    assert all(a["budget_microusd"] == b["budget_microusd"] for a, b in zip(current["arms"], old["arms"]))
    ordinary = _pack(v3.program("C2", "P10", "review"), [{"scenario_id":case["scenario_id"]}], models, caps)
    assert all("budget_retry_tokens" not in arm for arm in ordinary["arms"])
    ordinary["arms"][0]["budget_retry_tokens"] = 6144
    with pytest.raises(ValueError, match="budget retry"):
        xp.load_experiment(ordinary, PROMPT)
    other_models = (v3.CLOSE, v3.FAR)
    other = _pack(doc, [case], other_models, dict.fromkeys(other_models, 100_000))
    assert "budget_retry_tokens" not in other["arms"][0]
    other["arms"][0]["budget_retry_tokens"] = 6144
    with pytest.raises(ValueError, match="budget retry"):
        xp.load_experiment(other, PROMPT)
    for value in (0, True, 8192, 16384):
        invalid = deepcopy(current)
        invalid["arms"][0]["budget_retry_tokens"] = value
        with pytest.raises(ValueError, match="budget retry"):
            xp.load_experiment(invalid, PROMPT)


@pytest.mark.parametrize("collection,variant,band", [("C1", "base", 1), ("C2", "brief", 2)])
def test_mistral_expert_later_turn_retry_is_frozen_into_new_standard_draws(collection, variant, band):
    from scripts.collection_program_schedule import slot_keys

    model = "mistralai/mistral-large-4-0"
    doc = v3.program(collection, "P10", variant)
    cases = [{"scenario_id": f"P10-s{band * v3.BAND}"}]
    caps = dict.fromkeys(v3.TEACHERS, 65_000)
    current = _pack(doc, cases, v3.TEACHERS, caps, mistral_budget_fallback=True)
    old = _pack(doc, cases, v3.TEACHERS, caps)
    for arm in current["arms"]:
        if arm["model"] == model:
            assert arm["max_tokens"] == 8192
            assert arm["budget_retry_tokens"] == 6144
        else:
            assert "budget_retry_tokens" not in arm
    assert xp.load_experiment(current, PROMPT).batch_id != xp.load_experiment(old, PROMPT).batch_id
    assert list(slot_keys(current)) == list(slot_keys(old))
    assert current["budget_microusd"] == old["budget_microusd"]

    long_turn = _pack(doc, cases, v3.TEACHERS, caps, long_turn_models=[model], mistral_budget_fallback=True)
    arm = next(arm for arm in long_turn["arms"] if arm["model"] == model)
    assert "budget_retry_tokens" not in arm
    arm["budget_retry_tokens"] = 6144
    with pytest.raises(ValueError, match="budget retry"):
        xp.load_experiment(long_turn, PROMPT)


@pytest.mark.parametrize("enabled", [False, True])
def test_mistral_finishes_an_affordable_later_call_at_the_same_job_cap(enabled):
    from lab_arena.broker import max_openrouter_cost_microusd
    from lab_arena.collection_broker import ReservationExceedsBudget

    model = v3.MISTRAL_LARGE
    raw = _pack(v3.program("C1", "P10", "base"), [{"scenario_id": "P10-s10000000"}],
                v3.TEACHERS, dict.fromkeys(v3.TEACHERS, 65_000), mistral_budget_fallback=enabled)
    spec = xp.load_experiment(raw, PROMPT)
    arm = next(arm for arm in spec.raw["arms"] if arm["model"] == model)
    # Synthetic tariff: $5 per million output tokens. First turn uses $0.030 of $0.065.
    pricing = {"models": {model: {"prompt": "0", "completion": "0.000005",
                                  "internal_reasoning": "0", "request": "0", "web_search": "0"}}}
    remaining = arm["budget_microusd"]
    attempted, dispatched = [], []

    def dispatch(request, body):
        nonlocal remaining
        limit = body["max_tokens"]
        reserve = max_openrouter_cost_microusd(pricing, model, body, max_output_tokens=limit)
        attempted.append((request, limit))
        if reserve > remaining:
            raise ReservationExceedsBudget("budget_exhausted")
        dispatched.append(request)
        used = 6000 if request == "first" else 50
        remaining -= used * 5
        return {"id": request, "model": model, "usage": {"completion_tokens": used}}

    meter = xp.ExperimentMeter(SimpleNamespace(model_call=dispatch, versions={model: "fixture"}), arm)
    body = {"model": model, "max_tokens": 8192}
    meter.model_call("first", body)
    if enabled:
        meter.model_call("later", body)
        assert attempted == [("first", 8192), ("later", 8192), ("later", 6144)]
        assert dispatched == ["first", "later"] and remaining == 34_750
    else:
        with pytest.raises(ReservationExceedsBudget):
            meter.model_call("later", body)
        assert attempted == [("first", 8192), ("later", 8192)]
        assert dispatched == ["first"] and remaining == 35_000


@pytest.mark.parametrize(("collection", "variant", "band"), [("C1", "base", 1), ("C2", "brief", 2), ("C2", "review", 3)])
def test_future_matched_teacher_can_use_affordable_turn_without_rebuying_old_slots(collection, variant, band):
    from scripts.collection_program_schedule import slot_keys

    teacher = "mistralai/mistral-large-4-0"
    doc = v3.program(collection, "P9", variant)
    cases = [{"scenario_id": f"P9-s{band*v3.BAND+601}"}]
    caps = dict.fromkeys(v3.TEACHERS, 65_000)
    old = _pack(doc, cases, v3.TEACHERS, caps)
    new = _pack(doc, cases, v3.TEACHERS, caps, mistral_budget_fallback=True)
    assert xp.load_experiment(new, PROMPT).batch_id != xp.load_experiment(old, PROMPT).batch_id
    assert list(slot_keys(new)) == list(slot_keys(old))
    arm, = [a for a in new["arms"] if a["model"] == teacher]
    assert arm.pop("budget_retry_tokens") == 6144
    assert new == old


@pytest.mark.parametrize("pool_fixture", ["v3"], indirect=True)
@pytest.mark.parametrize("collection,variant,band", [("C1","base",1), ("C2","brief",2), ("C2","review",3)])
def test_existing_mistral_opt_in_receipt_and_legacy_cache_reexport(pool_fixture, collection, variant, band, tmp_path):
    from lab_arena.collection_workflow import build_scenario, read_artifact
    from copy import deepcopy

    env = pool_fixture
    family = "P9"
    sid = f"{family}-s{band * v3.BAND + 601}"
    raw = _pack(v3.program(collection, family, variant), [{"scenario_id": sid}], v3.TEACHERS,
                dict.fromkeys(v3.TEACHERS, 65_000), mistral_budget_fallback=True)
    idx = next(i for i,a in enumerate(raw["arms"]) if a["model"] == v3.MISTRAL_LARGE)
    raw["arms"].insert(0, raw["arms"].pop(idx))
    task = build_scenario(env.sources[1], sid)
    ref = env.sources[1].perfect(task)
    spec = simulation(env, raw, [[*ref["calls"], ref["answer"]]])
    job, = env.jobs
    manifest = read_artifact(env.objects, spec.batch_id, job["job_id"], "manifest",
                             {"sha256":job["artifact_sha256"]}, 16 << 20)
    assert "budget_retry_tokens" not in manifest["experiment"]
    assert manifest["experiment"]["settings_sha256"] == spec.settings_hash
    def export(name, previous=None):
        path = tmp_path / f"{name}.zip"
        read_prior = (lambda _: previous) if previous is not None else None
        write_dataset(spec, env.db, env.objects, path, full_trajectories=True, publish=False, prompt=PROMPT,
                      only_jobs={job["job_id"]}, _prior_source_free_row=read_prior)
        with ZipFile(path) as archive:
            return json.loads(archive.read(f"trajectories/{job['job_id']}.jsonl"))
    original = export("original")
    assert original["experiment"]["budget_retry_tokens"] == 6144 and original["verified_task_pass"]
    legacy = deepcopy(original)
    del legacy["experiment"]["budget_retry_tokens"]
    assert export("legacy", legacy) == original and "budget_retry_tokens" not in legacy["experiment"]
    assert export("new", original) == original
    forged = deepcopy(original)
    forged["experiment"]["budget_retry_tokens"] = 512
    with pytest.raises(ValueError,match="prior native trajectory"):
        export("forged", forged)
