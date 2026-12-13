"""Tests for overnight C1/C2/S3 expansion, A15 ordinal sealing, right-sized caps, and full-yield C4 rescues."""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import pytest

from lab_arena import collection_experiment as xp, collection_programs as v3
from lab_arena.collection_checkpoint import prepare_student_source
from lab_arena.collection_node_runs import node_trajectory
from scripts import (
    collection_program_schedule as schedule,
    freeze_sales_sandbox as freeze,
    import_collection_student as student_import,
)
from scripts.collection_review import write_new
from scripts.prepare_collection_experiment import sign, store_private_json
from tests.lab_arena.collection_inkling_and_standing_test import (
    _make_dossier,
    _mock_native_sources,
)
from tests.lab_arena.collection_judge_test import PROMPT
from tests.lab_arena.sales_training_freeze_test import row as freeze_row


def _install_fake_p9_sources(monkeypatch):
    entry = v3.sandbox("P9")
    fake_split = {"schema": "collection.split.v1", "training": {}, "heldout": {}}
    patched = {**entry, "partition": "sha256:" + freeze.digest(fake_split)}
    monkeypatch.setattr(
        v3,
        "_builtins",
        lambda: {"P9": {"sha256:" + freeze.digest(patched): patched}},
    )

    @contextmanager
    def fake_workflow_sources(champion, poet, *, corrections=False, builder_revision=None):
        producer = SimpleNamespace(
            source_revision=patched["builder"],
            training_partition=lambda fam, seed=None: fake_split,
            sandbox_v3=SimpleNamespace(
                tool_aliases=lambda fam, band: patched["aliases"][v3.VARIANTS[band]]
            ),
        )
        yield SimpleNamespace(source_revision="1" * 40), producer

    monkeypatch.setattr(schedule, "workflow_sources", fake_workflow_sources)
    return patched, fake_split


def test_a15_reserved_ordinals_sealed_across_programs_nodes_imports_and_freezer(
    monkeypatch, tmp_path
):
    for bad_ord in (200, 250, 299, 300, 399, -1, v3.BAND):
        assert not v3.is_eligible_training_ordinal(bad_ord)
    for good_ord in (0, 1, 51, 199, 400, 401, 599):
        assert v3.is_eligible_training_ordinal(good_ord)

    # 1. Program validation rejects A15 fit/pick ordinals across all three variants.
    for band, variant in v3.VARIANTS.items():
        coll = "C1" if band == 1 else "C2"
        models = v3.TEACHERS if band == 1 else (v3.CLOSE, v3.FAR)
        bad_raw = schedule._pack(
            v3.program(coll, "P9", variant),
            [{"scenario_id": f"P9-s{band * v3.BAND + 250}"}],
            models,
            dict.fromkeys(models, 35_000),
        )
        with pytest.raises(ValueError, match="case or model roster"):
            v3.validate_program(bad_raw)

        good_wave2 = schedule._pack(
            v3.program(coll, "P9", variant),
            [{"scenario_id": f"P9-s{band * v3.BAND + 405}"}],
            models,
            dict.fromkeys(models, 35_000),
            repeats=8,
        )
        v3.validate_program(good_wave2)
        assert xp.load_experiment(good_wave2, PROMPT)

    # 2. Schedule ordinal window helper rejects overlap with 200..399.
    for start, count in ((150, 60), (200, 100), (350, 100)):
        with pytest.raises(ValueError, match="200..399"):
            schedule.calibration_ordinals("P9", start=start, count=count)
    assert schedule.calibration_ordinals("P9", start=400, count=5) == [400, 401, 402, 403, 404]

    # 3. import_collection_student builder resolution handles legacy (<10M) vs V3 (>=10M) and blocks 200..399.
    _, legacy_builder = student_import.experiment_revisions(["C06-s3013"])
    assert (
        student_import._resolve_builder_revision({"task": "C06", "seed": 3013})
        == legacy_builder
    )
    assert (
        student_import._resolve_builder_revision({"task": "P9", "seed": 10_000_051})
        == v3.sandbox("P9")["builder"]
    )
    assert (
        student_import._resolve_builder_revision({"task": "P9", "seed": 10_000_405})
        == v3.sandbox("P9")["builder"]
    )
    with pytest.raises(ValueError, match="reserved dev ordinals"):
        student_import._resolve_builder_revision({"task": "P9", "seed": 10_000_250})

    # 4. Node trajectory & freezer reject 200..399 and accept odd (51) and wave-2 (405) ordinals.
    harness, builders, _, _ = _mock_native_sources(monkeypatch, family="P9", seed=10_000_250)
    builders.build = lambda task, s, shape=None, product=None: {
        "id": f"{task}-template",
        "prompt": f"Resolve outreach for {task}-s{s}",
        "files": {},
        "guard": "guarded",
    }
    sys_text = "Tools: commit_plan Today: 2026-11-29"
    bad_files = _make_dossier(
        tmp_path / "node-250",
        model=v3.INKLING_STUDENT,
        disposition="hold",
        seed=10_000_250,
        system_text=sys_text,
        prompt_text="Resolve outreach for P9-s10000250",
    )
    with pytest.raises(ValueError, match="reserved dev ordinals"):
        node_trajectory(
            bad_files,
            harness=harness,
            builders=builders,
            producer_run_id="ink-250",
            student_model=v3.INKLING_STUDENT,
            model_revision=v3.INKLING_STUDENT_REVISION,
            repeat=0,
        )

    good_files = _make_dossier(
        tmp_path / "node-405",
        model=v3.INKLING_STUDENT,
        disposition="hold",
        seed=10_000_405,
        system_text=sys_text,
        prompt_text="Resolve outreach for P9-s10000405",
    )
    traj_405 = node_trajectory(
        good_files,
        harness=harness,
        builders=builders,
        producer_run_id="ink-405",
        student_model=v3.INKLING_STUDENT,
        model_revision=v3.INKLING_STUDENT_REVISION,
        repeat=0,
    )
    assert traj_405["scenario_id"] == "P9-s10000405"

    bad_freeze_row = freeze_row("r-250", v3.CLOSE, 1, True, family="P9", ordinal=250)
    with pytest.raises(ValueError, match="program identity"):
        freeze.observation(bad_freeze_row, 256)
    good_freeze_row = freeze_row("r-405", v3.CLOSE, 1, True, family="P9", ordinal=405)
    obs_405 = freeze.observation(good_freeze_row, 256)
    assert obs_405.pattern == 5


def test_expand_overnight_compiles_alongside_baseline_packs_with_recommended_caps(
    monkeypatch, tmp_path, capsys
):
    _install_fake_p9_sources(monkeypatch)
    prompt_file = tmp_path / "prompt.json"
    write_new(prompt_file, PROMPT)
    offers = tmp_path / "offers"
    inputs = tmp_path / "inputs"
    common = [
        "--family",
        "P9",
        "--prompt",
        str(prompt_file),
        "--directory",
        str(offers),
        "--inputs",
        str(inputs),
        "--champion-repo",
        str(tmp_path),
        "--poet-repo",
        str(tmp_path),
    ]

    # Compile baseline C1 (0..199 base, 4,800 slots) and C2 (0..198 even paired, 1,600 slots).
    assert schedule.cli(["C1", "--cap-microusd", "95000", "--followups", *common]) == 0
    out_c1 = json.loads(capsys.readouterr().out)
    assert out_c1["slots"] == 4800

    assert schedule.cli(["C2", "--cap-microusd", "95000", "--followups", *common]) == 0
    out_c2 = json.loads(capsys.readouterr().out)
    assert out_c2["slots"] == 1600

    # Now compile expand-overnight into the SAME offers directory with --recommended-caps!
    assert (
        schedule.cli(
            [
                "expand-overnight",
                "--recommended-caps",
                "--followups",
                *common,
            ]
        )
        == 0
    )
    out_exp = json.loads(capsys.readouterr().out)
    # 3,200 (C2 even remaining 4 teachers) + 4,800 (C2 odd all 6 teachers) + 9,600 (C1 400..599 8 repeats) = 17,600!
    assert out_exp["slots"] == 17_600

    new_batch_ids = {b["batch"] for b in out_exp["batches"]}
    assert len(new_batch_ids) == 29  # 4 * 5 C2 packs + 9 C1 packs
    for bid in new_batch_ids:
        raw = json.loads((offers / f"{bid}.json").read_text())
        spec = xp.load_experiment(raw, PROMPT)
        assert spec.batch_id == bid
        caps = {a["model"]: a["budget_microusd"] for a in raw["arms"]}
        assert min(caps.values()) == 25_000
        # Required headroom in accepted native runs includes the next reserved call
        # as well as the cost of all earlier turns (integer microUSD).
        required = {
            "moonshotai/kimi-k3.1-pro": 176_181,
            "mistralai/mistral-large-4-0": 64_943,
            "deepseek/deepseek-v4-pro-0813": 99_329,
            "qwen/qwen3.8-27b": 41_782,
            "deepseek/deepseek-v4.1-flash-1017": 10_153,
            "nvidia/nemotron-3.5-super-vl": 12_051,
        }
        assert all(cap >= required[model] for model, cap in caps.items())
        if raw["program"]["collection"] == "C1":
            assert raw["followups"] == ["C4", "C5"]
            assert all(a["repeats"] == 8 for a in raw["arms"])
            assert all(v3.identity(c["scenario_id"])[2] >= 400 for c in raw["cases"])
        else:
            assert raw["program"]["collection"] == "C2"
            assert raw["followups"] == ["C4"]
            assert all(a["repeats"] == 4 for a in raw["arms"])


def test_eight_repeat_c1_and_c2_populate_s3_and_guard_c5_mid_batch(
    monkeypatch, tmp_path
):
    # 1. Verify 8-repeat C1 (ordinal 400) and 8-repeat C2 (brief, ordinal 401) populate S1, S2, and S3!
    rows = []
    for coll, variant, ordinal in (("C1", "base", 400), ("C2", "brief", 401)):
        for rep in range(1, 9):
            passed = rep <= 5
            r = freeze_row(
                f"{coll.lower()}-{rep}",
                v3.CLOSE,
                rep,
                passed,
                family="P9",
                variant=variant,
                ordinal=ordinal,
            )
            r["experiment"]["program"]["collection"] = coll
            r["provider_route"] = "deepinfra/fp8"
            r["messages"][-1]["content"] = "hold" if passed else f"release-{rep}"
            rows.append(r)

    monkeypatch.setattr(
        freeze,
        "packs",
        lambda *_: iter((r, None, "verified-arc") for r in rows),
    )
    bundle = tmp_path / "freeze-s3"
    manifest = freeze.freeze(tmp_path, bundle, snapshot="a" * 64)
    assert manifest["subnet_arm_counts"]["S1"]["examples"] == 10
    assert manifest["subnet_arm_counts"]["S2"]["examples"] == 6
    assert manifest["subnet_arm_counts"]["S3"]["examples"] == 2

    # 2. Verify stage_followups on an 8-repeat C1 pack at ordinal 1 (partial 4-of-8 release)
    #    and at ordinal 401 stages C4 on failures (including odd ordinals & >=400) WITHOUT
    #    triggering C5, and skips lock_pool_directory when a case produces 0 new packs.
    patched, fake_split = _install_fake_p9_sources(monkeypatch)
    offers = tmp_path / "offers"
    offers.mkdir()
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    store_private_json(inputs / f"{patched['partition'][7:]}.json", fake_split)
    exports = tmp_path / "exports"
    (exports / "snapshots").mkdir(parents=True)

    c1_8rep = schedule._pack(
        v3.program("C1", "P9", "base"),
        [{"scenario_id": "P9-s10000001"}, {"scenario_id": "P9-s10000401"}],
        v3.TEACHERS,
        dict.fromkeys(v3.TEACHERS, 35_000),
        repeats=8,
    )
    c1_8rep["followups"] = ["C4", "C5"]
    spec = xp.load_experiment(c1_8rep, PROMPT)
    write_new(offers / f"{spec.batch_id}.json", c1_8rep)

    roster_cases = {}
    fake_sources = {}
    for idx, (sid, has_failure) in enumerate(
        (("P9-s10000001", False), ("P9-s10000401", True))
    ):
        ordinal = v3.identity(sid)[2]
        released = []
        ds_sha = sha256(f"ds-{sid}".encode()).hexdigest()
        zip_path = exports / spec.batch_id / f"{ds_sha}.zip"
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(zip_path, "w", compression=ZIP_DEFLATED) as zf:
            zf.writestr("metadata.json", json.dumps({"dataset_sha256": f"sha256:{ds_sha}"}))
            # Simulate mid-batch snapshot where repeats 1..4 of all 6 teachers (24 runs, 50% pass) finished!
            for m_i, model_name in enumerate(v3.TEACHERS):
                for rep in range(1, 5):
                    rid = f"run-{ordinal}-{m_i}-{rep}"
                    passed = (
                        True
                        if not has_failure
                        else (rep <= 2)
                    )
                    traj = freeze_row(
                        rid, model_name, rep, passed, family="P9", variant="base", ordinal=ordinal
                    )
                    traj["batch_id"] = spec.batch_id
                    traj["experiment"]["program"] = deepcopy(c1_8rep["program"])
                    zf.writestr(f"trajectories/{rid}.jsonl", json.dumps(traj))
                    released.append(rid)
                    if not passed:
                        src_doc = {
                            "schema": "collection.funded-student.v1",
                            "scenario_id": sid,
                            "student_model": model_name,
                            "checkpoint_sha256": sha256(f"cp-{rid}".encode()).hexdigest(),
                            "rejected": {"role": "assistant", "content": f"bad-{rid}"},
                            "rejected_fatal": True,
                            "failure": {},
                        }
                        fake_sources[(spec.batch_id, rid)] = src_doc
        zip_path.chmod(0o600)
        arc_sha = sha256(zip_path.read_bytes()).hexdigest()
        roster_cases[sid] = {
            "file": f"{ds_sha}.zip",
            "dataset_sha256": f"sha256:{ds_sha}",
            "archive_sha256": arc_sha,
            "released": released,
        }

    snap_bytes = freeze.encoded(
        {"schema": "collection.private-export-index.v1", "offers": {spec.batch_id: roster_cases}}
    )
    snap_sha = sha256(snap_bytes).hexdigest()
    snap_file = exports / "snapshots" / f"{snap_sha}.json"
    snap_file.write_bytes(snap_bytes)
    snap_file.chmod(0o600)
    write_new(exports / "current.json", {"snapshot": snap_sha})
    monkeypatch.setattr(
        "lab_arena.collection_pool_source.funded_source",
        lambda db, objs, batch, rid, p, **kw: fake_sources[(batch, rid)],
    )

    # First case (P9-s10000001, all pass -> 0 follow-up packs) must NOT enter lock_pool_directory!
    with monkeypatch.context() as quiet:
        quiet.setattr(
            "scripts.prepare_collection_experiment.lock_pool_directory",
            lambda _: pytest.fail("empty follow-up case acquired paid admission lock"),
        )
        first = schedule.stage_followups(
            directory=offers,
            inputs=inputs,
            exports=exports,
            prompt=PROMPT,
            database=None,
            objects=None,
            max_cases=1,
        )
    assert len(first) == 1 and first[0]["scenario"] == "P9-s10000001" and first[0]["staged"] == []

    # Older reconcilers marked newly eligible failures as reviewed while skipping them.
    legacy = roster_cases["P9-s10000401"]["dataset_sha256"].removeprefix("sha256:")
    store_private_json(inputs / "program-followups" / spec.batch_id / (legacy + ".json"), {
        "batch": spec.batch_id, "scenario": "P9-s10000401", "dataset_sha256": "sha256:" + legacy,
    })

    # Second case (P9-s10000401, odd wave-2 ordinal >= 400!) stages 3 C4 rescues and ZERO C5 packs!
    second = schedule.stage_followups(
        directory=offers,
        inputs=inputs,
        exports=exports,
        prompt=PROMPT,
        database=None,
        objects=None,
        max_cases=4,
    )
    assert len(second) == 1 and second[0]["scenario"] == "P9-s10000401"
    staged = second[0]["staged"]
    assert len(staged) == v3.SOURCES_PER_ORDINAL["funded_failure"] == 3
    assert all(b["program"]["collection"] == "C4" for b in staged)
    assert not any(
        json.loads(p.read_text())["program"]["collection"] == "C5"
        for p in offers.glob("pool-*.json")
    )


def test_node_student_c4_import_retains_odd_and_wave2_ordinals(monkeypatch, tmp_path):
    patched, fake_split = _install_fake_p9_sources(monkeypatch)
    harness, builders, _, _ = _mock_native_sources(monkeypatch, family="P9", seed=10_000_051)
    builders.build = lambda task, s, shape=None, product=None: {
        "id": f"{task}-template",
        "prompt": f"Resolve outreach for {task}-s{s}",
        "files": {},
        "guard": "guarded",
    }

    @contextmanager
    def student_workflow_sources(champion, poet, *, corrections=False, builder_revision=None):
        builders.sandbox_v3 = SimpleNamespace(
            tool_aliases=lambda fam, band: v3.sandbox("P9")["aliases"][v3.VARIANTS[band]]
        )
        yield harness, builders

    monkeypatch.setattr(schedule, "workflow_sources", student_workflow_sources)

    key = Ed25519PrivateKey.generate()
    pk = tmp_path / "node-pk.pem"
    pub = tmp_path / "node-pub.pem"
    pk.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    pk.chmod(0o600)
    pub.write_bytes(
        key.public_key().public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )
    )
    monkeypatch.setenv("LAB_ARENA_COLLECTION_TRAINER_PUBLIC_KEY_FILE", str(pub))

    bundle = tmp_path / "student-bundle"
    sources_meta = {}
    sys_text = "Tools: commit_plan Today: 2026-11-29"
    # Test odd ordinal 51 (previously dropped by [::2]!) AND wave-2 ordinal 401 (previously dropped by <200!).
    for seed in (10_000_051, 10_000_401, 20_000_051):
        d = tmp_path / f"fail-{seed}"
        _make_dossier(
            d,
            model=v3.INKLING_STUDENT,
            disposition="release",
            repeat=0,
            seed=seed,
            system_text=sys_text,
            prompt_text=f"Resolve outreach for P9-s{seed}",
        )
        src = prepare_student_source(
            harness,
            builders,
            d,
            model=v3.INKLING_STUDENT,
            model_revision=v3.INKLING_STUDENT_REVISION,
        )
        ref = xp._hash(src)
        store_private_json(bundle / "inputs" / f"{ref[7:]}.json", src)
        sources_meta[ref] = {
            "role": "untuned_student",
            "model": v3.INKLING_STUDENT,
            "model_revision": v3.INKLING_STUDENT_REVISION,
            "source_run_id": f"ink-fail-{seed}",
            "rights": "owned_synthetic_training_and_review",
            "split": "training",
        }

    entry_now = v3.sandbox("P9")
    receipt = sign(
        {
            "schema": "collection.poet-student-sources.v2",
            "producer": "inkling-bf16-node",
            "split_sha256": entry_now["partition"],
            "sources": sources_meta,
        },
        pk,
    )
    store_private_json(bundle / "attestation.json", receipt)

    prompt_file = tmp_path / "prompt.json"
    write_new(prompt_file, PROMPT)
    offers = tmp_path / "c4-offers"
    inputs = tmp_path / "c4-inputs"

    compiled = schedule.compile_program(
        SimpleNamespace(
            collection="C4",
            family=["P9"],
            c4_teachers="fast",
            recommended_caps=False,
            cap_microusd=None,
            cap_for=[],
            directory=offers,
            inputs=inputs,
            prompt=prompt_file,
            student_bundle=bundle,
            exports=None,
            environment_file=None,
            champion_repo=tmp_path,
            poet_repo=tmp_path,
            start_pack=0,
            pack_count=None,
        )
    )
    # 2 base cases (51 and 401 -> 8 slots) + 1 brief case (51 -> 4 slots) = 12 slots (100% retained!).
    assert sum(b["slots"] for b in compiled) == 12
    for batch in compiled:
        manifest = json.loads((offers / (batch["batch"] + ".json")).read_bytes())
        assert {arm["model"]: arm["budget_microusd"] for arm in manifest["arms"]} == {
            "deepseek/deepseek-v4.1-flash-1017": 25_000, v3.CLOSE: 45_000,
        }
    assert {b["program"]["variant"] for b in compiled} == {"base", "brief"}


@pytest.mark.parametrize("exclusion", ["row", "index", "group", "export_only", "concurrent", "mixed_effort"])
def test_c5_requires_all_draws_usable_for_measurement(tmp_path, monkeypatch, exclusion):
    from lab_arena.collection_pool_source import NoCorrectionState

    entry, split = _install_fake_p9_sources(monkeypatch)
    offers, inputs, exports = (tmp_path / name for name in ("offers", "inputs", "exports"))
    offers.mkdir()
    inputs.mkdir()
    store_private_json(inputs / (entry["partition"][7:] + ".json"), split)
    (exports / "snapshots").mkdir(parents=True)
    monkeypatch.setenv("LAB_ARENA_COLLECTION_EXPORT_DIRECTORY", str(exports))
    sid = "P9-s10000000"
    raw = schedule._pack(v3.program("C1", "P9", "base"), [{"scenario_id": sid}],
                         v3.TEACHERS, schedule.RECOMMENDED_CAPS_MICROUSD, repeats=4)
    raw["followups"] = ["C4", "C5"]
    spec = xp.load_experiment(raw, PROMPT)
    batch = spec.batch_id
    write_new(offers / (batch + ".json"), raw)
    dataset = sha256(sid.encode()).hexdigest()
    archive = exports / batch / (dataset + ".zip")
    archive.parent.mkdir()
    observations = []
    with ZipFile(archive, "w") as z:
        for model in v3.TEACHERS:
            for repeat in range(1, 5):
                rid = f"run-{len(observations):02d}"
                passed = repeat <= 2
                row = freeze_row(rid, model, repeat, passed, family="P9", variant="base", ordinal=0)
                row.update(batch_id=batch, settings_sha256=spec.settings_hash, provider_route=raw["routes"][model])
                row["experiment"]["program"] = raw["program"]
                if not observations:
                    if exclusion == "row":
                        row["sampled_privacy"] = {"selected": 1, "sampled_out": 2, "revision": "a" * 64}
                    elif exclusion == "mixed_effort":
                        row["experiment"].update(reasoning_effort="none", reasoning_control=False)
                    elif exclusion == "export_only":
                        row["training_export_exclusion"] = "reasoning_on_output"
                        row["tokens"]["reasoning_tokens"] = 10
                blob = json.dumps(row).encode()
                z.writestr("trajectories/" + rid + ".jsonl", blob)
                observations.append({
                    "run_id": rid, "model": model, "repeat": repeat, "batch": batch,
                    "row_sha256": "sha256:" + sha256(blob).hexdigest(), "pass": passed,
                })
    archive.chmod(0o600)
    group = dict(dataset_sha256="sha256:" + dataset, file=archive.name,
                 archive_sha256=sha256(archive.read_bytes()).hexdigest(),
                 released=[obs["run_id"] for obs in observations])
    # A frozen index may record a later review without rewriting the row.
    # Conversely older snapshots may predate the summary entirely.
    if exclusion == "index":
        group["diagnostic_runs"] = {observations[0]["run_id"]: "sampled_privacy"}
    elif exclusion == "group":
        group["training_exclusion"] = "retired_desk_policy_state_conflict"
    index = json.dumps({"offers": {batch: {sid: group}}}).encode()
    digest = sha256(index).hexdigest()
    path = exports / "snapshots" / (digest + ".json")
    path.write_bytes(index)
    path.chmod(0o600)
    write_new(exports / "current.json", {"snapshot": digest})

    def no_source(*args, **kwargs):
        raise NoCorrectionState()

    monkeypatch.setattr("lab_arena.collection_pool_source.funded_source", no_source)
    if exclusion == "concurrent":
        original = schedule.publish

        def concurrent(packs, *args, **kwargs):
            assert [p["program"]["collection"] for p in packs] == ["C5"]
            assert len(original(packs, *args, **kwargs)) == 1
            return original(packs, *args, **kwargs)

        monkeypatch.setattr(schedule, "publish", concurrent)
    reviewed, = schedule.stage_followups(directory=offers, inputs=inputs, exports=exports,
                                         prompt=PROMPT, database=None, objects=None)
    proof = dict(schema="collection.pass-rate-selection.v1", snapshot=digest,
                 scenario_id=sid, observations=observations)
    sweep = schedule._pack(v3.program("C5", "P9", "base", selection=schedule._hash(proof)),
                           [{"scenario_id": sid}], v3.TEACHERS, schedule.RECOMMENDED_CAPS_MICROUSD, repeats=4)
    if exclusion == "concurrent":
        v3.verify_selection(proof, sweep, prompt=PROMPT, offers=offers)
        assert reviewed["observations"] == 24 and reviewed["staged"] == []
        assert len(list(offers.glob("pool-*.json"))) == 2
    elif exclusion != "export_only":
        assert reviewed["staged"] == []
        assert reviewed["observations"] == {"group": 0, "mixed_effort": 24}.get(exclusion, 23)
        with pytest.raises(ValueError, match="calibration row"):
            v3.verify_selection(proof, sweep, prompt=PROMPT, offers=offers)
    else:
        v3.verify_selection(proof, sweep, prompt=PROMPT, offers=offers)
        staged, = reviewed["staged"]
        assert staged["program"] == sweep["program"] and reviewed["observations"] == 24


def _followup_window(root, monkeypatch, count=16):
    entry, split = _install_fake_p9_sources(monkeypatch)
    offers, inputs, exports = (root / name for name in ("offers", "inputs", "exports"))
    offers.mkdir(parents=True)
    store_private_json(inputs / (entry["partition"][7:] + ".json"), split)
    (exports / "snapshots").mkdir(parents=True)
    ids = [f"P9-s{v3.BAND + n}" for n in range(count)]
    raw = schedule._pack(v3.program("C1", "P9", "base"), [{"scenario_id": sid} for sid in ids],
                         v3.TEACHERS, schedule.RECOMMENDED_CAPS_MICROUSD, repeats=4)
    raw["followups"] = ["C4", "C5"]
    batch = xp.load_experiment(raw, PROMPT).batch_id
    write_new(offers / (batch + ".json"), raw)
    (exports / batch).mkdir()
    groups = {}
    for n, sid in enumerate(ids):
        key = sha256(sid.encode()).hexdigest()
        path = exports / batch / (key + ".zip")
        row = freeze_row(sid, v3.CLOSE, 1, False, family="P9", variant="base", ordinal=n)
        row["experiment"]["program"] = raw["program"]
        with ZipFile(path, "w") as archive:
            archive.writestr("trajectories/" + sid + ".jsonl", json.dumps(row))
        path.chmod(0o600)
        groups[sid] = dict(file=path.name, dataset_sha256="sha256:" + key,
                           archive_sha256=sha256(path.read_bytes()).hexdigest(), released=[sid])
    blob = freeze.encoded({"offers": {batch: groups}})
    snapshot = sha256(blob).hexdigest()
    path = exports / "snapshots" / (snapshot + ".json")
    path.write_bytes(blob)
    path.chmod(0o600)
    write_new(exports / "current.json", {"snapshot": snapshot})

    def source(db, objects, parent, rid, prompt, **kwargs):
        assert batch == parent
        return dict(scenario_id=rid, student_model=v3.CLOSE, checkpoint_sha256=sha256(rid.encode()).hexdigest(),
                    rejected={"role": "assistant", "content": rid}, rejected_fatal=True, failure={})

    monkeypatch.setattr("lab_arena.collection_pool_source.funded_source", source)
    return dict(directory=offers, inputs=inputs, exports=exports, prompt=PROMPT,
                database=None, objects=None, max_cases=count)


def test_changed_archive_does_not_mark_a_review(tmp_path, monkeypatch):
    args = _followup_window(tmp_path, monkeypatch, count=1)
    archive, = args["exports"].glob("*/*.zip")
    archive.write_bytes(archive.read_bytes()[:-1])
    with pytest.raises(ValueError, match="changed baseline archive"):
        schedule.stage_followups(**args)
    assert not (args["inputs"] / "program-followups").exists()


def test_review_uses_the_archive_bytes_that_passed_verification(tmp_path, monkeypatch):
    args = _followup_window(tmp_path, monkeypatch, count=1)
    original = schedule.read_file

    def read_and_rotate(path, **kwargs):
        data = original(path, **kwargs)
        if path.suffix == ".zip":
            path.rename(path.with_suffix(".retired"))
        return data

    monkeypatch.setattr(schedule, "read_file", read_and_rotate)
    result = schedule.stage_followups(**args)
    assert len(result) == 1 and len(result[0]["staged"]) == 1


@pytest.mark.parametrize("damage", ["empty", "batch", "scenario", "dataset_sha256"])
def test_corrupt_review_marker_cannot_silently_skip_evidence(tmp_path, monkeypatch, damage):
    args = _followup_window(tmp_path, monkeypatch, count=1)
    assert len(schedule.stage_followups(**args)) == 1
    mark, = (args["inputs"] / "program-followups").glob("*/*.json")
    marker = json.loads(mark.read_bytes())
    marker[damage] = "changed"
    mark.write_text("" if damage == "empty" else json.dumps(marker))
    with pytest.raises(ValueError):
        schedule.stage_followups(**args)
    assert len(list(args["directory"].glob("pool-*.json"))) == 2


def test_followup_progress_only_reports_saved_groups(tmp_path, monkeypatch):
    from io import StringIO

    args = _followup_window(tmp_path, monkeypatch, count=10)
    original = schedule.publish
    progress = StringIO()

    def interrupt(packs, *params, **kwargs):
        if len(packs) == 2:
            raise RuntimeError("stop before last publication")
        return original(packs, *params, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(schedule, "publish", interrupt)
        with pytest.raises(RuntimeError, match="last publication"):
            schedule.stage_followups(**args, progress=progress)
    assert [json.loads(line) for line in progress.getvalue().splitlines()] == [
        {"followup_checkpoint": {"reviews": 4, "offers": 4}},
        {"followup_checkpoint": {"reviews": 8, "offers": 8}},
    ]
    assert len(list((args["inputs"] / "program-followups").glob("*/*.json"))) == 8
    assert len(schedule.stage_followups(**args)) == 2


def test_publication_expands_only_slots_in_requested_scenarios(tmp_path, monkeypatch):
    args = _followup_window(tmp_path, monkeypatch, count=16)
    keys = schedule.slot_keys
    visited = set()

    def observe(*params, **kwargs):
        for slot in keys(*params, **kwargs):
            visited.add(slot[1])
            yield slot

    monkeypatch.setattr(schedule, "slot_keys", observe)
    args["max_cases"] = 1
    review, = schedule.stage_followups(**args)
    assert len(review["staged"]) == 1
    assert visited == {review["scenario"]}


def test_followups_share_inventory_and_match_one_case_publications(tmp_path, monkeypatch):
    separate = _followup_window(tmp_path / "serial", monkeypatch)
    expected = [schedule.stage_followups(**{**separate, "max_cases": 1})[0] for _ in range(16)]
    together = _followup_window(tmp_path / "together", monkeypatch)
    scans = []
    original = schedule.publish

    def counted(packs, *args, **kwargs):
        scans.append(len(packs))
        return original(packs, *args, **kwargs)

    monkeypatch.setattr(schedule, "publish", counted)
    assert schedule.stage_followups(**together) == expected
    assert schedule.stage_followups(**together) == []

    def files(root):
        return {path.relative_to(root): path.read_bytes() for path in root.rglob("*.json")}

    for key in ("directory", "inputs"):
        assert files(separate[key]) == files(together[key])
    assert sum(scans) == 16 and len(scans) <= 4


def test_concurrent_correction_owner_cannot_shift_other_results(tmp_path, monkeypatch):
    args = _followup_window(tmp_path, monkeypatch, count=4)
    original = schedule.publish

    def concurrent(packs, prompt, directory, inputs, **kwargs):
        # Another publisher wins only the second decision with different teachers.
        rival = schedule._pack(packs[1]["program"], packs[1]["cases"], (v3.FAR, v3.MISTRAL_LARGE),
                               schedule.RECOMMENDED_CAPS_MICROUSD)
        assert original([rival], prompt, directory, inputs)
        return original(packs, prompt, directory, inputs, **kwargs)

    monkeypatch.setattr(schedule, "publish", concurrent)
    results = schedule.stage_followups(**args)
    assert [len(r["staged"]) for r in results] == [1, 0, 1, 1]
    for r in results:
        for offer in r["staged"]:
            path = args["directory"] / (offer["batch"] + ".json")
            assert json.loads(path.read_bytes())["cases"][0]["scenario_id"] == r["scenario"]
    assert schedule.stage_followups(**args) == []


def test_partial_marker_write_resumes_without_republishing(tmp_path, monkeypatch):
    from scripts import prepare_collection_experiment as prep

    args = _followup_window(tmp_path, monkeypatch, count=4)
    original = prep.store_private_json
    marked = []

    def interrupt(path, value):
        if "program-followups" in path.parts:
            if marked:
                raise RuntimeError("interrupted during checkpoint")
            marked.append(path)
        return original(path, value)

    with monkeypatch.context() as mp:
        mp.setattr(prep, "store_private_json", interrupt)
        with pytest.raises(RuntimeError, match="during checkpoint"):
            schedule.stage_followups(**args)
    assert len(marked) == 1 and marked[0].exists()
    assert len(list(args["directory"].glob("pool-*.json"))) == 5
    resumed = schedule.stage_followups(**args)
    assert len(resumed) == 3 and all(not r["staged"] for r in resumed)
    assert schedule.stage_followups(**args) == []


def test_followup_interrupted_publication_resumes_without_duplicate_purchases(tmp_path, monkeypatch):
    from scripts import prepare_collection_experiment as prep

    args = _followup_window(tmp_path, monkeypatch, count=6)
    original = prep.store_private_json
    writes = []

    def stop_on_second(path, value):
        if path.parent == args["directory"]:
            writes.append(path)
            if len(writes) == 2:
                raise RuntimeError("interrupted while publishing")
        original(path, value)

    with monkeypatch.context() as mp:
        mp.setattr(prep, "store_private_json", stop_on_second)
        with pytest.raises(RuntimeError, match="interrupted"):
            schedule.stage_followups(**args)
    assert len(list(args["directory"].glob("pool-*.json"))) == 2
    assert not (args["inputs"] / "program-followups").exists()
    resumed = schedule.stage_followups(**args)
    assert len(resumed) == 6 and resumed[0]["staged"] == []
    assert sum(len(case["staged"]) for case in resumed) == 5
    assert len(list(args["directory"].glob("pool-*.json"))) == 7
    assert schedule.stage_followups(**args) == []


def test_stage_followups_prioritizes_c3_and_c2_over_c1_and_rightsizes_fast_c4_caps(
    tmp_path, monkeypatch
):
    patched, fake_split = _install_fake_p9_sources(monkeypatch)
    offers = tmp_path / "offers"
    offers.mkdir()
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    store_private_json(inputs / f"{patched['partition'][7:]}.json", fake_split)
    exports = tmp_path / "exports"
    (exports / "snapshots").mkdir(parents=True)

    c1_sid = f"P9-s{v3.BAND + 1}"
    c1_raw = schedule._pack(
        v3.program("C1", "P9", "base"),
        [{"scenario_id": c1_sid}],
        v3.TEACHERS,
        {**dict.fromkeys(v3.TEACHERS, 45_000), "moonshotai/kimi-k3.1-pro": 180_000},
        repeats=4,
    )
    c1_raw["followups"] = ["C4", "C5"]

    c2_sid = f"P9-s{3 * v3.BAND + 2}"
    c2_raw = schedule._pack(
        v3.program("C2", "P9", "review"),
        [{"scenario_id": c2_sid}],
        v3.REMAINING_TEACHERS,
        {**dict.fromkeys(v3.REMAINING_TEACHERS, 45_000), "moonshotai/kimi-k3.1-pro": 180_000},
        repeats=4,
    )

    c3_sid = f"P9-s{2 * v3.BAND + 3}"
    c3_raw = schedule._pack(
        v3.program("C3", "P9", "brief"),
        [{"scenario_id": c3_sid}],
        (v3.INKLING_STUDENT,),
        {v3.INKLING_STUDENT: 15_000},
    )

    roster_offers = {}
    fake_sources = {}
    for sid, variant, role, fail_model, raw in (
        (c1_sid, "base", "expert", "moonshotai/kimi-k3.1-pro", c1_raw),
        (c2_sid, "review", "expert", "moonshotai/kimi-k3.1-pro", c2_raw),
        (c3_sid, "brief", "student", v3.INKLING_STUDENT, c3_raw),
    ):
        spec = xp.load_experiment(raw, PROMPT)
        write_new(offers / f"{spec.batch_id}.json", raw)
        ordinal = v3.identity(sid)[2]
        ds_sha = sha256(f"ds-{sid}".encode()).hexdigest()
        zip_path = exports / spec.batch_id / f"{ds_sha}.zip"
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        rid = f"fail-{spec.batch_id}-{ordinal}"
        with ZipFile(zip_path, "w", compression=ZIP_DEFLATED) as zf:
            zf.writestr("metadata.json", json.dumps({"dataset_sha256": f"sha256:{ds_sha}"}))
            traj = freeze_row(rid, fail_model, 1, False, family="P9", variant=variant, ordinal=ordinal)
            traj["batch_id"] = spec.batch_id
            traj["experiment"]["program"] = deepcopy(raw["program"])
            traj["experiment"]["role"] = role
            zf.writestr(f"trajectories/{rid}.jsonl", json.dumps(traj))
        zip_path.chmod(0o600)
        roster_offers[spec.batch_id] = {
            sid: {
                "file": f"{ds_sha}.zip",
                "dataset_sha256": f"sha256:{ds_sha}",
                "archive_sha256": sha256(zip_path.read_bytes()).hexdigest(),
                "released": [rid],
            }
        }
        fake_sources[(spec.batch_id, rid)] = {
            "schema": "collection.funded-student.v1",
            "scenario_id": sid,
            "student_model": fail_model,
            "checkpoint_sha256": sha256(f"cp-{rid}".encode()).hexdigest(),
            "rejected": {"role": "assistant", "content": f"bad-{rid}"},
            "rejected_fatal": True,
            "failure": {},
        }

    snap_bytes = freeze.encoded({"schema": "collection.private-export-index.v1", "offers": roster_offers})
    snap_sha = sha256(snap_bytes).hexdigest()
    snap_file = exports / "snapshots" / f"{snap_sha}.json"
    snap_file.write_bytes(snap_bytes)
    snap_file.chmod(0o600)
    write_new(exports / "current.json", {"snapshot": snap_sha})
    monkeypatch.setattr(
        "lab_arena.collection_pool_source.funded_source",
        lambda db, objs, batch, rid, p, **kw: fake_sources[(batch, rid)],
    )

    # Bounded tick 1 (max_cases=1): C3 (student) MUST be reconciled before C2 and C1!
    step1 = schedule.stage_followups(
        directory=offers,
        inputs=inputs,
        exports=exports,
        prompt=PROMPT,
        database=None,
        objects=None,
        max_cases=1,
        include_c2=True,
        include_c3=True,
        c4_teachers="fast",
        frontier_families=["P9"],
    )
    assert [r["scenario"] for r in step1] == [c3_sid]
    [frontier] = step1[0]["staged"]
    rescue = json.loads((offers / (frontier["batch"] + ".json")).read_bytes())
    assert len(rescue["arms"]) == 2
    assert all(a["model"] in schedule.FRONTIER_C4_TEACHERS for a in rescue["arms"])
    assert all(a["budget_microusd"] == schedule.RECOMMENDED_CAPS_MICROUSD[a["model"]] for a in rescue["arms"])


    # Bounded tick 2 (max_cases=1): C2 (review) MUST be reconciled before C1 (base),
    # and fast C4 teachers get right-sized 25k/45k caps instead of inheriting Kimi's 180k!
    step2 = schedule.stage_followups(
        directory=offers,
        inputs=inputs,
        exports=exports,
        prompt=PROMPT,
        database=None,
        objects=None,
        max_cases=1,
        include_c2=True,
        include_c3=True,
        c4_teachers="fast",
    )
    assert [r["scenario"] for r in step2] == [c2_sid]
    [c2_rescue] = step2[0]["staged"]
    c4_doc = json.loads((offers / (c2_rescue["batch"] + ".json")).read_bytes())
    arm_caps = {a["model"]: a["budget_microusd"] for a in c4_doc["arms"]}
    assert arm_caps == {
        "deepseek/deepseek-v4.1-flash-1017": 25_000,
        v3.CLOSE: 45_000,
    }

    # With `--collections C3,C2`, the remaining C1 base pack is skipped cleanly.
    assert (
        schedule.stage_followups(
            directory=offers,
            inputs=inputs,
            exports=exports,
            prompt=PROMPT,
            database=None,
            objects=None,
            max_cases=10,
            include_c2=True,
            include_c3=True,
            collections="C3,C2",
        )
        == []
    )


def test_scale_overnight_layers_inkling_c3_and_wave2_c2_alongside_expand_overnight(
    monkeypatch, tmp_path, capsys
):
    _install_fake_p9_sources(monkeypatch)
    prompt_file = tmp_path / "prompt.json"
    write_new(prompt_file, PROMPT)
    offers = tmp_path / "offers"
    inputs = tmp_path / "inputs"
    common = [
        "--family",
        "P9",
        "--prompt",
        str(prompt_file),
        "--directory",
        str(offers),
        "--inputs",
        str(inputs),
        "--champion-repo",
        str(tmp_path),
        "--poet-repo",
        str(tmp_path),
    ]

    # Seed baseline C1 + C2 + expand-overnight + one partial legacy C3 canary into `offers`:
    assert schedule.cli(["C1", "--cap-microusd", "95000", "--followups", *common]) == 0
    capsys.readouterr()
    assert schedule.cli(["C2", "--cap-microusd", "95000", "--followups", *common]) == 0
    capsys.readouterr()
    assert schedule.cli(["expand-overnight", "--recommended-caps", "--followups", *common]) == 0
    capsys.readouterr()
    assert (
        schedule.cli(
            [
                "C3",
                "--student-model",
                v3.INKLING_STUDENT,
                "--cap-microusd",
                "12000",
                "--ordinal-start",
                "0",
                "--ordinal-count",
                "1",
                *common,
            ]
        )
        == 0
    )
    capsys.readouterr()

    # Now compile scale-overnight into the SAME offers directory (default recommended caps & follow-ups):
    assert schedule.cli(["scale-overnight", "--ordinal-count", "4", *common]) == 0
    out_scale = json.loads(capsys.readouterr().out)
    # Wave-1 Inkling C3 (0..199 across 3 bands = 4,800, minus the 1-case base canary = -8 -> 4,792)
    # + Wave-2 Inkling C3 (400..403 across 3 bands = 12 * 8 = 96)
    # + Wave-2 C2 (400..403 across 2 bands * 6 teachers * 8 repeats = 384) = 5,272 new/non-conflicting slots!
    assert out_scale["slots"] == 5_272

    for b in out_scale["batches"]:
        raw = json.loads((offers / f"{b['batch']}.json").read_text())
        assert raw["followups"] == ["C4"]
        ordinals = [v3.identity(c["scenario_id"])[2] for c in raw["cases"]]
        assert all(n not in v3.A15_RESERVED_ORDINALS for n in ordinals)
        if raw["program"]["collection"] == "C3":
            assert [a["model"] for a in raw["arms"]] == [v3.INKLING_STUDENT]
            assert [a["budget_microusd"] for a in raw["arms"]] == [15_000]
            assert [a["repeats"] for a in raw["arms"]] == [8]
        else:
            assert raw["program"]["collection"] == "C2"
            assert all(n >= 400 for n in ordinals)
            assert all(a["repeats"] == 8 for a in raw["arms"])

    conf = (Path(__file__).resolve().parents[2] / "deploy" / "leadpoet-collection-v3-followups.conf").read_text()
    assert "--max-cases 16" in conf and "timeout 40s" in conf


def test_scale_extension_keeps_unowned_cases_in_a_partly_owned_chunk(monkeypatch, tmp_path, capsys):
    _install_fake_p9_sources(monkeypatch)
    prompt = tmp_path / "prompt.json"
    offers = tmp_path / "offers"
    write_new(prompt, PROMPT)
    common = [
        "--family", "P9", "--prompt", str(prompt), "--directory", str(offers),
        "--inputs", str(tmp_path / "inputs"), "--champion-repo", str(tmp_path),
        "--poet-repo", str(tmp_path), "--ordinal-start", "400",
    ]

    def stage(count):
        assert schedule.cli(["scale-overnight", "--ordinal-count", str(count), *common]) == 0
        capsys.readouterr()
        return {p.name: p.read_bytes() for p in offers.glob("pool-*.json")}

    start = stage(4)
    extended = stage(6)
    assert start.items() <= extended.items()
    manifests = [json.loads(data) for data in extended.values()]
    slots = [k for raw in manifests for k in schedule.slot_keys(raw)]
    assert len(slots) == len(set(slots)) == 6 * (3 * 8 + 2 * len(v3.TEACHERS) * 8)
    assert stage(6) == extended


def test_frontier_rescues_rotate_and_exclude_the_failed_generator():
    pool = schedule._normalize_c4_teachers("frontier")
    assert pool == ("moonshotai/kimi-k3.1-pro", v3.FAR, "mistralai/mistral-large-4-0")
    picks = [schedule.funded_rescue_teachers(pool, v3.INKLING_STUDENT, f"sha256:{n:064x}", rotate=True)
             for n in range(3)]
    assert picks == [(pool[0], pool[1]), (pool[1], pool[2]), (pool[2], pool[0])]
    for model in pool:
        pair = schedule.funded_rescue_teachers(pool, model, "sha256:" + "a" * 64, rotate=True)
        assert set(pair) == set(pool) - {model}
