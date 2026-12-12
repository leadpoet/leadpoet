"""Tests for Inkling-2-Mini student support, right-sized program caps, auto Phala vault sealing, and --replace-active."""

from __future__ import annotations

from copy import deepcopy
import json
import re
from types import SimpleNamespace
import uuid

from bittensor_wallet import Keypair
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import pytest

from lab_arena import (
    collection_cli,
    collection_experiment as xp,
    collection_intake as intake,
    collection_programs as v3,
    contracts,
    miner_cli,
)
from lab_arena.chain import wallet_signature_verifier
from lab_arena.collection_checkpoint import prepare_student_source, validate_student_source
from lab_arena.collection_intake import GENERATOR_ROUTES, GeneratorRoute
from lab_arena.collection_node_runs import RESTATEMENTS, node_trajectory, verified_restatements
from scripts import collection_program_schedule as schedule
from scripts import freeze_sales_sandbox as freeze
from scripts.prepare_collection_experiment import sign, store_private_json
from tests.lab_arena.collection_judge_test import PROMPT
from tests.lab_arena.sales_training_freeze_test import row as freeze_row


def test_approved_students_and_inkling_admission_gate(monkeypatch, tmp_path):
    assert v3.QWEN_STUDENT == "qwen/qwen3.5-4b"
    assert v3.QWEN_STUDENT_REVISION == "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
    assert v3.INKLING_STUDENT == "thinkingmachines/inkling-2-mini"
    assert v3.INKLING_STUDENT_REVISION == "ed40e7da625f594fc9c4990f5f66be24873c22d7"
    assert v3.STUDENT == v3.QWEN_STUDENT
    assert v3.STUDENT_REVISION == v3.QWEN_STUDENT_REVISION
    assert v3.APPROVED_STUDENTS == {
        v3.QWEN_STUDENT: v3.QWEN_STUDENT_REVISION,
        v3.INKLING_STUDENT: v3.INKLING_STUDENT_REVISION,
    }
    assert v3.is_approved_student("ThinkingMachines/Inkling-2-Mini", v3.INKLING_STUDENT_REVISION)
    assert v3.is_approved_student("Qwen/Qwen3.5-4B", v3.QWEN_STUDENT_REVISION)
    assert not v3.is_approved_student(v3.INKLING_STUDENT, v3.QWEN_STUDENT_REVISION)
    assert not v3.is_approved_student("unapproved/model", v3.INKLING_STUDENT_REVISION)
    assert not v3.is_approved_student(None, v3.INKLING_STUDENT_REVISION)

    with pytest.raises(ValueError, match="exact untuned"):
        v3.hosted_student_route(v3.QWEN_STUDENT)
    assert v3.hosted_student_route("ThinkingMachines/Inkling-2-Mini").tag == "primeintellect/fp4"
    with monkeypatch.context() as mp:
        mp.setitem(
            GENERATOR_ROUTES,
            v3.QWEN_STUDENT,
            GeneratorRoute(v3.QWEN_STUDENT_REVISION, "deepinfra/bf16"),
        )
        assert v3.hosted_student_route("Qwen/Qwen3.5-4B").tag == "deepinfra/bf16"

    key = Ed25519PrivateKey.generate()
    pk = tmp_path / "gate.pem"
    pk.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    pk.chmod(0o600)

    entry = deepcopy(v3.sandbox("P9"))
    entry["family"] = "P79"
    item = {"artifact_sha256": "sha256:" + "b" * 64}
    entry["evidence"] = {
        "independent_solver": dict(item, tested=200, matched=200),
        "teacher": dict(item, tested=50, passed=46, misses_reviewed=4),
        "lazy_policies": dict(
            item, failures=["suppress_all", "release_all", "copy_first", "cite_nothing"]
        ),
        "patterns": dict(item, distinct=200),
        "student": dict(
            item,
            model="ThinkingMachines/Inkling-2-Mini",
            model_revision=v3.INKLING_STUDENT_REVISION,
            tested=50,
            passed=22,
        ),
        "partition": dict(item, split_sha256=entry["partition"]),
    }
    assert v3.verify_admission(sign(entry, pk), key.public_key()) == entry

    no_rev = deepcopy(entry)
    no_rev["evidence"]["student"].pop("model_revision")
    assert v3.verify_admission(sign(no_rev, pk), key.public_key()) == no_rev

    wrong_rev = deepcopy(entry)
    wrong_rev["evidence"]["student"]["model_revision"] = v3.QWEN_STUDENT_REVISION
    with pytest.raises(ValueError, match="gates"):
        v3.verify_admission(sign(wrong_rev, pk), key.public_key())

    wrong_model = deepcopy(entry)
    wrong_model["evidence"]["student"] = dict(item, model="qwen/qwen3.5-9b", tested=50, passed=22)
    with pytest.raises(ValueError, match="gates"):
        v3.verify_admission(sign(wrong_model, pk), key.public_key())


def _mock_native_sources(monkeypatch, family="P9", seed=10_000_000):
    entry = v3.sandbox(family)
    tool_spec = {
        "type": "function",
        "function": {"name": "commit_plan", "parameters": {"type": "object"}},
    }
    system_template = "Tools: {names} Today: {today}"
    today_text = "2026-11-29"
    prompt_text = f"Resolve outreach for {family}-s{seed}"
    system_text = system_template.format(names="commit_plan", today=today_text)

    class World:
        def __init__(self):
            self.s = {}
            self.log = []

    class Branch:
        run_any = SimpleNamespace(
            SYSTEM=system_template,
            TODAY_TEXT=today_text,
            think_free=lambda s: re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL),
        )
        base = SimpleNamespace(collect=lambda ws: {})

        @staticmethod
        def fresh(task, scratch):
            scratch.mkdir(parents=True, exist_ok=True)
            return World(), [tool_spec]

        @staticmethod
        def dispatch(world, scratch, name, arguments):
            args = json.loads(arguments) if isinstance(arguments, str) else arguments
            world.s["plan"] = args["disposition"]
            world.log.append(name)
            return json.dumps({"ok": True, "disposition": args["disposition"]})

        @staticmethod
        def snapshot(task, world, scratch, answer=None):
            snap = {"files": {}, "log": list(world.log), "state": dict(world.s)}
            if answer is not None:
                snap["answer"] = answer
            return snap

        @staticmethod
        def history_of(folder):
            lines = [
                json.loads(line)
                for line in (folder / "transcript.jsonl").read_text().splitlines()
                if line.strip()
            ]
            messages = [
                {
                    k: v
                    for k, v in m.items()
                    if k not in ("reasoning", "reasoning_content", "raw_content", "finish_reason", "_sn71_original_message_index")
                }
                for m in lines
            ]
            turns = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
            return {"messages": messages, "turns": turns, "nudges": [], "lines": lines}

        @staticmethod
        def replay(task, hist, scratch, upto=None, grade=False):
            world, tools = Branch.fresh(task, scratch)
            limit = len(hist["turns"]) if upto is None else upto
            for idx in hist["turns"][:limit]:
                for call in hist["messages"][idx].get("tool_calls", ()):
                    Branch.dispatch(world, scratch, call["function"]["name"], call["function"]["arguments"])
            return {"differs": None, "world": world, "ws": scratch, "tools": tools}

        @staticmethod
        def locate(task, hist, end, scratch, grade):
            return {"branch": 0, "rejected_fatal": True}

    def grade_fn(task, end):
        ok = end.get("state", {}).get("plan") == "hold" and end.get("answer") == "Done."
        return {
            "score": 1 if ok else 0,
            "credits": {"dispositions": 1 if ok else 0},
            **({} if ok else {"hard_fail": "suppressed_contact_released"}),
        }

    partition = {"manifest": "fixture"}
    monkeypatch.setattr(
        v3,
        "_builtins",
        lambda: {
            family: {
                "sha256:" + freeze.digest({**entry, "partition": "sha256:" + freeze.digest(partition)}): {
                    **entry,
                    "partition": "sha256:" + freeze.digest(partition),
                }
            }
        },
    )
    updated_entry = v3.sandbox(family)
    builders = SimpleNamespace(
        source_revision=updated_entry["builder"],
        KEYS=re.compile(r"sk-or-v1-[A-Za-z0-9]{20,}"),
        branch=Branch,
        heldout=SimpleNamespace(found_in=lambda _: False),
        guard=SimpleNamespace(stamped=lambda plain: plain.get("guard") == "guarded"),
        build=lambda task, s, shape=None, product=None: {
            "id": f"{task}-template",
            "prompt": prompt_text,
            "files": {},
            "guard": "guarded",
        },
        plain=lambda task: task,
        training_partition=lambda fam, seed=None: partition,
        training_identity=lambda task, shape=None: {
            "template_id": family,
            "rule_pool": "fixture",
            "tool_variant": "base",
        },
        grade=grade_fn,
        perfect=lambda task: {"answer": "Done."},
    )
    harness = SimpleNamespace(source_revision="1" * 40)
    monkeypatch.setattr(
        "lab_arena.collection_node_runs.admit_built_split",
        lambda b, task, shape, part: {
            "template_id": family,
            "rule_pool": "fixture",
            "tool_variant": "base",
            "manifest_sha256": freeze.digest(part),
        },
    )
    return harness, builders, system_text, prompt_text


def _make_dossier(folder, *, model, disposition, repeat=0, family="P9", seed=10_000_000, system_text="", prompt_text=""):
    folder.mkdir(parents=True, exist_ok=True)
    call_id = "call-1"
    args_str = json.dumps({"disposition": disposition})
    tool_out = json.dumps({"ok": True, "disposition": disposition})
    passed = disposition == "hold"
    grade = {
        "score": 1 if passed else 0,
        "credits": {"dispositions": 1 if passed else 0},
        **({} if passed else {"hard_fail": "suppressed_contact_released"}),
    }
    transcript = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": prompt_text},
        {
            "role": "assistant",
            "content": "",
            "reasoning": "Check suppression list before scheduling.",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": "commit_plan", "arguments": args_str},
                }
            ],
            "finish_reason": "tool_calls",
        },
        {"role": "tool", "tool_call_id": call_id, "content": tool_out},
        {
            "role": "assistant",
            "content": "Done.",
            "reasoning": "Plan committed cleanly.",
            "finish_reason": "stop",
        },
    ]
    out = {
        "files": {},
        "log": ["commit_plan"],
        "state": {"plan": disposition},
        "answer": "Done.",
    }
    meta = {
        "local": True,
        "model": model,
        "repeat": repeat,
        "finish": "answered",
        "last_finish_reason": "stop",
    }
    trace = {"task": family, "seed": seed, "guard": "guarded"}
    (folder / "trace.json").write_text(json.dumps(trace), encoding="utf8")
    (folder / "meta.json").write_text(json.dumps(meta), encoding="utf8")
    (folder / "out.json").write_text(json.dumps(out), encoding="utf8")
    (folder / "check.json").write_text(json.dumps(grade), encoding="utf8")
    (folder / "transcript.jsonl").write_text(
        "".join(json.dumps(m) + "\n" for m in transcript), encoding="utf8"
    )
    return {
        name: (folder / name).read_text(encoding="utf8")
        for name in ("trace.json", "meta.json", "transcript.jsonl", "out.json", "check.json")
    }


def test_inkling_node_trajectory_checkpoint_restatement_and_provenance(monkeypatch, tmp_path):
    harness, builders, system_text, prompt_text = _mock_native_sources(monkeypatch)
    pass_files = _make_dossier(
        tmp_path / "ink-pass",
        model="ThinkingMachines/Inkling-2-Mini",
        disposition="hold",
        repeat=0,
        system_text=system_text,
        prompt_text=prompt_text,
    )
    traj = node_trajectory(
        pass_files,
        harness=harness,
        builders=builders,
        producer_run_id="ink-node-0",
        student_model="ThinkingMachines/Inkling-2-Mini",
        model_revision=v3.INKLING_STUDENT_REVISION,
        repeat=0,
    )
    assert traj["model"] == v3.INKLING_STUDENT
    assert traj["model_revision"] == v3.INKLING_STUDENT_REVISION
    assert traj["verified_task_pass"] is True
    assert traj["messages"][2]["reasoning"] == "Check suppression list before scheduling."

    with pytest.raises(ValueError, match="unexpected student weights"):
        node_trajectory(
            pass_files,
            harness=harness,
            builders=builders,
            producer_run_id="ink-node-bad",
            student_model="ThinkingMachines/Inkling-2-Mini",
            model_revision=v3.QWEN_STUDENT_REVISION,
            repeat=0,
        )

    fail_dir = tmp_path / "ink-fail"
    _make_dossier(
        fail_dir,
        model=v3.INKLING_STUDENT,
        disposition="release",
        repeat=1,
        system_text=system_text,
        prompt_text=prompt_text,
    )
    src = prepare_student_source(
        harness,
        builders,
        fail_dir,
        model=v3.INKLING_STUDENT,
        model_revision=v3.INKLING_STUDENT_REVISION,
    )
    assert src["student_model"] == v3.INKLING_STUDENT
    assert src["student_model_revision"] == v3.INKLING_STUDENT_REVISION
    assert validate_student_source(harness, builders, src) == src

    with pytest.raises(ValueError, match="invalid local student weights"):
        prepare_student_source(
            harness,
            builders,
            fail_dir,
            model=v3.INKLING_STUDENT,
            model_revision=v3.QWEN_STUDENT_REVISION,
        )

    key = Ed25519PrivateKey.generate()
    pk = tmp_path / "node-signer.pem"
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

    src_hash = xp._hash(src)
    receipt = sign(
        {
            "schema": "collection.poet-student-sources.v2",
            "producer": "inkling-node",
            "split_sha256": v3.sandbox("P9")["partition"],
            "sources": {
                src_hash: {
                    "role": "untuned_student",
                    "model": v3.INKLING_STUDENT,
                    "model_revision": v3.INKLING_STUDENT_REVISION,
                    "source_run_id": "ink-fail-1",
                    "rights": "owned_synthetic_training_and_review",
                    "split": "training",
                }
            },
        },
        pk,
    )
    raw = schedule._pack(
        v3.program("C4", "P9", "base", source_kind="node_student"),
        [v3.source_case(src)],
        (v3.CLOSE, v3.FAR),
        dict.fromkeys((v3.CLOSE, v3.FAR), 25_000),
        receipts=receipt,
    )
    spec = xp.load_experiment(raw, PROMPT)
    assert xp.verify_provenance(spec, receipt, {src_hash: src})["producer"] == "inkling-node"

    # Verify 8-draw Inkling restatement bundle & rejection of mixed-model 8-draw groups.
    monkeypatch.setattr(
        "lab_arena.collection_node_runs.restatement_verifier",
        lambda _: SimpleNamespace(verify_restatement=lambda teacher, rec: rec["repeat"] != 7),
    )
    teacher = freeze_row("teacher-1", v3.CLOSE, 1, True)
    teacher["builder_commit"] = builders.source_revision
    bundle = tmp_path / "restate-bundle"
    records = {}
    for rep in range(8):
        rec = {
            "schema": "poet.student-restatement.v1",
            "producer_run_id": f"ink-restate-{rep}",
            "student_model": v3.INKLING_STUDENT,
            "model_revision": v3.INKLING_STUDENT_REVISION,
            "teacher_run_id": "teacher-1",
            "teacher_trajectory_sha256": "sha256:" + "c" * 64,
            "checkpoint_sha256": "sha256:" + "d" * 64,
            "message_index": 2,
            "repeat": rep,
            "provider_response": {
                "id": f"resp-{rep}",
                "model": v3.INKLING_STUDENT,
                "choices": [{"message": teacher["messages"][2], "finish_reason": "stop"}],
            },
            "student_action": teacher["messages"][2],
        }
        digest = xp._hash(rec)
        records[digest] = rec["producer_run_id"]
        store_private_json(bundle / "restatements" / (digest[7:] + ".json"), rec)
    signed_restate = sign(
        {
            "schema": RESTATEMENTS,
            "producer": "inkling-node",
            "records": records,
            "rights": "owned_synthetic_training_and_review",
        },
        pk,
    )
    store_private_json(bundle / "restatements.json", signed_restate)
    accepted = list(
        verified_restatements(
            bundle, builders=builders, public_key=key.public_key(), teacher_by_id=lambda _: teacher
        )
    )
    assert len(accepted) == 7

    # Mixing 4 Qwen + 4 Inkling draws in one checkpoint group must fail completeness.
    mixed_bundle = tmp_path / "mixed-restate"
    mixed_records = {}
    for rep in range(8):
        is_ink = rep < 4
        model_id = v3.INKLING_STUDENT if is_ink else v3.QWEN_STUDENT
        model_rev = v3.INKLING_STUDENT_REVISION if is_ink else v3.QWEN_STUDENT_REVISION
        rec = {
            "schema": "poet.student-restatement.v1",
            "producer_run_id": f"mix-restate-{rep}",
            "student_model": model_id,
            "model_revision": model_rev,
            "teacher_run_id": "teacher-1",
            "teacher_trajectory_sha256": "sha256:" + "c" * 64,
            "checkpoint_sha256": "sha256:" + "d" * 64,
            "message_index": 2,
            "repeat": rep,
            "provider_response": {
                "id": f"mix-{rep}",
                "model": model_id,
                "choices": [{"message": teacher["messages"][2], "finish_reason": "stop"}],
            },
            "student_action": teacher["messages"][2],
        }
        digest = xp._hash(rec)
        mixed_records[digest] = rec["producer_run_id"]
        store_private_json(mixed_bundle / "restatements" / (digest[7:] + ".json"), rec)
    store_private_json(
        mixed_bundle / "restatements.json",
        sign(
            {
                "schema": RESTATEMENTS,
                "producer": "inkling-node",
                "records": mixed_records,
                "rights": "owned_synthetic_training_and_review",
            },
            pk,
        ),
    )
    with pytest.raises(ValueError, match="incomplete eight-draw"):
        list(
            verified_restatements(
                mixed_bundle,
                builders=builders,
                public_key=key.public_key(),
                teacher_by_id=lambda _: teacher,
            )
        )


def _student_row(run, model, revision, rep, passed, *, family="P9", variant="base", reasoning_text="Concise suppression check."):
    r = freeze_row(run, model, rep, passed, family=family, variant=variant, ordinal=145, student=True)
    r["model"] = model
    r["model_revision"] = revision
    r["messages"][-1]["reasoning"] = reasoning_text
    return r


def test_native_freeze_keep_short_reasoning_and_student_model_isolation(tmp_path, monkeypatch):
    teachers = [
        freeze_row("close-pass", freeze.CLOSE, 1, True),
        freeze_row("far-pass", freeze.FAR, 1, True),
    ]
    for cid, student_model in (
        ("expert-c4", freeze.CLOSE),
        ("qwen-c4", v3.QWEN_STUDENT),
    ):
        c4 = freeze_row(cid, freeze.FAR, 1, True)
        c4["experiment"]["role"] = "continuation"
        c4["experiment"]["program"].update(
            collection="C4",
            source_kind="node_student" if cid == "qwen-c4" else "funded_failure",
        )
        c4["student_model_for_test"] = student_model
        teachers.append(c4)

    def single_qwen_stream(*_):
        for t in teachers:
            if t["experiment"]["role"] == "continuation":
                prior = t.pop("student_model_for_test")
                t_copy = deepcopy(t)
                yield t_copy, {
                    "run_id": t_copy["run_id"],
                    "scenario_id": t_copy["scenario_id"],
                    "split": t_copy["split"],
                    "context": t_copy["messages"][:2],
                    "chosen": t_copy["messages"][2],
                    "tools": [],
                    "rejected": {
                        "role": "assistant",
                        "content": "release",
                        "reasoning": "Skipped suppression lookup.",
                    },
                    "student_model": prior,
                    "source_sha256": "aa",
                    "checkpoint_sha256": "bb",
                    "step_checks": {"same_pre_state": True},
                }, "arc"
            else:
                yield t, None, "arc"

    monkeypatch.setattr(freeze, "packs", single_qwen_stream)

    # Use 3/8 passes on P9 base to verify A2 (2..6 passes), A12 (>=3 base passes), AND A3 pairing all 5 failures!
    qwen_nodes = []
    for family, variant in (("P9", "base"), ("P9", "brief"), ("P9", "review"), ("P10", "base")):
        for i in range(8):
            passed = i < 3 if (family, variant) == ("P9", "base") else i < 4
            # Make repeat 0 have short reasoning and repeat 1 have over-limit (>10 words) reasoning
            thought = (
                " ".join(["verbose"] * 20)
                if (family, variant, i) == ("P9", "base", 1)
                else "Short step rationale."
            )
            qwen_nodes.append(
                _student_row(
                    f"qwen-{family}-{variant}-{i}",
                    v3.QWEN_STUDENT,
                    v3.QWEN_STUDENT_REVISION,
                    i,
                    passed,
                    family=family,
                    variant=variant,
                    reasoning_text=thought,
                )
            )
    qwen_restate = dict(
        _student_row("qwen-restate", v3.QWEN_STUDENT, v3.QWEN_STUDENT_REVISION, 0, True),
        teacher_run_id="close-pass",
    )

    dest = tmp_path / "qwen-freeze"
    manifest = freeze.freeze(
        tmp_path,
        dest,
        snapshot="2" * 64,
        short_words=10,
        node_rows=[(r, "qwen-bundle") for r in qwen_nodes],
        restated=[qwen_restate],
    )
    assert manifest["student_model"] == v3.QWEN_STUDENT
    assert manifest["positive_corrections"] == {"student": 1, "expert": 1}
    # P9 base has 3 passes and 5 failures, P10 base has 4 passes and 4 failures -> A3 has 5 + 4 = 9 pairs!
    assert manifest["arm_counts"]["A3"]["examples"] == 9
    assert manifest["arm_counts"]["A2"]["examples"] == 7

    # Default materialize strips reasoning on non-A6 arms.
    default_a1 = tmp_path / "default-A1.jsonl"
    freeze.materialize(dest, "A1", default_a1)
    rows_default_a1 = [json.loads(line) for line in default_a1.read_text().splitlines()]
    assert all(r["messages"][-1]["reasoning_content"] == "" for r in rows_default_a1)

    # materialize with --keep-short-reasoning preserves concise reasoning on A1-A4, A8, A9, A11-A14
    # while stripping over-limit (>10 words) reasoning and keeping A5/A7 stripped.
    for arm in freeze.ARM_ORDER:
        out_path = tmp_path / f"short-{arm}.jsonl"
        assert (
            freeze.materialize(dest, arm, out_path, keep_short_reasoning=True)
            == manifest["arm_counts"][arm]["examples"]
        )
    short_a1 = {
        r["run_id"]: r["messages"][-1]["reasoning_content"]
        for r in map(json.loads, (tmp_path / "short-A1.jsonl").read_text().splitlines())
    }
    assert short_a1["qwen-P9-base-0"] == "Short step rationale."
    assert short_a1["qwen-P9-base-1"] == ""  # >10 words stripped!

    short_a3 = json.loads((tmp_path / "short-A3.jsonl").read_text().splitlines()[0])
    assert short_a3["chosen"]["messages"][-1]["reasoning_content"] == "Short step rationale."
    assert short_a3["rejected"]["messages"][-1]["reasoning_content"] == "Short step rationale."

    short_a8 = json.loads((tmp_path / "short-A8.jsonl").read_text())
    assert short_a8["chosen"]["messages"][-1]["reasoning_content"] == "The recipient withdrew consent."
    # The student side of a correction pair never carries its reasoning (lab ruling, PR 1861).
    assert short_a8["rejected"]["messages"][-1]["reasoning_content"] == ""

    short_a9 = json.loads((tmp_path / "short-A9.jsonl").read_text())
    assert short_a9["chosen"]["messages"][-1]["reasoning_content"] == "The recipient withdrew consent."

    short_a11 = json.loads((tmp_path / "short-A11.jsonl").read_text())
    assert short_a11["messages"][-1]["reasoning_content"] == "Concise suppression check."

    short_a14_groups = [
        json.loads(line) for line in (tmp_path / "short-A14.jsonl").read_text().splitlines()
    ]
    by_id = {
        m["run_id"]: m["row"]["messages"][-1]["reasoning_content"]
        for g in short_a14_groups
        for m in g["members"]
    }
    assert by_id["qwen-P9-base-0"] == "Short step rationale."
    assert by_id["qwen-P9-base-1"] == ""

    # A5 and A7 remain reasoning-stripped controls even when keep_short_reasoning=True.
    short_a5 = json.loads((tmp_path / "short-A5.jsonl").read_text())
    short_a7 = json.loads((tmp_path / "short-A7.jsonl").read_text())
    assert short_a5["messages"][-1]["reasoning_content"] == ""
    assert short_a7["messages"][-1]["reasoning_content"] == ""

    # Test CLI materialize --keep-short-reasoning flag directly.
    cli_a12_ctrl = tmp_path / "cli-A12-ctrl.jsonl"
    freeze.main(
        [
            "materialize",
            "--bundle",
            str(dest),
            "--arm",
            "A12",
            "--control",
            "--keep-short-reasoning",
            "--output",
            str(cli_a12_ctrl),
        ]
    )
    ctrl_rows = [json.loads(line) for line in cli_a12_ctrl.read_text().splitlines()]
    assert any(r["messages"][-1]["reasoning_content"] == "Short step rationale." for r in ctrl_rows)

    # Now test mixed Qwen + Inkling snapshot: omitting --student-model must fail closed,
    # while passing --student-model cleanly isolates each student architecture!
    qwen_c4 = freeze_row("ink-c4", freeze.FAR, 1, True)
    qwen_c4["experiment"]["role"] = "continuation"
    qwen_c4["experiment"]["program"].update(collection="C4", source_kind="node_student")
    ink_c4 = freeze_row("qwen-c4-2", freeze.FAR, 1, True)
    ink_c4["experiment"]["role"] = "continuation"
    ink_c4["experiment"]["program"].update(collection="C4", source_kind="node_student")

    def mixed_stream(*_):
        yield freeze_row("close-pass", freeze.CLOSE, 1, True), None, "arc"
        for item, smodel in ((qwen_c4, v3.INKLING_STUDENT), (ink_c4, v3.QWEN_STUDENT)):
            yield item, {
                "run_id": item["run_id"],
                "scenario_id": item["scenario_id"],
                "split": item["split"],
                "context": item["messages"][:2],
                "chosen": item["messages"][2],
                "tools": [],
                "rejected": {"role": "assistant", "content": "release"},
                "student_model": smodel,
                "source_sha256": "aa",
                "checkpoint_sha256": "bb",
                "step_checks": {"same_pre_state": True},
            }, "arc"

    monkeypatch.setattr(freeze, "packs", mixed_stream)
    inkling_nodes = [
        _student_row(
            f"ink-P9-base-{i}",
            v3.INKLING_STUDENT,
            v3.INKLING_STUDENT_REVISION,
            i,
            i < 4,
        )
        for i in range(8)
    ]
    for r in inkling_nodes:
        if r["verified_task_pass"] is False:
            r["messages"][-1]["content"] = "unverified student action"
    ink_restate = dict(
        _student_row("ink-restate", v3.INKLING_STUDENT, v3.INKLING_STUDENT_REVISION, 0, True),
        teacher_run_id="close-pass",
    )

    with pytest.raises(ValueError, match="multiple student models"):
        freeze.freeze(
            tmp_path,
            tmp_path / "mixed-fail",
            snapshot="3" * 64,
            node_rows=[(r, "n") for r in qwen_nodes + inkling_nodes],
            restated=[qwen_restate, ink_restate],
        )

    qwen_isolated = tmp_path / "qwen-isolated"
    m_qwen = freeze.freeze(
        tmp_path,
        qwen_isolated,
        snapshot="3" * 64,
        node_rows=[(r, "n") for r in qwen_nodes + inkling_nodes],
        restated=[qwen_restate, ink_restate],
        student_model=v3.QWEN_STUDENT,
    )
    assert m_qwen["student_model"] == v3.QWEN_STUDENT
    from zipfile import ZipFile
    with ZipFile(qwen_isolated / "sources.zip") as archive:
        assert "restatements/ink-restate.jsonl" not in archive.namelist()
        assert all(f"runs/{row['run_id']}.jsonl" not in archive.namelist() for row in inkling_nodes)
        assert all(f"runs/{row['run_id']}.jsonl" in archive.namelist() for row in qwen_nodes)

    for arm in ("A1", "A2", "A3", "A4", "A8", "A10", "A11", "A12", "A13", "A14"):
        text = (qwen_isolated / "arms" / f"{arm}.jsonl").read_text()
        assert "ink-" not in text
        assert m_qwen["arm_counts"][arm]["examples"] > 0

    ink_isolated = tmp_path / "ink-isolated"
    m_ink = freeze.freeze(
        tmp_path,
        ink_isolated,
        snapshot="3" * 64,
        node_rows=[(r, "n") for r in qwen_nodes + inkling_nodes],
        restated=[qwen_restate, ink_restate],
        student_model=v3.INKLING_STUDENT,
    )
    assert m_ink["student_model"] == v3.INKLING_STUDENT
    for arm in ("A4", "A8"):
        text = (ink_isolated / "arms" / f"{arm}.jsonl").read_text()
        assert "qwen-" not in text
        assert m_ink["arm_counts"][arm]["examples"] > 0
    assert all(m_ink["arm_counts"][arm]["examples"] == 0 for arm in freeze.BF16_ONLY_STUDENT_ARMS)


def test_explicit_model_caps_and_override_in_schedule(tmp_path, monkeypatch, capsys):
    from contextlib import contextmanager

    entry = v3.sandbox("P9")
    fake_split = {"partition": "fixture"}
    patched_entry = {**entry, "partition": "sha256:" + freeze.digest(fake_split)}
    monkeypatch.setattr(
        v3,
        "_builtins",
        lambda: {"P9": {"sha256:" + freeze.digest(patched_entry): patched_entry}},
    )

    @contextmanager
    def fake_workflow_sources(champion, poet, *, corrections=False, builder_revision=None):
        producer = SimpleNamespace(
            source_revision=patched_entry["builder"],
            training_partition=lambda fam, seed=None: fake_split,
            sandbox_v3=SimpleNamespace(
                tool_aliases=lambda fam, band: patched_entry["aliases"][v3.VARIANTS[band]]
            ),
        )
        yield SimpleNamespace(source_revision="1" * 40), producer

    monkeypatch.setattr(schedule, "workflow_sources", fake_workflow_sources)

    from scripts.collection_review import write_new

    prompt_file = tmp_path / "prompt.json"
    write_new(prompt_file, PROMPT)
    offers_default = tmp_path / "offers-default"
    inputs_default = tmp_path / "inputs-default"

    rc = schedule.cli(
        [
            "C1",
            "--family",
            "P9",
            "--pack-count",
            "1",
            "--cap-microusd",
            "100000",
            "--prompt",
            str(prompt_file),
            "--directory",
            str(offers_default),
            "--inputs",
            str(inputs_default),
            "--champion-repo",
            str(tmp_path),
            "--poet-repo",
            str(tmp_path),
            "--cap-for",
            "qwen/qwen3.8-27b=20000",
        ]
    )
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["slots"] == 24
    (pack_path,) = list(offers_default.glob("pool-*.json"))
    pack = json.loads(pack_path.read_text())
    caps_by_model = {arm["model"]: arm["budget_microusd"] for arm in pack["arms"]}
    expected_caps = {
        **dict.fromkeys(GENERATOR_ROUTES, 100000),
        "qwen/qwen3.8-27b": 20_000,
    }
    assert caps_by_model == expected_caps

    # Explicit --cap-microusd still sets uniform caps across non-overridden models.
    offers_uniform = tmp_path / "offers-uniform"
    inputs_uniform = tmp_path / "inputs-uniform"
    assert (
        schedule.cli(
            [
                "C1",
                "--family",
                "P9",
                "--pack-count",
                "1",
                "--cap-microusd",
                "95000",
                "--prompt",
                str(prompt_file),
                "--directory",
                str(offers_uniform),
                "--inputs",
                str(inputs_uniform),
                "--champion-repo",
                str(tmp_path),
                "--poet-repo",
                str(tmp_path),
            ]
        )
        == 0
    )
    capsys.readouterr()
    (uniform_path,) = list(offers_uniform.glob("pool-*.json"))
    uniform_pack = json.loads(uniform_path.read_text())
    assert {arm["budget_microusd"] for arm in uniform_pack["arms"]} == {95_000}


def test_auto_phala_vault_detection_legacy_opt_out_and_replace_active_topup(monkeypatch, capsys):
    from lead_order_vault import envelope, trust
    from tests.lead_order_vault.vault_test import (
        DEPLOYMENT,
        ENCRYPTION,
        MANAGEMENT_KEY,
        OPENROUTER_KEY,
        _identity,
    )

    key = Keypair.create_from_uri("//AutoVaultAndTopup")
    terms = intake.terms("live", intake.POOL_SCOPE, reward_rate_bps=13000)
    monkeypatch.setenv("OPENROUTER_API_KEY", OPENROUTER_KEY)
    monkeypatch.setenv("OPENROUTER_MANAGEMENT_KEY", MANAGEMENT_KEY)

    # 1. When deployment.json has a URL, collection-register auto-enables Phala vault sealing.
    monkeypatch.setattr(trust, "load_deployment", lambda: DEPLOYMENT)
    monkeypatch.setattr(trust, "connect", lambda _: (_identity(), None))
    monkeypatch.setattr(trust, "on_chain", lambda *_: "fixture-owner")

    posted = []
    new_reg_id = str(uuid.uuid4())
    session = SimpleNamespace(
        get=lambda *a, **kw: SimpleNamespace(status_code=200, json=lambda: terms),
        post=lambda url, **kw: posted.append((url, kw["json"]))
        or SimpleNamespace(status_code=200, json=lambda: {"registration_id": new_reg_id}),
    )
    args = miner_cli.build_parser().parse_args(
        [
            "collection-register",
            "--spend-limit-usd",
            "50",
            "--accept-terms",
            terms["terms_sha256"],
        ]
    )
    assert collection_cli.run(args, lambda _: key, session=session) == 0
    capsys.readouterr()
    assert len(posted) == 1
    assert OPENROUTER_KEY not in json.dumps(posted) and MANAGEMENT_KEY not in json.dumps(posted)
    raw_key, header = envelope.open_envelope(posted[0][1]["credentials"]["envelope"], ENCRYPTION)
    assert raw_key == OPENROUTER_KEY and header.miner_hotkey == key.ss58_address

    # 2. If deployment.json has a URL and attestation fails, fail closed without sending plaintext.
    posted.clear()
    monkeypatch.setattr(
        trust, "connect", lambda _: (_ for _ in ()).throw(trust.TrustError("bad quote"))
    )
    assert (
        collection_cli.run(
            args,
            lambda _: pytest.fail("wallet opened after failed vault attestation"),
            session=session,
        )
        == 2
    )
    assert not posted
    assert "No plaintext fallback" in capsys.readouterr().err

    # 3. --legacy-kms opts out explicitly when needed.
    legacy_args = miner_cli.build_parser().parse_args(
        [
            "collection-register",
            "--spend-limit-usd",
            "50",
            "--accept-terms",
            terms["terms_sha256"],
            "--legacy-kms",
        ]
    )
    assert collection_cli.run(legacy_args, lambda _: key, session=session) == 0
    capsys.readouterr()
    assert set(posted[0][1]["credentials"]) == {"openrouter_api_key", "openrouter_management_key"}

    # 4. Replacement is one signed registration write after the live statement.
    monkeypatch.setattr(trust, "connect", lambda _: (_identity(), None))
    active_id = str(uuid.uuid4())
    revoked_already = str(uuid.uuid4())
    replacement_id = str(uuid.uuid4())
    calls = []

    def topup_post(url, *, json, **kwargs):
        action = url.rsplit("/", 1)[-1]
        calls.append((action, json))
        if action == "statement":
            contracts.validate_signed_request(
                json,
                expected_scope=intake.SCOPE["statement"],
                expected_round_id=intake.scope_id("live"),
                now=json["timestamp"],
                verify_signature=wallet_signature_verifier,
            )
            return SimpleNamespace(
                status_code=200,
                json=lambda: {
                    "enrollments": [
                        {
                            "registration_id": active_id,
                            "revoked_at": None,
                            "task_scope": intake.POOL_SCOPE,
                            "priority": 0,
                            "available_microusd": 80_000,
                        },
                        {
                            "registration_id": revoked_already,
                            "revoked_at": "2026-11-28T00:00:00Z",
                            "task_scope": intake.POOL_SCOPE,
                            "available_microusd": 0,
                        },
                    ],
                    "jobs": [],
                },
            )
        assert action == "register"
        auth = json["authorization"]
        checked = contracts.validate_signed_request(
            auth,
            expected_scope=intake.SCOPE["register"],
            expected_round_id=intake.scope_id("live"),
            now=auth["timestamp"],
            verify_signature=wallet_signature_verifier,
        )
        assert checked["body"]["spend_limit_microusd"] == 50_000_000
        assert checked["body"]["priority"] == 0
        assert checked["body"]["replaces_registration_id"] == active_id
        assert "envelope" in json["credentials"]
        return SimpleNamespace(status_code=200, json=lambda: {"registration_id": replacement_id})

    topup_session = SimpleNamespace(
        get=lambda *a, **kw: SimpleNamespace(status_code=200, json=lambda: terms),
        post=topup_post,
    )
    for cli_argv in (
        [
            "collection-register",
            "--spend-limit-usd",
            "50",
            "--replace-active",
            "--accept-terms",
            terms["terms_sha256"],
        ],
        [
            "collection-topup",
            "--spend-limit-usd",
            "50",
            "--accept-terms",
            terms["terms_sha256"],
        ],
    ):
        calls.clear()
        parsed = miner_cli.build_parser().parse_args(cli_argv)
        assert collection_cli.run(parsed, lambda _: key, session=topup_session) == 0
        output = json.loads(capsys.readouterr().out)
        assert output == {
            "registration_id": replacement_id,
            "revoked_registration_ids": [active_id],
            "status": "register",
        }
        assert [c[0] for c in calls] == ["statement", "register"]

    # 5. If no active grant exists, --replace-active skips revoke and enrolls cleanly.
    empty_calls = []

    def fresh_post(url, *, json, **kwargs):
        action = url.rsplit("/", 1)[-1]
        empty_calls.append(action)
        if action == "statement":
            return SimpleNamespace(status_code=200, json=lambda: {"enrollments": [], "jobs": []})
        return SimpleNamespace(status_code=200, json=lambda: {"registration_id": replacement_id})

    fresh_session = SimpleNamespace(
        get=lambda *a, **kw: SimpleNamespace(status_code=200, json=lambda: terms),
        post=fresh_post,
    )
    parsed = miner_cli.build_parser().parse_args(
        [
            "collection-register",
            "--spend-limit-usd",
            "50",
            "--replace-active",
            "--accept-terms",
            terms["terms_sha256"],
        ]
    )
    assert collection_cli.run(parsed, lambda _: key, session=fresh_session) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["revoked_registration_ids"] == []
    assert empty_calls == ["statement", "register"]


def test_explicit_legacy_cap_replay_preserves_existing_c2_packs(tmp_path, monkeypatch):
    from hashlib import sha256
    import pathlib
    import shlex
    from zipfile import ZipFile
    from scripts.collection_review import write_new

    # C2 follow-ups keep the original explicit caps, not automatic small defaults.
    config = pathlib.Path("deploy/leadpoet-collection-v3-followups.conf").read_text()
    line = next(l for l in config.splitlines() if l.startswith("ExecStopPost="))
    argv = shlex.split(line.split("=", 1)[1])
    assert "--include-c2" in argv and "--use-default-caps" not in argv
    assert "/home/ec2-user/venv311/bin/python3" in argv

    # Validate C2 followups == ["C4"] allowed and ["C4", "C5"] rejected on C2.
    c2_opted = schedule._pack(
        v3.program("C2", "P9", "brief"),
        [{"scenario_id": "P9-s20000000"}],
        (v3.CLOSE, v3.FAR),
        dict.fromkeys((v3.CLOSE, v3.FAR), 100_000),
    )
    c2_opted["followups"] = ["C4"]
    assert xp.load_experiment(c2_opted, PROMPT).batch_id.startswith("pool-")
    c2_bad = deepcopy(c2_opted)
    c2_bad["followups"] = ["C4", "C5"]
    with pytest.raises(ValueError, match="follow-ups"):
        xp.load_experiment(c2_bad, PROMPT)

    offers = tmp_path / "offers"
    inputs = tmp_path / "inputs"
    exports = tmp_path / "exports"
    (exports / "snapshots").mkdir(parents=True)
    offers.mkdir()
    inputs.mkdir()

    fake_split = {"partition": "p9-fixture"}
    split_sha = "sha256:" + freeze.digest(fake_split)
    p9_entry = {**v3.sandbox("P9"), "partition": split_sha}
    monkeypatch.setattr(
        v3,
        "_builtins",
        lambda: {"P9": {"sha256:" + freeze.digest(p9_entry): p9_entry}},
    )
    store_private_json(inputs / (split_sha[7:] + ".json"), fake_split)

    # Pre-populate 3 existing base C4 funded_failure packs on ordinal 0 (P9-s10000000)
    # to prove brief and review get their own independent 3-source quota!
    for idx in range(3):
        base_src = {
            "schema": "collection.funded-student.v1",
            "origin": {"batch_id": "pool-" + "0" * 64, "job_id": str(uuid.uuid4()), "artifact_sha256": "a" * 64},
            "scenario_id": "P9-s10000000",
            "student_model": v3.CLOSE,
            "source_sha256": f"{idx:064x}",
            "branch_turn": 0,
            "checkpoint": {"messages": [], "tools": [], "state": {}, "files": {}, "log": []},
            "checkpoint_sha256": f"{idx + 100:064x}",
            "rejected": {"role": "assistant", "content": f"wrong-base-{idx}"},
            "rejected_fatal": True,
            "failure": {"reason": "incorrect_terminal_decision", "turn": 0},
            "split": {},
        }
        src_digest = xp._hash(base_src)
        store_private_json(inputs / (src_digest[7:] + ".json"), base_src)
        c4_base = schedule._pack(
            v3.program("C4", "P9", "base", source_kind="funded_failure"),
            [v3.source_case(base_src)],
            (v3.FAR, "nvidia/nemotron-3.5-super-vl"),
            dict.fromkeys((v3.FAR, "nvidia/nemotron-3.5-super-vl"), 100_000),
        )
        c4_spec = xp.load_experiment(c4_base, PROMPT)
        write_new(offers / (c4_spec.batch_id + ".json"), c4_base)

    # Stage ALREADY-PUBLISHED C2 brief and review packs WITHOUT "followups" and with 100,000 micro-USD caps.
    roster_offers = {}
    fake_sources = {}
    original_c2_bytes = {}
    for band, variant in ((2, "brief"), (3, "review")):
        sid = f"P9-s{band * v3.BAND}"  # ordinal 0
        c2_raw = schedule._pack(
            v3.program("C2", "P9", variant),
            [{"scenario_id": sid}],
            (v3.CLOSE, v3.FAR),
            dict.fromkeys((v3.CLOSE, v3.FAR), 100_000),
        )
        assert "followups" not in c2_raw
        c2_spec = xp.load_experiment(c2_raw, PROMPT)
        manifest_path = offers / (c2_spec.batch_id + ".json")
        write_new(manifest_path, c2_raw)
        original_c2_bytes[c2_spec.batch_id] = manifest_path.read_bytes()

        batch_dir = exports / c2_spec.batch_id
        batch_dir.mkdir()
        ds_hex = sha256(variant.encode()).hexdigest()
        archive_path = batch_dir / (ds_hex + ".zip")
        released = []
        with ZipFile(archive_path, "x") as z:
            z.writestr("metadata.json", freeze.encoded({"dataset_sha256": "sha256:" + ds_hex}))
            for rep, (model_name, passed) in enumerate(
                ((v3.CLOSE, False), (v3.CLOSE, False), (v3.FAR, False), (v3.FAR, True)), start=1
            ):
                rid = str(uuid.uuid4())
                released.append(rid)
                traj = freeze_row(rid, model_name, rep, passed, family="P9", variant=variant, ordinal=0)
                traj["batch_id"] = c2_spec.batch_id
                traj["experiment"]["program"] = c2_raw["program"]
                z.writestr(f"trajectories/{rid}.jsonl", freeze.encoded(traj))
                if not passed:
                    fake_sources[(c2_spec.batch_id, rid)] = {
                        "schema": "collection.funded-student.v1",
                        "origin": {"batch_id": c2_spec.batch_id, "job_id": rid, "artifact_sha256": "b" * 64},
                        "scenario_id": sid,
                        "student_model": model_name,
                        "source_sha256": sha256(rid.encode()).hexdigest(),
                        "branch_turn": 0,
                        "checkpoint": {"messages": traj["messages"][:2], "tools": [], "state": {}, "files": {}, "log": []},
                        "checkpoint_sha256": sha256((rid + ":cp").encode()).hexdigest(),
                        "rejected": {"role": "assistant", "content": f"bad-{variant}-{rep}"},
                        "rejected_fatal": True,
                        "failure": {"reason": "incorrect_terminal_decision", "turn": 0},
                        "split": traj["split"],
                    }
        archive_path.chmod(0o600)
        roster_offers[c2_spec.batch_id] = {
            sid: {
                "file": archive_path.name,
                "archive_sha256": sha256(archive_path.read_bytes()).hexdigest(),
                "dataset_sha256": "sha256:" + ds_hex,
                "released": released,
            }
        }

    snap_doc = {"schema": "collection.private-export-index.v1", "offers": roster_offers}
    snap_bytes = freeze.encoded(snap_doc)
    snap_digest = sha256(snap_bytes).hexdigest()
    snap_file = exports / "snapshots" / (snap_digest + ".json")
    snap_file.write_bytes(snap_bytes)
    snap_file.chmod(0o600)
    write_new(exports / "current.json", {"snapshot": snap_digest})

    monkeypatch.setattr(
        "lab_arena.collection_pool_source.funded_source",
        lambda db, objs, batch, rid, prompt, **kw: fake_sources[(batch, rid)],
    )

    # Default include_c2=False ignores un-opted C2 packs.
    assert (
        schedule.stage_followups(
            directory=offers,
            inputs=inputs,
            exports=exports,
            prompt=PROMPT,
            database=None,
            objects=None,
            max_cases=10,
        )
        == []
    )

    # Explicitly include C2; both variants retain the parent ceiling (and no C5).
    reviewed = schedule.stage_followups(
        directory=offers,
        inputs=inputs,
        exports=exports,
        prompt=PROMPT,
        database=None,
        objects=None,
        max_cases=10,
        reference_route="deepinfra/fp8",
        include_c2=True,
        recommended_c4_caps=False,
    )
    assert len(reviewed) == 2
    staged_batches = [b for item in reviewed for b in item["staged"]]
    assert len(staged_batches) == 6  # 3 brief failures + 3 review failures on ordinal 0!
    for batch_info in staged_batches:
        raw_c4 = json.loads((offers / (batch_info["batch"] + ".json")).read_bytes())
        assert raw_c4["program"]["collection"] == "C4"
        assert raw_c4["program"]["variant"] in {"brief", "review"}
        assert raw_c4["program"]["source_kind"] == "funded_failure"
        for arm in raw_c4["arms"]:
            assert arm["budget_microusd"] == 100_000

    # Original C2 manifests on disk remain byte-for-byte untouched, and zero C5 packs were created.
    for bid, orig_bytes in original_c2_bytes.items():
        assert (offers / (bid + ".json")).read_bytes() == orig_bytes
    assert not any(
        json.loads(p.read_bytes())["program"]["collection"] == "C5"
        for p in offers.glob("pool-*.json")
    )
    # Idempotent on subsequent tick.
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
        )
        == []
    )


def test_subnet_arms_s1_s2_s3_freeze_and_materialize_with_short_reasoning(tmp_path, monkeypatch):
    records = []

    def expert_run(run_id, model, rep, passed, *, family="P9", variant="base", ordinal=145, action=None, thought="Brief check."):
        r = freeze_row(run_id, model, rep, passed, family=family, variant=variant, ordinal=ordinal)
        r["experiment"]["program"]["collection"] = "C1" if variant == "base" else "C2"
        r["messages"][-1]["content"] = action if action is not None else ("hold" if passed else f"release-{run_id}")
        r["messages"][-1]["reasoning"] = thought
        r["native_grade"] = {"score": 1.0 if passed else 0.25}
        return r

    # 1. C1 base: 6 teachers x 4 repeats. Different policies cannot form an eight-draw S3 group.
    for m_idx, teacher_model in enumerate(v3.TEACHERS):
        for rep in range(1, 5):
            passed = (m_idx + rep) % 2 == 0
            records.append((expert_run(f"c1-{m_idx}-{rep}", teacher_model, rep, passed, variant="base"), None))

    # 2. C2 brief: four draws each from CLOSE and FAR, still two separate policies.
    for rep in range(1, 5):
        records.append((expert_run(f"c2-brief-close-{rep}", v3.CLOSE, rep, rep <= 2, variant="brief"), None))
        records.append((expert_run(f"c2-brief-far-{rep}", v3.FAR, rep, rep <= 3, variant="brief"), None))

    # 3. C2 review: CLOSE has 0 passes / 4 failures, FAR has 3 passes / 1 failure on P9-s30000145!
    # Also make FAR's 1 failure accidentally emit "hold" (identical visible action to FAR's passes) to verify S2 skips identical actions!
    for rep in range(1, 5):
        records.append((expert_run(f"c2-rev-close-{rep}", v3.CLOSE, rep, False, variant="review"), None))
    for rep in range(1, 4):
        records.append((expert_run(f"c2-rev-far-{rep}", v3.FAR, rep, True, variant="review", action="hold"), None))
    records.append((expert_run("c2-rev-far-same-action-fail", v3.FAR, 4, False, variant="review", action="hold"), None))

    # 4. Zero-variance C2 brief on P8-s20000008 (all 8 pass -> must be excluded from S3!).
    for rep in range(1, 5):
        records.append((expert_run(f"c2-p8-close-{rep}", v3.CLOSE, rep, True, family="P8", variant="brief", ordinal=8), None))
        records.append((expert_run(f"c2-p8-far-{rep}", v3.FAR, rep, True, family="P8", variant="brief", ordinal=8), None))

    # 5. C4 exact-state continuations across review (expert failure) and base (Inkling student failure).
    for cid, variant, smodel, skind in (
        ("c4-rev-expert", "review", v3.CLOSE, "funded_failure"),
        ("c4-base-ink", "base", v3.INKLING_STUDENT, "node_student"),
    ):
        c4 = expert_run(cid, v3.FAR, 1, True, variant=variant, action="hold-corrected", thought="Exact fork reasoning.")
        c4["experiment"]["role"] = "continuation"
        c4["experiment"]["program"].update(collection="C4", source_kind=skind)
        pair = {
            "run_id": cid,
            "scenario_id": c4["scenario_id"],
            "split": c4["split"],
            "context": c4["messages"][:2],
            "chosen": c4["messages"][2],
            "tools": [],
            "rejected": {"role": "assistant", "content": "release-wrong", "reasoning": "Bad fork thought."},
            "student_model": smodel,
            "source_sha256": "11",
            "checkpoint_sha256": "22",
            "step_checks": {"same_pre_state": True},
        }
        records.append((c4, pair))

    # 6. C5 high-effort pass-rate-only run (must never enter S1, S2, or S3).
    c5 = expert_run("c5-high", v3.FAR, 1, True, variant="base")
    c5["experiment"]["reasoning_effort"] = "high"
    c5["experiment"]["program"].update(collection="C5", use="pass_rate_only")
    c5["no_loss_turns"] = list(c5["label_turns"])
    records.append((c5, None))

    monkeypatch.setattr(freeze, "packs", lambda *_: ((r, p, "arc") for r, p in records))
    dest = tmp_path / "subnet-freeze"
    manifest = freeze.freeze(tmp_path, dest, snapshot="4" * 64, short_words=16)

    # ARM_ORDER and manifest["arm_counts"] remain strictly A1..A14.
    assert tuple(manifest["arm_counts"]) == freeze.ARM_ORDER
    assert tuple(manifest["subnet_arm_counts"]) == ("S1", "S2", "S3")

    # S1: 12 C1 passes + 5 C2 brief passes + 3 C2 review passes + 8 P8 C2 passes + 2 C4 passes = 30 passes (no C5!).
    assert manifest["subnet_arm_counts"]["S1"]["examples"] == 30
    # S2: 2 C4 forks + 12 C1 pairs + 3 C2 brief pairs + 4 C2 review cross-teacher pairs (CLOSE 0% -> paired with FAR;
    # FAR's identical-action failure skipped!) = 21 pairs!
    assert manifest["subnet_arm_counts"]["S2"]["examples"] == 21
    # S3 must stay empty: no policy has eight verified independent draws.
    assert manifest["subnet_arm_counts"]["S3"]["examples"] == 0

    # Materialize default (reasoning stripped) vs --keep-short-reasoning across S1, S2, S3.
    s1_default = tmp_path / "S1-default.jsonl"
    assert freeze.materialize(dest, "S1", s1_default) == 30
    assert all(
        json.loads(line)["messages"][-1]["reasoning_content"] == ""
        for line in s1_default.read_text().splitlines()
    )

    for arm in ("S1", "S2", "S3"):
        out_file = tmp_path / f"{arm}-short.jsonl"
        freeze.main(
            [
                "materialize",
                "--bundle",
                str(dest),
                "--arm",
                arm,
                "--keep-short-reasoning",
                "--output",
                str(out_file),
            ]
        )
        lines = [json.loads(line) for line in out_file.read_text().splitlines()]
        assert len(lines) == manifest["subnet_arm_counts"][arm]["examples"]

    s1_short = [json.loads(l) for l in (tmp_path / "S1-short.jsonl").read_text().splitlines()]
    assert not any(r["run_id"] == "c5-high" for r in s1_short)
    assert all(r["messages"][-1]["reasoning_content"] != "" for r in s1_short)

    s2_short = [json.loads(l) for l in (tmp_path / "S2-short.jsonl").read_text().splitlines()]
    # Verify every materialized S2 pair has distinct stripped actions AND includes cross-teacher review pairs!
    rejected_ids = {p["rejected"]["run_id"] for p in s2_short}
    assert {"c2-rev-close-1", "c2-rev-close-2", "c2-rev-close-3", "c2-rev-close-4"} <= rejected_ids
    assert "c2-rev-far-same-action-fail" not in rejected_ids
    for p in s2_short:
        assert p["chosen"]["messages"][-1]["content"] != p["rejected"]["messages"][-1]["content"]
        assert p["chosen"]["messages"][-1]["reasoning_content"] != ""

    s3_short = [json.loads(l) for l in (tmp_path / "S3-short.jsonl").read_text().splitlines()]
    for group in s3_short:
        assert len(group["members"]) == 8
        rewards = [m["reward"] for m in group["members"]]
        assert min(rewards) < max(rewards)
        assert all(not m["run_id"].startswith("c2-p8-") for m in group["members"])
        assert all(m["row"]["messages"][-1]["reasoning_content"] != "" for m in group["members"])



def test_signed_node_and_failure_checkpoint_match_the_funded_opening(monkeypatch, tmp_path):
    from lab_arena.collection_checkpoint import prepare_student_source, validate_student_source
    from lab_arena.collection_node_runs import FILES, node_trajectory
    from lab_arena import collection_programs as programs

    harness, builders, _, prompt = _mock_native_sources(monkeypatch)
    source = tmp_path / "local"
    system = ("Complete this sales workflow with the available workspace tools. "
              "Read the job instructions and use the sources provided. Finish with your answer.")
    _make_dossier(source, model=programs.STUDENT, disposition="release", system_text=system, prompt_text=prompt)
    meta = json.loads((source / "meta.json").read_text())
    meta["system_prompt_source"] = "funded-workflow-v1"
    (source / "meta.json").write_text(json.dumps(meta))

    def replay():
        return node_trajectory({name: (source / name).read_text() for name in FILES}, harness=harness,
                               builders=builders, producer_run_id="matched-opening", student_model=programs.STUDENT,
                               model_revision=programs.STUDENT_REVISION, repeat=0)

    row = replay()
    assert row["verified_task_pass"] is False and row["messages"][0] == {"role": "system", "content": system}
    failure = prepare_student_source(harness, builders, source, model=programs.STUDENT, model_revision=programs.STUDENT_REVISION)
    assert validate_student_source(harness, builders, failure) == failure
    assert failure["checkpoint"]["messages"][0] == row["messages"][0]

    del meta["system_prompt_source"]
    (source / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="frozen harness"):
        replay()
    meta["system_prompt_source"] = "funded-workflow-v1"
    (source / "meta.json").write_text(json.dumps(meta))
    transcript = (source / "transcript.jsonl").read_text().replace(system, system + " Extra.")
    (source / "transcript.jsonl").write_text(transcript)
    with pytest.raises(ValueError, match="frozen harness"):
        replay()
