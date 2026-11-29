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
        v3.hosted_student_route(v3.INKLING_STUDENT)
    with monkeypatch.context() as mp:
        mp.setitem(
            GENERATOR_ROUTES,
            v3.INKLING_STUDENT,
            GeneratorRoute(v3.INKLING_STUDENT_REVISION, "deepinfra/bf16"),
        )
        assert v3.hosted_student_route("ThinkingMachines/Inkling-2-Mini").tag == "deepinfra/bf16"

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
    r = freeze_row(run, model, rep, passed, family=family, variant=variant, student=True)
    r["model"] = model
    r["model_revision"] = revision
    r["messages"][-1]["reasoning"] = reasoning_text
    return r


def test_inkling_freeze_keep_short_reasoning_and_student_model_isolation(tmp_path, monkeypatch):
    teachers = [
        freeze_row("close-pass", freeze.CLOSE, 1, True),
        freeze_row("far-pass", freeze.FAR, 1, True),
    ]
    for cid, student_model in (
        ("expert-c4", freeze.CLOSE),
        ("ink-c4", v3.INKLING_STUDENT),
    ):
        c4 = freeze_row(cid, freeze.FAR, 1, True)
        c4["experiment"]["role"] = "continuation"
        c4["experiment"]["program"].update(
            collection="C4",
            source_kind="node_student" if cid == "ink-c4" else "funded_failure",
        )
        c4["student_model_for_test"] = student_model
        teachers.append(c4)

    def single_inkling_stream(*_):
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

    monkeypatch.setattr(freeze, "packs", single_inkling_stream)

    # Use 3/8 passes on P9 base to verify A2 (2..6 passes), A12 (>=3 base passes), AND A3 pairing all 5 failures!
    inkling_nodes = []
    for family, variant in (("P9", "base"), ("P9", "brief"), ("P9", "review"), ("P10", "base")):
        for i in range(8):
            passed = i < 3 if (family, variant) == ("P9", "base") else i < 4
            # Make repeat 0 have short reasoning and repeat 1 have over-limit (>10 words) reasoning
            thought = (
                " ".join(["verbose"] * 20)
                if (family, variant, i) == ("P9", "base", 1)
                else "Short step rationale."
            )
            inkling_nodes.append(
                _student_row(
                    f"ink-{family}-{variant}-{i}",
                    v3.INKLING_STUDENT,
                    v3.INKLING_STUDENT_REVISION,
                    i,
                    passed,
                    family=family,
                    variant=variant,
                    reasoning_text=thought,
                )
            )
    ink_restate = dict(
        _student_row("ink-restate", v3.INKLING_STUDENT, v3.INKLING_STUDENT_REVISION, 0, True),
        teacher_run_id="close-pass",
    )

    dest = tmp_path / "ink-freeze"
    manifest = freeze.freeze(
        tmp_path,
        dest,
        snapshot="2" * 64,
        short_words=10,
        node_rows=[(r, "ink-bundle") for r in inkling_nodes],
        restated=[ink_restate],
    )
    assert manifest["student_model"] == v3.INKLING_STUDENT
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
    assert short_a1["ink-P9-base-0"] == "Short step rationale."
    assert short_a1["ink-P9-base-1"] == ""  # >10 words stripped!

    short_a3 = json.loads((tmp_path / "short-A3.jsonl").read_text().splitlines()[0])
    assert short_a3["chosen"]["messages"][-1]["reasoning_content"] == "Short step rationale."
    assert short_a3["rejected"]["messages"][-1]["reasoning_content"] == "Short step rationale."

    short_a8 = json.loads((tmp_path / "short-A8.jsonl").read_text())
    assert short_a8["chosen"]["messages"][-1]["reasoning_content"] == "The recipient withdrew consent."
    assert short_a8["rejected"]["messages"][-1]["reasoning_content"] == "Skipped suppression lookup."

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
    assert by_id["ink-P9-base-0"] == "Short step rationale."
    assert by_id["ink-P9-base-1"] == ""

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
    qwen_c4 = freeze_row("qwen-c4", freeze.FAR, 1, True)
    qwen_c4["experiment"]["role"] = "continuation"
    qwen_c4["experiment"]["program"].update(collection="C4", source_kind="node_student")
    ink_c4 = freeze_row("ink-c4-2", freeze.FAR, 1, True)
    ink_c4["experiment"]["role"] = "continuation"
    ink_c4["experiment"]["program"].update(collection="C4", source_kind="node_student")

    def mixed_stream(*_):
        yield freeze_row("close-pass", freeze.CLOSE, 1, True), None, "arc"
        for item, smodel in ((qwen_c4, v3.QWEN_STUDENT), (ink_c4, v3.INKLING_STUDENT)):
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
    qwen_nodes = [
        _student_row(
            f"qwen-P9-base-{i}",
            v3.QWEN_STUDENT,
            v3.QWEN_STUDENT_REVISION,
            i,
            i < 4,
        )
        for i in range(8)
    ]
    qwen_restate = dict(
        _student_row("qwen-restate", v3.QWEN_STUDENT, v3.QWEN_STUDENT_REVISION, 0, True),
        teacher_run_id="close-pass",
    )

    with pytest.raises(ValueError, match="multiple student models"):
        freeze.freeze(
            tmp_path,
            tmp_path / "mixed-fail",
            snapshot="3" * 64,
            node_rows=[(r, "n") for r in inkling_nodes + qwen_nodes],
            restated=[ink_restate, qwen_restate],
        )

    ink_isolated = tmp_path / "ink-isolated"
    m_ink = freeze.freeze(
        tmp_path,
        ink_isolated,
        snapshot="3" * 64,
        node_rows=[(r, "n") for r in inkling_nodes + qwen_nodes],
        restated=[ink_restate, qwen_restate],
        student_model="ThinkingMachines/Inkling-2-Mini",
    )
    assert m_ink["student_model"] == v3.INKLING_STUDENT
    for arm in ("A1", "A2", "A3", "A4", "A8", "A10", "A11", "A12", "A13", "A14"):
        text = (ink_isolated / "arms" / f"{arm}.jsonl").read_text()
        assert "qwen-" not in text
        assert m_ink["arm_counts"][arm]["examples"] > 0

    qwen_isolated = tmp_path / "qwen-isolated"
    m_qwen = freeze.freeze(
        tmp_path,
        qwen_isolated,
        snapshot="3" * 64,
        node_rows=[(r, "n") for r in inkling_nodes + qwen_nodes],
        restated=[ink_restate, qwen_restate],
        student_model=v3.QWEN_STUDENT,
    )
    assert m_qwen["student_model"] == v3.QWEN_STUDENT
    for arm in ("A1", "A2", "A3", "A4", "A8", "A10", "A11", "A14"):
        text = (qwen_isolated / "arms" / f"{arm}.jsonl").read_text()
        assert "ink-" not in text
        assert m_qwen["arm_counts"][arm]["examples"] > 0


def test_default_right_sized_model_caps_and_explicit_override_in_schedule(tmp_path, monkeypatch, capsys):
    from contextlib import contextmanager

    assert set(schedule.DEFAULT_MODEL_CAPS_MICROUSD) == set(GENERATOR_ROUTES)
    assert schedule.DEFAULT_MODEL_CAPS_MICROUSD["deepseek/deepseek-v4-pro-0813"] == 35_000
    assert schedule.DEFAULT_MODEL_CAPS_MICROUSD["moonshotai/kimi-k3.1-pro"] == 35_000
    assert schedule.DEFAULT_MODEL_CAPS_MICROUSD["mistralai/mistral-large-4-0"] == 25_000
    assert schedule.DEFAULT_MODEL_CAPS_MICROUSD["qwen/qwen3.8-27b"] == 25_000
    assert schedule.DEFAULT_MODEL_CAPS_MICROUSD["deepseek/deepseek-v4.1-flash-1017"] == 15_000
    assert schedule.DEFAULT_MODEL_CAPS_MICROUSD["nvidia/nemotron-3.5-super-vl"] == 15_000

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
        **schedule.DEFAULT_MODEL_CAPS_MICROUSD,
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

    # 4. --replace-active (and collection-topup) queries live statement, revokes active grant, and registers new cap.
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
        if action == "revoke":
            checked = contracts.validate_signed_request(
                json,
                expected_scope=intake.SCOPE["revoke"],
                expected_round_id=intake.scope_id("live"),
                now=json["timestamp"],
                verify_signature=wallet_signature_verifier,
            )
            assert checked["body"] == {"registration_id": active_id}
            return SimpleNamespace(status_code=200, json=lambda: {"registration_id": active_id})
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
        assert [c[0] for c in calls] == ["statement", "revoke", "register"]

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
