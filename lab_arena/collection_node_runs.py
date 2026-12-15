"""Authenticate Poet node trajectories and replay the original local tools before training."""

from __future__ import annotations

from contextlib import nullcontext
import base64
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import tempfile

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import load_pem_public_key

from lab_arena import collection_judge as judge
from lab_arena.collection_checkpoint import (
    FILES,
    MAX_SOURCE_BYTES,
    correction_scenario,
    require_private_evidence,
    require_node_transcript,
    student_answer_complete,
)
from lab_arena.collection_programs import (
    STUDENT,
    STUDENT_REVISION,
    _hash,
    identity,
    is_approved_student,
    is_approved_student_checkpoint,
    is_eligible_training_ordinal,
    sandbox,
    sandbox_for_builder,
    initial_sandbox,
    SHA,
    producer_partition,
)
from lab_arena.collection_quality import admit_built_split
from scripts.collection_review import read_file

NODES = "collection.poet-native-runs.v3"
RESTATEMENTS = "collection.poet-restatements.v3"


def authenticated(document, public_key, schema):
    key = (
        load_pem_public_key(read_file(public_key, maximum=8192, private=False))
        if isinstance(public_key, (str, Path))
        else public_key
    )
    body = {k: v for k, v in document.items() if k != "signature"}
    if (
        not isinstance(key, Ed25519PublicKey)
        or set(body) - ({"registry_sha256"} if schema == NODES else set()) != {"schema", "producer", "records", "rights"}
        or ("registry_sha256" in body and not SHA.fullmatch(str(body["registry_sha256"])))
        or body.get("rights") != "owned_synthetic_training_and_review"
        or body["schema"] != schema
        or not isinstance(body["producer"], str)
        or not isinstance(body["records"], dict)
        or not 1 <= len(body["records"]) <= 10000
    ):
        raise ValueError("invalid signed Poet run index")
    try:
        key.verify(
            base64.b64decode(document["signature"], validate=True),
            judge._json(body).encode(),
        )
    except (KeyError, ValueError, TypeError, InvalidSignature) as exc:
        raise ValueError("invalid node index signature") from exc
    return body


def _read_record(folder, digest):
    import re

    if not re.fullmatch(r"sha256:[0-9a-f]{64}", str(digest)):
        raise ValueError("invalid node object identity")
    value = json.loads(
        read_file(folder / (digest[7:] + ".json"), maximum=MAX_SOURCE_BYTES * 3)
    )
    if _hash(value) != digest:
        raise ValueError("node dossier differs from signed input")
    return value


def native_assistant_sources(literal, hist, native, scratch):
    """Locate surviving original messages with the pinned reader's own filtering rules."""
    assistant = [m for m in literal if m.get("role") == "assistant"]
    if len(assistant) == len(hist["turns"]):
        return assistant, {}
    marker = "_sn71_original_message_index"
    if any(marker in message for message in literal):
        raise ValueError("unexpected reserved field in original student transcript")
    indexed = scratch / "indexed-history"
    indexed.mkdir(mode=0o700)
    (indexed / "transcript.jsonl").write_text(
        "".join(json.dumps({**m, marker: i}, ensure_ascii=False) + "\n" for i, m in enumerate(literal)),
        encoding="utf8",
    )
    mapped = native.history_of(indexed)
    if any(mapped[k] != hist[k] for k in ("messages", "turns", "nudges")):
        raise ValueError("student transcript indexing changed native replay")
    positions = [m[marker] for m in mapped["lines"] if m["role"] == "assistant"]
    if len(positions) != len(hist["turns"]):
        raise ValueError("student transcript could not be mapped to native decisions")
    return [literal[i] for i in positions], {
        "native_transcript": literal, "native_assistant_message_indices": positions
    }


def node_trajectory(
    original,
    *,
    harness,
    builders,
    producer_run_id,
    student_model,
    model_revision,
    repeat,
    extra_student_revisions=(),
):
    """Return a checked run, including an unfinished/rejected one. A node's grade is never authoritative."""
    from lab_arena.collection_checkpoint import _student_history, student_system_prompt

    if type(repeat) is not int or not 0 <= repeat < 8:
        raise ValueError("unexpected student repeat")
    if not is_approved_student_checkpoint(
        student_model, model_revision, extra_revisions=extra_student_revisions
    ):
        raise ValueError("unexpected student weights")
    if (
        set(original) != set(FILES)
        or sum(len(v.encode()) for v in original.values()) > MAX_SOURCE_BYTES
    ):
        raise ValueError("missing or oversized original node dossier")
    for name, data in original.items():
        value = (
            [json.loads(line) for line in data.splitlines() if line.strip()]
            if name.endswith(".jsonl")
            else json.loads(data)
        )
        if name == "transcript.jsonl":
            require_node_transcript(value)
        else:
            require_private_evidence(value)
        if builders.KEYS.search(data):
            raise ValueError("private credential in synthetic node log")
    spec = json.loads(original["trace.json"])
    scenario = f"{spec['task']}-s{spec['seed']}"
    family, variant, ordinal = identity(scenario)
    if not is_eligible_training_ordinal(ordinal):
        raise ValueError("node scenario overlaps reserved dev ordinals")
    entry = sandbox_for_builder(family, builders.source_revision)
    if entry["kind"] != "train":
        raise ValueError("wrong node producer or held-out sandbox")
    task = correction_scenario(builders, {"original": original})
    part = producer_partition(builders, family, spec["seed"])
    if _hash(part) != entry["partition"]:
        raise ValueError("node partition differs from registry")
    stamp = admit_built_split(builders, task, spec.get("shape"), part)
    meta = json.loads(original["meta.json"])
    options = meta.get("request_extra") or {}
    template = options.get("chat_template_kwargs") or {}
    # Each draw has its own seed. Keep all other request options bound to its sampler.
    decoding = {
        "temperature": meta.get("temperature"),
        "max_tokens": meta.get("max_tokens"),
        "reasoning_effort": options.get("reasoning_effort") or "unspecified",
        "enable_thinking": template.get("enable_thinking"),
        "options_sha256": _hash({k: v for k, v in options.items() if k != "seed"}),
        "max_tokens_lowered": bool((meta.get("fixes") or {}).get("max_tokens_lowered")),
    }
    end = json.loads(original["out.json"])
    if (
        meta.get("local") is not True
        or meta.get("model") != student_model
        or meta.get("repeat", meta.get("run")) != repeat
    ):
        raise ValueError("node run lacks exact local student identity")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        folder = root / "original"
        folder.mkdir()
        for name, data in original.items():
            (folder / name).write_text(data, encoding="utf8")
        br = builders.branch
        hist = br.history_of(folder)
        if len(hist["turns"]) > 256:
            raise ValueError("node trace too long for bounded replay")
        messages = hist["messages"]
        tools = br.replay(task, hist, root / "replay", grade=False)
        if tools["differs"] is not None:
            raise ValueError("native tool reply differs from deterministic replay")
        actual = br.snapshot(task, tools["world"], tools["ws"])
        if any(
            judge.digest(actual[k]) != judge.digest(end[k])
            for k in ("files", "log", "state")
        ):
            raise ValueError("node final state differs from replay")
        if messages[:2] != [
            {
                "role": "system",
                "content": student_system_prompt(br.run_any, tools["tools"], meta),
            },
            {"role": "user", "content": task["prompt"]},
        ]:
            raise ValueError("node input does not match its frozen harness")
        if builders.heldout.found_in(judge._json(messages)):
            raise ValueError("held-out data in node trace")
        complete = student_answer_complete(meta) and not hist["nudges"]
        answer = messages[-1].get("content") or "" if messages else ""
        if "think>" in answer:
            answer = br.run_any.think_free(answer).strip()
        if complete and (
            not hist["turns"]
            or messages[-1]["role"] != "assistant"
            or messages[-1].get("tool_calls")
            or answer != end.get("answer")
        ):
            raise ValueError("student completion is not the observed final answer")
        grade = builders.grade(task, end)
        if judge.digest(grade) != judge.digest(json.loads(original["check.json"])):
            raise ValueError("submitted node grade differs from native grade")
        history = _student_history(builders, task, hist, root / "states")
        passed = (
            (grade["score"] == 1 and not grade.get("hard_fail")) if complete else None
        )
        mistake = None
        if passed is False:
            located = br.locate(task, hist, end, root / "branch", grade)
            turn = located.get("branch")
            mistake = {
                "turn": turn,
                "check": grade.get("hard_fail")
                or next(
                    (k for k, v in grade.get("credits", {}).items() if v != 1),
                    "native_grade",
                ),
                "kind": "observed_branch" if type(turn) is int else "terminal_check",
            }
        literal = [
            json.loads(line)
            for line in original["transcript.jsonl"].splitlines()
            if line.strip()
        ]
        assistant, original_history = native_assistant_sources(literal, hist, br, root)
        for idx, native in zip(hist["turns"], assistant, strict=True):
            for name in ("reasoning", "reasoning_content"):
                if isinstance(native.get(name), str) and native[name]:
                    messages[idx][name] = native[name]
            if not messages[idx].get("reasoning") and not messages[idx].get(
                "reasoning_content"
            ):
                import re
                exposed = re.match(
                    r"^\s*<think>(.*?)</think>",
                    native.get("raw_content") or "",
                    re.DOTALL,
                )
                if exposed:
                    messages[idx]["reasoning"] = exposed[1]
        return {
            "run_id": producer_run_id,
            "model": student_model.lower(),
            "native_decoding": decoding,
            "repeat": repeat,
            "model_revision": model_revision,
            "role": "student",
            "scenario_id": scenario,
            "ordinal": ordinal,
            "variant": variant,
            "case_pattern": ordinal % entry["patterns"],
            "split": stamp,
            "messages": messages,
            **original_history,
            "tools": tools["tools"],
            "label_turns": hist["turns"],
            "no_loss_turns": [] if complete else hist["turns"],
            "verified_complete": bool(complete),
            "verified_task_pass": passed,
            "first_failed_check": mistake,
            "native_grade": grade,
            "state_history": history,
            "harness_commit": harness.source_revision,
            "builder_commit": builders.source_revision,
        }


def _node_registry(body):
    families = {identity(record["scenario_id"])[0] for record in body["records"].values()}
    if len(families) != 1:
        raise ValueError("signed node bundle must name exactly one sandbox")
    family, = families
    digest = body.get("registry_sha256", _hash(initial_sandbox(family)))
    sandbox(family, digest)
    return family, digest


@dataclass(frozen=True)
class SignedBundle:
    """The exact index selected for this download, even if the folder is replaced."""

    path: Path
    index_sha256: str


def _signed_index(bundle, public_key, schema):
    path = bundle.path if isinstance(bundle, SignedBundle) else Path(bundle)
    name = "nodes.json" if schema == NODES else "restatements.json"
    raw = read_file(path / name)
    selected = SignedBundle(path, sha256(raw).hexdigest())
    if isinstance(bundle, SignedBundle) and selected != bundle:
        raise ValueError(f"signed node index changed: {name}")
    return selected, authenticated(json.loads(raw), public_key, schema)


def pinned_node_registry(bundle, public_key):
    """Bind the replay to the index that selected its source checkout."""
    selected, body = _signed_index(bundle, public_key, NODES)
    return selected, _node_registry(body)


def node_registry(bundle, public_key):
    return pinned_node_registry(bundle, public_key)[1]


def verified_node_runs(
    bundle, *, harness, builders, public_key, extra_student_revisions=()
):
    selected, body = _signed_index(bundle, public_key, NODES)
    bundle = selected.path
    seen = set()
    draws = set()
    fields = {
        "producer_run_id",
        "scenario_id",
        "student_model",
        "model_revision",
        "repeat",
        "source_sha256",
    }
    for info in body["records"].values():
        if not isinstance(info, dict) or set(info) != fields:
            raise ValueError("invalid signed native run")
        draw = (info["scenario_id"], info["model_revision"], info["repeat"])
        if info["producer_run_id"] in seen or draw in draws:
            raise ValueError("duplicate authenticated student draw")
        seen.add(info["producer_run_id"])
        draws.add(draw)
    family, registry = _node_registry(body)
    if sandbox(family, registry)["builder"] != builders.source_revision:
        raise ValueError("signed node registry differs from replay builder")
    for digest, info in body["records"].items():
        row = node_trajectory(
            _read_record(bundle / "nodes", digest),
            harness=harness,
            builders=builders,
            producer_run_id=info["producer_run_id"],
            student_model=info["student_model"],
            model_revision=info["model_revision"],
            repeat=info["repeat"],
            extra_student_revisions=extra_student_revisions,
        )
        if row["scenario_id"] != info["scenario_id"]:
            raise ValueError("node scenario differs from signed identity")
        row.update(
            producer=body["producer"],
            native_sha256=digest,
            source_sha256=info["source_sha256"],
        )
        if row["source_sha256"] is not None:
            src = _read_record(bundle / "inputs", row["source_sha256"])
            from lab_arena.collection_checkpoint import validate_student_source

            validate_student_source(
                harness,
                builders,
                src,
                extra_student_revisions=extra_student_revisions,
            )
            if (_hash(src["original"]) != digest
                    or src.get("student_model_revision") != row["model_revision"]
                    or src.get("student_model", "").lower() != row["model"]):
                raise ValueError("student branch belongs to another native run")
        yield row


def restatement_verifier(builders):
    """Use the separately reviewed node verifier with the original task builder on sys.path."""
    import subprocess, sys, types

    pin = "f4f006eb556f839b42d9f90b823654230cb627a1"
    source = subprocess.check_output(
        [
            "git",
            "-C",
            str(builders.poet_repo),
            "show",
            pin + ":harness/gtm-tasks/student_v3.py",
        ]
    )
    if (
        sha256(source).hexdigest()
        != "d03ed81848aa2a9d1a10d0079de71ec734b589f8508af94770c8a8544e5e1a53"
    ):
        raise ValueError("restatement verifier digest changed")
    module = types.ModuleType("collection_student_verifier")
    module.__file__ = str(Path(builders.__file__).parent / "student_v3.py")
    saved = list(sys.path)
    try:
        exec(compile(source, module.__file__, "exec"), module.__dict__)
    finally:
        sys.path[:] = saved
    return module


def require_restatement_evidence(row):
    # Only the original returned message and its exact replay copy carry local
    # student reasoning. Teacher evidence is checked against the released row.
    require_private_evidence(row, native_assistant_paths=frozenset({
        ("provider_response", "choices", "0", "message"), ("student_action",)
    }))


def verified_restatements(
    bundle,
    *,
    builders=None,
    public_key,
    teacher_by_id,
    builders_for_teacher=None,
    extra_student_revisions=(),
):
    selected, body = _signed_index(bundle, public_key, RESTATEMENTS)
    bundle = selected.path
    seen = set()
    groups = {}
    for digest, run_id in body["records"].items():
        record = _read_record(bundle / "restatements", digest)
        if (
            record["producer_run_id"] != run_id
            or not is_approved_student_checkpoint(
                record.get("student_model"),
                record.get("model_revision"),
                extra_revisions=extra_student_revisions,
            )
            or run_id in seen
        ):
            raise ValueError("restatement student identity or run ID differs")
        require_restatement_evidence(record)
        seen.add(run_id)
        key = (
            record["teacher_run_id"],
            record["teacher_trajectory_sha256"],
            record["checkpoint_sha256"],
            record["message_index"],
            str(record["student_model"]).lower(),
            record["model_revision"],
        )
        refs = groups.setdefault(key, {})
        rep = record["repeat"]
        if type(rep) is not int or not 0 <= rep < 8 or rep in refs:
            raise ValueError("duplicate or invalid restatement draw")
        refs[rep] = digest
    if any(set(refs) != set(range(8)) for refs in groups.values()):
        raise ValueError("incomplete eight-draw restatement group")
    for state, refs in groups.items():
        teacher = teacher_by_id(state[0])
        with (builders_for_teacher(teacher) if builders_for_teacher else nullcontext(builders)) as active:
            verifier = restatement_verifier(active)
            family, _, _ = identity(teacher["scenario_id"])
            if (
                not teacher["verified_complete"]
                or not teacher["verified_task_pass"]
                or teacher.get("builder_commit") != active.source_revision
                or sandbox_for_builder(family, active.source_revision)["kind"] != "train"
            ):
                raise ValueError("teacher lacks verified registered training evidence")
            accepted = []
            for digest in refs.values():
                record = _read_record(bundle / "restatements", digest)
                # This freshly loaded module is private to the group. Its
                # native replay and response checks stay intact; only the
                # student identity already authenticated above is selected.
                verifier.MODEL = record["student_model"]
                verifier.REVISION = record["model_revision"]
                if verifier.verify_restatement(teacher, record):
                    accepted.append(
                        {**record, "producer": body["producer"], "record_sha256": digest}
                    )
        yield from accepted
