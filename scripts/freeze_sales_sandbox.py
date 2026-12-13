"""Freeze a private, reproducible Sales Sandbox dataset for Poet training and evaluation."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, replace
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from lab_arena.collection_intake import HOSTED_STUDENT_ROUTES
from lab_arena.collection_judge import digest
from lab_arena.collection_programs import (
    APPROVED_STUDENTS,
    INKLING_STUDENT,
    INKLING_STUDENT_REVISION,
    QWEN_STUDENT,
    QWEN_STUDENT_REVISION,
    TEACHERS,
    EFFORT_MEASUREMENTS,
    is_approved_student,
    is_approved_student_checkpoint,
    is_hosted_quantized_student,
    normalize_student_revisions,
)
from lab_arena.collection_training_eligibility import (
    EXPORT_EXCLUSION_FIELD, EXPORT_EXCLUSIONS, reasoning_extraction_exclusion, row_training_exclusion,
    strip_pair_reasoning, strip_reasoning, student_side_flip,
    training_export_exclusion,
)
from scripts.collection_export_index import read_index_bytes
from scripts.collection_review import read_file

STUDENT = "Qwen/Qwen3.5-4B"
STUDENT_REV = QWEN_STUDENT_REVISION
INKLING_REV = INKLING_STUDENT_REVISION
CLOSE = "qwen/qwen3.8-27b"
FAR = "deepseek/deepseek-v4-pro-0813"
ARM_NAMES = (
    "own passes",
    "own passes on mid-difficulty cases",
    "own pass versus own failure",
    "teacher pass versus student failure",
    "close teacher without reasoning",
    "same close teacher with short reasoning",
    "far teacher without reasoning",
    "student-state corrections",
    "expert-state corrections",
    "own passes and failure labels",
    "student restatements",
    "three training variants",
    "two training sandboxes",
    "groups of eight scored student runs",
)
SUBNET_ARM_NAMES = (
    "multi-variant teacher and continuation passes",
    "subnet exact-state forks and frontier trajectory pairs",
    "subnet eight-run frontier reward groups",
)
MAX_ROW = 128 << 20
INPUT_SHA = re.compile(r"[0-9a-f]{64}")
POOL_ID = re.compile(r"(?:pool|dv)-[0-9a-f]{64}")
ARM_ORDER = tuple(f"A{n}" for n in range(1, 15))
SUBNET_ARM_ORDER = ("S1", "S2", "S3")
MATCHED_ARMS = ("A12", "A13")
ALL_ARM_ORDER = ARM_ORDER + SUBNET_ARM_ORDER
RECIPE_NAMES = dict(zip(ALL_ARM_ORDER, ARM_NAMES + SUBNET_ARM_NAMES, strict=True))
SHORT_REASONING_ARMS = frozenset(ALL_ARM_ORDER) - {"A5", "A7"}



# The original local Inkling release has BF16 dense weights and packed NVFP4/MXFP8
# experts. This identifies the checkpoint bytes, not a server's activation dtype.
INKLING_NATIVE_WEIGHT_SHA256 = "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1"
# Poet's compute_checkpoint_revision hashes the ordered shard names and SHA-256 values.
# This is the same release expressed as a local content revision.
INKLING_NATIVE_REVISIONS = {INKLING_STUDENT_REVISION, "ca20bbbcf1c91fe9939871f53b7852f8e840f47b"}
QUANTIZED_STUDENT_ORIGINS = {"hosted_quantized_student", "verified_node_mixed_checkpoint"}
BF16_ONLY_STUDENT_ARMS = {"A1", "A2", "A3", "A10", "A11", "A12", "A13", "A14"}


def original_native_inkling(model, revision):
    return model.lower() == INKLING_STUDENT and revision in INKLING_NATIVE_REVISIONS

def encoded(value):
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode()


def archive_entry(z, name, data):
    info = ZipInfo(name)
    info.compress_type = ZIP_DEFLATED
    info.external_attr = 0o600 << 16
    z.writestr(info, data)


def read_member(z, name):
    if z.getinfo(name).file_size > MAX_ROW:
        raise ValueError("oversized private training row")
    return json.loads(z.read(name))


def reasoning(message):
    for key in ("reasoning_content", "reasoning"):
        value = message.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    details = [
        entry.get("text", "")
        for entry in message.get("reasoning_details") or []
        if isinstance(entry, dict) and entry.get("type") == "reasoning.text"
    ]
    if details:
        return "\n".join(details).strip()
    content = message.get("content")
    if (
        isinstance(content, str)
        and content.lstrip().startswith("<think>")
        and "</think>" in content
    ):
        return content.lstrip()[len("<think>") : content.index("</think>")].strip()
    return ""


def _stripped_assistant_turn(message):
    # Compare actions as the trainer renders them, not transport IDs or JSON
    # spacing. This view never replaces the original captured message.
    content = message.get("content") or ""
    if isinstance(content, str) and content.lstrip().startswith("<think>"):
        content = (
            content.split("</think>", 1)[1].lstrip() if "</think>" in content else ""
        )
    out = {"role": message.get("role"), "content": content.strip() if isinstance(content, str) else content}
    if message.get("tool_calls"):
        calls = []
        for call in message["tool_calls"]:
            function = call.get("function") if isinstance(call, dict) else None
            if not isinstance(function, dict) or call.get("type") != "function":
                calls.append(call)
                continue
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                try:
                    parsed = json.loads(arguments)
                    if isinstance(parsed, dict):
                        arguments = parsed
                except ValueError:
                    pass  # Retained malformed attempts must not break the freeze.
            calls.append({"name": function.get("name"), "arguments": arguments})
        out["tool_calls"] = calls
    return out


def _stripped_actions_digest(messages):
    return digest(
        [_stripped_assistant_turn(m) for m in messages if m.get("role") == "assistant"]
    )


def initial_context(row):
    messages = row["messages"]
    first = next(
        (i for i, msg in enumerate(messages) if msg["role"] == "assistant"),
        len(messages),
    )
    return digest({"messages": messages[:first], "tools": row["tools"]})


def student_protocol(row):
    """Compare the same agent instructions while allowing the advertised tool names to vary."""
    names = ", ".join(tool["function"]["name"] for tool in row["tools"])
    system = [message.get("content") for message in row["messages"] if message["role"] == "system"]
    if names:
        system = [text.replace("Your tools are: " + names + ".", "Your tools are: {names}.")
                  if isinstance(text, str) else text for text in system]
    if "native_decoding" in row:
        settings = row["native_decoding"]
        if (settings["temperature"] is None or settings["max_tokens"] is None
                or settings["max_tokens_lowered"]):
            return None
        return digest([row.get("harness_commit"), system, row.get("producer"), settings])
    return digest([row.get("harness_commit"), system])


@dataclass(frozen=True)
class Observation:
    run: str
    model: str
    case: str
    family: str
    variant: str
    pattern: int | None
    collection: str
    origin: str
    role: str
    repeat: int
    group: str
    context: str
    builder: str
    split: str
    passed: bool | None
    first_failure: bool
    short: bool
    score: float | None
    effort: str
    route: str | None
    revision: str
    checkpoint: str | None
    has_targets: bool = True
    action_digest: str = ""
    protocol: str | None = ""

    @property
    def matched_case(self):
        # Different tools, initial evidence or pinned builders cannot be direct preferences.
        return self.case, self.builder, self.split, self.variant, self.context


def observation(row, short_words, *, node=False, student_revisions=(), for_archive=False):
    run = row["run_id"]
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", run) or row.get("capture_hold"):
        raise ValueError("invalid or quarantined training source")
    family, sep, seed = row["scenario_id"].rpartition("-s")
    split = row["split"]
    if not (
        sep
        and seed.isdigit()
        and int(seed) > 0
        and not 101 <= int(seed) <= 299
        and family == split["template_id"]
        and INPUT_SHA.fullmatch(split["manifest_sha256"])
    ):
        raise ValueError("unverified scenario partition")
    experiment = row.get("experiment") or {}
    program = experiment.get("program") or {}
    variant = program.get("variant", "base")
    collection = program.get(
        "collection", "C4" if experiment.get("role") == "continuation" else "C1"
    )
    if variant not in {"base", "brief", "review"} or collection not in {
        "C1",
        "C2",
        "C3",
        "C4",
        *EFFORT_MEASUREMENTS,
        "C6",
    }:
        raise ValueError("unexpected experimental partition")
    if program and (
        program.get("sandbox") != family
        or program.get("use")
        != ("pass_rate_only" if collection in EFFORT_MEASUREMENTS else "training")
    ):
        raise ValueError("program provenance differs from training purpose")
    if program:
        from lab_arena import collection_programs as programs

        entry = programs.program_entry(program)
        identified_family, identified_variant, ordinal = programs.identity(
            row["scenario_id"]
        )
        if (
            program.get("schema") != programs.SCHEMA
            or program.get("registry_sha256") != "sha256:" + digest(entry)
            or entry["kind"] != "train"
            or row["builder_commit"] != entry["builder"]
            or "sha256:" + split["manifest_sha256"] != entry["partition"]
            or (identified_family, identified_variant) != (family, variant)
            # A verified archive can retain a diagnostic from before the dev range was sealed.
            or (not programs.is_eligible_training_ordinal(ordinal)
                and not (for_archive and not node and row_training_exclusion(row)))
            or type(experiment.get("ordinal")) is not int
            or experiment["ordinal"] != ordinal
            or experiment.get("case_pattern") != ordinal % entry["patterns"]
        ):
            raise ValueError("scenario differs from its training-only program identity")
    if (experiment.get("reasoning_effort") == "high"
            and collection not in EFFORT_MEASUREMENTS and not (node and collection == "C3")):
        raise ValueError(
            "unclassified high-effort record cannot become a training target"
        )
    model = row["model"]
    revision = row["model_revision"]
    route = row.get("provider_route")
    quantized_route = HOSTED_STUDENT_ROUTES.get(model.lower())
    is_hosted_student = is_hosted_quantized_student(model, revision, route)
    if quantized_route and (not node or route == quantized_route.tag):
        # Node and hosted checkpoint identities are verified through separate inputs.
        if not (is_hosted_student and not node and collection == "C3"
                and experiment.get("role") == "student"):
            raise ValueError("student training source differs from the approved untuned weights or hosted C3 route")
    elif (node or collection in ("C3", "C6") or experiment.get("role") == "student") and not (
        is_approved_student_checkpoint(model, revision, extra_revisions=student_revisions)
    ):
        raise ValueError("student training source differs from the approved untuned weights")
    passed = (
        row.get("verified_task_pass") if row.get("verified_complete") is True else None
    )
    if passed is not None and type(passed) is not bool:
        raise ValueError("invalid native task label")
    turns = set(row.get("label_turns", ())) - set(row.get("no_loss_turns", ()))
    short = any(
        m["role"] == "assistant"
        and i in turns
        and 0 < len(reasoning(m).split()) <= short_words
        for i, m in enumerate(row["messages"])
    )
    if row.get("verified_complete") is True and (
        row.get("partial") or not row.get("final_turn_present", True)
    ):
        raise ValueError("inconsistent native completion")
    score = (row.get("native_grade") or {}).get("score")
    if score is not None and (type(score) not in (int, float) or not 0 <= score <= 1):
        raise ValueError("invalid native score")
    if node:
        origin = "verified_node_mixed_checkpoint" if original_native_inkling(row["model"], row["model_revision"]) else "verified_node"
    elif is_hosted_student:
        origin = "hosted_quantized_student"
    else:
        origin = "v3" if program else "earlier_training"
    return Observation(
        run,
        row["model"],
        row["scenario_id"],
        family,
        variant,
        experiment.get("case_pattern"),
        collection,
        origin,
        experiment.get("role", "expert"),
        experiment.get("repeat", 1),
        row["repeat_group_id"],
        initial_context(row),
        row["builder_commit"],
        split["manifest_sha256"],
        passed,
        bool(row.get("first_failed_check")),
        short,
        score,
        experiment.get("reasoning_effort", "low"),
        row.get("provider_route"),
        row["model_revision"],
        row.get("student_source_sha256"),
        bool(turns),
        _stripped_actions_digest(row["messages"]),
        student_protocol(row) if collection == "C3" else "",
    )


def read_export_index(root, snapshot):
    if not INPUT_SHA.fullmatch(snapshot):
        raise ValueError("invalid snapshot digest")
    raw = read_index_bytes(root / "snapshots" / (snapshot + ".json"))
    if sha256(raw).hexdigest() != snapshot:
        raise ValueError("private snapshot hash mismatch")
    index = json.loads(raw)
    if index["schema"] != "collection.private-export-index.v1":
        raise ValueError("unknown capture format")
    return index


@contextmanager
def _verified_zip(path, expected, error):
    """Parse the very same file that passed the digest check."""
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(error)
        stream.seek(0)
        with ZipFile(stream) as archive:
            yield archive


def packs(root, snapshot, *, batches=None):
    index = read_export_index(root, snapshot)
    for batch, cases in sorted(index["offers"].items()):
        if batches is not None and batch not in batches:
            continue
        if not POOL_ID.fullmatch(batch):
            raise ValueError("unexpected batch identity")
        for case, group in sorted(cases.items()):
            ready = sorted(group.get("released", ()))
            if not ready:
                continue
            if set(ready) & group.get("held", {}).keys():
                raise ValueError("quarantined run listed as released")
            name = group["file"]
            if not re.fullmatch(r"[0-9a-f]{64}\.zip", name):
                raise ValueError("invalid private archive path")
            path = root / batch / name
            with _verified_zip(path, group["archive_sha256"], "immutable archive hash mismatch") as z:
                if (
                    read_member(z, "metadata.json")["dataset_sha256"]
                    != group["dataset_sha256"]
                ):
                    raise ValueError("dataset hash differs from selected index")
                for rid in ready:
                    row = read_member(z, f"trajectories/{rid}.jsonl")
                    if (row["run_id"], row["batch_id"], row["scenario_id"]) != (
                        rid,
                        batch,
                        case,
                    ):
                        raise ValueError("trajectory identity mismatch")
                    exclusion = row_training_exclusion(row)
                    index_reason = group.get("training_exclusion") or group.get("diagnostic_runs", {}).get(rid)
                    if index_reason and index_reason != exclusion:
                        raise ValueError("export index training exclusion differs from its original row")
                    pair_path = f"pairs/{rid}.jsonl"
                    diagnostic_path = f"diagnostics/{pair_path}"
                    if diagnostic_path in z.NameToInfo:
                        if not (exclusion or row.get(EXPORT_EXCLUSION_FIELD)) or pair_path in z.NameToInfo:
                            raise ValueError("invalid diagnostic pair in export archive")
                        pair_path = diagnostic_path
                    pair = read_member(z, pair_path) if pair_path in z.NameToInfo else None
                    yield row, pair, group["archive_sha256"]


def make_arms(
    observations,
    corrections,
    restatements,
    variant_family,
    second_family,
    *,
    student_model=None,
    pair_student_models=None,
    restatement_models=None,
    comparison_controls=None,
):
    arms, comparisons = _common_arms(
        observations, corrections, restatements, student_model=student_model,
        pair_student_models=pair_student_models, restatement_models=restatement_models,
    )
    matched, controls = _matched_arms(comparisons, variant_family, second_family)
    if comparison_controls is not None:
        comparison_controls.update(controls)
    arms.update(matched)
    return {arm: arms[arm] for arm in ARM_ORDER}


def _common_arms(
    observations, corrections, restatements, *, student_model, pair_student_models, restatement_models,
):
    """Select the shared recipes and index eligible students for matched comparisons."""
    target_student = student_model.lower() if isinstance(student_model, str) else None
    arms = {a: [] for a in ARM_ORDER if a not in MATCHED_ARMS}
    comparisons = defaultdict(lambda: defaultdict(list))
    groups = defaultdict(list)
    teachers = defaultdict(list)
    obs = sorted(observations, key=lambda o: o.run)
    if target_student is None:
        observed_students = {
            o.model.lower()
            for o in obs
            if o.passed is not None and o.collection == "C3" and o.role == "student"
        }
        if pair_student_models:
            observed_students.update(
                pair_student_models[o.run]
                for o in obs
                if o.passed is not None
                and o.collection not in EFFORT_MEASUREMENTS
                and corrections.get(o.run) == "student"
                and o.run in pair_student_models
            )
        if restatement_models:
            observed_students.update(
                restatement_models[k] for k in restatements if k in restatement_models
            )
        if len(observed_students) > 1:
            raise ValueError(
                "multiple student models present; pass --student-model to isolate student training arms"
            )
    for o in obs:
        if o.passed is None or o.collection in EFFORT_MEASUREMENTS:
            continue
        if o.role == "student" and o.collection == "C3":
            if target_student is not None and o.model.lower() != target_student:
                continue
            groups[o.group].append(o)
            if o.origin not in QUANTIZED_STUDENT_ORIGINS:
                if o.passed and o.has_targets and o.protocol is not None:
                    ordinal = int(o.case.rpartition("-s")[2]) % 10_000_000
                    key = (o.model.lower(), o.revision, o.effort, o.origin, o.route or "", o.protocol, ordinal)
                    comparisons[key][o.family, o.builder, o.split, o.variant].append(o)
                if o.passed and o.variant == "base":
                    arms["A1"].append({"run": o.run})
                if not o.passed and o.first_failure and o.variant == "base":
                    arms["A10"].append({"run": o.run, "task": "diagnose_failure"})
        if (
            o.role == "expert"
            and o.collection == "C1"
            and o.passed
            and o.variant == "base"
        ):
            teachers[o.matched_case].append(o)
            if o.model == CLOSE and o.short:
                arms["A5"].append({"run": o.run})
                arms["A6"].append({"run": o.run})
            if o.model == FAR:
                arms["A7"].append({"run": o.run})
        if o.run in corrections:
            if corrections[o.run] == "student":
                if (
                    target_student is None
                    or pair_student_models is None
                    or pair_student_models.get(o.run) == target_student
                ):
                    arms["A8"].append({"pair": o.run})
            else:
                arms["A9"].append({"pair": o.run})
    for members in groups.values():
        # Frozen student groups are complete only with all eight original repetitions.
        repeats = [o.repeat for o in members]
        if (
            len(set(repeats)) != len(repeats)
            or len({o.matched_case for o in members}) != 1
            or len({(o.model.lower(), o.revision, o.origin) for o in members}) != 1
        ):
            raise ValueError(
                "student repeat group crosses cases or duplicates a repetition"
            )
        good = [o for o in members if o.passed]
        bad = [o for o in members if not o.passed]
        if members[0].variant != "base":
            continue
        # Quantized student runs are quarantined from positive SFT (A2),
        # student self-preference (A3) and on-policy RLOO (A14), feeding only A4/A8/S2.
        if members[0].origin not in QUANTIZED_STUDENT_ORIGINS:
            if len(members) == 8 and set(repeats) in (set(range(8)), set(range(1, 9))):
                if 2 <= len(good) <= 6:
                    arms["A2"].extend({"run": o.run} for o in good)
                if all(o.score is not None for o in members):
                    arms["A14"].append(
                        {
                            "group": [
                                [o.run, o.score]
                                for o in sorted(members, key=lambda x: x.repeat)
                            ]
                        }
                    )
            for i, b in enumerate(bad):
                if good:
                    arms["A3"].append({"chosen": good[i % len(good)].run, "rejected": b.run})
        candidates = teachers.get(members[0].matched_case, [])
        for i, b in enumerate(bad):
            choices = candidates
            if b.origin in QUANTIZED_STUDENT_ORIGINS:
                choices = [
                    teacher for teacher in candidates
                    if b.has_targets and teacher.has_targets and teacher.action_digest != b.action_digest
                ]
            if choices:
                arms["A4"].append({"chosen": choices[i % len(choices)].run, "rejected": b.run})
    arms["A10"] += arms["A1"]
    arms["A11"].extend(
        {"restatement": key}
        for key in sorted(restatements)
        if target_student is None
        or restatement_models is None
        or restatement_models.get(key) == target_student
    )

    return arms, comparisons


def _matched_arms(comparisons, variant_family, second_family):
    # A base-only control must cover the same producer ordinals as the treatment.
    arms = {a: [] for a in MATCHED_ARMS}
    controls = {a: [] for a in MATCHED_ARMS}
    for cells in comparisons.values():
        other = [o for (family, _, _, variant), rows in cells.items()
                 if family == second_family and variant == "base" for o in rows]
        for (family, builder, split, variant), base in cells.items():
            if family != variant_family or variant != "base":
                continue
            # Include one of the same base runs on both sides of each matched block.
            brief = cells.get((family, builder, split, "brief"), [])
            review = cells.get((family, builder, split, "review"), [])
            for i in range(min(len(base) // 3, len(brief), len(review))):
                block = base[3*i:3*i+3]
                arms["A12"].extend({"run": o.run} for o in (block[0], brief[i], review[i]))
                controls["A12"].extend({"run": o.run} for o in block)
            n = min(len(base) // 2, len(other))
            for i in range(n):
                block = base[2*i:2*i+2]
                arms["A13"].extend({"run": o.run} for o in (block[0], other[i]))
                controls["A13"].extend({"run": o.run} for o in block)
            other = other[n:]
    return arms, controls


def make_subnet_arms(
    observations,
    corrections,
    *,
    student_model=None,
    pair_student_models=None,
    distinct_pair_runs=None,
):
    target_student = student_model.lower() if isinstance(student_model, str) else None
    subnet = {a: [] for a in SUBNET_ARM_ORDER}
    obs = sorted(observations, key=lambda o: o.run)
    expert_by_case = defaultdict(list)
    student_bad_by_case = defaultdict(list)
    scored_by_case = defaultdict(list)
    for o in obs:
        if o.passed is None or o.collection in EFFORT_MEASUREMENTS:
            continue
        if (
            o.passed is True
            and o.role != "student"
            and o.collection in {"C1", "C2", "C4"}
            and o.model in TEACHERS
            and o.has_targets
        ):
            subnet["S1"].append({"run": o.run})
        if o.run in corrections and (
            distinct_pair_runs is None or o.run in distinct_pair_runs
        ):
            if (
                corrections[o.run] != "student"
                or target_student is None
                or pair_student_models is None
                or pair_student_models.get(o.run) == target_student
            ):
                subnet["S2"].append({"pair": o.run})
        if (
            o.origin in QUANTIZED_STUDENT_ORIGINS
            and not o.passed
            and o.has_targets
            and (target_student is None or o.model.lower() == target_student)
        ):
            student_bad_by_case[o.matched_case].append(o)
        if (
            o.role == "expert"
            and o.collection in {"C1", "C2"}
            and o.model in TEACHERS
            and o.has_targets
        ):
            expert_by_case[o.matched_case].append(o)
            if o.score is not None and o.group and o.revision and o.route:
                scored_by_case[(o.matched_case, o.group, o.model, o.revision, o.route, o.effort)].append(o)
    for case_key in sorted(expert_by_case):
        case_members = expert_by_case[case_key]
        any_good = [o for o in case_members if o.passed]
        if not any_good:
            continue
        by_model = defaultdict(list)
        for o in case_members:
            by_model[o.model].append(o)
        for model_name in sorted(by_model):
            model_runs = by_model[model_name]
            good_m = [o for o in model_runs if o.passed]
            bad_m = [o for o in model_runs if not o.passed]
            for i, b in enumerate(bad_m):
                chosen = None
                for pool in ((good_m, any_good) if good_m else (any_good,)):
                    rotated = pool[i % len(pool) :] + pool[: i % len(pool)]
                    chosen = next(
                        (
                            g
                            for g in rotated
                            if g.run != b.run and g.action_digest != b.action_digest
                        ),
                        None,
                    )
                    if chosen is not None:
                        break
                if chosen is not None:
                    subnet["S2"].append({"chosen": chosen.run, "rejected": b.run})
        for i, b in enumerate(student_bad_by_case.get(case_key, ())):
            rotated = any_good[i % len(any_good) :] + any_good[: i % len(any_good)]
            chosen = next(
                (
                    g
                    for g in rotated
                    if g.run != b.run and g.action_digest != b.action_digest
                ),
                None,
            )
            if chosen is not None:
                subnet["S2"].append({"chosen": chosen.run, "rejected": b.run})
    for case_key in sorted(scored_by_case):
        ordered = sorted(
            scored_by_case[case_key], key=lambda x: (x.repeat, x.model, x.run)
        )
        for idx in range(0, len(ordered), 8):
            chunk = ordered[idx : idx + 8]
            if (len(chunk) != 8 or len({x.run for x in chunk}) != 8
                    or len({x.repeat for x in chunk}) != 8):
                continue
            scores = [x.score for x in chunk]
            if min(scores) < max(scores):
                subnet["S3"].append({"group": [[x.run, x.score] for x in chunk],
                                     "behavior": _behavior(chunk[0])})
    return subnet


def _behavior(observation):
    return {"model": observation.model, "model_revision": observation.revision,
            "provider_route": observation.route, "reasoning_effort": observation.effort,
            "repeat_group_id": observation.group}


def trainer_row(row, *, short_words=0):
    """The trainer sees only the observed messages, tools and verified target positions."""
    messages = deepcopy(row["messages"])
    labels = list(row["label_turns"])
    if any(
        type(i) is not int
        or not 0 <= i < len(messages)
        or messages[i]["role"] != "assistant"
        for i in labels
    ):
        raise ValueError("invalid loss positions")
    # Short reasoning is kept only on target turns. Context turns, such as a continuation's
    # student prefix (no-loss turns), never carry reasoning, whatever --keep-short-reasoning says.
    targets = set(labels) - set(row.get("no_loss_turns", ()))
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        exposed = reasoning(m) if i in targets else ""
        content = m.get("content")
        if isinstance(content, str) and content.lstrip().startswith("<think>"):
            m["content"] = (
                content.split("</think>", 1)[1].lstrip()
                if "</think>" in content
                else ""
            )
        for k in ("reasoning", "reasoning_content", "reasoning_details"):
            m.pop(k, None)
        m["reasoning_content"] = (
            exposed if 0 < len(exposed.split()) <= short_words else ""
        )
    return dict(
        messages=messages,
        tools=row["tools"],
        label_turns=labels,
        no_loss_turns=row.get("no_loss_turns", []),
        steps=[],
        run_id=row["run_id"],
    )


def correction_branch(pair, action, short_words, run_id, native_tools):
    return trainer_row(
        {"messages": [*pair["context"], pair[action]], "tools": pair.get("tools", native_tools),
         "label_turns": [len(pair["context"])], "run_id": run_id},
        short_words=short_words,
    )


def correction_fingerprint(pair, short_words, native_tools):
    # IDs, receipts and grades remain in the source archive. The learner sees these two branches.
    return digest([correction_branch(pair, side, short_words, "", native_tools)
                   for side in ("chosen", "rejected")])


def distinct_corrections(entries, fingerprints):
    selected = {}
    for entry in entries:
        selected.setdefault(fingerprints[entry["pair"]], entry)
    return list(selected.values())


def validate_pair(row, pair):
    if (
        pair["run_id"] != row["run_id"]
        or pair["scenario_id"] != row["scenario_id"]
        or pair["split"] != row["split"]
    ):
        raise ValueError("correction pair differs from the native trajectory")
    pre = pair["context"]
    at = len(pre)
    if (
        row.get("verified_task_pass") is not True
        # Exported context carries no student reasoning; the native row keeps it.
        or [strip_reasoning(m) for m in pre] != [strip_reasoning(m) for m in row["messages"][:at]]
        or pair["chosen"] != row["messages"][at]
        or pair["chosen"] == pair["rejected"]
        or pair["step_checks"]["same_pre_state"] is not True
    ):
        raise ValueError("correction requires the original verified counterfactual")
    student_name = pair["student_model"].lower()
    if student_name in APPROVED_STUDENTS:
        source_kind = row.get("experiment", {}).get("program", {}).get("source_kind")
        if source_kind != "node_student" and not (
            source_kind == "funded_failure" and student_name in HOSTED_STUDENT_ROUTES
        ):
            raise ValueError("student correction lacks verified node provenance")
        return "student"
    return "expert"


def _write_recipe(directory, name, rows):
    digest = sha256()
    with (directory / "arms" / f"{name}.jsonl").open("xb") as stream:
        for row in rows:
            line = encoded(row)
            stream.write(line)
            digest.update(line)
    return {"examples": len(rows), "sha256": digest.hexdigest()}


def _write_arms(directory, arms, *, plain_forks=None, bounded_forks=None):
    counts = {}
    for arm, rows in arms.items():
        bounded = None
        if arm in ("A8", "A9"):
            bounded = distinct_corrections(rows, bounded_forks)
            rows = distinct_corrections(rows, plain_forks)
        counts[arm] = {"recipe": RECIPE_NAMES[arm], **_write_recipe(directory, arm, rows)}
        if bounded is not None and bounded != rows:
            counts[arm]["with_short_reasoning"] = _write_recipe(directory, arm + "-short", bounded)
    return counts


def _comparison_dir(bundle, index):
    # The first comparison is a standalone v3 freeze. Others store only the four varying recipes.
    return bundle if index == 0 else bundle / f"comparison-{index}"


def freeze(
    root,
    dest,
    *,
    snapshot=None,
    short_words=256,
    variant_family="P9",
    second_family="P10",
    additional_comparisons=(),
    node_rows=(),
    restated=(),
    student_model=None,
    student_revisions=(),
):
    families = [(variant_family, second_family), *additional_comparisons]
    if dest.exists() or not 1 <= short_words <= 4096 or any(a == b for a, b in families):
        raise ValueError("invalid or existing training output")
    if student_model is not None and (
        not isinstance(student_model, str)
        or student_model.lower() not in APPROVED_STUDENTS
    ):
        raise ValueError("unknown or unapproved student model")
    allowed_revisions = normalize_student_revisions(student_revisions)
    if allowed_revisions and (len(allowed_revisions) != 1 or not student_model):
        raise ValueError("select one student model and one active checkpoint per training freeze")
    selected_student = student_model.lower() if student_model is not None else None
    if snapshot is None:
        snapshot = json.loads(read_file(root / "current.json"))["snapshot"]
    observations = []
    corrections = {}
    plain_forks, bounded_forks = {}, {}
    pair_student_models = {}
    pair_revisions = {}
    distinct_pair_runs = set()
    seen = set()
    provenance = {}
    diagnostic = {}
    diagnostic_pairs = Counter()
    restatement_models = {}
    lineage = sha256()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir(mode=0o700)
        with ZipFile(bundle / "sources.zip", "x", compression=ZIP_DEFLATED) as z:

            def add(row, pair, source, node):
                o = observation(
                    row, short_words, node=node, student_revisions=allowed_revisions, for_archive=not node
                )
                if o.run in seen:
                    raise ValueError("duplicate source ID")
                seen.add(o.run)
                observations.append(o)
                blob = encoded(row)
                row_hash = sha256(blob).hexdigest()
                reason = training_export_exclusion(row)
                prefix = ""
                if reason:
                    diagnostic[o.run] = reason
                    prefix = "diagnostics/"
                archive_entry(z, prefix + "runs/" + o.run + ".jsonl", blob)
                if pair is not None:
                    pair = strip_pair_reasoning(pair)
                    if not reason and (flip := student_side_flip(pair)):
                        # The student's action is never a chosen target: the run trains, the pair does not.
                        diagnostic_pairs[flip] += 1
                        archive_entry(z, "diagnostics/pairs/" + o.run + ".jsonl", encoded(pair))
                        pair = None
                if pair is not None:
                    kind = validate_pair(row, pair)
                    if reason:
                        diagnostic_pairs[reason] += 1
                    else:
                        corrections[o.run] = kind
                        plain_forks[o.run] = correction_fingerprint(pair, 0, row["tools"])
                        bounded_forks[o.run] = correction_fingerprint(pair, short_words, row["tools"])
                        if _stripped_assistant_turn(
                            pair["chosen"]
                        ) != _stripped_assistant_turn(pair["rejected"]):
                            distinct_pair_runs.add(o.run)
                        if kind == "student":
                            pair_student_models[o.run] = pair["student_model"].lower()
                            pair_revisions[o.run] = pair.get("student_model_revision")
                    archive_entry(z, prefix + "pairs/" + o.run + ".jsonl", encoded(pair))
                lineage.update(encoded([o.run, source, row_hash]))
                provenance[o.run] = {"archive": source, "trajectory": row_hash}
                if o.origin == "verified_node_mixed_checkpoint":
                    provenance[o.run].update(
                        checkpoint_weight_encoding="mixed_nvfp4_mxfp8",
                        checkpoint_weight_file_sha256=INKLING_NATIVE_WEIGHT_SHA256,
                    )
                if reason:
                    provenance[o.run]["training_exclusion"] = reason

            for row, pair, source in packs(root, snapshot):
                add(row, pair, source, False)
            for row, source in node_rows:
                if selected_student is None or row["model"].lower() == selected_student:
                    add(row, None, source, True)

            def teacher_by_id(run):
                if run not in seen:
                    raise ValueError("unknown teacher in frozen snapshot")
                prefix = ""
                if run in diagnostic:
                    if diagnostic[run] not in EXPORT_EXCLUSIONS:
                        raise ValueError("diagnostic teacher is ineligible for restatement")
                    # Still a valid teacher; its restatements are kept out of training below.
                    prefix = "diagnostics/"
                teacher = read_member(z, f"{prefix}runs/{run}.jsonl")
                o = observation(teacher, short_words)
                if (
                    o.collection not in ("C1", "C2", "C4")
                    or not o.passed
                    or o.role == "student"
                ):
                    raise ValueError(
                        "teacher is outside the released training collection"
                    )
                return teacher

            diagnostic_restatements = {}
            records = restated(teacher_by_id) if callable(restated) else restated
            for rec in records:
                key = rec["run_id"]
                if (
                    key in seen
                    or key in restatement_models
                    or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", key)
                ):
                    raise ValueError("duplicate or invalid restatement ID")
                rec_model = rec.get("student_model") or rec.get("model")
                if not is_approved_student_checkpoint(
                    rec_model,
                    rec.get("model_revision"),
                    extra_revisions=allowed_revisions,
                ):
                    raise ValueError(
                        "student training source differs from the approved untuned weights"
                    )
                if selected_student is not None and rec_model.lower() != selected_student:
                    continue
                # A restatement trains on the student's own action and its teacher's target. Either
                # written with reasoning, or a teacher excluded only for that, keeps it out of training.
                teacher_reason = diagnostic.get(rec["teacher_run_id"])
                reason = reasoning_extraction_exclusion(dict(rec, model=rec.get("student_model") or rec.get("model"))) or (
                    teacher_reason if teacher_reason in EXPORT_EXCLUSIONS else None)
                if reason:
                    if key in diagnostic_restatements:
                        raise ValueError("duplicate or invalid restatement ID")
                    diagnostic_restatements[key] = reason
                    archive_entry(z, "diagnostics/restatements/" + key + ".jsonl", encoded(rec))
                    continue
                teacher_by_id(rec["teacher_run_id"])
                restatement_models[key] = (rec_model.lower(), rec["model_revision"])
                archive_entry(z, "restatements/" + key + ".jsonl", encoded(rec))
                lineage.update(encoded([key, digest(rec)]))
        eligible = [o for o in observations if o.run not in diagnostic]
        present_students = (
            {
                o.model.lower()
                for o in eligible
                if o.role == "student" and o.passed is not None and o.collection not in EFFORT_MEASUREMENTS
            }
            | set(pair_student_models.values())
            | {model for model, _ in restatement_models.values()}
        )
        if selected_student is None:
            if len(present_students) > 1:
                raise ValueError(
                    "multiple student models present; pass --student-model to isolate student training arms"
                )
            selected_student = next(iter(present_students), None)
        active_revision = allowed_revisions[0] if allowed_revisions else APPROVED_STUDENTS.get(selected_student)
        current = [o for o in eligible if o.origin not in {"verified_node", "verified_node_mixed_checkpoint"} or o.revision == active_revision]
        current_restatements = {
            run: model for run, (model, revision) in restatement_models.items()
            if revision == active_revision and not original_native_inkling(model, revision)
        }
        arms, comparisons = _common_arms(
            current,
            corrections,
            current_restatements.keys(),
            student_model=selected_student,
            pair_student_models={run: model for run, model in pair_student_models.items()
                                 if not pair_revisions[run] or pair_revisions[run] == active_revision},
            restatement_models=current_restatements,
        )
        subnet_arms = make_subnet_arms(
            eligible,
            corrections,
            student_model=selected_student,
            pair_student_models=pair_student_models,
            distinct_pair_runs=distinct_pair_runs,
        )
        (bundle / "arms").mkdir(mode=0o700)
        counts = _write_arms(bundle, arms, plain_forks=plain_forks, bounded_forks=bounded_forks)
        subnet_counts = _write_arms(bundle, subnet_arms)
        maps = defaultdict(list)
        for o in observations:
            maps[
                (
                    o.origin,
                    o.collection,
                    o.family,
                    o.variant,
                    o.case,
                    o.model,
                    o.role,
                    o.group,
                    diagnostic.get(o.run, ""),
                )
            ].append(o)
        with (bundle / "case-map.jsonl").open("xb") as f:
            for key, g in sorted(maps.items()):
                origin, coll, fam, v, case, model, role, group_id, exclusion = key
                f.write(
                    encoded(
                        dict(
                            origin=origin,
                            collection=coll,
                            sandbox=fam,
                            variant=v,
                            scenario=case,
                            model=model,
                            role=role,
                            pattern=g[0].pattern,
                            repeat_group_id=group_id,
                            **({"training_exclusion": exclusion} if exclusion else {}),
                            repeats=sorted(o.repeat for o in g),
                            reasoning_effort=g[0].effort,
                            route=g[0].route,
                            model_revision=g[0].revision,
                            source_state=g[0].checkpoint,
                            attempts=len(g),
                            passes=sum(o.passed is True for o in g),
                            failures=sum(o.passed is False for o in g),
                            incomplete=sum(o.passed is None for o in g),
                        )
                    )
                )
        (bundle / "provenance.json").write_bytes(encoded(provenance))
        with (bundle / "sources.zip").open("rb") as f:
            payload = file_digest(f, "sha256").hexdigest()
        common = {
            "schema": "collection.sales-training-freeze.v3",
            "snapshot": snapshot,
            "source_sha256": payload,
            "lineage_sha256": lineage.hexdigest(),
            "provenance_sha256": sha256(
                (bundle / "provenance.json").read_bytes()
            ).hexdigest(),
            "case_map_sha256": sha256(
                (bundle / "case-map.jsonl").read_bytes()
            ).hexdigest(),
            "short_reasoning_words": short_words,
            "student_model": selected_student,
            **({"student_revisions": list(allowed_revisions)} if allowed_revisions else {}),
            "runs": len(observations),
            "training_eligible_runs": sum(o.passed is not None for o in eligible),
            "retained_incomplete_runs": sum(o.passed is None for o in eligible),
            "diagnostic_runs": dict(Counter(diagnostic.values())),
            **({"diagnostic_restatements": dict(Counter(diagnostic_restatements.values()))}
               if diagnostic_restatements else {}),
            "diagnostic_correction_pairs": dict(diagnostic_pairs),
            "subnet_arm_counts": subnet_counts,
            "case_patterns_by_sandbox": {
                family: sorted(
                    {
                        o.pattern
                        for o in observations
                        if o.family == family and o.pattern is not None
                    }
                )
                for family in sorted({o.family for o in observations})
            },
            "verified_outcomes": {
                "pass": sum(o.passed is True for o in observations),
                "fail": sum(o.passed is False for o in observations),
                "incomplete": sum(o.passed is None for o in observations),
            },
            "positive_corrections": dict(Counter(corrections.values())),
            "verified_restatements": len(restatement_models),
            "sandbox_counts": dict(Counter(o.family for o in observations)),
            "collection_counts": dict(Counter(o.collection for o in observations)),
            "source_counts": dict(Counter(o.origin for o in observations)),
        }
        for index, (family, second) in enumerate(families):
            directory = _comparison_dir(bundle, index)
            if index:
                directory.mkdir(mode=0o700)
                (directory / "arms").mkdir(mode=0o700)
            matched, controls = _matched_arms(comparisons, family, second)
            arm_counts = {**counts, **_write_arms(directory, matched)}
            manifest = {
                **common,
                "arm_counts": {arm: arm_counts[arm] for arm in ARM_ORDER},
                "controls": {
                    arm: _write_recipe(directory, arm + "-control", rows)
                    for arm, rows in controls.items()
                },
                "matched_controls": {
                    "A12": [family, "base", "brief", "review"],
                    "A13": [family, second],
                },
            }
            (directory / "manifest.json").write_bytes(encoded(manifest))
            if index == 0:
                primary = manifest
        for file in bundle.rglob("*"):
            if file.is_file():
                file.chmod(0o600)
        bundle.rename(dest)
    return primary


def _source_version(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _check_output(arm, output, control):
    if arm not in ALL_ARM_ORDER or output.exists() or (control and arm not in MATCHED_ARMS):
        raise ValueError("unknown training arm, control, or existing destination")


def _manifest(directory):
    contents = read_file(directory / "manifest.json")
    manifest = json.loads(contents)
    if manifest["schema"] != "collection.sales-training-freeze.v3":
        raise ValueError("unexpected dataset")
    return manifest, sha256(contents).hexdigest()


@contextmanager
def open_bundle(directory):
    """Keep one verified descriptor and ZIP directory for this freeze's recipes."""
    manifest, checksum = _manifest(directory)
    source = directory / "sources.zip"
    version = _source_version(source.stat())
    with _verified_zip(source, manifest["source_sha256"], "shared training data changed") as archive:
        yield FrozenBundle(directory, manifest, checksum, archive, version, source)


@dataclass(frozen=True)
class FrozenBundle:
    directory: Path
    manifest: dict
    manifest_sha256: str
    archive: ZipFile
    source_version: tuple
    source: Path

    def comparison(self, index):
        """Index zero includes all arms. Later views contain only matched recipes and controls."""
        if index == 0:
            return self
        directory = _comparison_dir(self.source.parent, index)
        manifest, checksum = _manifest(directory)
        shared = ("snapshot", "student_model", "student_revisions", "source_sha256",
                  "case_map_sha256", "provenance_sha256", "lineage_sha256", "short_reasoning_words")
        if any(manifest.get(k) != self.manifest.get(k) for k in shared):
            raise ValueError("comparison inputs differ")
        return replace(self, directory=directory, manifest=manifest, manifest_sha256=checksum)

    def _recipe(self, arm, control, keep_short_reasoning):
        manifest = self.manifest
        name = arm + ("-control" if control else "")
        if control:
            expected = manifest["controls"][arm]
        elif arm in SUBNET_ARM_ORDER:
            if "subnet_arm_counts" not in manifest or arm not in manifest["subnet_arm_counts"]:
                raise ValueError(
                    "bundle predates subnet training arms; refreeze the verified snapshot"
                )
            expected = manifest["subnet_arm_counts"][arm]
        else:
            expected = manifest["arm_counts"][arm]
            if keep_short_reasoning and "with_short_reasoning" in expected:
                name += "-short"
                expected = expected["with_short_reasoning"]
        recipe = read_file(self.directory / "arms" / (name + ".jsonl"))
        if sha256(recipe).hexdigest() != expected["sha256"]:
            raise ValueError("training recipe hash differs")
        return recipe, expected["examples"]

    def materialize(self, arm, output, *, control=False, keep_short_reasoning=False):
        _check_output(arm, output, control)
        recipe, count = self._recipe(arm, control, keep_short_reasoning)
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=output.parent) as temp:
            for example in self._examples(arm, recipe, keep_short_reasoning):
                temp.write(encoded(example))
            temp.flush()
            os.fsync(temp.fileno())
            # The private freeze must stay immutable until each output is linked.
            if _source_version(self.source.stat()) != self.source_version:
                raise ValueError("shared training data changed")
            os.link(temp.name, output)
        return count

    def _examples(self, arm, recipe, keep_short_reasoning):
        manifest = self.manifest
        z = self.archive

        def get(run):
            if f"diagnostics/runs/{run}.jsonl" in z.NameToInfo:
                raise ValueError("diagnostic source in training recipe; refreeze the verified snapshot")
            row = read_member(z, f"runs/{run}.jsonl")
            if training_export_exclusion(row):
                raise ValueError("historical recipe includes a diagnostic source; refreeze the verified snapshot")
            if (arm in BF16_ONLY_STUDENT_ARMS and original_native_inkling(row["model"], row["model_revision"])
                    and (row.get("experiment") or {}).get("role") == "student"):
                raise ValueError("bf16 recipe includes the native mixed-weight checkpoint; refreeze the verified snapshot")
            return row

        keep_words = (
            manifest["short_reasoning_words"]
            if arm == "A6" or (keep_short_reasoning and arm in SHORT_REASONING_ARMS)
            else 0
        )

        def shape(r):
            return trainer_row(r, short_words=keep_words)

        for raw in recipe.splitlines():
            item = json.loads(raw)
            if "run" in item:
                orig = get(item["run"])
                # A diagnosis turns the original attempt into context, so it keeps no reasoning.
                example = (trainer_row(orig, short_words=0) if item.get("task") == "diagnose_failure"
                           else shape(orig))
                if arm == "S1":
                    example["scenario_id"] = orig["scenario_id"]
                if item.get("task") == "diagnose_failure":
                    first = orig["first_failed_check"]
                    answer = {
                        k: first[k] for k in ("check", "kind", "turn") if k in first
                    }
                    if not answer.get("check"):
                        raise ValueError("no verified failure to diagnose")
                    example["messages"].extend(
                        [
                            {
                                "role": "user",
                                "content": "Which task check first failed in this attempt?",
                            },
                            {
                                "role": "assistant",
                                "content": json.dumps(answer, sort_keys=True),
                            },
                        ]
                    )
                    example["label_turns"] = [len(example["messages"]) - 1]
                    example["no_loss_turns"] = []
            elif "pair" in item:
                origin = get(item["pair"])
                pair = strip_pair_reasoning(read_member(z, f"pairs/{item['pair']}.jsonl"))

                example = {
                    "chosen": correction_branch(pair, "chosen", keep_words, pair["run_id"], origin["tools"]),
                    "rejected": correction_branch(pair, "rejected", keep_words, pair["run_id"], origin["tools"]),
                    "checkpoint_sha256": pair["checkpoint_sha256"],
                    "source_sha256": pair["source_sha256"],
                }
                if arm == "S2":
                    example.update(
                        scenario_id=origin["scenario_id"],
                        student_failure=validate_pair(origin, pair) == "student",
                        rejected_model=pair["student_model"],
                    )
            elif "chosen" in item:
                better, worse = get(item["chosen"]), get(item["rejected"])
                if initial_context(better) != initial_context(worse):
                    raise ValueError(
                        "paired trajectories have different initial contexts"
                    )
                chosen_row, rejected_row = shape(better), shape(worse)
                if arm == "S2" and [
                    _stripped_assistant_turn(m)
                    for m in better["messages"]
                    if m.get("role") == "assistant"
                ] == [
                    _stripped_assistant_turn(m)
                    for m in worse["messages"]
                    if m.get("role") == "assistant"
                ]:
                    raise ValueError(
                        "subnet preference pair has identical visible actions"
                    )
                example = {"chosen": chosen_row, "rejected": rejected_row}
                if arm == "S2":
                    if better["scenario_id"] != worse["scenario_id"]:
                        raise ValueError("subnet preference pair crosses scenarios")
                    example.update(
                        scenario_id=worse["scenario_id"],
                        student_failure=(worse.get("experiment") or {}).get("role") == "student",
                        rejected_model=worse["model"],
                    )
            elif "group" in item:
                example = _reward_group(arm, item, manifest, get, shape)
            else:
                record = read_member(z, f"restatements/{item['restatement']}.jsonl")
                rec_model = record.get("student_model") or record.get("model") or ""
                if original_native_inkling(rec_model, record.get("model_revision")):
                    raise ValueError("bf16 restatement uses the native mixed-weight checkpoint; refreeze the verified snapshot")
                get(record["teacher_run_id"])
                example = shape(record)
            yield example


def materialize(bundle, arm, output, *, control=False, keep_short_reasoning=False):
    """Render one standalone recipe with the same checks used by the full download."""
    # Fail invalid CLI requests before scanning a potentially large source archive.
    _check_output(arm, output, control)
    with open_bundle(bundle) as frozen:
        return frozen.materialize(arm, output, control=control, keep_short_reasoning=keep_short_reasoning)


def _reward_group(arm, item, manifest, get, shape):
    members = []
    facts = []
    models = set()
    scenarios = set()
    for rid, score in item["group"]:
        row = get(rid)
        if arm == "S3":
            facts.append(observation(row, manifest["short_reasoning_words"]))
        if arm == "A14":
            models.add((row["model"].lower(), row["model_revision"]))
            scenarios.add(row["scenario_id"])
        members.append({"run_id": rid, "reward": score, "row": shape(row)})

    example = {"members": members}
    if arm == "S3":
        scores = [o.score for o in facts]
        if (len(facts) != 8 or len({o.run for o in facts}) != 8
                or len({o.repeat for o in facts}) != 8
                or len({o.matched_case for o in facts}) != 1
                or any(o.passed is None or o.collection not in {"C1", "C2"}
                       or o.role != "expert" or o.model not in TEACHERS or not o.has_targets
                       or not o.route or not o.revision or not o.group
                       or _behavior(o) != item.get("behavior") for o in facts)
                or scores != [score for _, score in item["group"]]
                or None in scores or min(scores) == max(scores)):
            raise ValueError("subnet reward group lacks one verified generator policy; refreeze")
        example.update(behavior=item["behavior"], scenario_id=facts[0].case)
    if arm == "A14":
        if len(models) != 1 or len(scenarios) != 1:
            raise ValueError("reward group crosses student checkpoints or scenarios")
        model, revision = models.pop()
        allowed = manifest.get("student_revisions") or [APPROVED_STUDENTS.get(model)]
        if model != (manifest.get("student_model") or model) or revision not in allowed:
            raise ValueError("reward group belongs to another student checkpoint")
        example.update(model_revision=revision, scenario_id=scenarios.pop())
    return example


def signed_students(
    bundles, harness, builders, key, *, sources_for_bundle=None, student_revisions=()
):
    from contextlib import nullcontext
    from lab_arena.collection_node_runs import verified_node_runs
    from lab_arena.collection_programs import program as make_program, sandbox_for_builder

    def rows(bundle):
        sources = sources_for_bundle(bundle) if sources_for_bundle else nullcontext((harness, builders))
        with sources as (agent, producer):
            yield from verified_node_runs(
                bundle,
                harness=agent,
                builders=producer,
                public_key=key,
                extra_student_revisions=student_revisions,
            )

    seen_repeats = set()
    for bundle in bundles:
        for row in rows(bundle):
            family = row["split"]["template_id"]
            group = [
                row["model_revision"],
                row["builder_commit"],
                row["scenario_id"],
                initial_context(row),
            ]
            rep = row["repeat"]
            if (
                type(rep) is not int
                or not 0 <= rep < 8
                or (tuple(group), rep) in seen_repeats
            ):
                raise ValueError("invalid or duplicate node repetition")
            seen_repeats.add((tuple(group), rep))
            # Identity checking above stays independent of the sampling settings.
            group.extend([row["producer"], row["native_decoding"]])
            entry = sandbox_for_builder(family, row["builder_commit"])
            program = make_program("C3", family, row["variant"], registry_sha256="sha256:" + digest(entry))
            exact = {
                **row,
                "repeat_group_id": "sha256:" + digest(group),
                "partial": not row["verified_complete"],
                "final_turn_present": row["verified_complete"],
                "experiment": {
                    "program": program,
                    "ordinal": row["ordinal"],
                    "case_pattern": row["case_pattern"],
                    "role": "student",
                    "reasoning_effort": row["native_decoding"]["reasoning_effort"],
                    "repeat": rep,
                },
            }
            yield exact, row["native_sha256"]


def signed_restatements(
    bundles,
    builders,
    key,
    teacher_by_id,
    *,
    builders_for_teacher=None,
    student_revisions=(),
):
    from lab_arena.collection_node_runs import verified_restatements

    seen = set()
    for bundle in bundles:
        for row in verified_restatements(
            bundle,
            builders=builders,
            public_key=key,
            teacher_by_id=teacher_by_id,
            builders_for_teacher=builders_for_teacher,
            extra_student_revisions=student_revisions,
        ):
            turn = row["message_index"]
            teacher = teacher_by_id(row["teacher_run_id"])
            repeat = (
                row["teacher_run_id"],
                row["checkpoint_sha256"],
                str(row["student_model"]).lower(),
                row["model_revision"],
                row["repeat"],
            )
            if repeat in seen:
                raise ValueError("duplicate restatement repetition")
            seen.add(repeat)
            yield {
                **row,
                "run_id": row["producer_run_id"],
                "messages": [*teacher["messages"][:turn], row["student_action"]],
                "tools": teacher["tools"],
                "label_turns": [turn],
                "no_loss_turns": [],
            }


def signed_inputs(node_bundles, restatement_bundles, champion_repo, poet_repo, *, student_revisions=()):
    """Verify producer inputs against pinned builders and resolve teachers during the freeze."""
    if not node_bundles and not restatement_bundles:
        return (), ()
    from lab_arena.collection_node_runs import node_registry
    from lab_arena.collection_programs import sandbox
    from lab_arena.collection_workflow import workflow_sources

    key_file = os.environ.get("LAB_ARENA_COLLECTION_TRAINER_PUBLIC_KEY_FILE")
    if not key_file or not champion_repo or not poet_repo:
        raise ValueError(
            "signed node input requires the pinned producer public key and both source checkouts"
        )
    key = Path(key_file)

    def sources(builder):
        return workflow_sources(champion_repo, poet_repo, corrections=True, builder_revision=builder)

    def sources_for_bundle(bundle):
        family, registration = node_registry(bundle, key)
        return sources(sandbox(family, registration)["builder"])

    @contextmanager
    def builders_for_teacher(teacher):
        with sources(teacher["builder_commit"]) as (_, builders):
            yield builders

    nodes = signed_students(
        node_bundles,
        None,
        None,
        key,
        sources_for_bundle=sources_for_bundle,
        student_revisions=student_revisions,
    )

    def restatements(lookup):
        return signed_restatements(
            restatement_bundles,
            None,
            key,
            lookup,
            builders_for_teacher=builders_for_teacher,
            student_revisions=student_revisions,
        )

    return nodes, restatements


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    snap = sub.add_parser("freeze")
    snap.add_argument("--export-root", required=True, type=Path)
    snap.add_argument(
        "--snapshot",
        help="Immutable index SHA-256. Defaults to the current operator index.",
    )
    snap.add_argument("--output", required=True, type=Path)
    snap.add_argument(
        "--short-words",
        type=int,
        default=256,
        help="Maximum exposed words per complete reasoning turn in A6",
    )
    snap.add_argument("--variant-family", default="P9")
    snap.add_argument("--second-family", default="P10")
    snap.add_argument(
        "--student-model",
        help="Approved student model to isolate in student training arms when multiple students exist",
    )
    snap.add_argument(
        "--student-revision",
        action="append",
        default=[],
        help="Additional approved 40-hex bf16 student checkpoint SHA for multi-round post-training (repeatable)",
    )
    snap.add_argument(
        "--node-bundle",
        type=Path,
        action="append",
        default=[],
        help="Private signed C3 input from the registered Poet producer",
    )
    snap.add_argument(
        "--restatement-bundle",
        type=Path,
        action="append",
        default=[],
        help="Private signed C6 input referring to teacher rows in this snapshot",
    )
    snap.add_argument("--champion-repo", type=Path)
    snap.add_argument("--poet-repo", type=Path)
    train = sub.add_parser("materialize")
    train.add_argument("--bundle", required=True, type=Path)
    train.add_argument("--arm", choices=ALL_ARM_ORDER, required=True)
    train.add_argument("--control", action="store_true")
    train.add_argument(
        "--keep-short-reasoning",
        action="store_true",
        help="Preserve concise exposed reasoning up to manifest short_reasoning_words on student, pair and group arms",
    )
    train.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    os.umask(0o077)
    if args.action == "freeze":
        try:
            nodes, restatements = signed_inputs(
                args.node_bundle, args.restatement_bundle, args.champion_repo, args.poet_repo,
                student_revisions=args.student_revision,
            )
        except ValueError as error:
            parser.error(str(error))
        m = freeze(
            args.export_root,
            args.output,
            snapshot=args.snapshot,
            short_words=args.short_words,
            variant_family=args.variant_family,
            second_family=args.second_family,
            node_rows=nodes,
            restated=restatements,
            student_model=args.student_model,
            student_revisions=args.student_revision,
        )
        print(
            json.dumps(
                {
                    "snapshot": m["snapshot"],
                    "runs": m["runs"],
                    "examples": {k: v["examples"] for k, v in m["arm_counts"].items()},
                    "subnet_examples": {
                        k: v["examples"] for k, v in m["subnet_arm_counts"].items()
                    },
                }
            )
        )
    else:
        print(
            json.dumps(
                {
                    "arm": args.arm,
                    "examples": materialize(
                        args.bundle,
                        args.arm,
                        args.output,
                        control=args.control,
                        keep_short_reasoning=args.keep_short_reasoning,
                    ),
                }
            )
        )


if __name__ == "__main__":
    main()
