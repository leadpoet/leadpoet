"""Freeze a private, reproducible Sales Sandbox dataset for Poet training and evaluation."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import closing, contextmanager
from copy import deepcopy
from dataclasses import dataclass, field, replace
from hashlib import file_digest, sha256
from io import BytesIO
from itertools import chain, islice, zip_longest
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import NamedTuple
import zipfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo
import zlib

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
from scripts.collection_export_index import ordered_results, read_index_bytes, scan_parts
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
MAX_BUFFERED_PACK = 1 << 20
DEFAULT_SHORT_WORDS = 256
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


_JSON = json.JSONEncoder(sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def encoded(value):
    return (_JSON.encode(value) + "\n").encode()


@dataclass(frozen=True, slots=True)
class _Deflated:
    data: bytes
    original_size: int
    crc: int

    def __len__(self):
        return len(self.data)

    def append_to(self, z, info):
        """Append one verified raw DEFLATE stream to the new, single-writer ZIP."""
        # zipfile has no writestr equivalent for compressed bytes. Keep its
        # header, ZIP64 sizing rule and directory bookkeeping together here.
        info.file_size = self.original_size
        info.compress_size = len(self.data)
        info.CRC = self.crc
        info.header_offset = z.fp.tell()
        z._writecheck(info)
        zip64 = self.original_size * 1.05 > zipfile.ZIP64_LIMIT
        if zip64 and not z._allowZip64:
            raise zipfile.LargeZipFile("Filesize would require ZIP64 extensions")
        z.fp.write(info.FileHeader(zip64))
        z.fp.write(self.data)
        z.start_dir = z.fp.tell()
        z.filelist.append(info)
        z.NameToInfo[info.filename] = info


def archive_entry(z, name, data):
    info = ZipInfo(name)
    info.compress_type = ZIP_DEFLATED
    info.external_attr = 0o600 << 16
    if isinstance(data, _Deflated):
        data.append_to(z, info)
    else:
        z.writestr(info, data)


def _write_entries(z, entries):
    for name, data in entries:
        archive_entry(z, name, data)


_WRITE_BATCH_BYTES = 1 << 20


def _write_export(z, entries):
    """Overlap ordered ZIP writes with validation, with only one batch in flight."""
    with ThreadPoolExecutor(max_workers=1) as writer:
        pending = None
        batch = []
        size = 0
        for name, data in entries:
            batch.append((name, data))
            size += len(data)
            if size < _WRITE_BATCH_BYTES:
                continue

            if pending is not None:
                pending.result()
            if len(data) >= _WRITE_BATCH_BYTES:
                # A single large entry can exceed the budget. Drain it before reading more.
                _write_entries(z, batch)
                pending = None
            else:
                pending = writer.submit(_write_entries, z, batch)
            batch = []
            size = 0

        if pending is not None:
            pending.result()
        _write_entries(z, batch)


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
    if isinstance(content, str):
        text = content.lstrip()
        if text.startswith("<think>") and "</think>" in text:
            return text[len("<think>") : text.index("</think>")].strip()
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


def _assistant_actions(messages):
    for message in messages:
        if message.get("role") == "assistant":
            yield _stripped_assistant_turn(message)


def _same_actions(left, right):
    # Check the final decision first. A differing action is conclusive even
    # when both runs share a long history. An unmatched turn also differs.
    a = _assistant_actions(reversed(left))
    b = _assistant_actions(reversed(right))
    return all(x == y for x, y in zip_longest(a, b))


def _initial_inputs(row):
    messages = row["messages"]
    first = next(
        (i for i, msg in enumerate(messages) if msg["role"] == "assistant"),
        len(messages),
    )
    return {"messages": messages[:first], "tools": row["tools"]}


def initial_context(row):
    return digest(_initial_inputs(row))


def _validate_decoded_json(value):
    """Reject non-finite numbers and lone surrogates that json.loads accepts.

    Matched contexts get these checks from canonical encoding. Unmatched ones
    need neither a sorted copy of the input nor a digest.
    """
    if isinstance(value, str):
        if not value.isascii():
            value.encode("utf-8")
    elif isinstance(value, dict):
        for key, item in value.items():
            _validate_decoded_json(key)
            _validate_decoded_json(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _validate_decoded_json(item)
    elif isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite number in initial context")
    elif value is not None and not isinstance(value, int):
        raise TypeError("invalid JSON value in initial context")


def student_protocol(row):
    """Compare the same agent instructions while allowing the advertised tool names to vary."""
    inputs = _student_protocol_inputs(row)
    return digest(inputs) if inputs is not None else None


def _student_protocol_inputs(row):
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
        return [row.get("harness_commit"), system, row.get("producer"), settings]
    return [row.get("harness_commit"), system]


@dataclass(frozen=True, slots=True)
class _RunFacts:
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
    context: str | None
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

    @property
    def is_base_teacher(self):
        return self.collection == "C1" and self.role == "expert" and self.variant == "base" and self.passed is True

    @property
    def is_student_repeat(self):
        return self.collection == "C3" and self.role == "student"

    @property
    def matched_case(self):
        # Different tools, initial evidence or pinned builders cannot be direct preferences.
        if self.context is None:
            raise ValueError("case matching requires an initial context digest")
        return self.case, self.builder, self.split, self.variant, self.context


@dataclass(frozen=True, slots=True)
class Observation(_RunFacts):
    action_digest: str = ""
    protocol: str | None = ""


def observation(row, short_words, *, node=False, student_revisions=(), for_archive=False):
    """Add the comparison keys needed when selecting recipes."""
    fields = _run_fields(
        row, short_words, node=node, student_revisions=student_revisions, for_archive=for_archive
    )
    return _selection_observation(row, fields, initial_context(row))


def report_observation(row, *, capture=None):
    """Validate a released row and build only the keys used by the daily A1–A14 counts."""
    fields = _run_fields(row, 256, for_archive=True, capture=capture)
    reason = row_training_exclusion(row)
    facts = _RunFacts(**fields, context=None)
    if not reason and _needs_report_comparison(facts):
        return _selection_observation(row, fields, initial_context(row)), None
    _validate_unmatched(row, facts)
    if not reason and facts.is_student_repeat:
        # Even repeats without loss targets need a context for group validation.
        return replace(facts, context=initial_context(row)), None
    _validate_decoded_json(_initial_inputs(row))
    return facts, reason


def _needs_report_comparison(facts):
    # A4 compares passing base teachers with failed quantized students.
    # Only non-quantized student passes can enter the A12/A13 protocol comparison.
    if facts.is_base_teacher:
        return True
    if not facts.is_student_repeat or not facts.has_targets:
        return False
    if facts.origin in QUANTIZED_STUDENT_ORIGINS:
        return facts.passed is False
    return facts.passed is True


def _validate_unmatched(row, facts):
    """Check the same input structure without parsing tool arguments or hashing comparisons."""
    if facts.collection == "C3":
        _student_protocol_inputs(row)
    for message in row["messages"]:
        if message.get("role") == "assistant":
            calls = message.get("tool_calls")
            if calls and not isinstance(calls, Iterable):
                raise ValueError("invalid assistant tool calls")


def _selection_observation(row, fields, context):
    return Observation(
        **fields,
        context=context,
        action_digest=digest(list(_assistant_actions(row["messages"]))),
        protocol=student_protocol(row) if fields["collection"] == "C3" else "",
    )


def _has_short_reasoning(messages, turns, short_words, capture):
    """Count all captured messages when reporting, but only labeled turns qualify as short."""
    short = False
    for i, message in enumerate(messages):
        role = message["role"]
        if role == "tool" and capture is not None:
            capture["tool_results"] += 1
        if role != "assistant" or (capture is None and i not in turns):
            continue
        text = reasoning(message)
        if capture is not None:
            capture["assistant_messages"] += 1
            capture["messages_with_readable_reasoning"] += bool(text)
        if not short and i in turns and text and len(text.split(None, short_words)) <= short_words:
            if capture is None:
                return True
            short = True
    return short


def _run_fields(row, short_words, *, node=False, student_revisions=(), for_archive=False, capture=None):
    """Validate source identity, completion and scores for both selection and reward replay."""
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
    messages = row["messages"]
    if not isinstance(messages, (list, tuple)):
        raise TypeError("expected a sequence of messages")
    short = _has_short_reasoning(messages, turns, short_words, capture)
    if row.get("verified_complete") is True and (
        row.get("partial") or not row.get("final_turn_present", True)
    ):
        raise ValueError("inconsistent native completion")
    score = (row.get("native_grade") or {}).get("score")
    if score is not None and (type(score) not in (int, float) or not 0 <= score <= 1):
        raise ValueError("invalid native score")
    # Even runs outside matching must carry tools. The archive encoder checks
    # the entire row for valid JSON, including the prompt and tool definitions.
    if "tools" not in row:
        raise KeyError("tools")
    if node:
        origin = "verified_node_mixed_checkpoint" if original_native_inkling(row["model"], row["model_revision"]) else "verified_node"
    elif is_hosted_student:
        origin = "hosted_quantized_student"
    else:
        origin = "v3" if program else "earlier_training"
    return dict(
        run=run,
        model=model,
        case=row["scenario_id"],
        family=family,
        variant=variant,
        pattern=experiment.get("case_pattern"),
        collection=collection,
        origin=origin,
        role=experiment.get("role", "expert"),
        repeat=experiment.get("repeat", 1),
        group=row["repeat_group_id"],
        builder=row["builder_commit"],
        split=split["manifest_sha256"],
        passed=passed,
        first_failure=bool(row.get("first_failed_check")),
        short=short,
        score=score,
        effort=experiment.get("reasoning_effort", "low"),
        route=route,
        revision=revision,
        checkpoint=row.get("student_source_sha256"),
        has_targets=bool(turns),
    )


def _verified_index_bytes(root, snapshot):
    if not INPUT_SHA.fullmatch(snapshot):
        raise ValueError("invalid snapshot digest")
    raw = read_index_bytes(root / "snapshots" / (snapshot + ".json"))
    if sha256(raw).hexdigest() != snapshot:
        raise ValueError("private snapshot hash mismatch")
    return raw


def _keep_member_ids(fields):
    # JSON objects arrive from the inside out. Release ledger details one group
    # at a time, retaining every ID for held and pending membership checks.
    members = fields.get("members")
    # Pending groups can have only a queue marker or a hold map before release.
    if isinstance(members, dict) and ("released" in fields or "held" in fields or "queued" in fields):
        # Keep only outstanding billing states for the daily case map. They belong
        # to this snapshot even if a later receipt has already cleared the bill.
        pending = {run: member["state"] for run, member in members.items()
                   if isinstance(member, dict) and member.get("state") in ("billing_pending", "partial_billing_pending")}
        fields.pop("pending_billing", None)
        if pending:
            fields["pending_billing"] = pending
        fields["members"] = list(members)
    return fields


def read_export_index(root, snapshot, *, member_ids_only=False):
    """Keep the full roster by default. Compact readers keep member IDs and outstanding billing states."""
    hook = _keep_member_ids if member_ids_only else None
    # Hand the bytes directly to the decoder so they can be freed after decoding to text.
    index = json.loads(_verified_index_bytes(root, snapshot), object_hook=hook)
    if index["schema"] != "collection.private-export-index.v1":
        raise ValueError("unknown capture format")
    return index


def _source_version(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _pack_input(source, limit, error):
    """Keep a snapshot of small packs and a version stamp for larger ones."""
    info = os.fstat(source.fileno())
    if info.st_size > limit:
        return source, _source_version(info)
    # Bound the read even if the file grows after fstat.
    snapshot = BytesIO(source.read(info.st_size + 1))
    if snapshot.getbuffer().nbytes != info.st_size:
        raise ValueError(error)
    return snapshot, None


@contextmanager
def _verified_zip(path, expected, error, *, buffer_limit=0):
    """Verify before decoding. Frozen bundles keep their own publication checks."""
    with path.open("rb") as source:
        stream, version = _pack_input(source, buffer_limit, error) if buffer_limit else (source, None)

        def check_streamed_pack():
            if version is not None and _source_version(os.fstat(source.fileno())) != version:
                raise ValueError(error)

        if file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(error)
        check_streamed_pack()
        stream.seek(0)
        with ZipFile(stream) as archive:
            yield archive
        check_streamed_pack()


def packs(root, snapshot, *, batches=None):
    """Stream a private snapshot, releasing its roster as the training archive grows."""
    offers = read_export_index(root, snapshot, member_ids_only=True)["offers"]
    yield from _read_packs(root, offers, batches, consume=True)


def packs_from_index(root, index, *, batches=None):
    """Keep the caller's verified index intact for later membership checks."""
    yield from _read_packs(root, index["offers"], batches, consume=False)


def _read_packs(root, offers, batches, *, consume):
    # Sorting items would pin every case until the last batch, even after pop().
    for batch in sorted(offers.keys()):
        cases = offers.pop(batch) if consume else offers[batch]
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
            with _verified_zip(
                path, group["archive_sha256"], "immutable archive hash mismatch", buffer_limit=MAX_BUFFERED_PACK
            ) as z:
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
            if o.passed is not None and o.is_student_repeat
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
        if o.is_student_repeat:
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
        if o.is_base_teacher:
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


def _distinct_pass(passes, failure, start):
    """Walk the existing list in round-robin order without copying it for each failure."""
    for offset in range(len(passes)):
        candidate = passes[(start + offset) % len(passes)]
        if candidate.run != failure.run and candidate.action_digest != failure.action_digest:
            return candidate
    return None


def _preference_pairs(failures, all_passes, *, same_model=()):
    for i, failure in enumerate(failures):
        chosen = _distinct_pass(same_model, failure, i)
        if chosen is None and len(same_model) < len(all_passes):
            chosen = _distinct_pass(all_passes, failure, i)
        if chosen is not None:
            yield {"chosen": chosen.run, "rejected": failure.run}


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
            subnet["S2"].extend(_preference_pairs(bad_m, any_good, same_model=good_m))
        student_failures = student_bad_by_case.get(case_key, ())
        subnet["S2"].extend(_preference_pairs(student_failures, any_good))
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
    """Give standalone callers editable messages independent of the source."""
    example = _trainer_view(row, short_words)
    example["messages"] = deepcopy(example["messages"])
    return example


def _trainer_view(row, short_words):
    """Project a row for immediate serialization. Nested tool payloads stay read-only."""
    source = row["messages"]
    labels = list(row["label_turns"])
    if any(
        type(i) is not int
        or not 0 <= i < len(source)
        or source[i]["role"] != "assistant"
        for i in labels
    ):
        raise ValueError("invalid loss positions")

    # Context and no-loss turns never expose reasoning, even in a short-reasoning arm.
    no_loss = row.get("no_loss_turns", [])
    targets = set(labels).difference(no_loss)
    messages = []
    for i, original in enumerate(source):
        if original["role"] != "assistant":
            messages.append(original)
            continue
        message = strip_reasoning(original)
        exposed = reasoning(original) if short_words and i in targets else ""
        message["reasoning_content"] = exposed if exposed and len(exposed.split()) <= short_words else ""
        messages.append(message)
    return dict(
        messages=messages,
        tools=row["tools"],
        label_turns=labels,
        no_loss_turns=no_loss,
        steps=[],
        run_id=row["run_id"],
    )


def _correction_views(pair, short_words, run_id, native_tools):
    """Project the two actions in the same context for hashing or immediate serialization."""
    context = pair["context"]
    tools = pair.get("tools", native_tools)

    def branch(action):
        return _trainer_view(
            {"messages": [*context, action], "tools": tools,
             "label_turns": [len(context)], "run_id": run_id},
            short_words,
        )

    return branch(pair["chosen"]), branch(pair["rejected"])


def correction_fingerprint(pair, short_words, native_tools):
    # IDs, receipts and grades remain in the source archive. The learner sees these two branches.
    return digest(_correction_views(pair, short_words, "", native_tools))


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


def _file_sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


class _RunSource(NamedTuple):
    archive: str
    trajectory: str
    exclusion: str | None
    mixed_checkpoint: bool

    def record(self):
        record = {"archive": self.archive, "trajectory": self.trajectory}
        if self.mixed_checkpoint:
            record.update(
                checkpoint_weight_encoding="mixed_nvfp4_mxfp8",
                checkpoint_weight_file_sha256=INKLING_NATIVE_WEIGHT_SHA256,
            )
        if self.exclusion:
            record["training_exclusion"] = self.exclusion
        return record


_PROVENANCE_BATCH_SIZE = 1024


def _write_provenance(path, sources):
    """Write one canonical JSON object without building all its records at once."""
    runs = sorted(sources)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("{")
        for start in range(0, len(runs), _PROVENANCE_BATCH_SIZE):
            if start:
                stream.write(",")
            batch = {run: sources[run].record() for run in runs[start : start + _PROVENANCE_BATCH_SIZE]}
            # Keys are globally sorted. Join the object interiors so batch boundaries
            # never change the bytes covered by the provenance hash.
            stream.write(_JSON.encode(batch)[1:-1])
        stream.write("}\n")


class _CaseKey(NamedTuple):
    # Field order is also the canonical sort order of case-map.jsonl.
    origin: str
    collection: str
    sandbox: str
    variant: str
    scenario: str
    model: str
    role: str
    repeat_group_id: str
    training_exclusion: str


@dataclass(slots=True)
class _CaseRepeats:
    pattern: int | None
    effort: str
    route: str | None
    revision: str
    checkpoint: str | None
    repeats: list[int] = field(default_factory=list)
    passes: int = 0
    failures: int = 0
    incomplete: int = 0

    def add(self, observation):
        self.repeats.append(observation.repeat)
        self.passes += observation.passed is True
        self.failures += observation.passed is False
        self.incomplete += observation.passed is None

    def record(self, key):
        record = key._asdict()
        if not key.training_exclusion:
            del record["training_exclusion"]
        record.update(
            pattern=self.pattern,
            repeats=sorted(self.repeats),
            reasoning_effort=self.effort,
            route=self.route,
            model_revision=self.revision,
            source_state=self.checkpoint,
            attempts=len(self.repeats),
            passes=self.passes,
            failures=self.failures,
            incomplete=self.incomplete,
        )
        return record


class _CaseMap:
    """Aggregate diagnostic attempts without retaining their selection metadata."""

    def __init__(self):
        self.groups = {}
        self.patterns = defaultdict(set)

    def add(self, o, exclusion):
        key = _CaseKey(o.origin, o.collection, o.family, o.variant, o.case, o.model, o.role, o.group, exclusion)
        group = self.groups.get(key)
        if group is None:
            # Use the first attempt's metadata even if repeats arrive out of order.
            group = self.groups[key] = _CaseRepeats(o.pattern, o.effort, o.route, o.revision, o.checkpoint)
        group.add(o)
        patterns = self.patterns[o.family]
        if o.pattern is not None:
            patterns.add(o.pattern)

    def write(self, path):
        """Derive manifest totals from the same groups written to the case map."""
        sandboxes, collections, sources = Counter(), Counter(), Counter()
        exclusions = Counter()
        outcomes = {"pass": 0, "fail": 0, "incomplete": 0}
        with path.open("xb") as stream:
            for key in sorted(self.groups):
                group = self.groups[key]
                attempts = len(group.repeats)
                sandboxes[key.sandbox] += attempts
                collections[key.collection] += attempts
                sources[key.origin] += attempts
                if key.training_exclusion:
                    exclusions[key.training_exclusion] += attempts
                outcomes["pass"] += group.passes
                outcomes["fail"] += group.failures
                outcomes["incomplete"] += group.incomplete
                stream.write(encoded(group.record(key)))
        return {
            "runs": sum(outcomes.values()),
            "verified_outcomes": outcomes,
            "diagnostic_runs": dict(exclusions),
            "sandbox_counts": dict(sandboxes),
            "collection_counts": dict(collections),
            "source_counts": dict(sources),
            "case_patterns_by_sandbox": {k: sorted(v) for k, v in sorted(self.patterns.items())},
        }


def _write_jsonl(stream, rows):
    """Count records and hash the exact bytes written, including each newline."""
    digest = sha256()
    count = 0
    for count, row in enumerate(rows, 1):
        line = encoded(row)
        stream.write(line)
        digest.update(line)
    return count, digest.hexdigest()


def _write_recipe(directory, name, rows):
    with (directory / "arms" / f"{name}.jsonl").open("xb") as stream:
        count, checksum = _write_jsonl(stream, rows)
    return {"examples": count, "sha256": checksum}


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


class _Correction(NamedTuple):
    kind: str
    plain_fork: str
    bounded_fork: str
    distinct: bool
    student_model: str | None
    revision: str | None


def _prepare_pair(row, pair, reason, short_words):
    """Validate against the original row while the reader still holds both inputs."""
    pair = strip_pair_reasoning(pair)
    # A flipped student's action can never be the chosen target, even when its run trains.
    if not reason and (flip := student_side_flip(pair)):
        return flip, encoded(pair)
    kind = validate_pair(row, pair)
    if reason:
        return reason, encoded(pair)
    return _Correction(
        kind,
        correction_fingerprint(pair, 0, row["tools"]),
        correction_fingerprint(pair, short_words, row["tools"]),
        _stripped_assistant_turn(pair["chosen"]) != _stripped_assistant_turn(pair["rejected"]),
        pair["student_model"].lower() if kind == "student" else None,
        pair.get("student_model_revision"),
    ), encoded(pair)


class _PreparedRun(NamedTuple):
    facts: _RunFacts
    source: _RunSource
    correction: _Correction | str | None  # Selected pair, exclusion reason or no pair.


def _prepare_run(row, pair, source, short_words, revisions=(), *, node=False):
    """Separate the compact selection facts from the canonical archive bytes."""
    fields = _run_fields(
        row, short_words, node=node, student_revisions=revisions, for_archive=not node
    )
    reason = training_export_exclusion(row)
    if reason:
        facts = _RunFacts(**fields, context=None)
        _validate_unmatched(row, facts)
    else:
        facts = _selection_observation(row, fields, initial_context(row))
    data = encoded(row)
    provenance = _RunSource(
        source, sha256(data).hexdigest(), reason, mixed_checkpoint=facts.origin == "verified_node_mixed_checkpoint"
    )
    prefix = "diagnostics/" if reason else ""
    entries = [(prefix + "runs/" + facts.run + ".jsonl", data)]
    correction = None
    if pair is not None:
        correction, payload = _prepare_pair(row, pair, reason, short_words)
        prefix = "diagnostics/" if isinstance(correction, str) else ""
        entries.append((prefix + "pairs/" + facts.run + ".jsonl", payload))
    return _PreparedRun(facts, provenance, correction), entries


# Each reader validates, encodes and compresses whole batches. Transcripts
# stay off the process queue, even for unusually large cases.
_EXPORT_READERS = 6
_ROWS_PER_PART = 256


class _Span(NamedTuple):
    name: str
    size: int
    checksum: bytes
    original_size: int
    crc: int

    @classmethod
    def write(cls, stream, name, data):
        packed = zlib.compress(data, wbits=-zlib.MAX_WBITS)
        stream.write(packed)
        return cls(name, len(packed), sha256(packed).digest(), len(data), zlib.crc32(data))

    def read(self, stream):
        data = stream.read(self.size)
        if len(data) != self.size or sha256(data).digest() != self.checksum:
            raise ValueError("prepared export bytes changed")
        return self.name, _Deflated(data, self.original_size, self.crc)


def _prepare_part(root, offers, path):
    records = []
    with path.open("xb") as stream:
        for row, pair, source in packs_from_index(root, {"offers": offers}):
            record, entries = _prepare_run(row, pair, source, DEFAULT_SHORT_WORDS)
            records.append((record, [_Span.write(stream, name, data) for name, data in entries]))
    return path, records


def _part_entries(inputs, path, records):
    with path.open("rb") as stream:
        for record, spans in records:
            inputs.index_run(record)
            for span in spans:
                yield span.read(stream)
        if stream.read(1):
            raise ValueError("prepared export bytes changed")


def _paid_entries(inputs, root, snapshot, directory):
    offers = read_export_index(root, snapshot, member_ids_only=True)["offers"]
    parts = scan_parts(offers, _ROWS_PER_PART, consume=True)
    first = list(islice(parts, _EXPORT_READERS))
    if len(first) < _EXPORT_READERS:
        for part in first:
            for row, pair, source in packs_from_index(root, {"offers": part}):
                yield from inputs.add_run(row, pair, source, node=False)
        return

    # A large batch can delay later parts. Queue at most two per reader
    # and join the pool before the caller forks the two model builds.
    with tempfile.TemporaryDirectory(dir=directory) as scratch, ProcessPoolExecutor(
        _EXPORT_READERS, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        jobs = (
            pool.submit(_prepare_part, root, part, Path(scratch) / str(i))
            for i, part in enumerate(chain(first, parts))
        )
        for path, records in ordered_results(jobs, 2 * _EXPORT_READERS):
            yield from _part_entries(inputs, path, records)
            path.unlink()


class _FreezeInputs:
    """One source archive and its selection indexes, built in deterministic input order."""

    def __init__(self, short_words, allowed_revisions):
        self.short_words = short_words
        self.allowed_revisions = allowed_revisions
        self.diagnostic_restatements = {}
        self.case_map = _CaseMap()
        self.eligible = []
        self.corrections = {}
        self.plain_forks, self.bounded_forks = {}, {}
        self.pair_student_models = {}
        self.pair_revisions = {}
        self.distinct_pair_runs = set()
        self.provenance = {}
        self.diagnostic_pairs = Counter()
        self.restatement_models = {}
        self.lineage = sha256()

    def export_entries(self, root, snapshot):
        for row, pair, source in packs(root, snapshot):
            yield from self.add_run(row, pair, source, node=False)

    def add_run(self, row, pair, source, *, node):
        record, entries = _prepare_run(row, pair, source, self.short_words, self.allowed_revisions, node=node)
        self.index_run(record)
        return entries

    def index_run(self, record: _PreparedRun):
        """Apply snapshot-wide checks in order, including duplicates across reader boundaries."""
        facts, source, correction = record
        run = facts.run
        if run in self.provenance:
            raise ValueError("duplicate source ID")
        if source.exclusion:
            self.case_map.add(facts, source.exclusion)
        else:
            self.eligible.append(facts)
        self.lineage.update(encoded([run, source.archive, source.trajectory]))
        self.provenance[run] = source

        if isinstance(correction, str):
            self.diagnostic_pairs[correction] += 1
        elif correction is not None:
            self.corrections[run] = correction.kind
            self.plain_forks[run] = correction.plain_fork
            self.bounded_forks[run] = correction.bounded_fork
            if correction.distinct:
                self.distinct_pair_runs.add(run)
            if correction.kind == "student":
                self.pair_student_models[run] = correction.student_model
                self.pair_revisions[run] = correction.revision

    def add_restatements(self, z, restated, selected_student):
        def teacher_by_id(run):
            source = self.provenance.get(run)
            if source is None:
                raise ValueError("unknown teacher in frozen snapshot")
            prefix = ""
            if source.exclusion:
                if source.exclusion not in EXPORT_EXCLUSIONS:
                    raise ValueError("diagnostic teacher is ineligible for restatement")
                # Still a valid teacher; its restatements are kept out of training below.
                prefix = "diagnostics/"
            teacher = read_member(z, f"{prefix}runs/{run}.jsonl")
            o = _RunFacts(**_run_fields(teacher, self.short_words), context=None)
            if (
                o.collection not in ("C1", "C2", "C4")
                or not o.passed
                or o.role == "student"
            ):
                raise ValueError(
                    "teacher is outside the released training collection"
                )
            return teacher

        records = restated(teacher_by_id) if callable(restated) else restated
        for rec in records:
            key = rec["run_id"]
            if (
                key in self.provenance
                or key in self.restatement_models
                or key in self.diagnostic_restatements
                or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", key)
            ):
                raise ValueError("duplicate or invalid restatement ID")
            rec_model = rec.get("student_model") or rec.get("model")
            if not is_approved_student_checkpoint(
                rec_model,
                rec.get("model_revision"),
                extra_revisions=self.allowed_revisions,
            ):
                raise ValueError(
                    "student training source differs from the approved untuned weights"
                )
            if selected_student is not None and rec_model.lower() != selected_student:
                continue
            # A restatement trains on the student's own action and its teacher's target. Either
            # written with reasoning, or a teacher excluded only for that, keeps it out of training.
            teacher = self.provenance.get(rec["teacher_run_id"])
            reason = reasoning_extraction_exclusion(dict(rec, model=rec_model))
            if not reason and teacher is not None and teacher.exclusion in EXPORT_EXCLUSIONS:
                reason = teacher.exclusion
            if reason:
                self.diagnostic_restatements[key] = reason
                archive_entry(z, "diagnostics/restatements/" + key + ".jsonl", encoded(rec))
                continue
            teacher_by_id(rec["teacher_run_id"])
            self.restatement_models[key] = (rec_model.lower(), rec["model_revision"])
            archive_entry(z, "restatements/" + key + ".jsonl", encoded(rec))
            self.lineage.update(encoded([key, digest(rec)]))

    def write_metadata(self, bundle, snapshot, selected_student, families):
        _write_provenance(bundle / "provenance.json", self.provenance)
        del self.provenance
        # Selection already retains these runs. Group them only after releasing the ZIP
        # and provenance indexes. Exclusions keep the two sets of groups disjoint.
        for o in self.eligible:
            self.case_map.add(o, "")
        case_counts = self.case_map.write(bundle / "case-map.jsonl")
        del self.case_map

        return self._write_recipes(bundle, snapshot, selected_student, families, case_counts)

    def _infer_student(self):
        present_students = (
            {
                o.model.lower()
                for o in self.eligible
                if o.role == "student" and o.passed is not None and o.collection not in EFFORT_MEASUREMENTS
            }
            | set(self.pair_student_models.values())
            | {model for model, _ in self.restatement_models.values()}
        )
        if len(present_students) > 1:
            raise ValueError(
                "multiple student models present; pass --student-model to isolate student training arms"
            )
        return next(iter(present_students), None)

    def _write_recipes(self, bundle, snapshot, selected_student, families, case_counts):
        if selected_student is None:
            selected_student = self._infer_student()
        active_revision = self.allowed_revisions[0] if self.allowed_revisions else APPROVED_STUDENTS.get(selected_student)
        current = [
            o for o in self.eligible
            if o.origin not in {"verified_node", "verified_node_mixed_checkpoint"} or o.revision == active_revision
        ]
        current_restatements = {
            run: model for run, (model, revision) in self.restatement_models.items()
            if revision == active_revision and not original_native_inkling(model, revision)
        }
        arms, comparisons = _common_arms(
            current,
            self.corrections,
            current_restatements.keys(),
            student_model=selected_student,
            pair_student_models={
                run: model for run, model in self.pair_student_models.items()
                if not self.pair_revisions[run] or self.pair_revisions[run] == active_revision
            },
            restatement_models=current_restatements,
        )
        (bundle / "arms").mkdir(mode=0o700)
        counts = _write_arms(bundle, arms, plain_forks=self.plain_forks, bounded_forks=self.bounded_forks)
        del arms
        subnet_arms = make_subnet_arms(
            self.eligible,
            self.corrections,
            student_model=selected_student,
            pair_student_models=self.pair_student_models,
            distinct_pair_runs=self.distinct_pair_runs,
        )
        subnet_counts = _write_arms(bundle, subnet_arms)
        common = {
            "schema": "collection.sales-training-freeze.v3",
            "snapshot": snapshot,
            "source_sha256": _file_sha256(bundle / "sources.zip"),
            "lineage_sha256": self.lineage.hexdigest(),
            "provenance_sha256": _file_sha256(bundle / "provenance.json"),
            "case_map_sha256": _file_sha256(bundle / "case-map.jsonl"),
            "short_reasoning_words": self.short_words,
            "student_model": selected_student,
            **({"student_revisions": list(self.allowed_revisions)} if self.allowed_revisions else {}),
            **case_counts,
            "training_eligible_runs": sum(o.passed is not None for o in self.eligible),
            "retained_incomplete_runs": sum(o.passed is None for o in self.eligible),
            **({"diagnostic_restatements": dict(Counter(self.diagnostic_restatements.values()))}
               if self.diagnostic_restatements else {}),
            "diagnostic_correction_pairs": dict(self.diagnostic_pairs),
            "subnet_arm_counts": subnet_counts,
            "positive_corrections": dict(Counter(self.corrections.values())),
            "verified_restatements": len(self.restatement_models),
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
        return primary


@dataclass
class PreparedExport:
    """Single-use paid inputs. Fork before consuming so each model gets private indexes."""

    root: Path
    snapshot: str
    path: Path
    checksum: str
    inputs: _FreezeInputs | None

    def take(self, root, snapshot, destination, short_words, revisions):
        if self.inputs is None:
            raise ValueError("paid export already consumed")
        if (root, snapshot, short_words, revisions) != (
            self.root, self.snapshot, self.inputs.short_words, self.inputs.allowed_revisions
        ):
            raise ValueError("paid export inputs differ")
        # Never append to the shared file. Verify the actual private copy before
        # using any of its teachers or recording the completed archive's digest.
        shutil.copyfile(self.path, destination)
        if _file_sha256(destination) != self.checksum:
            raise ValueError("paid export changed")
        inputs, self.inputs = self.inputs, None
        return inputs


def prepare_export(root, snapshot, path):
    """Build the student-independent prefix once for a paired hourly refresh."""
    inputs = _FreezeInputs(DEFAULT_SHORT_WORDS, ())
    with ZipFile(path, "x", compression=ZIP_DEFLATED) as z:
        with closing(_paid_entries(inputs, root, snapshot, path.parent)) as entries:
            _write_export(z, entries)
    path.chmod(0o600)
    return PreparedExport(root, snapshot, path, _file_sha256(path), inputs)


def freeze(
    root,
    dest,
    *,
    snapshot=None,
    short_words=DEFAULT_SHORT_WORDS,
    variant_family="P9",
    second_family="P10",
    additional_comparisons=(),
    node_rows=(),
    restated=(),
    student_model=None,
    student_revisions=(),
    prepared_export=None,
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
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir(mode=0o700)
        source = bundle / "sources.zip"
        if prepared_export is None:
            inputs = _FreezeInputs(short_words, allowed_revisions)
        else:
            inputs = prepared_export.take(root, snapshot, source, short_words, allowed_revisions)
        with ZipFile(source, "x" if prepared_export is None else "a", compression=ZIP_DEFLATED) as z:
            if prepared_export is None:
                _write_entries(z, inputs.export_entries(root, snapshot))
            for row, address in node_rows:
                if selected_student is None or row["model"].lower() == selected_student:
                    _write_entries(z, inputs.add_run(row, None, address, node=True))
            inputs.add_restatements(z, restated, selected_student)

        # A closed ZipFile still owns its full member index. Release it before writing metadata.
        del z
        primary = inputs.write_metadata(bundle, snapshot, selected_student, families)
        for file in bundle.rglob("*"):
            if file.is_file():
                file.chmod(0o600)
        bundle.rename(dest)
    return primary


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

    def materialize(self, arm, output, *, control=False, keep_short_reasoning=False) -> tuple[int, str]:
        """Return the example count and the digest of the rendered file."""
        _check_output(arm, output, control)
        recipe, count = self._recipe(arm, control, keep_short_reasoning)
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=output.parent) as temp:
            written, checksum = _write_jsonl(temp, self._examples(arm, recipe, keep_short_reasoning))
            if type(count) is not int or written != count:
                raise ValueError("materialized example count differs from training recipe")
            temp.flush()
            os.fsync(temp.fileno())
            # The private freeze must stay immutable until each output is linked.
            if _source_version(self.source.stat()) != self.source_version:
                raise ValueError("shared training data changed")
            os.link(temp.name, output)
        return count, checksum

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

        def shape(row):
            return _trainer_view(row, keep_words)

        for raw in recipe.splitlines():
            item = json.loads(raw)
            if "run" in item:
                orig = get(item["run"])
                # A diagnosis uses the entire attempt as context.
                diagnose = item.get("task") == "diagnose_failure"
                example = _trainer_view(orig, 0 if diagnose else keep_words)
                if arm == "S1":
                    example["scenario_id"] = orig["scenario_id"]
                if diagnose:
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
                chosen, rejected = _correction_views(pair, keep_words, pair["run_id"], origin["tools"])
                example = {
                    "chosen": chosen,
                    "rejected": rejected,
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
                example = _trajectory_pair(arm, get(item["chosen"]), get(item["rejected"]), shape)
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
        count, _ = frozen.materialize(arm, output, control=control, keep_short_reasoning=keep_short_reasoning)
        return count


def _trajectory_pair(arm, better, worse, shape):
    if initial_context(better) != initial_context(worse):
        raise ValueError("paired trajectories have different initial contexts")
    example = {"chosen": shape(better), "rejected": shape(worse)}
    if arm == "S2":
        if _same_actions(better["messages"], worse["messages"]):
            raise ValueError("subnet preference pair has identical visible actions")
        if better["scenario_id"] != worse["scenario_id"]:
            raise ValueError("subnet preference pair crosses scenarios")
        example.update(
            scenario_id=worse["scenario_id"],
            student_failure=(worse.get("experiment") or {}).get("role") == "student",
            rejected_model=worse["model"],
        )
    return example


def _reward_group(arm, item, manifest, get, shape):
    members = []
    facts = []
    models = set()
    scenarios = set()
    for rid, score in item["group"]:
        row = get(rid)
        if arm == "S3":
            fields = _run_fields(row, manifest["short_reasoning_words"])
            facts.append(_RunFacts(**fields, context=initial_context(row)))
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


def _verified_student_rows(bundles, harness, builders, key, revisions, sources):
    """Replay each signed draw once, yielding in the caller's original order."""
    from lab_arena.collection_node_runs import pinned_node_registry, verified_node_runs
    from lab_arena.collection_programs import sandbox

    def verify(bundle, agent, producer):
        return verified_node_runs(
            bundle, harness=agent, builders=producer, public_key=key, extra_student_revisions=revisions
        )

    if sources is None:
        for bundle in bundles:
            yield from verify(bundle, harness, builders)
        return

    # Pinned builders use flat imports, so only one may be active in this process.
    # Group by the authenticated sandbox, never by a folder name or unsigned field.
    groups = defaultdict(list)
    offsets = []
    for index, bundle in enumerate(bundles):
        selected, registration = pinned_node_registry(bundle, key)
        groups[registration].append((index, selected))
        offsets.append([])

    # Verification order can differ from the input order that fixes ZIP bytes
    # and lineage. Keep offsets in memory and spill large replays to an anonymous file.
    with tempfile.SpooledTemporaryFile(max_size=8 << 20) as verified:
        for (family, registration), group in groups.items():
            with sources(sandbox(family, registration)["builder"]) as (agent, producer):
                for index, bundle in group:
                    for row in verify(bundle, agent, producer):
                        data = encoded(row)
                        offsets[index].append((verified.tell(), len(data), sha256(data).digest()))
                        verified.write(data)

        for bundle_rows in offsets:
            for start, size, checksum in bundle_rows:
                verified.seek(start)
                data = verified.read(size)
                if sha256(data).digest() != checksum:
                    raise ValueError("verified node row changed before freeze")
                yield json.loads(data)


def signed_students(
    bundles, harness, builders, key, *, sources_for_builder=None, student_revisions=()
):
    from lab_arena.collection_programs import program as make_program, sandbox_for_builder

    rows = _verified_student_rows(bundles, harness, builders, key, student_revisions, sources_for_builder)
    seen_repeats = set()
    for row in rows:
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
    from lab_arena.collection_workflow import workflow_sources

    key_file = os.environ.get("LAB_ARENA_COLLECTION_TRAINER_PUBLIC_KEY_FILE")
    if not key_file or not champion_repo or not poet_repo:
        raise ValueError(
            "signed node input requires the pinned producer public key and both source checkouts"
        )
    key = Path(key_file)

    def sources(builder):
        return workflow_sources(champion_repo, poet_repo, corrections=True, builder_revision=builder)

    @contextmanager
    def builders_for_teacher(teacher):
        with sources(teacher["builder_commit"]) as (_, builders):
            yield builders

    nodes = signed_students(
        node_bundles,
        None,
        None,
        key,
        sources_for_builder=sources,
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
