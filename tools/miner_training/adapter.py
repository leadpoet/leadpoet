"""Offline validation for a Glimmer rank-8 attention LoRA artifact.

The validator reads one safetensors file as data. It never imports or executes
miner code and never reads a miner-provided adapter configuration. A trusted
adapter file supplies the exact tensor names, shapes, and dtypes for the
pinned model revision.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import sys
from typing import Any, Mapping


RANK = 8
ATTENTION_BLOCKS = 52
PROJECTIONS = frozenset({"q_proj", "k_proj", "v_proj", "o_proj"})
TARGET_MODULES = ATTENTION_BLOCKS * len(PROJECTIONS)
TENSOR_COUNT = TARGET_MODULES * 2

# Bounds parsing and avoid accepting values that are finite yet clearly
# pathological. The held-out quality evaluator remains responsible for model
# behavior and usefulness.
MAX_FILE_BYTES = 256 * 1024 * 1024
MAX_HEADER_BYTES = 256 * 1024
MAX_ABS_VALUE = 64.0
ADAPTER_FILENAME = "adapter_model.safetensors"
FINGERPRINT_DOMAIN = b"SN71-GLIMMER-LORA-v1\0"

_FLOAT_WIDTHS = {"F16": 2, "BF16": 2, "F32": 4, "F64": 8}
_LORA_NAME = re.compile(r"^(?P<module>.+)\.lora_(?P<side>A|B)\.weight$")


class AdapterValidationError(ValueError):
    """A stable, non-sensitive adapter validation failure."""


@dataclass(frozen=True)
class ValidationResult:
    sha256: str
    tensor_count: int
    target_count: int
    tensor_bytes: int


@dataclass(frozen=True)
class _Tensor:
    name: str
    dtype: str
    shape: tuple[int, ...]
    payload: memoryview


@dataclass(frozen=True)
class _SafeTensors:
    metadata: Mapping[str, str]
    tensors: Mapping[str, _Tensor]


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise AdapterValidationError("header_duplicate_key")
        value[key] = item
    return value


def _reject_json_constant(_value: str) -> None:
    raise AdapterValidationError("header_nonstandard_json_constant")


def _parse_safetensors(blob: bytes) -> _SafeTensors:
    if not isinstance(blob, bytes):
        raise AdapterValidationError("artifact_bytes_required")
    if len(blob) > MAX_FILE_BYTES:
        raise AdapterValidationError("artifact_file_size_limit")
    if len(blob) < 8:
        raise AdapterValidationError("artifact_header_truncated")

    header_size = struct.unpack_from("<Q", blob, 0)[0]
    if header_size == 0 or header_size > MAX_HEADER_BYTES:
        raise AdapterValidationError("artifact_header_size_limit")
    if header_size % 8:
        raise AdapterValidationError("artifact_header_alignment_invalid")
    data_start = 8 + header_size
    if data_start > len(blob):
        raise AdapterValidationError("artifact_header_truncated")

    try:
        header = json.loads(
            blob[8:data_start].decode("utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_json_constant,
        )
    except AdapterValidationError:
        raise
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError, RecursionError) as exc:
        raise AdapterValidationError("artifact_header_invalid") from exc
    if not isinstance(header, dict):
        raise AdapterValidationError("artifact_header_invalid")
    metadata = header.pop("__metadata__", {})
    if (not isinstance(metadata, dict)
            or any(not isinstance(key, str) or not isinstance(value, str)
                   for key, value in metadata.items())):
        raise AdapterValidationError("artifact_metadata_invalid")

    if len(header) != TENSOR_COUNT:
        raise AdapterValidationError("artifact_tensor_count_invalid")
    data = memoryview(blob)[data_start:]
    pending: list[tuple[str, str, tuple[int, ...], int, int]] = []
    ranges: list[tuple[int, int]] = []
    for name, spec in header.items():
        if not isinstance(name, str) or not name or name.startswith("__"):
            raise AdapterValidationError("artifact_tensor_name_invalid")
        if not isinstance(spec, dict) or set(spec) != {"dtype", "shape", "data_offsets"}:
            raise AdapterValidationError("artifact_tensor_spec_invalid")
        dtype = spec["dtype"]
        shape = spec["shape"]
        offsets = spec["data_offsets"]
        if not isinstance(dtype, str) or dtype not in _FLOAT_WIDTHS:
            raise AdapterValidationError("artifact_tensor_dtype_invalid")
        if (not isinstance(shape, list) or not shape
                or len(shape) != 2
                or any(type(dimension) is not int or dimension <= 0 for dimension in shape)):
            raise AdapterValidationError("artifact_tensor_shape_invalid")
        if (not isinstance(offsets, list) or len(offsets) != 2
                or any(type(offset) is not int for offset in offsets)):
            raise AdapterValidationError("artifact_tensor_offsets_invalid")

        start, end = offsets
        width = _FLOAT_WIDTHS[dtype]
        if shape[0] > len(data) // width or shape[1] > len(data) // (shape[0] * width):
            raise AdapterValidationError("artifact_tensor_shape_invalid")
        expected_bytes = math.prod(shape) * width
        if start < 0 or end < start or end > len(data) or end - start != expected_bytes:
            raise AdapterValidationError("artifact_tensor_offsets_invalid")
        ranges.append((start, end))
        pending.append((name, dtype, tuple(shape), start, end))

    cursor = 0
    for start, end in sorted(ranges):
        if start != cursor:
            raise AdapterValidationError("artifact_tensor_ranges_not_contiguous")
        cursor = end
    if cursor != len(data):
        raise AdapterValidationError("artifact_tensor_ranges_not_contiguous")

    tensors = {
        name: _Tensor(name, dtype, shape, data[start:end])
        for name, dtype, shape, start, end in pending
    }
    return _SafeTensors(dict(metadata), tensors)


def _validate_glimmer_schema(reference: _SafeTensors) -> dict[str, _Tensor]:
    if len(reference.tensors) != TENSOR_COUNT:
        raise AdapterValidationError("reference_tensor_count_invalid")

    pairs: dict[str, dict[str, _Tensor]] = {}
    attention_groups: dict[str, set[str]] = {}
    for name, tensor in reference.tensors.items():
        match = _LORA_NAME.fullmatch(name)
        if match is None:
            raise AdapterValidationError("reference_tensor_name_invalid")
        module = match.group("module")
        side = match.group("side")
        projection = module.rsplit(".", 1)[-1]
        if projection not in PROJECTIONS or "." not in module:
            raise AdapterValidationError("reference_attention_projection_invalid")
        attention_parent = module.rsplit(".", 1)[0]
        attention_groups.setdefault(attention_parent, set()).add(projection)
        module_pair = pairs.setdefault(module, {})
        if side in module_pair:
            raise AdapterValidationError("reference_lora_pair_invalid")
        module_pair[side] = tensor

    if len(pairs) != TARGET_MODULES or len(attention_groups) != ATTENTION_BLOCKS:
        raise AdapterValidationError("reference_attention_layout_invalid")
    if any(projections != PROJECTIONS for projections in attention_groups.values()):
        raise AdapterValidationError("reference_attention_layout_invalid")
    for module_pair in pairs.values():
        if set(module_pair) != {"A", "B"}:
            raise AdapterValidationError("reference_lora_pair_invalid")
        a_tensor, b_tensor = module_pair["A"], module_pair["B"]
        if (len(a_tensor.shape) != 2 or len(b_tensor.shape) != 2
                or a_tensor.shape[0] != RANK or b_tensor.shape[1] != RANK):
            raise AdapterValidationError("reference_lora_rank_invalid")
        if a_tensor.dtype != b_tensor.dtype:
            raise AdapterValidationError("reference_lora_pair_dtype_invalid")

    return reference.tensors


def _validate_values(tensor: _Tensor) -> None:
    if tensor.dtype == "BF16":
        values = (
            struct.unpack("<f", struct.pack("<I", bits << 16))[0]
            for (bits,) in struct.iter_unpack("<H", tensor.payload)
        )
    else:
        format_code = {"F16": "e", "F32": "f", "F64": "d"}[tensor.dtype]
        values = (value for (value,) in struct.iter_unpack("<" + format_code, tensor.payload))

    for value in values:
        if not math.isfinite(value):
            raise AdapterValidationError("artifact_tensor_non_finite")
        if abs(value) > MAX_ABS_VALUE:
            raise AdapterValidationError("artifact_tensor_value_limit")


def _canonical_fingerprint(document: _SafeTensors) -> str:
    ordered = [document.tensors[name] for name in sorted(document.tensors)]
    canonical = json.dumps(
        {
            "metadata": dict(document.metadata),
            "tensors": [
                {"name": tensor.name, "dtype": tensor.dtype, "shape": list(tensor.shape)}
                for tensor in ordered
            ],
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    digest = hashlib.sha256()
    digest.update(FINGERPRINT_DOMAIN)
    digest.update(len(canonical).to_bytes(8, "big"))
    digest.update(canonical)
    for tensor in ordered:
        name = tensor.name.encode("utf-8")
        digest.update(len(name).to_bytes(4, "big"))
        digest.update(name)
        digest.update(len(tensor.payload).to_bytes(8, "big"))
        digest.update(tensor.payload)
    return digest.hexdigest()


def require_new_update(candidate: bytes, previous: bytes | None = None) -> None:
    """Reject zero or numerically equivalent B @ A updates after schema validation.

    For two adapters the difference is [B, -D] @ [A; C]. Orthogonal
    transformations preserve its Frobenius norm, so two skinny QR factors
    suffice. Never construct a full attention matrix or change the signed
    tensor fingerprint. Ill-conditioned differences at roundoff are held.
    """
    import numpy as np

    def factor(tensor):
        if tensor.dtype == "BF16":
            bits = np.frombuffer(tensor.payload, dtype="<u2").astype(np.uint32)
            values = (bits << 16).view(np.float32)
        else:
            values = np.frombuffer(tensor.payload, dtype="<f" + str(_FLOAT_WIDTHS[tensor.dtype]))
        return values.reshape(tensor.shape).astype(np.float64, copy=False)

    current = _parse_safetensors(candidate).tensors
    other = _parse_safetensors(previous).tensors if previous is not None else None
    for name in current:
        if not name.endswith(".lora_A.weight"):
            continue
        right = name.removesuffix(".lora_A.weight") + ".lora_B.weight"
        a, b = factor(current[name]), factor(current[right])
        if other is not None:
            a = np.vstack((a, factor(other[name])))
            b = np.hstack((b, -factor(other[right])))
        reduced = np.linalg.qr(b, mode="r") @ np.linalg.qr(a.T, mode="r").T
        scale = np.linalg.norm(b) * np.linalg.norm(a)
        if np.linalg.norm(reduced) > 128 * math.ulp(1.) * scale:
            return
    raise AdapterValidationError("equivalent update" if other is not None else "zero update")


def validate_adapter_bytes(candidate: bytes, reference: bytes) -> ValidationResult:
    """Validate a candidate against a trusted, pinned Glimmer adapter schema.

    The reference supplies exact key names, shapes, dtypes, and metadata. Its
    values are not copied into the candidate and need not match candidate
    values. Both files are parsed as data only.
    """
    reference_doc = _parse_safetensors(reference)
    expected = _validate_glimmer_schema(reference_doc)
    candidate_doc = _parse_safetensors(candidate)
    if candidate_doc.metadata != reference_doc.metadata:
        raise AdapterValidationError("artifact_metadata_mismatch")
    if set(candidate_doc.tensors) != set(expected):
        raise AdapterValidationError("artifact_tensor_set_mismatch")

    for name, reference_tensor in expected.items():
        candidate_tensor = candidate_doc.tensors[name]
        if (candidate_tensor.shape != reference_tensor.shape
                or candidate_tensor.dtype != reference_tensor.dtype):
            raise AdapterValidationError("artifact_tensor_schema_mismatch")
        _validate_values(candidate_tensor)

    return ValidationResult(
        sha256=_canonical_fingerprint(candidate_doc),
        tensor_count=len(candidate_doc.tensors),
        target_count=TARGET_MODULES,
        tensor_bytes=sum(len(tensor.payload) for tensor in candidate_doc.tensors.values()),
    )


def read_regular_file(path: Path, limit: int = MAX_FILE_BYTES) -> bytes:
    try:
        mode = os.lstat(path).st_mode
    except OSError as exc:
        raise AdapterValidationError("artifact_file_unavailable") from exc
    if not stat.S_ISREG(mode):
        raise AdapterValidationError("artifact_file_must_be_regular")

    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
        with os.fdopen(descriptor, "rb") as stream:
            opened = os.fstat(stream.fileno())
            if not stat.S_ISREG(opened.st_mode) or opened.st_size > limit:
                raise AdapterValidationError("artifact_file_size_limit")
            contents = stream.read(limit + 1)
    except AdapterValidationError:
        raise
    except OSError as exc:
        raise AdapterValidationError("artifact_file_unavailable") from exc
    if len(contents) > limit:
        raise AdapterValidationError("artifact_file_size_limit")
    return contents


def _candidate_file_path(path: Path) -> Path:
    try:
        mode = os.lstat(path).st_mode
    except OSError as exc:
        raise AdapterValidationError("artifact_file_unavailable") from exc
    if stat.S_ISLNK(mode):
        raise AdapterValidationError("artifact_package_symlink_forbidden")
    if stat.S_ISREG(mode):
        if path.name != ADAPTER_FILENAME:
            raise AdapterValidationError("artifact_filename_invalid")
        return path
    if not stat.S_ISDIR(mode):
        raise AdapterValidationError("artifact_package_type_invalid")

    try:
        with os.scandir(path) as entries:
            names = []
            for entry in entries:
                names.append(entry.name)
                if len(names) > 1:
                    raise AdapterValidationError("artifact_package_files_invalid")
                if entry.name != ADAPTER_FILENAME or not entry.is_file(follow_symlinks=False):
                    raise AdapterValidationError("artifact_package_files_invalid")
    except AdapterValidationError:
        raise
    except OSError as exc:
        raise AdapterValidationError("artifact_package_unavailable") from exc
    if names != [ADAPTER_FILENAME]:
        raise AdapterValidationError("artifact_package_files_invalid")
    return path / ADAPTER_FILENAME


def validate_adapter_file(candidate_path: str | os.PathLike[str],
                          reference_path: str | os.PathLike[str], *,
                          expected_reference: str | None = None) -> ValidationResult:
    """Validate an artifact file or a directory containing only that file."""
    candidate_file = _candidate_file_path(Path(candidate_path))
    reference_file = Path(reference_path)
    if reference_file.name != ADAPTER_FILENAME:
        raise AdapterValidationError("reference_filename_invalid")
    reference = read_regular_file(reference_file)
    if expected_reference is not None and hashlib.sha256(reference).hexdigest() != expected_reference:
        raise AdapterValidationError("reference_digest_mismatch")
    return validate_adapter_bytes(read_regular_file(candidate_file), reference)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate an offline Glimmer rank-8 LoRA package")
    parser.add_argument("candidate", type=Path, help="adapter_model.safetensors or its one-file package directory")
    parser.add_argument("--reference", type=Path, required=True, help="trusted pinned adapter_model.safetensors")
    args = parser.parse_args(argv)
    try:
        result = validate_adapter_file(args.candidate, args.reference)
    except (AdapterValidationError, OSError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, sort_keys=True), file=sys.stderr)
        return 2
    print(json.dumps({"ok": True, **asdict(result)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
