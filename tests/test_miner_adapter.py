from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys

import pytest

from tools.miner_training import adapter


ROOT = Path(__file__).resolve().parents[1]


def _bf16(value: float) -> bytes:
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    return struct.pack("<H", bits >> 16)


def _entries(*, rank: int = 8, value: float = 0.125, override: dict | None = None) -> dict:
    values = {}
    for layer in range(adapter.ATTENTION_BLOCKS):
        for projection in sorted(adapter.PROJECTIONS):
            module = f"base_model.model.layers.{layer}.self_attn.{projection}"
            a_shape = (rank, 4)
            b_shape = (4, rank)
            a_value = _bf16(value)
            b_value = _bf16(value / 2)
            values[f"{module}.lora_A.weight"] = ["BF16", a_shape, a_value * (rank * 4)]
            values[f"{module}.lora_B.weight"] = ["BF16", b_shape, b_value * (4 * rank)]
    if override:
        values.update(override)
    return values


def _pack(entries: dict, *, header_order: list[str] | None = None,
          payload_order: list[str] | None = None, metadata: dict | None = None) -> bytes:
    keys = list(entries)
    payload_keys = payload_order if payload_order is not None else keys
    header_keys = header_order if header_order is not None else keys
    payload = bytearray()
    offsets = {}
    for key in payload_keys:
        raw = entries[key][2]
        start = len(payload)
        payload.extend(raw)
        offsets[key] = [start, len(payload)]
    header = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    for key in header_keys:
        dtype, shape, _raw = entries[key]
        header[key] = {"dtype": dtype, "shape": list(shape), "data_offsets": offsets[key]}
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    header_bytes += b" " * (-len(header_bytes) % 8)
    return struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(payload)


def _valid_pair(*, value: float = 0.125, header_reverse: bool = False) -> tuple[bytes, bytes]:
    reference_entries = _entries()
    candidate_entries = _entries(value=value)
    keys = list(reference_entries)
    if header_reverse:
        ref_header_keys = list(reversed(keys))
        candidate_header_keys = list(reversed(keys))
        ref_payload_keys = list(reversed(keys))
        candidate_payload_keys = list(reversed(keys))
    else:
        ref_header_keys = keys
        candidate_header_keys = keys
        ref_payload_keys = keys
        candidate_payload_keys = keys
    metadata = {"format": "pt"}
    reference = _pack(reference_entries, header_order=ref_header_keys,
                      payload_order=ref_payload_keys, metadata=metadata)
    candidate = _pack(candidate_entries, header_order=candidate_header_keys,
                      payload_order=candidate_payload_keys, metadata=metadata)
    return candidate, reference


def test_accepts_exact_rank8_text_attention_schema() -> None:
    candidate, reference = _valid_pair()

    result = adapter.validate_adapter_bytes(candidate, reference)

    assert result.tensor_count == 416
    assert result.target_count == 208
    assert result.tensor_bytes == 416 * 8 * 4 * 2
    assert len(result.sha256) == 64
    int(result.sha256, 16)


def test_fingerprint_ignores_header_and_payload_order() -> None:
    candidate, reference = _valid_pair()
    reordered_candidate, reordered_reference = _valid_pair(header_reverse=True)

    first = adapter.validate_adapter_bytes(candidate, reference)
    second = adapter.validate_adapter_bytes(reordered_candidate, reordered_reference)

    assert first.sha256 == second.sha256


def test_tensor_payloads_are_views_of_the_bounded_input() -> None:
    _candidate, reference = _valid_pair()

    parsed = adapter._parse_safetensors(reference)
    payload = next(iter(parsed.tensors.values())).payload

    assert isinstance(payload, memoryview)
    assert payload.obj is reference


@pytest.mark.parametrize("mutation", ["missing", "extra"])
def test_rejects_candidate_tensor_set_changes(mutation: str) -> None:
    candidate, reference = _valid_pair()
    entries = _entries()
    if mutation == "missing":
        entries.pop(next(iter(entries)))
    else:
        entries["base_model.model.layers.0.self_attn.q_proj.lora_C.weight"] = ["BF16", (8, 4), _bf16(0) * 32]

    with pytest.raises(adapter.AdapterValidationError):
        adapter.validate_adapter_bytes(_pack(entries, metadata={"format": "pt"}), reference)


def test_rejects_candidate_shape_or_dtype_changes() -> None:
    _candidate, reference = _valid_pair()
    entries = _entries()
    key = next(key for key in entries if key.endswith("lora_A.weight"))
    entries[key] = ["BF16", (8, 5), _bf16(0.125) * 40]

    with pytest.raises(adapter.AdapterValidationError, match="schema_mismatch"):
        adapter.validate_adapter_bytes(_pack(entries, metadata={"format": "pt"}), reference)


def test_rejects_reference_with_wrong_rank() -> None:
    candidate, _reference = _valid_pair()
    bad_reference = _pack(_entries(rank=4), metadata={"format": "pt"})

    with pytest.raises(adapter.AdapterValidationError, match="rank_invalid"):
        adapter.validate_adapter_bytes(candidate, bad_reference)


@pytest.mark.parametrize("raw,reason", [(struct.pack("<H", 0x7FC0), "non_finite"),
                                         (_bf16(128.0), "value_limit")])
def test_rejects_non_finite_and_out_of_bound_values(raw: bytes, reason: str) -> None:
    _candidate, reference = _valid_pair()
    entries = _entries()
    first = next(iter(entries))
    entries[first] = ["BF16", (8, 4), raw + _bf16(0.125) * 31]

    with pytest.raises(adapter.AdapterValidationError, match=reason):
        adapter.validate_adapter_bytes(_pack(entries, metadata={"format": "pt"}), reference)


def test_rejects_non_attention_reference_projection() -> None:
    entries = _entries()
    key_a = next(key for key in entries if key.endswith("q_proj.lora_A.weight"))
    key_b = key_a.replace("lora_A", "lora_B")
    bad_a = key_a.replace("q_proj", "gate_proj")
    bad_b = key_b.replace("q_proj", "gate_proj")
    entries[bad_a] = entries.pop(key_a)
    entries[bad_b] = entries.pop(key_b)
    candidate = _pack(entries, metadata={"format": "pt"})

    with pytest.raises(adapter.AdapterValidationError, match="attention_projection_invalid"):
        adapter.validate_adapter_bytes(candidate, candidate)


def test_rejects_duplicate_header_json_keys() -> None:
    header = b'{"x":1,"x":2}'
    header += b" " * (-len(header) % 8)
    blob = struct.pack("<Q", len(header)) + header + b"\x00\x00"

    with pytest.raises(adapter.AdapterValidationError, match="duplicate_key"):
        adapter._parse_safetensors(blob)


def test_rejects_oversized_header_before_json_decode() -> None:
    size = adapter.MAX_HEADER_BYTES + 8
    blob = struct.pack("<Q", size) + (b" " * size)

    with pytest.raises(adapter.AdapterValidationError, match="header_size_limit"):
        adapter._parse_safetensors(blob)


def test_rejects_recursively_nested_header_without_leaking_recursion_error() -> None:
    nested = b"[" * 2000 + b"0" + b"]" * 2000
    header = b'{"__metadata__":{"value":' + nested + b"}}"
    header += b" " * (-len(header) % 8)
    blob = struct.pack("<Q", len(header)) + header

    # Some JSON decoders can finish this depth. Metadata still must be flat.
    with pytest.raises(adapter.AdapterValidationError) as failure:
        adapter._parse_safetensors(blob)
    if isinstance(failure.value.__cause__, RecursionError):
        assert str(failure.value) == "artifact_header_invalid"
    else:
        assert failure.value.__cause__ is None
        assert str(failure.value) == "artifact_metadata_invalid"


def test_normalizes_decoder_recursion_error(monkeypatch) -> None:
    def at_limit(*args, **kwargs):
        raise RecursionError

    monkeypatch.setattr(adapter.json, "loads", at_limit)
    with pytest.raises(adapter.AdapterValidationError, match="^artifact_header_invalid$") as failure:
        adapter._parse_safetensors(struct.pack("<Q", 8) + b"{}      ")
    assert isinstance(failure.value.__cause__, RecursionError)


def test_rejects_non_string_dtype_without_type_error() -> None:
    entries = _entries()
    blob = bytearray(_pack(entries, metadata={"format": "pt"}))
    header_size = struct.unpack_from("<Q", blob)[0]
    data_start = 8 + header_size
    header = json.loads(blob[8:data_start])
    first_name = next(name for name in header if name != "__metadata__")
    header[first_name]["dtype"] = []
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    malformed = struct.pack("<Q", len(encoded)) + encoded + bytes(blob[data_start:])

    with pytest.raises(adapter.AdapterValidationError, match="dtype_invalid"):
        adapter._parse_safetensors(malformed)


def test_rejects_non_matrix_shape_before_byte_count_math() -> None:
    entries = _entries()
    blob = bytearray(_pack(entries, metadata={"format": "pt"}))
    header_size = struct.unpack_from("<Q", blob)[0]
    data_start = 8 + header_size
    header = json.loads(blob[8:data_start])
    first_name = next(name for name in header if name != "__metadata__")
    header[first_name]["shape"] = [8, 4, 1]
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    malformed = struct.pack("<Q", len(encoded)) + encoded + bytes(blob[data_start:])

    with pytest.raises(adapter.AdapterValidationError, match="shape_invalid"):
        adapter._parse_safetensors(malformed)


def test_rejects_overlapping_tensor_ranges() -> None:
    entries = _entries()
    blob = bytearray(_pack(entries, metadata={"format": "pt"}))
    header_size = struct.unpack_from("<Q", blob)[0]
    data_start = 8 + header_size
    header = json.loads(blob[8:data_start])
    first_name = next(name for name in header if name != "__metadata__")
    second_name = next(name for name in header if name not in {"__metadata__", first_name})
    header[second_name]["data_offsets"] = list(header[first_name]["data_offsets"])
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    malformed = struct.pack("<Q", len(encoded)) + encoded + bytes(blob[data_start:])

    with pytest.raises(adapter.AdapterValidationError, match="ranges_not_contiguous"):
        adapter._parse_safetensors(malformed)


def test_rejects_extra_package_sidecar_without_reading_it(tmp_path: Path) -> None:
    candidate, reference = _valid_pair()
    package = tmp_path / "package"
    package.mkdir()
    candidate_path = package / adapter.ADAPTER_FILENAME
    reference_path = tmp_path / adapter.ADAPTER_FILENAME
    candidate_path.write_bytes(candidate)
    reference_path.write_bytes(reference)
    (package / "adapter_config.json").write_bytes(b"this is deliberately not JSON")

    with pytest.raises(adapter.AdapterValidationError, match="package_files_invalid"):
        adapter.validate_adapter_file(package, reference_path)


def test_rejects_symlink_candidate(tmp_path: Path) -> None:
    candidate, reference = _valid_pair()
    target = tmp_path / adapter.ADAPTER_FILENAME
    reference_path = tmp_path / "trusted" / adapter.ADAPTER_FILENAME
    reference_path.parent.mkdir()
    target.write_bytes(candidate)
    reference_path.write_bytes(reference)
    link = tmp_path / "link"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlink creation is unavailable")

    with pytest.raises(adapter.AdapterValidationError, match="symlink_forbidden"):
        adapter.validate_adapter_file(link, reference_path)


def test_cli_emits_machine_readable_result(tmp_path: Path) -> None:
    candidate, reference = _valid_pair()
    package = tmp_path / "miner-package"
    package.mkdir()
    (package / adapter.ADAPTER_FILENAME).write_bytes(candidate)
    reference_path = tmp_path / "trusted" / adapter.ADAPTER_FILENAME
    reference_path.parent.mkdir()
    reference_path.write_bytes(reference)

    result = subprocess.run(
        [sys.executable, "-m", "tools.miner_training.adapter", str(package),
         "--reference", str(reference_path)],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["ok"] is True
    assert payload["tensor_count"] == 416
    assert payload["target_count"] == 208



def test_seal_and_verify_cli(tmp_path):
    from tools.miner_training import screen

    blob, schema = _valid_pair(value=.5)
    candidate = tmp_path / adapter.ADAPTER_FILENAME
    candidate.write_bytes(blob)
    ref = tmp_path / "trusted" / adapter.ADAPTER_FILENAME
    ref.parent.mkdir()
    ref.write_bytes(schema)
    private = tmp_path / "private"
    recipe = tmp_path / "recipe"
    recipe.write_text("fictional exercise")
    protocol = screen.canonical("round")
    command = [sys.executable, "-m", "tools.miner_training.entry", str(candidate),
               "--reference", str(ref), "--hotkey", "miner"]
    seal = command + ["seal", "--protocol", protocol, "--recipe", str(recipe), "--private", str(private)]
    receipt = json.loads(subprocess.check_output(seal, cwd=ROOT))
    assert set(receipt) == {"hotkey", "commitment"}
    original = private.read_bytes()
    assert subprocess.run(seal, cwd=ROOT, capture_output=True).returncode != 0
    assert private.read_bytes() == original
    entry = json.loads(original)
    plan = dict(reference=hashlib.sha256(schema).hexdigest(), protocol=protocol, entries=[entry], sealed=[receipt], base=screen.BASE,
                parent=screen.canonical("other"),
                cases={screen.canonical([lane, flag]): dict(lane=lane, permitted=flag, family=screen.canonical(1))
                       for lane in screen.LANES for flag in (True, False)})
    path = tmp_path / "plan"
    path.write_text(json.dumps(plan))
    verify = command + ["verify", "--recipe", str(recipe), "--plan", str(path), "--plan-sha256", screen.canonical(plan)]
    assert json.loads(subprocess.check_output(verify, cwd=ROOT))["adapter"] == entry["adapter"]
    recipe.write_text("substituted")
    assert subprocess.run(verify, cwd=ROOT, capture_output=True).returncode != 0
    recipe.write_text("fictional exercise")
    ref.write_bytes(blob)
    assert subprocess.run(verify, cwd=ROOT, capture_output=True).returncode != 0
    ref.write_bytes(schema)
    candidate.write_bytes(schema)
    assert subprocess.run(verify, cwd=ROOT, capture_output=True).returncode != 0

@pytest.mark.parametrize("dtype", ["BF16", "F16", "F32", "F64"])
def test_update_gate_matches_explicit_products_across_rank_bases(dtype):
    """Small integer oracle, independent of the skinny QR implementation."""
    def encode(values):
        if dtype == "BF16":
            return b"".join(map(_bf16, values))
        return struct.pack("<" + str(len(values)) + {"F16": "e", "F32": "f", "F64": "d"}[dtype], *values)

    def blob(left, right, *, change_last=False):
        entries = _entries()
        for name in entries:
            matrix = right if name.endswith(".lora_A.weight") else left
            values = [x for row in matrix for x in row]
            if change_last and name == next(reversed(entries)):
                values[-1] += 1
            entries[name] = dtype, (len(matrix), len(matrix[0])), encode(values)
        return _pack(entries)

    def product(left, right):
        return [[sum(x*y for x, y in zip(row, col)) for col in zip(*right)] for row in left]

    a = [[(r * 3 + c * 7) % 11 - 4 for c in range(11)] for r in range(8)]
    b = [[(r * 5 - c * 2) % 13 - 5 for c in range(8)] for r in range(13)]
    # Mix two axes, then flip signs and reverse every rank.
    a2, b2 = [row[:] for row in a], [row[:] for row in b]
    a2[0] = [x + y for x, y in zip(a[0], a[1])]
    for row in b2:
        row[1] -= row[0]
    a2 = [[-x for x in row] for row in reversed(a2)]
    b2 = [[-x for x in reversed(row)] for row in b2]
    assert product(b, a) == product(b2, a2)
    original, equivalent = blob(b, a), blob(b2, a2)
    assert adapter.validate_adapter_bytes(equivalent, original).sha256 != (
        adapter.validate_adapter_bytes(original, original).sha256)
    adapter.require_new_update(equivalent)
    with pytest.raises(adapter.AdapterValidationError, match="equivalent"):
        adapter.require_new_update(equivalent, original)
    # One real changed coefficient in just the last projection must be seen.
    changed = blob(b, a, change_last=True)
    b[-1][-1] += 1
    assert product(b, a) != product(b2, a2)
    adapter.require_new_update(changed, original)
