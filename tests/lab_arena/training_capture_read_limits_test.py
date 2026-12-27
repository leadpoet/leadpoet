"""Large capture limits must not become per-read allocations."""

import gzip
import hashlib
import io
import os
from types import SimpleNamespace

import pytest

from lab_arena import bounded_io, training_capture as capture, training_input as inputs
from lab_arena import training_observations as observations


CLAIM = "sha256:" + "1" * 64


def _read_request(objects):
    # A valid pointer with a response that inflates past the allowed size.
    digest = hashlib.sha256(b"{}").hexdigest()
    return capture.read_request(objects, {
        "schema_version": capture.SCHEMA_VERSION, "status": "stored", "encoding": "gzip",
        "ref": capture.OBJECT_PREFIX + digest + ".json.gz", "sha256": "sha256:" + digest,
        "size_bytes": 2, "compressed_bytes": len(objects.data),
    })


@pytest.mark.parametrize("module,limit_name,reader,error,reason", [
    (inputs, "MAX_OBJECT_BYTES", lambda o: inputs.read_input(o, "r1", "execute", 1, CLAIM),
     inputs.InputCaptureError, "input_size_limit"),
    (capture, "MAX_OBJECT_BYTES", _read_request, capture.CaptureError, "request_size_mismatch"),
    (observations, "MAX_OBJECT_BYTES", lambda o: observations.read_snapshot(o, "r1", "execute", 1, CLAIM),
     observations.ObservationError, "size_limit"),
    (observations, "MAX_SEGMENT_BYTES", lambda o: observations.read_segment(o, "r1", "execute", 1, CLAIM, 0),
     observations.ObservationError, "segment_size_limit"),
])
def test_capture_readers_enforce_the_limit_across_chunks(monkeypatch, module, limit_name, reader, error, reason):
    limit = bounded_io.READ_CHUNK_BYTES + 17
    monkeypatch.setattr(module, limit_name, limit)
    data = gzip.compress(b"x" * (limit + 1))

    def get(ref, maximum):
        assert len(data) < maximum
        return data

    objects = SimpleNamespace(data=data, get_bounded=get, get_optional_bounded=get)
    original = gzip.GzipFile.read
    sizes = []

    def read(self, size=-1):
        sizes.append(size)
        return original(self, size)

    monkeypatch.setattr(gzip.GzipFile, "read", read)
    with pytest.raises(error, match=f"^{reason}$"):
        reader(objects)
    assert sizes and all(0 < size <= bounded_io.READ_CHUNK_BYTES for size in sizes)


def test_exact_limit_survives_short_reads():
    class ShortReads(io.BytesIO):
        def read(self, size):
            return super().read(min(size, 317))

    raw = b"a" * (bounded_io.READ_CHUNK_BYTES + 1)
    assert bounded_io.read_bounded(ShortReads(raw), len(raw), error="oversize") == raw


@pytest.mark.parametrize("tail", [b"end", b"END", b"en", b"ends"])
def test_audit_collision_checks_every_byte_before_unlink(tmp_path, monkeypatch, tail):
    pytest.importorskip("fcntl")
    from lab_arena import capture_retention

    owner = capture_retention.InputRetention(SimpleNamespace(work_dir=tmp_path)).observations
    owner._record_limit = 2 * bounded_io.READ_CHUNK_BYTES
    path = tmp_path / "pending.json"
    target = capture_retention.private_directory(tmp_path, "audit", create=True) / "pending.invalid"
    prefix = b"a" * bounded_io.READ_CHUNK_BYTES
    for file, end in ((path, b"end"), (target, tail)):
        file.write_bytes(prefix + end)
        file.chmod(0o600)
    original = os.pread
    reads = []

    def read(fd, size, offset):
        assert 0 < size <= bounded_io.READ_CHUNK_BYTES
        reads.append(offset)
        return original(fd, size, offset)

    monkeypatch.setattr(os, "pread", read)
    with capture_retention.locked_record(path, owner._record_limit) as descriptor:
        os.lseek(descriptor, 9, os.SEEK_SET)
        if tail == b"end":
            owner._park(path, "invalid", descriptor)
            assert not path.exists()
        else:
            with pytest.raises(ValueError, match="audit identity conflict"):
                owner._park(path, "invalid", descriptor)
            assert path.read_bytes() == prefix + b"end"
        assert os.lseek(descriptor, 0, os.SEEK_CUR) == 9
    if len(tail) == 3:
        assert bounded_io.READ_CHUNK_BYTES in reads
    assert target.read_bytes() == prefix + tail
