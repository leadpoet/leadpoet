"""The private native export writer preserves canonical bytes and streams them."""

import stat

import pytest

from lab_arena.contracts import ArenaContractError, canonical_json
from scripts import export_arena_training as export


def test_private_export_streams_canonical_json(tmp_path, monkeypatch):
    writes = []
    fdopen = export.os.fdopen

    class TrackedStream:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            self.stream.__enter__()
            return self

        def __exit__(self, *args):
            return self.stream.__exit__(*args)

        def write(self, chunk):
            writes.append(len(chunk))
            return self.stream.write(chunk)

    monkeypatch.setattr(export.os, "fdopen", lambda *args, **kwargs: TrackedStream(fdopen(*args, **kwargs)))
    document = {"z": [1, None, True, -0.0], "é": {"quoted": 'Ω𐍈\n"\\'}, "a": ["x" * 8192] * 10}
    path = tmp_path / "example.json"
    export.write_private(path, document)
    assert path.read_bytes() == (canonical_json(document) + "\n").encode("utf-8")
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert len(writes) > 2


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), object()])
def test_private_export_removes_partial_file_on_invalid_json(tmp_path, invalid):
    path = tmp_path / "example.json"
    with pytest.raises(ArenaContractError):
        export.write_private(path, {"a": "prefix", "z": invalid})
    assert not path.exists()


def test_private_export_keeps_existing_file_and_removes_encoding_failure(tmp_path):
    path = tmp_path / "example.json"
    path.write_text("existing")
    with pytest.raises(FileExistsError):
        export.write_private(path, {"replacement": True})
    assert path.read_text() == "existing"
    failed = tmp_path / "failed.json"
    with pytest.raises(UnicodeEncodeError):
        export.write_private(failed, {"a": "prefix", "z": "\ud800"})
    assert not failed.exists()


@pytest.mark.parametrize("count", [0, 1, 31, 32, 33, 64, 65])
def test_private_export_batch_boundaries_match_canonical_json(tmp_path, count):
    rows = [{"z": [i, {"é": "𐍈\\n"}], "a": [None, True, -0.0]} for i in range(count)]
    document = {"z": {"nested": [3, 2, 1]}, "é": rows, "a": [], "b": "quoted\\\""}
    path = tmp_path / "example.json"
    export.write_private(path, document)
    assert path.read_bytes() == (canonical_json(document) + "\n").encode("utf-8")


@pytest.mark.parametrize("document", [{3: "c", 1: "a"}, [1, {"z": 2, "a": 1}], "value", None])
def test_private_export_non_native_documents_use_canonical_encoding(tmp_path, document):
    path = tmp_path / "example.json"
    export.write_private(path, document)
    assert path.read_bytes() == (canonical_json(document) + "\n").encode("utf-8")


def test_private_export_cleans_up_invalid_later_batch(tmp_path):
    path = tmp_path / "example.json"
    with pytest.raises(ArenaContractError):
        export.write_private(path, {"rows": [*range(33), float("nan")]})
    assert not path.exists()
