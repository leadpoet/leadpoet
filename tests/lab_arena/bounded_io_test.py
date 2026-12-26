import gzip
import json
import weakref

import pytest

from scripts import prepare_arena_training_dataset as training
from scripts import prepare_collection_research_index as research


def test_research_index_releases_excluded_export_before_next_read():
    class Export(dict):
        pass

    refs = []
    runs = [{"run_id": str(i), "icp_id": str(i), "source": "arena", "split": "train", "used": True}
            for i in range(3)]

    def load(row):
        assert all(ref() is None for ref in refs)
        example = Export(run_id=row["run_id"], icp={"icp_id": row["icp_id"]})
        refs.append(weakref.ref(example))
        return example

    inventory = {"seed": 1, "runs": runs}
    assert research.build_index(inventory, {"0", "1", "2"}, load) == (
        {}, {"example_schema_unsupported": 3}
    )


def test_small_gzip_reads_never_request_the_full_export_limit(tmp_path, monkeypatch):
    path = tmp_path / "example.json.gz"
    path.write_bytes(gzip.compress(b'{"ok":true}'))
    original = gzip.GzipFile.read

    def limited_read(self, size=-1):
        assert 0 < size <= 64 * 1024
        return original(self, size)

    monkeypatch.setattr(gzip.GzipFile, "read", limited_read)
    assert list(training._examples([path])) == [{"ok": True}]
    assert research._example(path) == {"ok": True}


@pytest.mark.parametrize("compressed", [False, True])
def test_export_limits_apply_to_decoded_bytes_across_chunks(tmp_path, monkeypatch, compressed):
    document = {"text": "Ω" * 70000}
    raw = json.dumps(document, ensure_ascii=False).encode()
    path = tmp_path / ("example.json.gz" if compressed else "example.json")
    path.write_bytes(gzip.compress(raw) if compressed else raw)

    monkeypatch.setattr(research, "MAX_EXAMPLE_BYTES", len(raw))
    assert research._example(path) == document
    assert list(training._examples([path], max_example_bytes=len(raw))) == [document]

    monkeypatch.setattr(research, "MAX_EXAMPLE_BYTES", len(raw) - 1)
    with pytest.raises(ValueError, match="native export size exceeds limit"):
        research._example(path)
    with pytest.raises(ValueError, match="example_too_large"):
        list(training._examples([path, path], max_total_bytes=2 * len(raw) - 1))


def test_truncated_gzip_after_valid_json_is_rejected(tmp_path):
    path = tmp_path / "truncated.json.gz"
    path.write_bytes(gzip.compress(b'{"ok":true}')[:-4])
    with pytest.raises(EOFError):
        list(training._examples([path]))
    with pytest.raises(EOFError):
        research._example(path)
