import json
from hashlib import sha256
from pathlib import Path
from tarfile import open as open_tar

import pytest
from scripts import collection_training_delivery as delivery


def test_signed_index_must_match_accepted_path(tmp_path):
    data = b'{"records":{}}'
    child = tmp_path / ("qwen-4b-local-" + sha256(data).hexdigest())
    child.mkdir(mode=0o700)
    index = child / "nodes.json"
    index.write_bytes(data)
    index.chmod(0o600)
    assert delivery.admitted(tmp_path, "nodes.json") == [child]
    index.write_bytes(b"{}")
    with pytest.raises(ValueError, match="address"):
        delivery.admitted(tmp_path, "nodes.json")


def test_download_is_atomic_and_resumes_on_new_inputs(tmp_path, monkeypatch):
    current = tmp_path / "watch" / "exports" / "current.json"
    current.parent.mkdir(parents=True)
    snapshot = "1" * 64
    current.write_text(json.dumps({"snapshot": snapshot}))
    current.chmod(0o600)
    sources = tmp_path / "sources"
    sources.mkdir()
    for repo in ("sales-agent-a.git", "poet-workflows-b.git"):
        (sources / repo).mkdir()
    dest = tmp_path / "private" / "download.tar.gz"
    def freeze(flags):
        folder = Path(flags[flags.index("--output") + 1])
        folder.mkdir()
        spec = {"arm_counts": {}, "controls": {}, "source_sha256": "shared",
                "snapshot": flags[flags.index("--snapshot") + 1]}
        manifest = folder / "manifest.json"
        manifest.write_text(json.dumps(spec))
        manifest.chmod(0o600)
        for name in ("sources.zip", "case-map.jsonl"):
            (folder / name).write_bytes(b"verified")
    monkeypatch.setattr(delivery.training, "main", freeze)
    monkeypatch.setattr(delivery.training, "materialize", lambda b, a, p, control: p.write_text(a))
    assert delivery.refresh(tmp_path, dest)
    with open_tar(dest) as t:
        assert "P9-P10/A14.jsonl" in t.getnames() and "P7-P8/A12-control.jsonl" in t.getnames()
        assert t.getnames().count("sources.zip") == 1
    dest.write_bytes(b"interrupted download")
    assert delivery.refresh(tmp_path, dest)
    original = dest.read_bytes()
    assert not delivery.refresh(tmp_path, dest)
    # A valid first manifest does not prove the rest of the gzip stream arrived.
    dest.write_bytes(original[:-17])
    assert delivery.refresh(tmp_path, dest)
    with open_tar(dest) as verified:
        assert verified.extractfile("sources.zip").read() == b"verified"
    original = dest.read_bytes()
    current.write_text(json.dumps({"snapshot": "2" * 64}))
    def unavailable(*args, **kwargs):
        raise ValueError("incomplete source")
    monkeypatch.setattr(delivery.training, "materialize", unavailable)
    with pytest.raises(ValueError, match="incomplete source"):
        delivery.refresh(tmp_path, dest)
    assert dest.read_bytes() == original
