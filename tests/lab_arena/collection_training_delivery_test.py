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
    index.write_bytes(b"{}")
    with pytest.raises(ValueError, match="address"):
        delivery.signed_student_inputs(tmp_path, "nodes.json", None, delivery.training.STUDENT)


@pytest.fixture
def freeze_bundle(tmp_path, monkeypatch):
    """Run the real freezer and renderer with synthetic inputs instead of signed repositories."""
    from tests.lab_arena.sales_training_freeze_test import row

    training = delivery.training
    teacher = row("teacher", training.CLOSE, 1, True)
    monkeypatch.setattr(training, "packs", lambda *_: iter([(teacher, None, "archive")]))

    def freeze(args):
        training.freeze(tmp_path, Path(args[args.index("--output") + 1]),
                        snapshot=args[args.index("--snapshot") + 1],
                        student_model=args[args.index("--student-model") + 1],
                        variant_family=args[args.index("--variant-family") + 1],
                        second_family=args[args.index("--second-family") + 1])

    monkeypatch.setattr(training, "main", freeze)
    return freeze


def test_download_verifies_each_frozen_archive_once(tmp_path, monkeypatch, freeze_bundle):
    training = delivery.training
    for repo in ("sales-agent-a.git", "poet-workflows-b.git"):
        (tmp_path / "sources" / repo).mkdir(parents=True)

    verified = []
    digest = training.file_digest

    def count(stream, algorithm):
        if Path(stream.name).name == "sources.zip":
            verified.append(Path(stream.name).parent.name)
        return digest(stream, algorithm)

    monkeypatch.setattr(training, "file_digest", count)
    out = tmp_path / "training.tar.gz"
    assert delivery._write_download(tmp_path, out, training.STUDENT, "1" * 64)
    with open_tar(out) as archive:
        header = json.load(archive.extractfile("delivery.json"))
        assert header["files"]["sources.zip"] == header["source_sha256"]
        assert json.load(archive.extractfile("P9-P10/A5.jsonl"))["run_id"] == "teacher"
        assert archive.extractfile("P7-P8/A13-control.jsonl").read() == b""
    assert delivery.current_download(out, header["inputs"])
    # Each freeze hashes its own source in a staging directory named "bundle".
    assert [name for name in verified if name != "bundle"] == ["freeze-P9", "freeze-P7"]


def test_download_is_atomic_and_resumes_on_new_inputs(tmp_path, monkeypatch, freeze_bundle):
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
    from tests.lab_arena.sales_training_freeze_test import correction_rows

    monkeypatch.setattr(delivery.training, "packs",
                        lambda *_: correction_rows(delivery.training.CLOSE, "funded_failure"))
    assert delivery.refresh(tmp_path, dest)
    with open_tar(dest) as t:
        assert "P9-P10/A14.jsonl" in t.getnames() and "P7-P8/A12-control.jsonl" in t.getnames()
        assert t.getnames().count("sources.zip") == 1
        assert len(t.extractfile("P9-P10/A9-short.jsonl").readlines()) == 3
        assert len(t.extractfile("P9-P10/A9.jsonl").readlines()) == 2
        expected_source = t.extractfile("sources.zip").read()
        assert "P7-P8/A9-short.jsonl" not in t.getnames()
    dest.write_bytes(b"interrupted download")
    assert delivery.refresh(tmp_path, dest)
    original = dest.read_bytes()
    assert not delivery.refresh(tmp_path, dest)
    # A valid first manifest does not prove the rest of the gzip stream arrived.
    dest.write_bytes(original[:-17])
    assert delivery.refresh(tmp_path, dest)
    with open_tar(dest) as verified:
        assert verified.extractfile("sources.zip").read() == expected_source
    original = dest.read_bytes()
    current.write_text(json.dumps({"snapshot": "2" * 64}))
    def unavailable(*args, **kwargs):
        raise ValueError("incomplete source")
    monkeypatch.setattr(delivery.training.FrozenBundle, "materialize", unavailable)
    with pytest.raises(ValueError, match="incomplete source"):
        delivery.refresh(tmp_path, dest)
    assert dest.read_bytes() == original


@pytest.mark.parametrize("name", ["manifest.json", "sources.zip", "case-map.jsonl"])
def test_changed_comparison_cannot_replace_the_last_download(tmp_path, monkeypatch, freeze_bundle, name):
    for repo in ("sales-agent-a.git", "poet-workflows-b.git"):
        (tmp_path / "sources" / repo).mkdir(parents=True)
    dest = tmp_path / "download.tar.gz"
    dest.write_bytes(b"previous download")

    def change_first_comparison(args):
        freeze_bundle(args)
        folder = Path(args[args.index("--output") + 1])
        if folder.name == "freeze-P7":
            with (folder.parent / "freeze-P9" / name).open("ab") as stream:
                stream.write(b" ")

    monkeypatch.setattr(delivery.training, "main", change_first_comparison)
    with pytest.raises(ValueError, match="changed before packaging"):
        delivery._write_download(tmp_path, dest, delivery.training.STUDENT, "1" * 64)
    assert dest.read_bytes() == b"previous download"


def test_explicit_inkling_delivery_has_its_own_model_identity_and_requires_a_return(tmp_path, monkeypatch):
    out=tmp_path/"current"/"inkling-training.tar.gz"
    # No signed source has arrived for the separate Inkling download.
    assert not delivery.refresh(tmp_path,out,student_model=delivery.training.INKLING_STUDENT)
    assert not out.exists()


def test_signed_inkling_discovery_uses_signatures_and_checkpoint_instead_of_folder_names(tmp_path):
    from base64 import b64encode
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from lab_arena import collection_judge as judge
    from lab_arena.collection_node_runs import NODES
    from lab_arena.collection_programs import QWEN_STUDENT, QWEN_STUDENT_REVISION, INKLING_STUDENT, INKLING_STUDENT_REVISION

    key = Ed25519PrivateKey.generate()
    def write(folder, model, revision):
        folder.mkdir()
        body = {"schema": NODES, "producer": "trusted-node",
                "rights": "owned_synthetic_training_and_review",
                "records": {"sha256:" + "0"*64: {"student_model": model, "model_revision": revision}}}
        data = {**body, "signature": b64encode(key.sign(judge._json(body).encode())).decode()}
        path=folder/"nodes.json"
        path.write_text(json.dumps(data)); path.chmod(0o600)
        return path

    qwen_path = write(tmp_path/"arbitrary-qwen-name", QWEN_STUDENT, QWEN_STUDENT_REVISION)
    write(tmp_path/"quantized-hosted-revision", INKLING_STUDENT, "hosted-alias")
    path = write(tmp_path/"arbitrary-inkling-name", INKLING_STUDENT, INKLING_STUDENT_REVISION)
    path.parent.rename(tmp_path / ("qwen-4b-local-" + sha256(path.read_bytes()).hexdigest()))
    path, = tmp_path.glob("qwen-4b-local-*/nodes.json")
    assert delivery.signed_student_inputs(tmp_path, "nodes.json", key.public_key(), QWEN_STUDENT) == {
        sha256(qwen_path.read_bytes()).hexdigest(): qwen_path.parent,
    }
    result = delivery.signed_student_inputs(tmp_path, "nodes.json", key.public_key(), INKLING_STUDENT)
    assert result == {sha256(path.read_bytes()).hexdigest(): path.parent}
    with pytest.raises(ValueError, match="signature"):
        delivery.signed_student_inputs(tmp_path, "nodes.json", Ed25519PrivateKey.generate().public_key(), INKLING_STUDENT)


def test_mixed_training_delivery_selects_exact_model_without_touching_qwen(tmp_path, monkeypatch, freeze_bundle):
    root=tmp_path
    current=root/"watch/exports/current.json";current.parent.mkdir(parents=True)
    current.write_text(json.dumps({"snapshot":"1"*64}));current.chmod(0o600)
    sources=root/"sources";sources.mkdir()
    for name in ("sales-agent-a.git","poet-workflows-b.git"):(sources/name).mkdir()
    nodes=root/"pilot/paid/node-bundles";nodes.mkdir(parents=True)
    checked=nodes/"signed-inkling";checked.mkdir()
    monkeypatch.setattr(delivery,"signed_student_inputs",lambda _,index,key,model:{"node-digest":checked} if index=="nodes.json" else {})
    def freeze(args):
        assert args[args.index("--student-model")+1] == delivery.training.INKLING_STUDENT
        assert args[args.index("--node-bundle")+1] == str(checked)
        freeze_bundle(args)

    monkeypatch.setattr(delivery.training, "main", freeze)
    old=root/"qwen-training.tar.gz";old.write_bytes(b"existing qwen")
    out=root/"inkling-training.tar.gz"
    assert delivery.refresh(root,out,student_model=delivery.training.INKLING_STUDENT)
    with open_tar(out) as z:
        header=json.load(z.extractfile("delivery.json"))
        assert header["inputs"]["model"]==delivery.training.INKLING_STUDENT
        assert header["inputs"]["nodes"]==["node-digest"]
    assert old.read_bytes()==b"existing qwen"
    assert not delivery.refresh(root,out,student_model=delivery.training.INKLING_STUDENT)


def test_inkling_delivery_publishes_on_released_hosted_c3_without_node_bundles(tmp_path, monkeypatch, freeze_bundle):
    root = tmp_path
    exports = root / "watch" / "exports"
    (exports / "snapshots").mkdir(parents=True)
    offers = root / "pilot" / "paid" / "offers"
    offers.mkdir(parents=True)
    sources = root / "sources"
    sources.mkdir()
    for name in ("sales-agent-a.git", "poet-workflows-b.git"):
        (sources / name).mkdir()

    batch = "pool-" + "c" * 64
    offer_file = offers / (batch + ".json")
    offer_file.write_text(
        json.dumps(
            {
                "program": {"collection": "C3", "sandbox": "P9", "variant": "review"},
                "arms": [{"model": delivery.training.INKLING_STUDENT, "budget_microusd": 15_000}],
            }
        )
    )
    offer_file.chmod(0o600)
    snap_doc = {
        "schema": "collection.private-export-index.v1",
        "offers": {batch: {"P9-s30000001": {"released": ["run-1"]}}},
    }
    snap_bytes = json.dumps(snap_doc, sort_keys=True).encode()
    snap_sha = sha256(snap_bytes).hexdigest()
    snap_file = exports / "snapshots" / (snap_sha + ".json")
    snap_file.write_bytes(snap_bytes)
    snap_file.chmod(0o600)
    current = exports / "current.json"
    current.write_text(json.dumps({"snapshot": snap_sha}))
    current.chmod(0o600)

    def freeze(args):
        assert args[args.index("--student-model") + 1] == delivery.training.INKLING_STUDENT
        assert "--node-bundle" not in args
        freeze_bundle(args)

    monkeypatch.setattr(delivery.training, "main", freeze)
    out = root / "inkling-training.tar.gz"
    assert delivery.refresh(root, out, student_model=delivery.training.INKLING_STUDENT)
    with open_tar(out) as z:
        header = json.load(z.extractfile("delivery.json"))
        assert header["inputs"]["model"] == delivery.training.INKLING_STUDENT
        assert header["inputs"]["nodes"] == []


def test_hosted_delivery_requires_a_valid_published_snapshot(tmp_path):
    offers = tmp_path / "offers"
    offers.mkdir()
    snapshot = "a" * 64
    with pytest.raises(FileNotFoundError):
        delivery.hosted_student_released(offers, tmp_path, snapshot, delivery.training.INKLING_STUDENT)

    index = {"schema": "collection.private-export-index.v1",
             "offers": {"../unexpected": {"case": {"released": ["run"]}}}}
    data = json.dumps(index).encode()
    snapshot = sha256(data).hexdigest()
    snapshots = tmp_path / "snapshots"
    snapshots.mkdir()
    file = snapshots / (snapshot + ".json")
    file.write_bytes(data)
    file.chmod(0o600)
    with pytest.raises(ValueError, match="batch identity"):
        delivery.hosted_student_released(offers, tmp_path, snapshot, delivery.training.INKLING_STUDENT)


def test_hourly_downloads_share_the_paid_snapshot_when_exports_advance(tmp_path, monkeypatch, freeze_bundle, request):
    import os
    import sys

    previous_mask = os.umask(0o077)
    request.addfinalizer(lambda: os.umask(previous_mask))
    exports = tmp_path / "watch" / "exports"
    exports.mkdir(parents=True)
    current = exports / "current.json"
    first, later = "1" * 64, "2" * 64
    current.write_text(json.dumps({"snapshot": first}))
    current.chmod(0o600)
    for name in ("sales-agent-a.git", "poet-workflows-b.git"):
        (tmp_path / "sources" / name).mkdir(parents=True)
    key = "LAB_ARENA_COLLECTION_TRAINER_PUBLIC_KEY_FILE"
    monkeypatch.setattr(delivery, "_read_scoped_environment", lambda _: {key: "test-key"})
    monkeypatch.setenv(key, "test-key")
    monkeypatch.setattr(sys, "argv", ["delivery", "--collection-root", str(tmp_path),
                                     "--environment-file", str(tmp_path / "unused")])
    # The Inkling build runs in a forked child, so record the snapshot it checked on disk.
    seen_file = tmp_path / "hosted-checks"
    monkeypatch.setattr(delivery, "hosted_student_released",
                        lambda _o, _e, snap, _m: seen_file.open("a").write(snap + "\n") > 0)

    def freeze(args):
        freeze_bundle(args)
        current.write_text(json.dumps({"snapshot": later}))

    monkeypatch.setattr(delivery.training, "main", freeze)
    delivery.main()
    outputs = tmp_path / "poet-training" / "current"
    for filename in ("qwen-training.tar.gz", "inkling-training.tar.gz"):
        with open_tar(outputs / filename) as archive:
            assert json.load(archive.extractfile("delivery.json"))["inputs"]["snapshot"] == first
    assert seen_file.read_text().split() == [first]
    delivery.main()
    for filename in ("qwen-training.tar.gz", "inkling-training.tar.gz"):
        with open_tar(outputs / filename) as archive:
            assert json.load(archive.extractfile("delivery.json"))["inputs"]["snapshot"] == later

    pinned = tmp_path / "private-cut"
    outputs = list(delivery.refresh_models(tmp_path, pinned, snapshot=first))
    assert all(changed for _, changed in outputs) and len(outputs) == 2
    for output, _ in outputs:
        with open_tar(output) as archive:
            assert json.load(archive.extractfile("delivery.json"))["inputs"]["snapshot"] == first
    assert json.loads(current.read_text())["snapshot"] == later


def test_models_build_concurrently_and_a_child_failure_surfaces(tmp_path, monkeypatch, freeze_bundle):
    import time

    current = tmp_path / "watch" / "exports" / "current.json"
    current.parent.mkdir(parents=True)
    current.write_text(json.dumps({"snapshot": "1" * 64}))
    current.chmod(0o600)
    for name in ("sales-agent-a.git", "poet-workflows-b.git"):
        (tmp_path / "sources" / name).mkdir(parents=True)
    monkeypatch.setenv("LAB_ARENA_COLLECTION_TRAINER_PUBLIC_KEY_FILE", "test-key")
    monkeypatch.setattr(delivery, "hosted_student_released", lambda *_: True)
    meet = tmp_path / "meet"
    meet.mkdir()

    def freeze(args):
        model = args[args.index("--student-model") + 1]
        (meet / sha256(model.encode()).hexdigest()).touch()
        deadline = time.monotonic() + 30
        while len(list(meet.iterdir())) < 2:
            if time.monotonic() > deadline:
                raise AssertionError("the two model builds did not overlap")
            time.sleep(0.01)
        if model == delivery.training.INKLING_STUDENT:
            raise ValueError("inkling build failed")
        freeze_bundle(args)

    monkeypatch.setattr(delivery.training, "main", freeze)
    directory = tmp_path / "out"
    outputs = delivery.refresh_models(tmp_path, directory)
    assert next(outputs) == (directory / "qwen-training.tar.gz", True)
    with pytest.raises(ValueError, match="inkling build failed"):
        next(outputs)
    assert not (directory / "inkling-training.tar.gz").exists()
