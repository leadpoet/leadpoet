import gzip
from io import BytesIO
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
def training_sources(tmp_path):
    for repo in ("sales-agent-a.git", "poet-workflows-b.git"):
        (tmp_path / "sources" / repo).mkdir(parents=True)


@pytest.fixture
def freeze_bundle(training_sources, monkeypatch):
    """Run the real freezer and renderer with synthetic inputs instead of signed repositories."""
    from tests.lab_arena.sales_training_freeze_test import row

    training = delivery.training
    teacher = row("teacher", training.CLOSE, 1, True)
    monkeypatch.setattr(training, "packs", lambda *_: iter([(teacher, None, "archive")]))

    # Both delivery paths should read the fixture's synthetic stream.
    monkeypatch.setattr(training, "_paid_entries",
                        lambda inputs, root, snapshot, directory: inputs.export_entries(root, snapshot))
    return training.freeze


def test_download_verifies_each_frozen_archive_once(tmp_path, monkeypatch, freeze_bundle):
    training = delivery.training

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
        members = archive.getmembers()
        assert members[0].name == "delivery.json"
        assert all(m.isfile() and m.mode == 0o600 for m in members)
        assert all(m.uid == m.gid == m.mtime == 0 and not m.uname and not m.gname for m in members)
        header = json.load(archive.extractfile("delivery.json"))
        assert header["files"]["sources.zip"] == header["source_sha256"]
        assert json.load(archive.extractfile("P9-P10/A5.jsonl"))["run_id"] == "teacher"
        assert archive.extractfile("P7-P8/A13-control.jsonl").read() == b""
    assert delivery.current_download(out, header["inputs"])
    # One digest during creation and one verification before rendering both comparisons.
    assert verified.count("bundle") == 1
    assert len(verified) == 2


def test_download_counts_cover_all_delivered_recipes(tmp_path, freeze_bundle):
    out = tmp_path / "training.tar.gz"
    assert delivery._write_download(tmp_path, out, delivery.training.STUDENT, "1" * 64)
    with open_tar(out) as archive:
        header = json.load(archive.extractfile("delivery.json"))
        for label, summary in header["comparisons"].items():
            manifest = json.load(archive.extractfile(label + "/manifest.json"))
            assert summary["counts"] == {**manifest["arm_counts"], **manifest["subnet_arm_counts"]}
            assert summary["controls"] == manifest["controls"]
            for arm, counts in summary["counts"].items():
                folder = label if arm in delivery.training.MATCHED_ARMS else "P9-P10"
                payload = archive.extractfile(f"{folder}/{arm}.jsonl")
                assert len(payload.readlines()) == counts["examples"]


@pytest.mark.parametrize("damage", ["count", "control", "omitted_file", "source", "row", "shared_count"])
def test_repeat_download_reconciles_header_and_frozen_manifests(tmp_path, freeze_bundle, damage):
    out = tmp_path / "training.tar.gz"
    assert delivery._write_download(tmp_path, out, delivery.training.STUDENT, "1" * 64)
    with open_tar(out) as archive:
        header = json.load(archive.extractfile("delivery.json"))
        files = {name: archive.extractfile(name).read() for name in header["files"]}
    if damage == "count":
        header["comparisons"]["P9-P10"]["counts"]["A5"]["examples"] += 1
    elif damage == "control":
        header["comparisons"]["P7-P8"]["controls"]["A13"]["examples"] += 1
    elif damage == "omitted_file":
        del files["P9-P10/S2.jsonl"], header["files"]["P9-P10/S2.jsonl"]
    elif damage == "row":
        name = "P9-P10/A5.jsonl"
        assert files[name]
        files[name] = b""
        header["files"][name] = sha256(files[name]).hexdigest()
    elif damage == "shared_count":
        name = "P7-P8/manifest.json"
        manifest = json.loads(files[name])
        manifest["arm_counts"]["A5"]["examples"] += 1
        header["comparisons"]["P7-P8"]["counts"]["A5"]["examples"] += 1
        files[name] = delivery.training.encoded(manifest)
        header["files"][name] = sha256(files[name]).hexdigest()
    else:
        header["source_sha256"] = "0" * 64
    # Every declared payload still has the right digest and the tar and gzip are complete.
    with open_tar(out, "w:gz") as archive:
        for name, data in {"delivery.json": delivery.training.encoded(header), **files}.items():
            archive.addfile(delivery._private_member(name, len(data)), BytesIO(data))
    assert not delivery.current_download(out, header["inputs"])
    assert delivery._write_download(tmp_path, out, delivery.training.STUDENT, "1" * 64)
    assert delivery.current_download(out, header["inputs"])


@pytest.mark.parametrize("comparison", [".", "comparison-1"])
def test_wrong_frozen_example_count_cannot_replace_download(tmp_path, monkeypatch, freeze_bundle, comparison):
    out = tmp_path / "training.tar.gz"
    out.write_bytes(b"previous download")

    def change_count(root, bundle, **options):
        result = freeze_bundle(root, bundle, **options)
        path = bundle / comparison / "manifest.json"
        manifest = json.loads(path.read_bytes())
        manifest["subnet_arm_counts"]["S1"]["examples"] += 1
        path.write_bytes(delivery.training.encoded(manifest))
        return result

    monkeypatch.setattr(delivery.training, "freeze", change_count)
    with pytest.raises(ValueError, match="example count"):
        delivery._write_download(tmp_path, out, delivery.training.STUDENT, "1" * 64)
    assert out.read_bytes() == b"previous download"


def test_repeat_download_checks_payload_even_when_header_and_gzip_are_valid(tmp_path, freeze_bundle):
    out = tmp_path / "training.tar.gz"
    assert delivery._write_download(tmp_path, out, delivery.training.STUDENT, "1" * 64)
    with open_tar(out) as archive:
        header = json.load(archive.extractfile("delivery.json"))
        payload = archive.getmember("P9-P10/A5.jsonl")
    data = bytearray(gzip.decompress(out.read_bytes()))
    assert payload.size > 0
    data[payload.offset_data] ^= 1
    out.write_bytes(gzip.compress(data))
    assert not delivery.current_download(out, header["inputs"])


def test_repeat_download_rejects_unlisted_data_after_the_tar_end(tmp_path, freeze_bundle):
    out = tmp_path / "training.tar.gz"
    assert delivery._write_download(tmp_path, out, delivery.training.STUDENT, "1" * 64)
    with open_tar(out) as archive:
        header = json.load(archive.extractfile("delivery.json"))
    with gzip.open(out, "ab") as extra:
        extra.write(b"unlisted data")
    assert not delivery.current_download(out, header["inputs"])


def _matched_students(pairs):
    from tests.lab_arena.sales_training_freeze_test import row

    for i, (family, other) in enumerate(pairs, 1):
        for ordinal in range(50, 50 + i):
            for sandbox, variant, repeats in (
                (family, "base", 3), (family, "brief", 1), (family, "review", 1), (other, "base", 1),
            ):
                for rep in range(repeats):
                    run = f"{sandbox}-{variant}-{ordinal}-{rep}"
                    student = row(run, delivery.training.STUDENT, rep, True, student=True,
                                  family=sandbox, variant=variant, ordinal=ordinal)
                    yield student, "signed"


def test_shared_freeze_matches_two_standalone_builds(tmp_path, monkeypatch, freeze_bundle):
    from tests.lab_arena.sales_training_freeze_test import correction_rows

    training = delivery.training
    snapshot = "1" * 64
    pairs = [("P9", "P10"), ("P7", "P8")]
    students = list(_matched_students(pairs))

    calls = []

    def packs(*_):
        calls.append("export")
        yield from correction_rows(training.CLOSE, "funded_failure")

    def nodes(*args, **kwargs):
        calls.append("students")
        yield from students

    def restatements(*args, **kwargs):
        calls.append("restatements")
        return ()

    monkeypatch.setattr(training, "packs", packs)
    monkeypatch.setattr(training, "signed_students", nodes)
    monkeypatch.setattr(training, "signed_restatements", restatements)
    monkeypatch.setenv("LAB_ARENA_COLLECTION_TRAINER_PUBLIC_KEY_FILE", "test-key")
    monkeypatch.setattr(delivery, "signed_student_inputs", lambda path, index, *_: {index: path})
    out = tmp_path / "training.tar.gz"
    assert delivery._write_download(tmp_path, out, training.STUDENT, snapshot)
    assert calls == ["export", "students", "restatements"]
    assert out.stat().st_mode & 0o777 == 0o600

    expected = {"delivery.json", "sources.zip", "case-map.jsonl"}
    with open_tar(out) as archive:
        for i, (family, other) in enumerate(pairs, 1):
            label = f"{family}-{other}"
            folder = tmp_path / label
            manifest = freeze_bundle(tmp_path, folder, snapshot=snapshot, student_model=training.STUDENT,
                                     node_rows=students, variant_family=family, second_family=other)
            for name in ("sources.zip", "case-map.jsonl"):
                assert archive.extractfile(name).read() == (folder / name).read_bytes()
            expected.add(label + "/manifest.json")
            assert archive.extractfile(label + "/manifest.json").read() == (folder / "manifest.json").read_bytes()
            assert manifest["controls"]["A12"]["examples"] == 3 * i
            assert manifest["controls"]["A13"]["examples"] == 2 * i
            for recipe in (folder / "arms").iterdir():
                arm = recipe.stem.split("-")[0]
                if i == 2 and arm not in ("A12", "A13"):
                    continue
                standalone = tmp_path / (label + "-" + recipe.name)
                count = training.materialize(folder, arm, standalone, control="-control" in recipe.stem,
                                             keep_short_reasoning="-short" in recipe.stem)
                name = label + "/" + recipe.name
                expected.add(name)
                payload = archive.extractfile(name).read()
                assert payload == standalone.read_bytes(), name
                assert len(payload.splitlines()) == count
        assert sorted(archive.getnames()) == sorted(expected)


def test_mismatched_case_map_cannot_replace_download(tmp_path, monkeypatch, freeze_bundle):
    dest = tmp_path / "download.tar.gz"
    dest.write_bytes(b"previous download")

    def change_map(root, folder, **options):
        result = freeze_bundle(root, folder, **options)
        path = folder / "comparison-1" / "manifest.json"
        manifest = json.loads(path.read_bytes())
        manifest["case_map_sha256"] = sha256(b"").hexdigest()
        path.write_bytes(delivery.training.encoded(manifest))
        return result

    monkeypatch.setattr(delivery.training, "freeze", change_map)
    with pytest.raises(ValueError, match="comparison inputs differ"):
        delivery._write_download(tmp_path, dest, delivery.training.STUDENT, "1" * 64)
    assert dest.read_bytes() == b"previous download"


def test_download_is_atomic_and_resumes_on_new_inputs(tmp_path, monkeypatch, freeze_bundle):
    current = tmp_path / "watch" / "exports" / "current.json"
    current.parent.mkdir(parents=True)
    snapshot = "1" * 64
    current.write_text(json.dumps({"snapshot": snapshot}))
    current.chmod(0o600)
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


@pytest.mark.parametrize("name", ["manifest.json", "sources.zip", "case-map.jsonl", "comparison-1/manifest.json"])
def test_changed_comparison_cannot_replace_the_last_download(tmp_path, monkeypatch, freeze_bundle, name):
    dest = tmp_path / "download.tar.gz"
    dest.write_bytes(b"previous download")

    render = delivery._render_arms

    def change_after_render(frozen, temp, label, arms):
        files = render(frozen, temp, label, arms)
        if label == "P7-P8":
            with (frozen.source.parent / name).open("ab") as stream:
                stream.write(b" ")
        return files

    monkeypatch.setattr(delivery, "_render_arms", change_after_render)
    with pytest.raises(ValueError, match="changed before packaging"):
        delivery._write_download(tmp_path, dest, delivery.training.STUDENT, "1" * 64)
    assert dest.read_bytes() == b"previous download"


def test_training_archive_is_one_gzip_member_with_the_exact_tar_bytes(tmp_path, monkeypatch):
    import zlib
    from hashlib import shake_256

    monkeypatch.setattr(delivery, "_COPY_BYTES", 4096)
    payloads = [b"", b"one", shake_256(b"zip").digest(131073), b"repeat" * 50000]

    def populate(archive):
        for i, data in enumerate(payloads):
            archive.addfile(delivery._private_member(str(i), len(data)), BytesIO(data))

    reference = BytesIO()
    with open_tar(fileobj=reference, mode="w") as archive:
        populate(archive)
    output = tmp_path / "download.tar.gz"
    with delivery._training_archive(output) as archive:
        populate(archive)

    # Single-member readers must see the entire tar, including the end padding.
    decoder = zlib.decompressobj(wbits=31)
    assert decoder.decompress(output.read_bytes()) == reference.getvalue()
    assert decoder.eof and not decoder.unused_data


def test_gzip_backpressure_limits_unwritten_blocks_and_preserves_order(monkeypatch):
    monkeypatch.setattr(delivery, "_GZIP_WORKERS", 2)
    stream = BytesIO()
    with delivery.ThreadPoolExecutor(2) as workers:
        writer = delivery._GzipWriter(stream, workers)
        for i in range(20):
            writer.write(bytes([i]))
            assert len(writer.pending) <= 4
        writer.finish()
        assert not writer.pending
    assert gzip.decompress(stream.getvalue()) == bytes(range(20))


def test_compressor_failure_cannot_replace_previous_download(tmp_path, monkeypatch, freeze_bundle):
    dest = tmp_path / "download.tar.gz"
    dest.write_bytes(b"previous download")

    def fail(data):
        raise OSError("compression failed")

    monkeypatch.setattr(delivery, "_deflate_block", fail)
    with pytest.raises(OSError, match="compression failed"):
        delivery._write_download(tmp_path, dest, delivery.training.STUDENT, "1" * 64)
    assert dest.read_bytes() == b"previous download"


@pytest.mark.parametrize("relative", ["freeze/case-map.jsonl", "P9-P10-A5.jsonl"])
def test_payload_changed_at_packaging_cannot_replace_download(tmp_path, monkeypatch, freeze_bundle, relative):
    dest = tmp_path / "download.tar.gz"
    dest.write_bytes(b"previous download")

    def change_before_copy(name=None, mode="r", **kwargs):
        if mode == "w" and Path(name).name == "ready.tar.gz":
            path = Path(name).parent / relative
            data = path.read_bytes()
            assert data
            path.write_bytes(b"!" + data[1:])
        return open_tar(name, mode, **kwargs)

    monkeypatch.setattr(delivery.tarfile, "open", change_before_copy)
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
    root = tmp_path
    current = root / "watch" / "exports" / "current.json"
    current.parent.mkdir(parents=True)
    current.write_text(json.dumps({"snapshot": "1" * 64}))
    current.chmod(0o600)
    checked = root / "pilot" / "paid" / "node-bundles" / "signed-inkling"
    checked.mkdir(parents=True)
    monkeypatch.setattr(delivery, "signed_student_inputs",
                        lambda _, index, key, model: {"node-digest": checked} if index == "nodes.json" else {})

    def signed_inputs(nodes, restatements, agent, poet):
        assert nodes == [delivery.SignedBundle(checked, "node-digest")] and restatements == []
        return (), ()

    monkeypatch.setattr(delivery.training, "signed_inputs", signed_inputs)
    old = root / "qwen-training.tar.gz"
    old.write_bytes(b"existing qwen")
    out = root / "inkling-training.tar.gz"
    assert delivery.refresh(root, out, student_model=delivery.training.INKLING_STUDENT)
    with open_tar(out) as z:
        header = json.load(z.extractfile("delivery.json"))
        assert header["inputs"]["model"] == delivery.training.INKLING_STUDENT
        assert header["inputs"]["nodes"] == ["node-digest"]
        for label in ("P9-P10", "P7-P8"):
            manifest = json.load(z.extractfile(label + "/manifest.json"))
            assert manifest["student_model"] == delivery.training.INKLING_STUDENT.lower()
    assert old.read_bytes() == b"existing qwen"
    assert not delivery.refresh(root, out, student_model=delivery.training.INKLING_STUDENT)


@pytest.mark.parametrize("mismatch", [None, "model", "role", "route", "revision", "program", "held"])
def test_inkling_delivery_publishes_on_released_hosted_c3_without_node_bundles(tmp_path, freeze_bundle, mismatch):
    from zipfile import ZipFile
    from tests.lab_arena.collection_hosted_inkling_c3_test import _hosted_inkling_row

    root = tmp_path
    exports = root / "watch" / "exports"
    (exports / "snapshots").mkdir(parents=True)
    offers = root / "pilot" / "paid" / "offers"
    offers.mkdir(parents=True)

    row = _hosted_inkling_row("run-1", 1, True, variant="review", ordinal=1)
    batch = row["batch_id"]
    offer_file = offers / (batch + ".json")
    offer_file.write_text(json.dumps({"program": row["experiment"]["program"], "arms": [{"model": row["model"]}]}))
    offer_file.chmod(0o600)
    if mismatch == "program":
        row["experiment"]["program"]["collection"] = "C1"
    elif mismatch == "role":
        row["experiment"]["role"] = "expert"
    elif mismatch:
        field = {"model": "model", "revision": "model_revision", "route": "provider_route", "held": "capture_hold"}
        row[field[mismatch]] = "different"
    archive = exports / batch / ("a" * 64 + ".zip")
    archive.parent.mkdir()
    with ZipFile(archive, "w") as pack:
        pack.writestr("metadata.json", json.dumps({"dataset_sha256": "sha256:" + archive.stem}))
        pack.writestr("trajectories/run-1.jsonl", delivery.training.encoded(row))
    group = dict(released=["run-1"], members={"run-1": {}}, file=archive.name,
                 archive_sha256=sha256(archive.read_bytes()).hexdigest(), dataset_sha256="sha256:" + archive.stem)
    snap_doc = {
        "schema": "collection.private-export-index.v1",
        "offers": {batch: {row["scenario_id"]: group}},
    }
    snap_bytes = json.dumps(snap_doc, sort_keys=True).encode()
    snap_sha = sha256(snap_bytes).hexdigest()
    snap_file = exports / "snapshots" / (snap_sha + ".json")
    snap_file.write_bytes(snap_bytes)
    snap_file.chmod(0o600)
    current = exports / "current.json"
    current.write_text(json.dumps({"snapshot": snap_sha}))
    current.chmod(0o600)

    out = root / "inkling-training.tar.gz"
    if mismatch:
        assert not delivery.refresh(root, out, student_model=delivery.training.INKLING_STUDENT)
        assert not out.exists()
        return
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


@pytest.mark.parametrize("failure", [None, "archive", "readback", "existing", "report"])
def test_scheduled_downloads_use_the_published_case_map_snapshot(tmp_path, monkeypatch, freeze_bundle, failure, request):
    import os
    import shlex
    import sys
    from lab_arena import service, store
    from scripts import collection_daily_case_map as daily

    exports = tmp_path / "watch" / "exports"
    exports.mkdir(parents=True)
    current = exports / "current.json"
    from scripts import collection_snapshot_retention as retention

    mask = os.umask(0o077)
    request.addfinalizer(lambda: os.umask(mask))
    source = b'{"schema":"collection.private-export-index.v1","offers":{}}'
    before, after = sha256(source).hexdigest(), "b" * 64
    snapshots = exports / "snapshots"
    snapshots.mkdir()
    target = snapshots / (before + ".json")
    target.write_bytes(source)
    archive_key = retention.ARCHIVE_PREFIX + before + ".json.gz"
    previous = tmp_path / "watch/case-maps/2026-12-15.json"
    previous.parent.mkdir()
    previous.write_bytes(b"previous map")
    current.write_text(json.dumps({"snapshot": before}))
    current.chmod(0o600)
    published = []
    config = tmp_path / "gateway.env"
    config.write_text("LAB_ARENA_SUPABASE_URL=https://example.invalid\nLAB_ARENA_SERVICE_KEY=test-value\n"
                      "LAB_ARENA_COLLECTION_TRAINER_PUBLIC_KEY_FILE=test-key\nLAB_ARENA_BUCKET=test-bucket\n")
    config.chmod(0o600)

    def map_while_exporter_advances(root, manifest_dir, db, snapshot):
        assert snapshot == before
        current.write_text(json.dumps({"snapshot": after}))
        return {"snapshot": snapshot, "observed_utc": "2026-12-15T00:04:00+00:00"}

    class Storage(service.LocalObjectStore):
        def put(self, key, payload):
            if key == archive_key:
                if failure == "archive":
                    raise OSError("upload interrupted")
            else:
                assert gzip.decompress(self.get(archive_key)) == source
                if failure == "report":
                    raise OSError("report interrupted")
                published.append(json.loads(payload)["snapshot"])
            super().put(key, payload)

        def get_bounded(self, key, max_bytes):
            if failure == "readback" and key == archive_key:
                return b"bad readback"
            return super().get_bounded(key, max_bytes)

    objects = Storage(tmp_path / "objects")
    if failure == "existing":
        objects.put(archive_key, gzip.compress(b"different index"))

    monkeypatch.setattr(os, "environ", os.environ.copy())
    monkeypatch.setattr(store, "PostgrestTransport", lambda *args, **kwargs: object())
    monkeypatch.setattr(service, "S3ObjectStore", lambda *args, **kwargs: objects)
    monkeypatch.setattr(daily, "report", map_while_exporter_advances)
    monkeypatch.setattr(delivery, "hosted_student_released", lambda *_: True)
    unit = Path(__file__).parents[2] / "deploy/leadpoet-collection-case-map.service"
    commands = {"scripts.collection_daily_case_map": daily.main, "scripts.collection_training_delivery": delivery.main}
    for line in unit.read_text().splitlines():
        if line.startswith(("ExecStart=", "ExecStartPost=")):
            args = shlex.split(line.split("=", 1)[1])
            args = args[args.index("-m") + 1:]
            args[args.index("--environment-file") + 1] = str(config)
            args[args.index("--collection-root") + 1] = str(tmp_path)
            monkeypatch.setattr(sys, "argv", args)
            if failure:
                with pytest.raises((OSError, retention.RetentionError)):
                    commands[args[0]]()
                assert previous.read_bytes() == b"previous map"
                assert not (tmp_path / "poet-training/current").exists()
                assert published == []
                return
            commands[args[0]]()
    assert published == [before]
    assert json.loads(previous.read_bytes())["snapshot"] == before
    # The next hourly refresh can supersede every pointer before the three-hour grace expires.
    target.unlink()
    assert retention.restore(objects, exports, before)
    assert target.read_bytes() == source
    assert delivery.published_snapshots(tmp_path) == {before}
    for model in ("qwen", "inkling"):
        with open_tar(tmp_path / "poet-training/current" / (model + "-training.tar.gz")) as archive:
            assert json.load(archive.extractfile("delivery.json"))["inputs"]["snapshot"] == before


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
    key = "LAB_ARENA_COLLECTION_TRAINER_PUBLIC_KEY_FILE"
    monkeypatch.setattr(delivery, "_read_scoped_environment", lambda _: {key: "test-key"})
    monkeypatch.setenv(key, "test-key")
    monkeypatch.setattr(sys, "argv", ["delivery", "--collection-root", str(tmp_path),
                                     "--environment-file", str(tmp_path / "unused")])
    # The Inkling build runs in a forked child, so record the snapshot it checked on disk.
    seen_file = tmp_path / "hosted-checks"
    monkeypatch.setattr(delivery, "hosted_student_released",
                        lambda _o, _e, snap, _m: seen_file.open("a").write(snap + "\n") > 0)

    def freeze(*args, **options):
        result = freeze_bundle(*args, **options)
        current.write_text(json.dumps({"snapshot": later}))
        return result

    monkeypatch.setattr(delivery.training, "freeze", freeze)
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
    monkeypatch.setenv("LAB_ARENA_COLLECTION_TRAINER_PUBLIC_KEY_FILE", "test-key")
    monkeypatch.setattr(delivery, "hosted_student_released", lambda *_: True)
    meet = tmp_path / "meet"
    meet.mkdir()

    def freeze(*args, **options):
        model = options["student_model"]
        (meet / sha256(model.encode()).hexdigest()).touch()
        deadline = time.monotonic() + 30
        while len(list(meet.iterdir())) < 2:
            if time.monotonic() > deadline:
                raise AssertionError("the two model builds did not overlap")
            time.sleep(0.01)
        if model == delivery.training.INKLING_STUDENT:
            raise ValueError("inkling build failed")
        return freeze_bundle(*args, **options)

    monkeypatch.setattr(delivery.training, "freeze", freeze)
    directory = tmp_path / "out"
    outputs = delivery.refresh_models(tmp_path, directory)
    assert next(outputs) == (directory / "qwen-training.tar.gz", True)
    with pytest.raises(ValueError, match="inkling build failed"):
        next(outputs)
    assert not (directory / "inkling-training.tar.gz").exists()


def test_paired_refresh_freezes_paid_rows_once_and_matches_standalone(tmp_path, monkeypatch, training_sources):
    from tests.lab_arena.collection_daily_case_map_test import _case_snapshot
    from tests.lab_arena.sales_training_freeze_test import correction_rows, row

    training = delivery.training
    reads = tmp_path / "reads"
    teacher = row("teacher", training.CLOSE, 1, True)
    held = dict(teacher, run_id="diagnostic", tokens={"reasoning_tokens": 10})
    records = [(teacher, None), (held, None)]
    records.extend((r, p) for r, p, _ in correction_rows(training.CLOSE, "funded_failure"))
    exports = tmp_path / "watch" / "exports"
    exports.mkdir(parents=True)
    snapshot = _case_snapshot(exports, records)
    read_index = training.read_export_index

    def counted_index(root, selected, **kwargs):
        with reads.open("a") as log:
            print(selected, file=log)
        return read_index(root, selected, **kwargs)

    def inputs(directory, index, key, model):
        return {model: model}

    def signed(nodes, restatements, agent, poet):
        selected, = nodes
        assert restatements == nodes
        model = selected.path
        label = "qwen" if model == training.STUDENT else "inkling"
        student = row(label, model, 1, True, student=True)
        student["model_revision"] = training.APPROVED_STUDENTS[model.lower()]
        restated = dict(student, run_id=label + "-restated", teacher_run_id="teacher")
        return [(student, "signed")], [restated]

    monkeypatch.setattr(training, "_ROWS_PER_PART", 1)
    monkeypatch.setattr(training, "read_export_index", counted_index)
    monkeypatch.setattr(delivery, "signed_student_inputs", inputs)
    monkeypatch.setattr(training, "signed_inputs", signed)
    out = tmp_path / "downloads"

    def refresh():
        return list(delivery.refresh_models(tmp_path, out, snapshot=snapshot))

    results = refresh()
    assert [changed for _, changed in results] == [True, True]
    assert reads.read_text().splitlines() == [snapshot]
    assert [changed for _, changed in refresh()] == [False, False]
    assert reads.read_text().splitlines() == [snapshot]

    for (path, _), model in zip(results, (training.STUDENT, training.INKLING_STUDENT), strict=True):
        other = tmp_path / path.name
        assert delivery._write_download(tmp_path, other, model, snapshot)
        assert gzip.decompress(path.read_bytes()) == gzip.decompress(other.read_bytes())
    reads.write_text("")
    results[1][0].write_bytes(b"interrupted")
    assert [changed for _, changed in refresh()] == [False, True]
    assert reads.read_text().splitlines() == [snapshot]


@pytest.mark.parametrize("failed", ["qwen", "inkling"])
def test_failed_input_check_does_not_block_other_model(tmp_path, monkeypatch, freeze_bundle, failed):
    training = delivery.training
    blocked = training.STUDENT if failed == "qwen" else training.INKLING_STUDENT

    def inputs(directory, index, key, model):
        if model == blocked:
            raise ValueError("bad signature")
        return {}

    monkeypatch.setattr(delivery, "signed_student_inputs", inputs)
    monkeypatch.setattr(delivery, "hosted_student_released", lambda *_: True)
    previous = tmp_path / (failed + "-training.tar.gz")
    previous.write_bytes(b"previous")
    with pytest.raises(ValueError, match="bad signature"):
        list(delivery.refresh_models(tmp_path, tmp_path, snapshot="a" * 64))
    assert previous.read_bytes() == b"previous"
    other = "inkling" if failed == "qwen" else "qwen"
    with open_tar(tmp_path / (other + "-training.tar.gz")) as archive:
        header = json.load(archive.extractfile("delivery.json"))
        assert header["inputs"]["model"] != blocked


def test_changed_paid_export_cannot_replace_download(tmp_path, monkeypatch, freeze_bundle):
    training = delivery.training
    original = training.prepare_export

    def changed(*args):
        export = original(*args)
        with export.path.open("ab") as stream:
            stream.write(b"unverified")
        return export

    monkeypatch.setattr(training, "prepare_export", changed)
    monkeypatch.setattr(delivery, "hosted_student_released", lambda *_: True)
    outputs = [tmp_path / (model + "-training.tar.gz") for model in ("qwen", "inkling")]
    for path in outputs:
        path.write_bytes(b"previous")
    with pytest.raises(ValueError, match="paid export changed"):
        list(delivery.refresh_models(tmp_path, tmp_path, snapshot="a" * 64))
    assert all(path.read_bytes() == b"previous" for path in outputs)


def test_last_background_write_failure_preserves_both_downloads(tmp_path, monkeypatch, freeze_bundle):
    from threading import current_thread
    from tests.lab_arena.sales_training_freeze_test import row

    training = delivery.training
    rows = [row(name, training.CLOSE, 1, True) for name in ("first", "last")]
    monkeypatch.setattr(training, "packs", lambda *_: ((r, None, "export") for r in rows))
    monkeypatch.setattr(training, "_WRITE_BATCH_BYTES", sum(len(training.encoded(r)) for r in rows))
    monkeypatch.setattr(delivery, "hosted_student_released", lambda *_: True)
    writers = []
    original = training.archive_entry

    def write(z, name, data):
        if name == "runs/last.jsonl":
            writers.append(current_thread())
            raise OSError("archive write failed")
        original(z, name, data)

    monkeypatch.setattr(training, "archive_entry", write)
    outputs = [tmp_path / name for name in (delivery.QWEN_DOWNLOAD, delivery.INKLING_DOWNLOAD)]
    for path in outputs:
        path.write_bytes(b"previous")
    with pytest.raises(OSError, match="archive write failed"):
        list(delivery.refresh_models(tmp_path, tmp_path, snapshot="a" * 64))
    assert len(writers) == 1 and not writers[0].is_alive()
    assert all(path.read_bytes() == b"previous" for path in outputs)


@pytest.mark.parametrize("name", ["nodes", "restatements"])
def test_replaced_index_cannot_publish_under_planned_digest(tmp_path, monkeypatch, freeze_bundle, name):
    from scripts.collection_review import write_new

    monkeypatch.setenv("LAB_ARENA_COLLECTION_TRAINER_PUBLIC_KEY_FILE", "unused")
    folder = tmp_path / "admitted"
    folder.mkdir()
    index = folder / (name + ".json")
    write_new(index, {"version": 1})
    address = sha256(index.read_bytes()).hexdigest()

    def discover(directory, filename, key, model):
        return {address: folder} if filename == index.name else {}

    monkeypatch.setattr(delivery, "signed_student_inputs", discover)
    output = tmp_path / "previous.tar.gz"
    output.write_bytes(b"previous")
    plan = delivery._plan_download(tmp_path, output, delivery.training.STUDENT, "a" * 64)
    index.write_bytes(b'{"version": 2}')
    with pytest.raises(ValueError, match="signed node index changed"):
        plan.publish()
    assert output.read_bytes() == b"previous"


@pytest.mark.parametrize(("failure", "message"), [
    ("duplicate", "duplicate source ID"),
    ("archive", "immutable archive hash mismatch"),
    ("writer", "archive write failed"),
])
def test_parallel_failure_preserves_downloads_and_removes_scratch(
    tmp_path, monkeypatch, training_sources, failure, message,
):
    from tests.lab_arena.collection_daily_case_map_test import _case_snapshot
    from tests.lab_arena.sales_training_freeze_test import row

    training = delivery.training
    exports = tmp_path / "watch" / "exports"
    exports.mkdir(parents=True)
    records = [(row(str(i), training.CLOSE, 1, True), None) for i in range(6)]
    if failure == "duplicate":
        records[-1] = records[0]
    snapshot = _case_snapshot(exports, records)
    if failure == "archive":
        sorted(exports.glob("pool-*/*.zip"))[-1].write_bytes(b"changed")
    if failure == "writer":
        def fail(*args):
            raise OSError(message)

        monkeypatch.setattr(training, "archive_entry", fail)
        monkeypatch.setattr(training, "_WRITE_BATCH_BYTES", 1)
    monkeypatch.setattr(training, "_ROWS_PER_PART", 1)
    monkeypatch.setattr(delivery, "hosted_student_released", lambda *_: True)
    downloads = tmp_path / "downloads"
    downloads.mkdir()
    outputs = [downloads / name for name in (delivery.QWEN_DOWNLOAD, delivery.INKLING_DOWNLOAD)]
    for path in outputs:
        path.write_bytes(b"previous")
    with pytest.raises((ValueError, OSError), match=message):
        list(delivery.refresh_models(tmp_path, downloads, snapshot=snapshot))
    assert all(path.read_bytes() == b"previous" for path in outputs)
    assert not any(path.is_dir() for path in downloads.iterdir())
