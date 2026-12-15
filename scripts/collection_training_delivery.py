"""Refresh the private trainer download from one export snapshot and the admitted node bundles."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import gzip
from hashlib import file_digest, sha256
from io import BytesIO
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import tarfile
import zlib

from scripts import freeze_sales_sandbox as training
from scripts.collection_review import open_bounded_file, read_file
from scripts.lab_arena_restart_claim_guard import _read_scoped_environment


def signed_student_inputs(directory, index, key, model):
    """Select by signed data from the existing intake, independently of the folder label."""
    from lab_arena.collection_node_runs import NODES, RESTATEMENTS, authenticated, _read_record

    found = {}
    folders = {p.parent for p in directory.glob("*/" + index)}
    folders.update(directory.glob("qwen-4b-local-*"))
    revision = training.APPROVED_STUDENTS[model.lower()]
    for folder in sorted(folders):
        if folder.name.startswith("."):
            continue  # Intake builds each new bundle in private until it is atomically admitted.
        file = folder / index
        if file.is_symlink() or file.parent.is_symlink():
            raise ValueError("invalid admitted node path")
        contents = read_file(file)
        address = sha256(contents).hexdigest()
        if folder.name.startswith("qwen-4b-local-") and folder.name.removeprefix("qwen-4b-local-") != address:
            raise ValueError("admitted student index differs from its address")
        document = json.loads(contents)
        schema = NODES if index == "nodes.json" else RESTATEMENTS
        body = authenticated(document, key, schema)
        if index == "nodes.json":
            rows = body["records"].values()
        else:
            rows = (_read_record(file.parent / "restatements", digest) for digest in body["records"])
        if any(((r.get("student_model") or r.get("model") or "").lower(), r.get("model_revision"))
               == (model.lower(), revision) for r in rows):
            found.setdefault(address, folder)
    return found


def hosted_student_released(offers_dir, exports_dir, snapshot, student_model):
    """True when the frozen export snapshot contains released hosted C3 runs for student_model."""
    if not offers_dir.is_dir():
        return False
    roster = training.read_export_index(exports_dir, snapshot, member_ids_only=True)["offers"]
    canonical = student_model.lower()
    for batch, cases in sorted(roster.items()):
        if not training.POOL_ID.fullmatch(batch):
            raise ValueError("unexpected batch identity")
        if not any(group.get("released") for group in cases.values()):
            continue
        offer_path = offers_dir / (batch + ".json")
        if not offer_path.is_file():
            continue
        raw = json.loads(read_file(offer_path))
        if raw.get("program", {}).get("collection") != "C3":
            continue
        if any(
            isinstance(arm, dict) and str(arm.get("model", "")).lower() == canonical
            for arm in raw.get("arms", ())
        ):
            return True
    return False


def current_download(path, identity):
    if not path.is_file():
        return False
    try:
        # GzipFile already buffers decompressed data. Read each member fully in order
        # so tar never has to seek backwards and replay the gzip stream.
        with gzip.open(path, "rb") as compressed, tarfile.open(fileobj=compressed, mode="r:") as archive:
            member = archive.next()
            if not member or member.name != "delivery.json" or not member.isfile() or member.size > 4 << 20:
                return False
            header = json.load(archive.extractfile(member))
            if not isinstance(header, dict) or header.get("inputs") != identity:
                return False
            remaining = header.get("files")
            if not isinstance(remaining, dict) or not remaining or "delivery.json" in remaining:
                return False
            while remaining:
                member = archive.next()
                if not member or not member.isfile() or member.name not in remaining:
                    return False
                with archive.extractfile(member) as stream:
                    if file_digest(stream, "sha256").hexdigest() != remaining.pop(member.name):
                        return False
            # Only zero padding and the two tar end blocks may follow the last payload.
            # Reading to EOF also checks the gzip footer.
            padding = 0
            while chunk := compressed.read(1 << 20):
                if chunk.strip(b"\0"):
                    return False
                padding += len(chunk)
            return padding >= 2 * tarfile.BLOCKSIZE
    except (tarfile.TarError, gzip.BadGzipFile, zlib.error, EOFError, UnicodeDecodeError, json.JSONDecodeError):
        return False


@contextmanager
def _publication_lock(directory):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (directory / ".training-refresh.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def refresh(root, output, *, student_model=training.STUDENT):
    with _publication_lock(output.parent):
        return _write_download(root, output, student_model, None)


def refresh_models(root, directory, *, snapshot=None):
    """Render both student comparisons from the same immutable paid export.

    The two downloads share inputs but no outputs, and each build is single-threaded.
    Inkling builds in a forked child while Qwen builds here, so the hourly refresh
    takes the longer build instead of their sum. The content of each is unchanged.
    """
    with _publication_lock(directory):
        if snapshot is None:
            snapshot = json.loads(read_file(root / "watch" / "exports" / "current.json"))["snapshot"]
        qwen = directory / "qwen-training.tar.gz"
        inkling = directory / "inkling-training.tar.gz"
        with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("fork")) as child:
            pending = child.submit(_write_download, root, inkling, training.INKLING_STUDENT, snapshot)
            yield qwen, _write_download(root, qwen, training.STUDENT, snapshot)
            yield inkling, pending.result()


def _private_member(name, size):
    """Keep local owners and timestamps out of the trainer download."""
    info = tarfile.TarInfo(name)
    info.mode = 0o600
    info.size = size
    return info


class _HashingReader:
    """Hash only the bytes copied into the tar member."""

    def __init__(self, stream):
        self.stream = stream
        self.digest = sha256()

    def read(self, size):
        data = self.stream.read(size)
        self.digest.update(data)
        return data


@dataclass(frozen=True)
class _Payload:
    path: Path
    checksum: str

    def add_to(self, archive, name):
        # These private files can exceed the in-memory review limit. Stream them in chunks.
        with open_bounded_file(self.path, maximum=sys.maxsize) as (stream, size):
            reader = _HashingReader(stream)
            archive.addfile(_private_member(name, size), reader)
            if reader.digest.hexdigest() != self.checksum:
                raise ValueError(f"{name} changed before packaging completed")


def _render_arms(frozen, temp, label, arms):
    """Render this comparison's recipes in delivery order from a single open ZIP."""
    files = {}

    def render(arm, suffix="", **options):
        name = arm + suffix + ".jsonl"
        path = temp / (label + "-" + name)
        _, checksum = frozen.materialize(arm, path, **options)
        files[label + "/" + name] = _Payload(path, checksum)

    for arm in arms:
        render(arm)
        if arm in training.MATCHED_ARMS:
            render(arm, "-control", control=True)
        if "with_short_reasoning" in frozen.manifest["arm_counts"].get(arm, {}):
            render(arm, "-short", keep_short_reasoning=True)
    return files


def _render_comparisons(bundle, temp, identity):
    """Build each manifest and the payload list in the trainer's established order."""
    files = {}
    metadata = {}
    with training.open_bundle(bundle) as frozen:
        for i, pair in enumerate(identity["comparisons"]):
            comparison = frozen.comparison(i)
            manifest = comparison.manifest
            if (
                manifest["snapshot"] != identity["snapshot"]
                or manifest["student_model"] != identity["model"].lower()
                or manifest["matched_controls"]["A13"] != pair
            ):
                raise ValueError("comparison inputs differ")
            label = "-".join(pair)
            metadata[label] = {"counts": manifest["arm_counts"], "controls": manifest["controls"]}
            files[label + "/manifest.json"] = _Payload(
                comparison.directory / "manifest.json", comparison.manifest_sha256
            )
            if not i:
                files["sources.zip"] = _Payload(bundle / "sources.zip", manifest["source_sha256"])
                files["case-map.jsonl"] = _Payload(bundle / "case-map.jsonl", manifest["case_map_sha256"])
            arms = training.MATCHED_ARMS if i else training.ALL_ARM_ORDER
            files.update(_render_arms(comparison, temp, label, arms))
    return files, metadata


def _publish_download(output, temp, identity, files, metadata):
    """Write the header first, then verify every payload in the same pass that packages it."""
    sums = {name: payload.checksum for name, payload in files.items()}
    delivery = dict(inputs=identity, source_sha256=sums["sources.zip"], comparisons=metadata, files=sums)
    header = training.encoded(delivery)
    staged = temp / "ready.tar.gz"
    with tarfile.open(staged, "w:gz", compresslevel=1, copybufsize=1 << 20) as archive:
        archive.addfile(_private_member("delivery.json", len(header)), BytesIO(header))
        for name, payload in files.items():
            payload.add_to(archive, name)
    # Keep the previous download available until the new one is complete.
    staged.chmod(0o600)
    os.replace(staged, output)


def _write_download(root, output, student_model, snapshot):
    paid = root / "pilot" / "paid"
    if student_model not in (training.STUDENT, training.INKLING_STUDENT):
        raise ValueError("unapproved student delivery model")
    exports = root / "watch" / "exports"
    key = os.environ.get("LAB_ARENA_COLLECTION_TRAINER_PUBLIC_KEY_FILE")
    found = signed_student_inputs(paid / "node-bundles", "nodes.json", key, student_model)
    optional_hosted = student_model == training.INKLING_STUDENT and not found
    if snapshot is None:
        if optional_hosted and not (exports / "current.json").is_file():
            return False
        snapshot = json.loads(read_file(exports / "current.json"))["snapshot"]
    if optional_hosted and not hosted_student_released(paid / "offers", exports, snapshot, student_model):
        return False
    restatements = signed_student_inputs(paid / "restatement-bundles", "restatements.json", key, student_model)
    nodes, restated = list(found.values()), list(restatements.values())
    node_ids, restatement_ids = sorted(found), sorted(restatements)
    agent, = (root / "sources").glob("sales-agent-*.git")
    poet, = (root / "sources").glob("poet-workflows-*.git")
    identity = dict(snapshot=snapshot, nodes=node_ids, restatements=restatement_ids,
                    compiler=sha256(Path(training.__file__).read_bytes()).hexdigest(),
                    release=subprocess.check_output(
                        ["git", "rev-parse", "HEAD"], cwd=Path(training.__file__).parent, text=True
                    ).strip(),
                    model=student_model, comparisons=[["P9", "P10"], ["P7", "P8"]])
    if current_download(output, identity):
        return False
    with TemporaryDirectory(dir=output.parent) as td:
        temp = Path(td)
        bundle = temp / "freeze"
        node_rows, restated_rows = training.signed_inputs(nodes, restated, agent, poet)
        (first, second), *additional = identity["comparisons"]
        training.freeze(
            exports, bundle, snapshot=snapshot, student_model=student_model,
            node_rows=node_rows, restated=restated_rows,
            variant_family=first, second_family=second, additional_comparisons=additional,
        )
        files, metadata = _render_comparisons(bundle, temp, identity)
        _publish_download(output, temp, identity, files, metadata)
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection-root", type=Path, required=True)
    parser.add_argument("--environment-file", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    env = _read_scoped_environment(args.environment_file)
    key = "LAB_ARENA_COLLECTION_TRAINER_PUBLIC_KEY_FILE"
    os.environ[key] = env[key]
    directory = args.collection_root / "poet-training" / "current"
    for output, refreshed in refresh_models(args.collection_root, directory):
        result = {"refreshed": refreshed, "file": str(output)}
        if output.name == "inkling-training.tar.gz":
            result["available"] = output.is_file()
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
