"""Refresh the private trainer download from one export snapshot and the admitted node bundles."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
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
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import tarfile
import zlib

from lab_arena.collection_node_runs import SignedBundle
from scripts import freeze_sales_sandbox as training
from scripts.collection_review import MAX_PRIVATE_FILE_BYTES, open_bounded_file, read_file
from scripts.lab_arena_restart_claim_guard import _read_scoped_environment

QWEN_DOWNLOAD = "qwen-training.tar.gz"
INKLING_DOWNLOAD = "inkling-training.tar.gz"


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
        if not any(
            isinstance(arm, dict) and str(arm.get("model", "")).lower() == canonical
            for arm in raw.get("arms", ())
        ):
            continue
        # An offer identifies candidates. Only the released, hash-checked row
        # establishes which student and checkpoint actually ran.
        for row, _, _ in training.packs_from_index(exports_dir, {"offers": {batch: cases}}):
            experiment = row.get("experiment") or {}
            if (
                not row.get("capture_hold")
                and experiment.get("program") == raw["program"]
                and experiment.get("role") == "student"
                and row["model"].lower() == canonical
                and training.is_hosted_quantized_student(
                    row["model"], row.get("model_revision"), row.get("provider_route")
                )
            ):
                return True
    return False


def _summary(manifest, identity, pair):
    if (
        manifest["snapshot"] != identity["snapshot"]
        or manifest["student_model"] != identity["model"].lower()
        or manifest["matched_controls"]["A13"] != pair
        or set(manifest["arm_counts"]) != set(training.ARM_ORDER)
        or set(manifest["subnet_arm_counts"]) != set(training.SUBNET_ARM_ORDER)
        or set(manifest["controls"]) != set(training.MATCHED_ARMS)
    ):
        raise ValueError("comparison inputs differ")
    counts = {**manifest["arm_counts"], **manifest["subnet_arm_counts"]}
    return {"counts": counts, "controls": manifest["controls"]}


def _arm_files(summary, primary=None):
    """Share all but the matched recipes across comparisons, including their counts."""
    counts = summary["counts"]
    for arm in training.ALL_ARM_ORDER:
        entry = counts[arm]
        if primary is not None and arm not in training.MATCHED_ARMS:
            if entry != primary["counts"][arm]:
                raise ValueError("shared training recipe or example count differs")
            continue
        yield arm + ".jsonl", arm, {}, entry["examples"]
        if arm in training.MATCHED_ARMS:
            yield arm + "-control.jsonl", arm, {"control": True}, summary["controls"][arm]["examples"]
        if "with_short_reasoning" in entry:
            yield arm + "-short.jsonl", arm, {"keep_short_reasoning": True}, entry["with_short_reasoning"]["examples"]


def _matches_rows(stream, checksum, examples):
    """The writer terminates every JSON record with a newline, including the last one."""
    digest = sha256()
    count = 0
    last = b"\n"
    while block := stream.read(1 << 20):
        digest.update(block)
        count += block.count(b"\n")
        last = block[-1:]
    return type(examples) is int and count == examples and last == b"\n" and digest.hexdigest() == checksum


def _inventory(identity, summaries):
    manifests, rows = {}, {}
    primary = None
    for pair in identity["comparisons"]:
        label = "-".join(pair)
        summary = summaries[label]
        manifests[label + "/manifest.json"] = (pair, summary)
        for name, _, _, count in _arm_files(summary, primary):
            rows[label + "/" + name] = count
        if primary is None:
            primary = summary
    if len(summaries) != len(manifests):
        raise ValueError("unexpected training comparison")
    return manifests, rows


def _check_header(member):
    if (not member or member.name != "delivery.json" or not member.isfile()
            or not 0 < member.size <= 4 << 20):
        raise ValueError("invalid training download header")


def _download_snapshot(path):
    # The writer emits a plain tar header first. Reject unexpected metadata and
    # check the length before reading even the first member of a multi-GB archive.
    with open_bounded_file(path, maximum=sys.maxsize) as (stream, _), gzip.GzipFile(fileobj=stream) as raw:
        member = tarfile.TarInfo.frombuf(raw.read(tarfile.BLOCKSIZE), "utf-8", "strict")
        _check_header(member)
        data = raw.read(member.size)
    if len(data) != member.size:
        raise ValueError("short training download header")
    digest = json.loads(data)["inputs"]["snapshot"]
    if not isinstance(digest, str) or not training.INPUT_SHA.fullmatch(digest):
        raise ValueError("invalid training snapshot")
    return digest


def current_directory(root):
    return Path(root) / "poet-training" / "current"


def published_snapshots(root):
    """Read the two atomic publications, including a previous build left by a failed refresh."""
    directory = current_directory(root)
    snapshots = set()
    for name in (QWEN_DOWNLOAD, INKLING_DOWNLOAD):
        try:
            snapshots.add(_download_snapshot(directory / name))
        except FileNotFoundError:
            continue  # A student may not yet have a published download.
        except (OSError, EOFError, zlib.error, tarfile.TarError, ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"cannot read {name} snapshot") from exc
    return snapshots


def current_download(path, identity):
    if not path.is_file():
        return False
    try:
        # GzipFile already buffers decompressed data. Read each member fully in order
        # so tar never has to seek backwards and replay the gzip stream.
        with gzip.open(path, "rb") as compressed, tarfile.open(fileobj=compressed, mode="r:") as archive:
            member = archive.next()
            _check_header(member)
            header = json.load(archive.extractfile(member))
            if not isinstance(header, dict) or header.get("inputs") != identity:
                return False
            files = header["files"]
            if not isinstance(files, dict) or header["source_sha256"] != files["sources.zip"]:
                return False
            # Check the summaries against the embedded manifests in the same
            # streaming pass. A file missing from both tar and header still matters.
            manifests, rows = _inventory(identity, header["comparisons"])
            if files.keys() != {"sources.zip", "case-map.jsonl", *manifests, *rows}:
                return False
            remaining = files.copy()
            while remaining:
                member = archive.next()
                if not member or not member.isfile() or member.name not in remaining:
                    return False
                with archive.extractfile(member) as stream:
                    expected = remaining.pop(member.name)
                    if member.name in rows:
                        if not _matches_rows(stream, expected, rows[member.name]):
                            return False
                        continue
                    if member.name not in manifests:
                        if file_digest(stream, "sha256").hexdigest() != expected:
                            return False
                        continue
                    if member.size > MAX_PRIVATE_FILE_BYTES:
                        return False
                    data = stream.read()
                    if sha256(data).hexdigest() != expected:
                        return False
                    manifest = json.loads(data)
                    if (manifest["source_sha256"] != files["sources.zip"]
                            or manifest["case_map_sha256"] != files["case-map.jsonl"]):
                        return False
                    pair, summary = manifests[member.name]
                    if summary != _summary(manifest, identity, pair):
                        return False
            # Only zero padding and the two tar end blocks may follow the last payload.
            # Reading to EOF also checks the gzip footer.
            padding = 0
            while chunk := compressed.read(1 << 20):
                if chunk.strip(b"\0"):
                    return False
                padding += len(chunk)
            return padding >= 2 * tarfile.BLOCKSIZE
    except (tarfile.TarError, gzip.BadGzipFile, zlib.error, EOFError, KeyError, TypeError, ValueError):
        return False


@contextmanager
def publication_lock(directory):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (directory / ".training-refresh.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def refresh(root, output, *, student_model=training.STUDENT):
    with publication_lock(output.parent):
        return _write_download(root, output, student_model, None)


def refresh_models(root, directory, *, snapshot=None):
    """Pin both downloads to one export, even if the exporter advances mid-build."""
    with publication_lock(directory):
        if snapshot is None:
            snapshot = json.loads(read_file(root / "watch" / "exports" / "current.json"))["snapshot"]
        qwen = directory / QWEN_DOWNLOAD
        inkling = directory / INKLING_DOWNLOAD

        # Validating two current multi-GB downloads can itself be expensive.
        # Join both checks before forking. An error in one cannot block its sibling.
        with ThreadPoolExecutor(2) as checks:
            first = checks.submit(_plan_download, root, qwen, training.STUDENT, snapshot)
            second = checks.submit(_plan_download, root, inkling, training.INKLING_STUDENT, snapshot)

        # Finish any valid rebuild before propagating a sibling's error in delivery order.
        plans = [check.result() for check in (first, second) if check.exception() is None]
        pending = [plan for plan in plans if plan is not None]
        if len(pending) < 2:
            for plan in pending:
                plan.publish()
            yield qwen, first.result() is not None
            yield inkling, second.result() is not None
            return

        qwen_plan, inkling_plan = pending
        with TemporaryDirectory(dir=directory) as temp:
            paid = training.prepare_export(qwen_plan.exports, snapshot, Path(temp) / "paid.zip")
            # Fork after closing the shared ZIP. Passing the indexes at worker
            # initialization keeps them off the queue and preserves the SHA-256 state.
            with ProcessPoolExecutor(
                1, mp_context=multiprocessing.get_context("fork"), initializer=_inherit_export, initargs=(paid,)
            ) as child:
                inkling_result = child.submit(_publish_inkling, inkling_plan)
                yield qwen, qwen_plan.publish(paid)
                yield inkling, inkling_result.result()


# Set only in the one-shot forked worker. The parent always passes its copy explicitly.
_worker_export: training.PreparedExport


def _inherit_export(paid):
    global _worker_export
    _worker_export = paid


def _publish_inkling(plan):
    return plan.publish(_worker_export)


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
    for name, arm, options, _ in arms:
        path = temp / (label + "-" + name)
        _, checksum = frozen.materialize(arm, path, **options)
        files[label + "/" + name] = _Payload(path, checksum)
    return files


def _render_comparisons(bundle, temp, identity):
    """Build each manifest and the payload list in the trainer's established order."""
    files = {}
    metadata = {}
    primary = None
    with training.open_bundle(bundle) as frozen:
        for i, pair in enumerate(identity["comparisons"]):
            comparison = frozen.comparison(i)
            manifest = comparison.manifest
            label = "-".join(pair)
            metadata[label] = _summary(manifest, identity, pair)
            files[label + "/manifest.json"] = _Payload(
                comparison.directory / "manifest.json", comparison.manifest_sha256
            )
            if not i:
                files["sources.zip"] = _Payload(bundle / "sources.zip", manifest["source_sha256"])
                files["case-map.jsonl"] = _Payload(bundle / "case-map.jsonl", manifest["case_map_sha256"])
            arms = _arm_files(metadata[label], primary)
            files.update(_render_arms(comparison, temp, label, arms))
            if not i:
                primary = metadata[label]
    return files, metadata


# The two model builds package concurrently on the collection runner.
# Each tar copy uses 1 MiB chunks. Bound both CPU and buffered results.
_GZIP_WORKERS = 3
_COPY_BYTES = 1 << 20


def _deflate_block(data):
    """Produce a byte-aligned, non-final DEFLATE block with no history dependency."""
    compressor = zlib.compressobj(level=1, wbits=-zlib.MAX_WBITS)
    return compressor.compress(data) + compressor.flush(zlib.Z_SYNC_FLUSH)


class _GzipWriter:
    """Compress tar writes in parallel and emit one standard gzip member in order."""

    def __init__(self, stream, workers):
        self.stream = stream
        self.workers = workers
        self.pending = deque()
        self.crc = self.size = 0
        # RFC 1952 header, DEFLATE, no filename or timestamp, fast compression.
        stream.write(b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x04\xff")

    def tell(self):
        return self.size

    def write(self, data):
        if len(self.pending) >= 2 * _GZIP_WORKERS:
            self._drain_one()
        self.pending.append(self.workers.submit(_deflate_block, data))
        self.crc = zlib.crc32(data, self.crc)
        self.size += len(data)
        return len(data)

    def _drain_one(self):
        self.stream.write(self.pending.popleft().result())

    def finish(self):
        while self.pending:
            self._drain_one()
        # End the single DEFLATE stream, then record the CRC and size modulo 4 GiB.
        self.stream.write(zlib.compress(b"", wbits=-zlib.MAX_WBITS))
        self.stream.write(struct.pack("<II", self.crc, self.size & 0xffffffff))


@contextmanager
def _training_archive(path):
    with path.open("xb") as stream, ThreadPoolExecutor(_GZIP_WORKERS) as workers:
        writer = _GzipWriter(stream, workers)
        with tarfile.open(path, "w", fileobj=writer, copybufsize=_COPY_BYTES) as archive:
            yield archive
        writer.finish()


def _publish_download(output, temp, identity, files, metadata):
    """Write the header first, then verify every payload in the same pass that packages it."""
    sums = {name: payload.checksum for name, payload in files.items()}
    delivery = dict(inputs=identity, source_sha256=sums["sources.zip"], comparisons=metadata, files=sums)
    header = training.encoded(delivery)
    staged = temp / "ready.tar.gz"
    with _training_archive(staged) as archive:
        archive.addfile(_private_member("delivery.json", len(header)), BytesIO(header))
        for name, payload in files.items():
            payload.add_to(archive, name)
    # Keep the previous download available until the new one is complete.
    staged.chmod(0o600)
    os.replace(staged, output)


@dataclass(frozen=True)
class _Download:
    output: Path
    identity: dict
    exports: Path
    nodes: list[SignedBundle]
    restatements: list[SignedBundle]
    agent: Path
    poet: Path

    def publish(self, paid=None):
        identity = self.identity
        with TemporaryDirectory(dir=self.output.parent) as td:
            temp = Path(td)
            bundle = temp / "freeze"
            nodes, restated = training.signed_inputs(self.nodes, self.restatements, self.agent, self.poet)
            (first, second), *additional = identity["comparisons"]
            training.freeze(
                self.exports, bundle, snapshot=identity["snapshot"], student_model=identity["model"],
                node_rows=nodes, restated=restated, prepared_export=paid,
                variant_family=first, second_family=second, additional_comparisons=additional,
            )
            files, metadata = _render_comparisons(bundle, temp, identity)
            _publish_download(self.output, temp, identity, files, metadata)
            return True


def _write_download(root, output, student_model, snapshot):
    plan = _plan_download(root, output, student_model, snapshot)
    return plan.publish() if plan else False


def _plan_download(root, output, student_model, snapshot):
    paid = root / "pilot" / "paid"
    if student_model not in (training.STUDENT, training.INKLING_STUDENT):
        raise ValueError("unapproved student delivery model")
    exports = root / "watch" / "exports"
    key = os.environ.get("LAB_ARENA_COLLECTION_TRAINER_PUBLIC_KEY_FILE")
    found = signed_student_inputs(paid / "node-bundles", "nodes.json", key, student_model)
    optional_hosted = student_model == training.INKLING_STUDENT and not found
    if snapshot is None:
        if optional_hosted and not (exports / "current.json").is_file():
            return None
        snapshot = json.loads(read_file(exports / "current.json"))["snapshot"]
    if optional_hosted and not hosted_student_released(paid / "offers", exports, snapshot, student_model):
        return None
    restatements = signed_student_inputs(paid / "restatement-bundles", "restatements.json", key, student_model)
    nodes = [SignedBundle(path, address) for address, path in found.items()]
    restated = [SignedBundle(path, address) for address, path in restatements.items()]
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
        return None
    return _Download(output, identity, exports, nodes, restated, agent, poet)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection-root", type=Path, required=True)
    parser.add_argument("--environment-file", type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    env = _read_scoped_environment(args.environment_file)
    publish_downloads(args.collection_root, env)


def publish_downloads(root, env, *, snapshot=None):
    key = "LAB_ARENA_COLLECTION_TRAINER_PUBLIC_KEY_FILE"
    os.environ[key] = env[key]
    directory = current_directory(root)
    for output, refreshed in refresh_models(root, directory, snapshot=snapshot):
        result = {"refreshed": refreshed, "file": str(output)}
        if output.name == INKLING_DOWNLOAD:
            result["available"] = output.is_file()
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
