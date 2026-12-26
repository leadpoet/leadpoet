"""Publish private, immutable comparison packs from the existing assigned-job ledger."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager
from functools import lru_cache
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from threading import Event, Lock
import re
import time
from zipfile import BadZipFile, ZipFile

from lab_arena import collection_intake as intake, collection_judge as judge
from lab_arena.collection_pool import POOL_PAYMENT_RULE
from lab_arena.collection_journal import ExportReads, VerifiedObjectCache, ordered_reads
from lab_arena.collection_pointer_reads import pointer_digest
from lab_arena.collection_programs import UnknownSandboxRevision
from lab_arena.collection_training_eligibility import CITATION_REVIEW, CITATION_RULE, citation_desk, reasoning_extraction_exclusion, row_training_exclusion, training_exclusion
from lab_arena.collection_experiment import load_experiment
from lab_arena.collection_experiment_export import write_dataset
from lab_arena.collection_workflow import store_artifact
from scripts.collection_batch import write_exports
from scripts import collection_export_index as export_index
from scripts.collection_review import read_file
from scripts.run_locked_collection import load_batch, verify_live_panel


# Shared by four case proofs and the dedicated S3 client. Roster reads have a separate bound.
EXPORT_READERS = 48
# Roster pages read ahead of manifest checks. The serial two-page reads left one tick
# about 70 seconds for proofs; see test_roster_pages_are_read_ahead_in_order.
ROSTER_PAGES_AHEAD = 6
# A roster page carries at most this many offers, and at most NEW_ROSTER_PAGE whose rows
# are not yet known. Unchanged offers return only their digest; changed ones return
# their rows, so a page never carries more rows than 32 offers.
ROSTER_PAGE = 32
NEW_ROSTER_PAGE = 8
# Digests of the rosters behind the current index, bound to that index and to the
# code that derives members from a roster (see _member_code).
ROSTER_STATE = "roster-digests.json"
ROSTER_STATE_SCHEMA = "collection.export-roster-digests.v1"
MEMBER_ROSTER_FIELDS = frozenset({"state", "job_status", "evidence_sha256"})
_ROSTER_DIGEST = re.compile(r"[0-9a-f]{64}")
# Local, already-released ZIPs only. Keep the original proof deadline and publication reserve.
PAIR_BACKFILL_LIMIT = 256
PAIR_BACKFILL_SECONDS = 1.0
TERMINAL = {"accepted", "failed", "rejected"}
EXPORTABLE = {"settled", "partial_billing_pending"}


class ExportWindowExpired(Exception):
    """Stop the watch tick without being translated into a retryable socket timeout."""


class OfferRows:
    """Read one consistent job/grant roster across the pack's validation and export.

    A roster the database proved unchanged has no rows until a case needs them.
    ``digest`` then identifies the rows behind the current index entry.
    """

    def __init__(self, db, batch, experiment=None, roster=None):
        self.batch = batch
        self.db = db
        self.experiment = experiment
        self.approval = None if experiment else db.rpc("collection_offer_schedule_v1", {"p_offer": batch})
        self.digest = None
        self.changed = False
        self._lock = Lock()
        if roster is None:
            self.rows, self.funding = _read_roster(db, batch)
        else:
            self.digest, content = roster
            self.rows, self.funding = content if content is not None else (None, None)

    def load(self):
        """Read unchanged rows before packing. False means they changed during this tick."""
        with self._lock:
            if self.rows is None and not self.changed:
                page = self.db.rpc("collection_export_rosters_v2", {"p_batches": [self.batch], "p_known": [None]})
                digest, content = _roster_value(self.batch, page.get(self.batch) if isinstance(page, dict) else None, None)
                if digest == self.digest:
                    self.rows, self.funding = content
                else:
                    # The next tick reads the new rows with every other change.
                    self.changed = True
            return not self.changed

    def rpc(self, name, args):
        if args == {"p_offer": self.batch} and name == "collection_offer_schedule_v1":
            return self.approval
        if args == {"p_batch": self.batch}:
            if name == "collection_batch_jobs_v1":
                return self.rows
            if name == "collection_training_consents_v1":
                return self.funding
        return self.db.rpc(name, args)


def _read_roster(db, batch):
    # New and legacy offers also need jobs and grants from one statement snapshot.
    page = db.rpc("collection_export_rosters_v1", {"p_batches": [batch]})
    if not isinstance(page, dict) or set(page) != {batch}:
        raise ValueError("incomplete export roster page")
    return _roster_rows(batch, page[batch])


def _roster_rows(batch, value):
    if (not isinstance(value, dict) or not isinstance(value.get("jobs"), list)
            or not isinstance(value.get("consents"), list)
            or any(row["batch_id"] != batch for row in value["jobs"])):
        raise ValueError("invalid export roster page")
    return value["jobs"], value["consents"]


def _roster_value(batch, value, known):
    """Return (digest, (jobs, consents)), or (digest, None) when it equals ``known``."""
    if not isinstance(value, dict) or not isinstance(value.get("roster_sha256"), str) \
            or not _ROSTER_DIGEST.fullmatch(value["roster_sha256"]):
        raise ValueError("invalid export roster page")
    if set(value) == {"roster_sha256"}:
        if value["roster_sha256"] != known:
            raise ValueError("invalid export roster page")
        return value["roster_sha256"], None
    if set(value) != {"roster_sha256", "jobs", "consents"}:
        raise ValueError("invalid export roster page")
    return value["roster_sha256"], _roster_rows(batch, value)


@lru_cache(maxsize=1)
def _member_code():
    """Members come from this module and the evidence digest. A change to either reads every roster again."""
    return hashlib.sha256(Path(__file__).read_bytes() + b"\0" + Path(judge.__file__).read_bytes()).hexdigest()


def _roster_digests(directory, snapshot):
    """Digests saved with this exact index and member code. Anything else reads every roster again."""
    try:
        state = json.loads(read_file(directory / ROSTER_STATE))
    except (OSError, ValueError):
        return {}
    if not isinstance(state, dict):
        return {}
    rosters = state.get("rosters")
    if (snapshot is None or state.get("schema") != ROSTER_STATE_SCHEMA or state.get("snapshot") != snapshot
            or state.get("code") != _member_code()
            or not isinstance(rosters, dict)
            or not all(isinstance(d, str) and _ROSTER_DIGEST.fullmatch(d) for d in rosters.values())):
        return {}
    return rosters


def _save_roster_digests(directory, snapshot, rosters):
    # Written after the index it describes. A crash in between leaves a digest set for
    # the previous index, which the next tick ignores.
    state = {"schema": ROSTER_STATE_SCHEMA, "snapshot": snapshot, "code": _member_code(), "rosters": rosters}
    with tempfile.NamedTemporaryFile(dir=directory, mode="w", delete=False) as out:
        try:
            json.dump(state, out, sort_keys=True)
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            os.unlink(out.name)
            raise
    os.replace(out.name, directory / ROSTER_STATE)


def _manifest_rosters(manifests, prior_offers, known, db, reads):
    def read_page(paths):
        batches = [p.stem for p in paths if p.stem.startswith("pool-") and p.stem in prior_offers]
        sent = [known.get(batch) for batch in batches]
        page = db.rpc("collection_export_rosters_v2", {"p_batches": batches, "p_known": sent}) if batches else {}
        if not isinstance(page, dict) or set(page) != set(batches):
            raise ValueError("incomplete export roster page")
        rosters = {batch: _roster_value(batch, page[batch], digest) for batch, digest in zip(batches, sent)}
        return [(p, rosters.get(p.stem)) for p in paths]

    def pages():
        page, fresh = [], 0
        for path in manifests:
            page.append(path)
            fresh += path.stem.startswith("pool-") and path.stem in prior_offers and path.stem not in known
            if len(page) == ROSTER_PAGE or fresh == NEW_ROSTER_PAGE:
                yield page
                page, fresh = [], 0
        if page:
            yield page

    # A few pages share the existing read pool and are read ahead while the caller checks
    # earlier manifests. This bounds memory and database concurrency and retains manifest
    # order. New offers still go through normal identity checks first.
    ahead = deque()
    for page in pages():
        ahead.append(reads.submit(read_page, page))
        if len(ahead) >= ROSTER_PAGES_AHEAD:
            yield from ahead.popleft().result()
    while ahead:
        yield from ahead.popleft().result()


def _reason(exc):
    if isinstance(exc, FileNotFoundError) or getattr(exc, "response", {}).get("Error", {}).get(
        "Code"
    ) in {
        "NoSuchKey",
        "NotFound",
        "404",
    }:
        return "missing_artifact"
    if isinstance(exc, (ValueError, KeyError, TypeError)):
        return "unverified_evidence"
    raise exc


def _export_version(raw):
    program = raw.get("program") or {}
    if program.get("sandbox") == "P8" and program.get("source_kind") == "node_student":
        return 4  # Reassess signed P8 memo corrections, including direct grounded writes.
    return 2


def _group_export_version(raw, members):
    # Only marked failed pool groups need the one-time refusal-prefix reassessment.
    if raw.get("payment_rule") == POOL_PAYMENT_RULE and any(m.get("quarantine") for m in members.values()):
        return 5
    return _export_version(raw)


@lru_cache(maxsize=1)
def _reader_tree():
    """Scope row reuse to a single release of the private export reader."""
    root = Path(__file__).resolve().parents[1]
    try:
        subprocess.run(
            ["git", "diff", "--quiet", "HEAD", "--", "lab_arena", "scripts"],
            cwd=root, check=True, stderr=subprocess.DEVNULL,
        )
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD^{tree}"], cwd=root,
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _prior_source_free_rows(stack, directory, previous, members, reader):
    if not reader or previous.get("reader_tree") != reader or not previous.get("file"):
        return None
    reusable = {
        rid for rid in previous.get("released", ())
        if rid in members and members[rid] == previous.get("members", {}).get(rid)
        and members[rid].get("job_status") == "accepted" and members[rid]["state"] == "settled"
    }
    if not reusable:
        return None
    name = previous["dataset_sha256"].removeprefix("sha256:") + ".zip"
    if name != previous["file"] or Path(name).name != name:
        raise ValueError("invalid previous archive path")
    path = directory / name
    if not path.is_file():
        return None
    stream = stack.enter_context(path.open("rb"))
    if hashlib.file_digest(stream, "sha256").hexdigest() != previous["archive_sha256"]:
        # Appending a sibling can still build a fresh archive from original
        # evidence. A damaged local ZIP supplies no rows to that build.
        return None
    archive = stack.enter_context(ZipFile(stream))

    def prior_row(rid):
        if rid in reusable:
            return json.loads(archive.read(f"trajectories/{rid}.jsonl"))
        return None

    return prior_row


@contextmanager
def _checked_archive(path):
    """CRC-check each entry without decompressing the parsed rows twice."""
    try:
        with ZipFile(path) as archive:
            checked = set()

            def read(name):
                # Track entries, not names. A duplicate name can hide a corrupt earlier entry.
                entry = archive.getinfo(name)
                checked.add(entry)
                return archive.read(entry)

            yield archive, read
            for entry in archive.infolist():
                if entry not in checked:
                    with archive.open(entry) as stream:
                        while stream.read(1 << 20):
                            pass
    except BadZipFile as exc:
        raise ValueError("invalid stored private trajectory archive") from exc


def _pack(raw, prompt, source, objects, directory, scenario, members, previous):
    """A missing or unsafe attempt must not hide its independently verified siblings."""
    ready = {rid for rid, row in members.items() if row["state"] in EXPORTABLE}
    held = {}
    result = {"members": members, "held": held, "export_version": _group_export_version(raw, members)}
    if not ready:
        return result
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as td, ExitStack() as stack:
        prior_row = None
        if source.experiment:
            result["reader_tree"] = _reader_tree()
            if previous.get("export_version") == result["export_version"]:
                prior_row = _prior_source_free_rows(stack, directory, previous, members, result["reader_tree"])
        file = Path(td) / "pack.zip"

        def build(ids, output):
            if source.experiment:
                return write_dataset(source.experiment, source, objects, output, full_trajectories=True,
                                     only_jobs=ids, publish=False, prompt=prompt, _prior_source_free_row=prior_row)
            return write_exports(raw, prompt, source, objects, output, only_jobs=ids, publish=False)

        try:
            meta = build(ready, file)
        except Exception as exc:
            reason = _reason(exc)
            if len(ready) == 1:
                held[next(iter(ready))] = reason
                return result
            for index, rid in enumerate(sorted(ready)):
                try:
                    build({rid}, Path(td) / f"check-{index}.zip")
                except Exception as single:
                    held[rid] = _reason(single)
            ready -= held.keys()
            if not ready:
                return result
            meta = build(ready, file)

        target = directory / (meta["dataset_sha256"].removeprefix("sha256:") + ".zip")
        try:
            os.link(file, target)
        except FileExistsError:
            # A repeated build can have different ZIP timestamps. Compare every member.
            with ZipFile(file) as candidate, ZipFile(target) as saved:
                if candidate.namelist() != saved.namelist() or any(
                    candidate.read(name) != saved.read(name) for name in candidate.namelist()
                ):
                    raise ValueError("previous private archive differs from verified rows")
        diagnostic = {}
        export_excluded = {}
        correction = (raw.get("program") or {}).get("collection") == "C4"
        with _checked_archive(target) as (archive, read):
            if json.loads(read("metadata.json")) != meta:
                raise ValueError("invalid stored private trajectory archive")
            if correction:
                case = next(item for item in raw["cases"] if item["scenario_id"] == scenario)
                files = set(archive.namelist())
                result["inkling_pair_runs"] = []
                result["inkling_decision_sha256"] = case["decision_sha256"]
            for rid in sorted(ready):
                row = json.loads(read(f"trajectories/{rid}.jsonl"))
                if row["run_id"] != rid or row["scenario_id"] != scenario:
                    raise ValueError("private archive contains a different assigned run")
                if row.get("capture_hold"):
                    if row["messages"]:
                        raise ValueError("held transcript in private archive")
                    held[rid] = row["capture_hold"]
                    continue
                if reason := row_training_exclusion(row):
                    diagnostic[rid] = reason
                    continue
                if reason := reasoning_extraction_exclusion(row):
                    # Kept and still a correction source or measurement; never a training row.
                    export_excluded[rid] = reason
                if correction and _inkling_repair(rid, case, files, read, row):
                    result["inkling_pair_runs"].append(rid)
        if diagnostic:
            result["diagnostic_runs"] = diagnostic
        if export_excluded:
            result["training_export_exclusions"] = export_excluded
        with target.open("rb") as stream:
            archive_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        if previous.get("dataset_sha256") != meta["dataset_sha256"]:
            if source.experiment:
                # All chunks from this experiment share its frozen, private partition.
                # Re-read the immutable input stored with a released job rather than copying held-out IDs into the ZIP.
                from lab_arena.collection_workflow import read_artifact
                split = read_artifact(objects, source.batch, min(ready - held.keys() or ready), "split",
                                      {"sha256": raw["split_sha256"]}, 128 << 20)
            else:
                split = raw["split_manifest"]
            store_artifact(objects, source.batch, "export", "split", split)
            store_artifact(objects, source.batch, "export", "release", meta)
        result.update(
            file=target.name,
            archive_sha256=archive_hash,
            bytes=target.stat().st_size,
            released=sorted(ready - held.keys()),
            dataset_sha256=meta["dataset_sha256"],
            trajectory_rows=meta["rows"],
            preference_pairs=meta["preference_pairs"],
        )
    return result


def _inkling_repair(rid, case, files, read, row=None):
    """Count reasoning-only exclusions as repairs so we don't buy the same correction twice."""
    from lab_arena.collection_programs import INKLING_STUDENT
    from lab_arena.collection_training_eligibility import EXPORT_EXCLUSION_FIELD, EXPORT_EXCLUSIONS

    path = f"pairs/{rid}.jsonl"
    if path not in files:
        path = f"diagnostics/pairs/{rid}.jsonl"
        trajectory = f"trajectories/{rid}.jsonl"
        if path not in files or trajectory not in files:
            return False
        if row is None:  # Backfilling a previously published archive.
            row = json.loads(read(trajectory))
        if row.get(EXPORT_EXCLUSION_FIELD) not in EXPORT_EXCLUSIONS:
            return False
    pair = json.loads(read(path))
    if pair["run_id"] != rid or pair["scenario_id"] != case["scenario_id"] or pair["source_sha256"] != case["source_sha256"]:
        raise ValueError("archived correction does not bind the frozen mistake")
    return pair["student_model"].lower() == INKLING_STUDENT


def _inkling_pair_runs(archive, group, case):
    files = set(archive.namelist())
    return [
        rid for rid in group.get("released", ())
        if rid not in group.get("diagnostic_runs", {}) and _inkling_repair(rid, case, files, archive.read)
    ]


def _index_inkling_pairs(directory, group, case):
    with (directory / group["file"]).open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != group["archive_sha256"]:
            raise ValueError("correction archive hash mismatch")
        stream.seek(0)
        with ZipFile(stream) as archive:
            return dict(group, inkling_pair_runs=_inkling_pair_runs(archive, group, case),
                        inkling_decision_sha256=case["decision_sha256"])


def _review_citation_pack(directory, case, group):
    """Apply the row-level finding to an unchanged archive without a second provider or DB replay."""
    if not group.get("file") or group.get("label_review") == CITATION_REVIEW:
        return group
    file = directory / group["file"]
    with file.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != group["archive_sha256"]:
            raise ValueError("immutable archive hash mismatch in citation review")
        stream.seek(0)
        diagnostic = {rid: reason for rid, reason in group.get("diagnostic_runs", {}).items()
                      if reason != CITATION_RULE}
        with ZipFile(stream) as archive:
            for rid in group.get("released", ()):
                row = json.loads(archive.read(f"trajectories/{rid}.jsonl"))
                if row["run_id"] != rid or row["scenario_id"] != case:
                    raise ValueError("archived citation review run differs from the registered case")
                if reason := row_training_exclusion(row):
                    diagnostic[rid] = reason
    updated = dict(group, label_review=CITATION_REVIEW)
    if diagnostic:
        updated["diagnostic_runs"] = diagnostic
    else:
        updated.pop("diagnostic_runs", None)
    return updated


def _index_chunks(data):
    """Stream judge._json(data) in offer order, buffering small writes up to one block."""
    if set(data) != {"schema", "offers"} or not isinstance(data["offers"], dict):
        # Older callers may republish a previously stored manifest shape.
        yield judge._json(data).encode()
        return

    offers = data["offers"]
    block = bytearray(b'{"offers":{')
    for index, batch in enumerate(sorted(offers)):
        if index:
            block.extend(b",")
        block.extend(judge._json(batch).encode())
        block.extend(b":")
        groups = judge._json(offers[batch]).encode()
        # Large offers go straight to the writer instead of being copied into the buffer.
        if len(block) + len(groups) >= export_index.CHUNK_BYTES:
            yield block
            yield groups
            block = bytearray()
        else:
            block.extend(groups)
        del groups
    block.extend(b'},"schema":' + judge._json(data["schema"]).encode() + b"}")
    yield block


def _save(directory, data):
    snapshots = directory / "snapshots"
    snapshots.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=directory) as tmp:
        checksum = hashlib.sha256()
        size = 0
        for chunk in _index_chunks(data):
            size += len(chunk)
            if size > export_index.MAX_INDEX_BYTES:
                raise ValueError("private export index exceeds the supported file size")
            checksum.update(chunk)
            tmp.write(chunk)
        tmp.flush()
        os.fsync(tmp.fileno())
        digest = checksum.hexdigest()
        target = snapshots / (digest + ".json")
        try:
            os.link(tmp.name, target)
        except FileExistsError:
            if not export_index.matches_index_file(target, tmp):
                raise ValueError("private snapshot manifest hash changed")
            # An older index published again is current from now on.
            os.utime(target)
    # The current pointer is published only after all referenced files and the manifest exist.
    with tempfile.NamedTemporaryFile(dir=directory, mode="w", delete=False) as pointer:
        json.dump({"snapshot": digest}, pointer)
        pointer.flush()
        os.fsync(pointer.fileno())
    os.replace(pointer.name, directory / "current.json")
    return digest


def _partial_pointer(objects, key):
    # The exporter will isolate an oversized or malformed artifact to its row.
    return pointer_digest(objects, key)


def _retry_need(batch, rid, member, hold, *, native):
    """True or False when no read decides, else the prefix whose split pointers decide."""
    unsealed = member["job_status"] == "failed" and not member.get("interruption")
    if not unsealed and (not hold or (hold == "quarantine" and member.get("quarantine"))):
        return False
    if native and hold == "missing_verified_split" and member["job_status"] == "failed":
        return f"collection/{batch}/{rid}/saved/"
    return True


def _split_ready(objects, prefix):
    # The private partial exporter needs both saved partition pointers.
    # Their arrival warrants a full replay, which still authenticates each.
    return all(_partial_pointer(objects, prefix + name) is not None
               for name in ("split.json", "split-stamp.json"))


def _any_retry(objects, needs):
    """The members' retry checks in order, stopping at the first that allows a retry."""
    return any(_split_ready(objects, need) if isinstance(need, str) else need for need in needs)


def _verified_groups(work, build, sources, deadline):
    """Share the existing reader pool. The caller advances the index in proof order."""
    paired = deadline is not None and len(work) > 2
    stopped = Event()

    def before_read():
        if stopped.is_set() or time.monotonic() >= deadline:
            raise ExportWindowExpired("private case proof stopped at its deadline")

    completed = False
    previous_seconds = None
    # Proofs mostly wait on S3. Two kept the exporter's one core about half busy
    # (Dec 11 benchmark: 4.2-5.5 runs/s); four share the same readers at about
    # 85% CPU (6.8 runs/s) and publish byte-identical archives.
    width = 1 if not paired else 4 if sources.width >= 4 else 2
    with ThreadPoolExecutor(max_workers=width) as proofs:
        try:
            offset = 0
            while offset < len(work):
                started = time.monotonic()
                if deadline is not None and previous_seconds is not None and deadline - started <= previous_seconds + 1:
                    return
                # Time the first real case before admitting any second proof.
                count = width if completed else 1
                group = work[offset:offset + count]
                offset += len(group)
                if len(group) == 1:
                    # Retain the existing single-case signal and full read budget.
                    item = group[0]
                    yield item, build(item, sources)
                else:
                    futures = []
                    for item in group:
                        # Each verifier gets its own manifest cache and a share of the same object readers.
                        reader = ExportReads(sources.objects, sources.executor, sources.width // len(group),
                                             overlap_receipts=sources.overlap_receipts, before_read=before_read,
                                             cache=sources.cache)
                        futures.append(proofs.submit(build, item, reader))
                    for item, future in zip(group, futures):
                        yield item, future.result()
                        completed = True
                completed = True
                previous_seconds = time.monotonic() - started
        except ExportWindowExpired:
            if not completed:
                raise
        finally:
            # No more original reads start after the proof alarm or an error.
            # Running bounded reads finish before the single writer publishes.
            stopped.set()


def _needs_billing_recheck(previous, members):
    """A late bill can invalidate an archive that also contains unchanged paid rows."""
    if previous.get("billing_recheck"):
        return True
    before = previous.get("members", {})
    released = previous.get("released", ())
    return any(
        before.get(rid, {}).get("state") == "partial_billing_pending"
        and members.get(rid, {}).get("state") == "settled"
        for rid in released
    ) and any(
        members.get(rid, {}).get("job_status") == "accepted" and members[rid] == before.get(rid)
        for rid in released
    )


def _failed_runs(data, prior):
    """Pair each failed job with its prior evidence without indexing every successful job."""
    if data.rows is None:
        for group in prior.values():
            for rid, member in group["members"].items():
                if member["job_status"] == "failed":
                    yield rid, member
        return

    for job in data.rows:
        if job["status"] == "failed":
            rid = job["job_id"]
            group = prior.get(job["scenario_id"], {})
            yield rid, group.get("members", {}).get(rid, {})


def _refresh_members(members, pointers):
    """Reuse verified members until an independent pointer or the member shape changes."""
    current = members
    for rid, prior in members.items():
        updates = pointers.get(rid)
        if updates is None and prior.keys() == MEMBER_ROSTER_FIELDS:
            continue
        # The roster digest authenticates only these fields. Discard obsolete
        # fields and rebuild pointer evidence from this tick's verified reads.
        member = {field: prior[field] for field in MEMBER_ROSTER_FIELDS}
        if updates:
            member.update(updates)
        if member != prior:
            if current is members:
                current = members.copy()
            current[rid] = member
    return current


def _members_by_case(data, prior, pointers):
    if data.rows is None:
        # The database proved this batch unchanged. An empty group has no
        # registered work and must still fail the caller's disappearance check.
        return {case: _refresh_members(group["members"], pointers)
                for case, group in prior.items() if group["members"]}

    funding = data.funding or ()
    grants = {r["job_id"]: r for r in funding}
    if len(grants) != len(funding):
        raise ValueError("duplicate original funding grant")
    by_case = defaultdict(dict)
    for job in data.rows:
        rid = job["job_id"]
        auth = grants.pop(rid, None)
        members = by_case[job["scenario_id"]]
        if not auth:
            raise ValueError("job funding changed while preparing export")
        status = job["status"]
        state = status
        if status in TERMINAL:
            if not auth["unresolved"]:
                state = "settled"
            elif data.experiment and status == "failed":
                state = "partial_billing_pending"
            else:
                state = "billing_pending"
        members[rid] = {
            "state": state,
            "job_status": status,
            "evidence_sha256": judge.digest([job, auth]),
            **pointers.get(rid, {}),
        }
    if grants:
        raise ValueError("job funding without a registered job")
    return by_case


def observe(private_root, directory, db, objects, previous=None, *, max_groups=3, deadline=None, begin_publication=None,
            pointer_reads=None):
    """One bounded watcher tick. Backfills and holds use the same public batch exporter.

    ``pointer_reads(keys, fallback)``, when given, returns ``_partial_pointer`` for
    each key in order (see lab_arena.collection_pointer_reads).
    """
    intake.register_signatures()
    directory.mkdir(mode=0o700, exist_ok=True, parents=True)
    with (directory / ".lock").open("a") as lock, ThreadPoolExecutor(max_workers=EXPORT_READERS) as reads:
        fcntl.flock(lock, fcntl.LOCK_EX)
        objects = ExportReads(objects, reads, EXPORT_READERS, overlap_receipts=True,
                              cache=VerifiedObjectCache.open(directory.parent / "export-object-cache"))
        current = directory / "current.json"
        old_digest = None
        old = {}
        if current.exists():
            old_digest = json.loads(read_file(current))["snapshot"]
            if not intake.SHA.fullmatch("sha256:" + old_digest):
                raise ValueError("invalid private snapshot identifier")
            contents = export_index.read_index_bytes(directory / "snapshots" / (old_digest + ".json"))
            if hashlib.sha256(contents).hexdigest() != old_digest:
                raise ValueError("private export index changed")
            # Snapshot retention reads an index's time as when it was last current.
            os.utime(directory / "snapshots" / (old_digest + ".json"))
            old = json.loads(contents)["offers"]
            del contents
        known = _roster_digests(directory, old_digest)
        prompt = json.loads(read_file(private_root / "prompt.json"))
        # Every manifest binds this one prompt. Hash it once per tick, not twice per manifest.
        prompt_digest = judge.digest(prompt)
        paid = private_root / "paid"
        legacy = paid / "batch.json"
        manifests = ([legacy] if legacy.is_file() else []) + sorted(
            path for path in (paid / "offers").glob("*.json") if path.name.startswith(("dv-", "pool-"))
        )
        inputs = {}
        work = []
        offers = {}
        awaiting_reader = 0
        awaiting_jobs = 0
        from lead_order_vault import icp_fit
        from lab_arena import collection_email_rl, collection_gtm_workflows, collection_icp_fit, collection_p_panel_spec, collection_ranked_spec, collection_scorecard
        for path, roster in _manifest_rosters(manifests, old, known, db, reads):
            raw = json.loads(read_file(path))
            if raw.get("schema") == collection_ranked_spec.SCHEMA:
                if path.stem != collection_ranked_spec.load(raw).batch_id:
                    raise ValueError("ranked evaluation file differs from its batch identity")
                continue
            if raw.get("schema") in (icp_fit.SCHEMA, collection_icp_fit.FRONTIER_SCHEMA, collection_gtm_workflows.SCHEMA,
                                     collection_p_panel_spec.SCHEMA, collection_email_rl.SCHEMA,
                                     collection_scorecard.SCHEMA):
                # Verify the frozen identity before excluding evaluation evidence.
                verified_eval = load_experiment(raw, prompt, prompt_digest=prompt_digest)
                if path.stem != verified_eval.batch_id:
                    raise ValueError("evaluation file differs from its batch identity")
                continue
            try:
                experiment = (load_experiment(raw, prompt, for_archive=True, prompt_digest=prompt_digest)
                              if raw.get("payment_rule") == POOL_PAYMENT_RULE else None)
            except UnknownSandboxRevision:
                # A rolling release may stage the next catalog before this reader updates.
                # Its ledger stays authoritative until a compatible reader verifies the pack.
                batch = path.stem
                if (
                    batch in old
                    or not batch.startswith("pool-")
                    or not intake.SHA.fullmatch("sha256:" + batch.removeprefix("pool-"))
                ):
                    raise
                program = raw["program"]
                registered = db.rpc("collection_registered_sandbox_v1", {"p_family": program["sandbox"]})
                if registered != {"kind": "train", "registry_sha256": program["registry_sha256"]}:
                    raise
                rows = db.rpc("collection_batch_jobs_v1", {"p_batch": batch})
                if not isinstance(rows, list) or any(row["batch_id"] != batch for row in rows):
                    raise
                awaiting_reader += 1
                awaiting_jobs += len(rows)
                continue
            batch = experiment.batch_id if experiment else load_batch(raw, prompt).batch_id
            if path != legacy and path.stem != batch:
                raise ValueError("paid manifest name differs from its contents")
            if batch in inputs:
                continue
            data = OfferRows(db, batch, experiment, roster)
            if not experiment and not data.approval:
                if data.rows or batch in old:
                    raise ValueError("missing historical export approval")
                continue  # A measured offer may be installed before staging.
            if not experiment:
                verify_live_panel(raw, load_batch(raw, prompt), data.approval["pilot_evidence"])
            inputs[batch] = (raw, data)

        # Interrupted jobs are spread across many sparse batches. Feed all of
        # their absent pointers through the same readers once per tick.
        def threaded_pointers(keys):
            return list(ordered_reads(objects, lambda key: _partial_pointer(objects, key), keys))

        # These pointers are write-once. Every writer creates them with an S3
        # If-None-Match condition, the bucket is versioned under Object Lock, and
        # the collection role cannot delete. A pointer this verified index already
        # holds is therefore final. Only an absent pointer can still appear, for
        # example a provider callback that quarantines a run after it failed, so
        # every absent or unreadable pointer is read again on each tick.
        pointers = defaultdict(lambda: defaultdict(dict))
        paths = []
        for batch, (_, data) in inputs.items():
            if not data.experiment:
                continue
            for rid, member in _failed_runs(data, old.get(batch, {})):
                for name, path in (("interruption", "interruption.json"), ("quarantine", "saved/quarantine.json")):
                    digest = member.get(name) if member.get("job_status") == "failed" else None
                    if isinstance(digest, str) and intake.SHA.fullmatch("sha256:" + digest):
                        pointers[batch][rid][name] = digest
                    else:
                        paths.append((batch, rid, name, path))
        keys = [f"collection/{batch}/{rid}/{path}" for batch, rid, _, path in paths]
        # The client CPU of each read, not S3, bounds this step. Worker processes
        # read the same keys with the same result (lab_arena.collection_pointer_reads).
        digests = pointer_reads(keys, threaded_pointers) if pointer_reads is not None else threaded_pointers(keys)
        if len(digests) != len(paths):
            raise ValueError("incomplete failed-run pointer reads")
        for (batch, rid, name, _), digest in zip(paths, digests):
            pointers[batch][rid][name] = digest
        split_checks = []

        for batch, (raw, data) in inputs.items():
            experiment = data.experiment
            prior = old[batch] if data.rows is None else old.get(batch, {})
            by_case = _members_by_case(data, prior, pointers.get(batch, {}))
            groups = offers[batch] = {}
            # A surviving scenario can still lose one attempt. Digest matches
            # reuse the full prior membership, so check only freshly read IDs.
            if any(case not in by_case or (data.rows is not None and not group["members"].keys() <= by_case[case].keys())
                   for case, group in prior.items()):
                raise ValueError("previously registered work disappeared")
            for case, members in sorted(by_case.items()):
                version = _group_export_version(raw, members)
                prior_group = prior.get(case, {})
                same_members = members == prior_group.get("members")
                same = same_members and prior_group.get("export_version") == version
                exists = (
                    not prior_group.get("file") or (directory / batch / prior_group["file"]).is_file()
                )
                if same and exists and not prior_group.get("queued"):
                    groups[case] = prior_group
                else:
                    # A change to a queued attempt cannot invalidate its published siblings.
                    # Check all prior released or held members, including billing evidence.
                    before = prior_group.get("members", {})
                    published = set(prior_group.get("released", ())) | set(prior_group.get("held", {}))
                    # An older index without the failed row's pointer fingerprints
                    # cannot prove it is still safe. Rebuild before linking that ZIP.
                    kept = exists and all(i in before and members.get(i) == before[i] for i in published)
                    eligible = {rid for rid, member in members.items() if member["state"] in EXPORTABLE}
                    if kept and prior_group.get("export_version") == version and eligible == published:
                        # Every exportable row has already been checked. A running sibling
                        # may change its receipts every tick without adding a training row.
                        groups[case] = {**prior_group, "members": members}
                        groups[case].pop("queued", None)
                    else:
                        groups[case] = {**(prior_group if kept else {}), "members": members, "queued": True}
                if groups[case].get("queued"):
                    # A verified archive is already available during a format upgrade.
                    # New funded work comes first; the regular retry pass backfills old packs.
                    was_checked = prior_group.get("file") or (version == 5 and prior_group.get("held"))
                    # A prior tick can save a growing roster before it publishes its ZIP.
                    # An unchanged roster can therefore still contain new paid output.
                    upgrade_only = same_members and exists and was_checked and not same and eligible <= published
                    priority = 1 if upgrade_only else 0
                    if version == 4 and prior_group.get("export_version") != version:
                        priority = -1  # Newly usable signed student corrections precede ordinary backfill.
                    if _needs_billing_recheck(prior_group, members):
                        # Rebuild with the original evidence. A deferred tick can
                        # retain this priority without linking the stale ZIP.
                        groups[case]["billing_recheck"] = True
                        priority = -2
                    work.append((priority, batch, case))
                else:
                    held = prior_group.get("held", {})
                    needs = [_retry_need(batch, rid, member, held.get(rid), native=experiment is not None)
                             for rid, member in members.items()]
                    needs = [need for need in needs if need]
                    if needs and needs[0] is True:
                        work.append((1, batch, case))
                    elif needs:
                        split_checks.append((batch, case, needs))
        # A held split retry waits on two saved pointers. Check each group's members in
        # order on the shared readers instead of one group after another. The order of
        # work is decided by its sort below, not by when a group was found.
        ready = list(ordered_reads(objects, lambda check: _any_retry(objects, check[2]), split_checks))
        if len(ready) != len(split_checks):
            raise ValueError("incomplete held split pointer reads")
        work.extend((1, batch, case) for (batch, case, _), retry in zip(split_checks, ready) if retry)
        withdrawn = sorted(set(old) - set(offers))
        if withdrawn:
            # An operator can withdraw a staged pool offer before any job runs. Its index
            # entry has no groups, so it can leave the index once the database also
            # shows no job. Any other missing manifest still stops publication.
            if any(old[batch] or not batch.startswith("pool-") for batch in withdrawn):
                raise ValueError("a historical paid export manifest is missing")
            for i in range(0, len(withdrawn), 8):
                page = withdrawn[i:i + 8]
                rosters = db.rpc("collection_export_rosters_v1", {"p_batches": page})
                if (not isinstance(rosters, dict) or set(rosters) != set(page)
                        or any(not isinstance(r, dict) or r.get("jobs") for r in rosters.values())):
                    raise ValueError("a historical paid export manifest is missing")

        cursor = (previous or {}).get("last_group", "")
        pass_number = (previous or {}).get("pass", 0) + 1
        # Retries and new releases each resume where their own scan stopped.
        # An unrelated retry or an urgent student pack must not rewind the paid backlog.
        positions = {name: (previous or {}).get("group_positions", {}).get(name, cursor)
                     for name in ("new", "retry")}

        def order(item):
            priority, batch, case = item
            bucket = "retry" if priority == 1 else "new"
            rank = int(priority <= 0) if pass_number % 4 == 0 else priority
            return rank, priority != -2, batch + "/" + case <= positions[bucket], batch, case

        work.sort(key=order)
        def build(item, sources):
            _, batch, case = item
            raw, data = inputs[batch]
            if not data.load():
                return None  # Its rows changed after this tick's check. The next tick reads them.
            return _pack(raw, prompt, data, sources, directory / batch, case,
                         offers[batch][case]["members"], old.get(batch, {}).get(case, {}))

        with closing(_verified_groups(work[:max_groups], build, objects, deadline)) as verified:
            for (priority, batch, case), packed in verified:
                if packed is None:
                    continue
                offers[batch][case] = packed
                cursor = batch + "/" + case
                if priority >= 0:
                    positions["retry" if priority == 1 else "new"] = cursor

        if begin_publication is not None:
            begin_publication()

        # Apply a retrospective quality finding to the new index immediately.
        # Existing content-addressed archives remain valid original evidence.
        for batch, groups in offers.items():
            manifest_program = inputs[batch][0].get("program")
            for case, group in groups.items():
                reason = training_exclusion(manifest_program, case)
                if reason:
                    groups[case] = dict(group, training_exclusion=reason)
                elif citation_desk(manifest_program):
                    groups[case] = _review_citation_pack(directory / batch, case, group)
        # Bound historical archive reads per pass. New releases are indexed in _pack.
        backfill_until = None
        mistakes = set()
        unchecked = 0
        reads = 0
        for batch, groups in offers.items():
            raw = inputs[batch][0]
            if (raw.get("program") or {}).get("collection") != "C4":
                continue
            cases = {case["scenario_id"]: case for case in raw["cases"]}
            for sid, group in groups.items():
                if not group.get("file") or group.get("training_exclusion"):
                    continue
                if "inkling_pair_runs" not in group:
                    if backfill_until is None:
                        backfill_until = time.monotonic() + PAIR_BACKFILL_SECONDS
                        if deadline is not None:
                            backfill_until = min(backfill_until, deadline)
                    if reads >= PAIR_BACKFILL_LIMIT or time.monotonic() >= backfill_until:
                        unchecked += 1
                        continue
                    group = groups[sid] = _index_inkling_pairs(directory / batch, group, cases[sid])
                    reads += 1
                eligible_runs = set(group["released"]) - set(group.get("diagnostic_runs", {}))
                if eligible_runs.intersection(group["inkling_pair_runs"]):
                    mistakes.add(cases[sid]["decision_sha256"])
        manifest = {"schema": "collection.private-export-index.v1", "offers": offers}
        digest = _save(directory, manifest) if offers != old or old_digest is None else old_digest
        rosters = {batch: data.digest for batch, (_, data) in inputs.items() if data.digest}
        if digest != old_digest or rosters != known:
            _save_roster_digests(directory, digest, rosters)
        counts = Counter()
        for groups in offers.values():
            for group in groups.values():
                counts["registered"] += len(group["members"])
                released = len(group.get("released", ()))
                counts["released"] += released
                diagnostic = released if group.get("training_exclusion") else len(group.get("diagnostic_runs", {}))
                if diagnostic:
                    counts["diagnostic_released"] += diagnostic
                counts["held"] += len(group.get("held", {}))
                counts["pending"] += (
                    len(group["members"]) - len(group.get("released", ())) - len(group.get("held", {}))
                )
        if awaiting_reader:
            counts["awaiting_registry_reader"] = awaiting_reader
            counts["awaiting_registry_jobs"] = awaiting_jobs
        return {"snapshot": digest, "last_group": cursor, "group_positions": positions, "pass": pass_number,
                "distinct_usable_inkling_mistakes": len(mistakes),
                "correction_archives_unchecked": unchecked, **counts}
