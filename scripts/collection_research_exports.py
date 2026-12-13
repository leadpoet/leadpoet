"""Export every finished, labelled live research job into the research training datasets.

Each job is exported once and never rewritten, from its own frozen record: the database job,
the manifest it points to, the license whose hash is in the captured evidence, and the miners'
signed grants. Today's agent pin plays no part, so agent upgrades never strand a job.

Natively accepted trajectories go to <collection>/poet-training/research/positive/, natively
rejected ones (code_rejected) to .../negative/, and index.json lists both. Runs without a
training label (failed or incomplete) have no example to export and are not listed.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import tempfile
import time
from zipfile import ZipFile

from lab_arena.collection_pool import LIVE_RESEARCH_GRANT_HASHES
from lab_arena.collection_research_pool import export_research_job

INDEX_SCHEMA = "collection.research-training-index.v1"
DATASETS = {"accepted": "positive", "code_rejected": "negative"}
MEMBERS = {"positive": "positive.jsonl", "negative": "negative.jsonl"}
RETRY_SECONDS = 900


def _read_index(path):
    if not path.exists():
        return {"schema": INDEX_SCHEMA, "jobs": {}, "errors": {}}
    index = json.loads(path.read_bytes())
    if index.get("schema") != INDEX_SCHEMA or not isinstance(index.get("jobs"), dict):
        raise ValueError("research training index differs from its schema")
    index.setdefault("errors", {})
    return index


def _write_index(path, index):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=".index-", delete=False) as stream:
        try:
            json.dump(index, stream, sort_keys=True, indent=1)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            os.unlink(stream.name)
            raise
    os.replace(stream.name, path)


def _export(root, entry, database, objects):
    dataset = DATASETS[entry["training_status"]]
    final = root / dataset / f"{entry['job_id']}.zip"
    final.parent.mkdir(mode=0o700, exist_ok=True)
    if not final.exists():
        # Verified in full and written privately (0600) outside the datasets, then linked into place.
        staged = root / "staging" / final.name
        export_research_job(entry["batch_id"], database, objects, staged)
        os.link(staged, final)
        staged.unlink()
    # An archive already in place (a crash before the index was written) is checked, not rebuilt.
    with final.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    with ZipFile(final) as archive:
        metadata = json.loads(archive.read("metadata.json"))
        members = set(archive.namelist())
    if (
        metadata["run_id"] != entry["job_id"]
        or metadata["batch_id"] != entry["batch_id"]
        or metadata["training_status"] != entry["training_status"]
        or metadata.get("agent_revision") != entry["harness_commit"]
        or MEMBERS[dataset] not in members
        or MEMBERS["negative" if dataset == "positive" else "positive"] in members
    ):
        raise ValueError("exported research archive differs from its job")
    return {
        "batch_id": entry["batch_id"],
        "training_status": metadata["training_status"],
        "dataset": dataset,
        "file": f"{dataset}/{final.name}",
        "archive_sha256": digest,
        "rows": metadata["rows"],
        "agent_revision": metadata["agent_revision"],
        "cost_microusd": metadata["cost_microusd"],
        "price_microusd": metadata["price_microusd"],
        "finished_at": entry["finished_at"],
        "exported_at": datetime.now(timezone.utc).isoformat(),
    }


def _dataset_counts(index):
    counts = Counter(record["dataset"] for record in index["jobs"].values())
    return {"positive": counts["positive"], "negative": counts["negative"]}


def _recent_summary(index, every, clock):
    if index.get("ready") or "checked_at" not in index or clock() - index["checked_at"] >= every:
        return None
    return {"skipped": "checked recently", **_dataset_counts(index)}


def sweep(collection_root, database, objects, *, limit=1, clock=time.time, every=None):
    """Export up to `limit` new jobs; a job that fails waits RETRY_SECONDS before its next try."""
    root = Path(collection_root) / "poet-training" / "research"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"skipped": "another research export is running"}
        index_path = root / "index.json"
        index = _read_index(index_path)
        # Decide from the same locked index we will update. Manual sweeps always run.
        if every is not None:
            recent = _recent_summary(index, every, clock)
            if recent is not None:
                return recent
        # Only an interrupted export (killed or timed out) leaves anything here; it was never published.
        shutil.rmtree(root / "staging", ignore_errors=True)
        (root / "staging").mkdir(mode=0o700)
        roster = database.rpc("collection_research_export_jobs_v1",
                              {"p_terms": sorted(LIVE_RESEARCH_GRANT_HASHES)})

        def ready(entry):
            last = index["errors"].get(entry["job_id"])
            return entry["job_id"] not in index["jobs"] and not (last and clock() - last["at"] < RETRY_SECONDS)

        exported, failed = [], {}
        for entry in roster:
            job = entry["job_id"]
            if not ready(entry):
                continue
            if len(exported) + len(failed) >= limit:
                break
            # Recorded first, so an attempt the service kills still waits out its back-off.
            index["errors"][job] = {"at": int(clock()), "error": "Interrupted", "detail": "export did not finish"}
            _write_index(index_path, index)
            try:
                if callable(objects):  # The watch opens its object store only for a job to export.
                    objects = objects()
                record = _export(root, entry, database, objects)
            except Exception as exc:  # Recorded per job; one bad job never blocks the others.
                index["errors"][job] = {"at": int(clock()), "error": type(exc).__name__, "detail": str(exc)[:200]}
                failed[job] = type(exc).__name__
            else:
                index["jobs"][job] = record
                index["errors"].pop(job, None)
                exported.append(job)
            index["observed_at"] = datetime.now(timezone.utc).isoformat()
            _write_index(index_path, index)
        datasets = _dataset_counts(index)
        index["checked_at"] = int(clock())
        index["pending"] = sum(1 for e in roster if e["job_id"] not in index["jobs"])
        index["ready"] = sum(1 for e in roster if ready(e))
        _write_index(index_path, index)
        return {"listed": len(roster), "exported": exported, "failed": failed,
                **datasets, "pending": index["pending"], "ready": index["ready"]}


class ExportBudgetExpired(Exception):
    pass


def tick(collection_root, database, env, *, budget, every=300, clock=time.time):
    """The watch's step: at most one export within `budget` seconds. The roster is read every `every`
    seconds, or on the next tick while a job is ready; a job in its back-off waits for the periodic read."""
    from lab_arena.service import S3ObjectStore

    if budget < 15:
        # Keep the read-only path for short ticks without touching staging or taking a lock.
        path = Path(collection_root) / "poet-training" / "research" / "index.json"
        return _recent_summary(_read_index(path), every, clock) or {"skipped": "no time left in this tick"}

    def expired(*_):
        raise ExportBudgetExpired("research export exceeded its time budget")

    prior = signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, budget)
        objects = lambda: S3ObjectStore(env["LAB_ARENA_BUCKET"], prefix=env.get("LAB_ARENA_OBJECT_PREFIX", ""))
        return sweep(collection_root, database, objects, limit=1, clock=clock, every=every)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, prior)


def main(argv=None):
    from lab_arena.service import S3ObjectStore
    from lab_arena.store import PostgrestTransport
    from scripts.lab_arena_restart_claim_guard import _read_scoped_environment

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection-root", type=Path, required=True)
    parser.add_argument("--environment-file", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args(argv)
    os.umask(0o077)
    env = _read_scoped_environment(args.environment_file)
    db = PostgrestTransport(env["LAB_ARENA_SUPABASE_URL"], service_key=env["LAB_ARENA_SERVICE_KEY"])
    objects = S3ObjectStore(env["LAB_ARENA_BUCKET"], prefix=env.get("LAB_ARENA_OBJECT_PREFIX", ""))
    print(json.dumps(sweep(args.collection_root, db, objects, limit=args.limit), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
