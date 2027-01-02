import fcntl
import json
import os
import threading
from contextlib import contextmanager
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from lab_arena import collection_research_pool as pool
from scripts import collection_research_exports as exports


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class Intake:
    """Room appears on attempt `free_on`; records every preview and claim."""

    def __init__(self, free_on):
        self.free_on, self.previews, self.claims = free_on, 0, []

    def claim_research_pool(self, spec, revision, *, expected_model="*"):
        assert revision == pool.PUBLIC_COMPANY_AGENT_REV
        if expected_model is None:
            self.previews += 1
            return {"model": spec.raw["model"]} if self.previews >= self.free_on else None
        self.claims.append(expected_model)
        return {"job_id": "job", "model": expected_model}


def research_spec():
    return SimpleNamespace(raw={
        "model": "qwen/model", "budget_microusd": 200_000, "agent_revision": pool.PUBLIC_COMPANY_AGENT_REV,
        "payer_selection": pool.INDEPENDENT_PAYERS, "required_research_tariff": pool.PLAIN_HTML_TARIFF,
    })


def test_research_claim_waits_for_room_with_one_price_read_and_no_gap():
    clock, intake, reads, refreshed = Clock(), Intake(free_on=4), [], []
    table = {"qwen/model": 1}

    def prices(model):
        reads.append(model)
        return table

    job, pricing = pool.claim_research_job(intake, research_spec(), prices, wait_seconds=60,
                                           refresh=lambda: refreshed.append(clock()), clock=clock, sleep=clock.sleep)
    assert job == {"job_id": "job", "model": "qwen/model"} and pricing is table
    # Three refused previews created nothing; the fourth preview and its claim ran back to back.
    assert intake.previews == 4 and intake.claims == ["qwen/model"]
    assert reads == ["qwen/model"] and len(refreshed) == 3 and clock() == 1012


def test_research_claim_gives_up_at_its_deadline_and_never_claims_without_room():
    clock, intake = Clock(), Intake(free_on=10**9)
    job, pricing = pool.claim_research_job(intake, research_spec(), lambda m: {m: 1}, wait_seconds=10,
                                           clock=clock, sleep=clock.sleep)
    assert (job, pricing) == (None, None) and intake.previews == 3 and intake.claims == []
    once = Intake(free_on=10**9)
    assert pool.claim_research_job(once, research_spec(), lambda m: {m: 1}, clock=clock, sleep=clock.sleep) == (None, None)
    assert once.previews == 1  # The default is the old single attempt.


def test_research_claim_rereads_a_price_older_than_ten_minutes():
    clock, intake, reads = Clock(), Intake(free_on=200), []
    job, _ = pool.claim_research_job(intake, research_spec(), lambda m: reads.append(m) or {m: len(reads)},
                                     wait_seconds=1800, clock=clock, sleep=clock.sleep)
    assert job is not None and len(reads) == 2  # Read at 0 s and again at 600 s, not per attempt.


class Hold:
    """The standing admission queues: records each held span, or refuses while a lane is inside."""

    def __init__(self, clock, busy=False):
        self.clock, self.busy, self.tries, self.spans, self.active = clock, busy, 0, [], False

    @contextmanager
    def __call__(self):
        self.tries += 1
        if self.busy:
            raise self.busy("standing claim-admission queue")
        self.active, started = True, self.clock()
        try:
            yield
        finally:
            self.active = False
            self.spans.append((started, self.clock()))


class HeldRoomIntake(Intake):
    """Standing lanes refill freed room at once; it stays free only while they are held."""

    def __init__(self, hold, free_after):
        super().__init__(free_on=None)
        self.hold, self.free_after, self.held = hold, free_after, 0

    def claim_research_pool(self, spec, revision, *, expected_model="*"):
        if expected_model is None:
            self.previews += 1
            self.held += self.hold.active
            return {"model": spec.raw["model"]} if self.hold.active and self.held >= self.free_after else None
        assert self.hold.active  # The claim runs inside the hold, right after its preview.
        return super().claim_research_pool(spec, revision, expected_model=expected_model)


def test_research_claim_holds_standing_admission_only_until_it_claims():
    clock = Clock()
    hold = Hold(clock)
    intake = HeldRoomIntake(hold, free_after=2)
    job, _ = pool.claim_research_job(intake, research_spec(), lambda m: {m: 1}, wait_seconds=1800,
                                     hold=hold, clock=clock, sleep=clock.sleep)
    # One unheld attempt, then one hold: released as soon as the claim lands, 8 s later.
    assert job == {"job_id": "job", "model": "qwen/model"} and intake.claims == ["qwen/model"]
    assert hold.spans == [(1000, 1008)] and not hold.active and intake.previews == 3


def test_research_claim_holds_at_most_twice_with_a_gap_and_waits_unheld_after():
    clock = Clock()
    hold = Hold(clock)
    intake = HeldRoomIntake(hold, free_after=10**9)
    assert pool.claim_research_job(intake, research_spec(), lambda m: {m: 1}, wait_seconds=1800,
                                   hold=hold, clock=clock, sleep=clock.sleep) == (None, None)
    assert hold.spans == [(1000, 1120), (1180, 1300)] and intake.claims == []
    assert intake.previews == 1 + 1800 // pool.CLAIM_RETRY_SECONDS and clock() == 2800
    # A lane inside a queue, or a missing or unreadable directory: the claim keeps waiting unheld.
    for error in (TimeoutError, FileNotFoundError, PermissionError):
        clock, busy = Clock(), Hold(Clock(), busy=error)
        unheld = Intake(free_on=30)
        job, _ = pool.claim_research_job(unheld, research_spec(), lambda m: {m: 1}, wait_seconds=1800,
                                         hold=busy, clock=clock, sleep=clock.sleep)
        assert job is not None and busy.tries == 2 and busy.spans == []


def test_research_claim_holds_only_while_the_epoch_room_is_below_its_budget():
    def run(readings):
        clock = Clock()
        hold = Hold(clock)
        intake = HeldRoomIntake(hold, free_after=10**9)
        reads = iter(readings)

        def room():
            value = next(reads, readings[-1])
            if isinstance(value, Exception):
                raise value
            return value

        pool.claim_research_job(intake, research_spec(), lambda m: {m: 1}, wait_seconds=600,
                                hold=hold, room=room, clock=clock, sleep=clock.sleep)
        return hold.spans

    # Enough room, an epoch that is not current (None), or an unreadable room: refused for
    # another reason, so standing claims are never paused.
    assert run([200_000]) == [] and run([None]) == [] and run([ConnectionError()]) == []
    # Short room: held. Once room is plentiful, the second hold is not taken.
    assert run([199_999, 10**6]) == [(1000, 1120)]
    assert run([0]) == [(1000, 1120), (1180, 1300)]


def test_an_error_during_a_held_attempt_releases_the_hold():
    clock = Clock()
    hold = Hold(clock)

    class Failing(HeldRoomIntake):
        def claim_research_pool(self, spec, revision, *, expected_model="*"):
            if self.hold.active:
                raise ConnectionError("gateway database unavailable")
            return super().claim_research_pool(spec, revision, expected_model=expected_model)

    with pytest.raises(ConnectionError):
        pool.claim_research_job(Failing(hold, free_after=1), research_spec(), lambda m: {m: 1},
                                wait_seconds=600, hold=hold, clock=clock, sleep=clock.sleep)
    assert not hold.active and hold.spans == [(1000, 1004)]


def test_hold_takes_every_standing_admission_queue_or_none(tmp_path):
    from scripts.prepare_collection_experiment import (
        hold_standing_admission, lock_pool_admission, standing_admission_queues)

    for shard in range(4):
        with lock_pool_admission(tmp_path, shard=shard, lanes=128):
            pass
    (tmp_path / ".claim-preview").mkdir()
    queues = [".claim-admission", ".claim-admission-1", ".claim-admission-2", ".claim-admission-3"]
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".claim-admission")) == queues

    def free(name):
        fd = os.open(tmp_path / name, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            return False
        finally:
            os.close(fd)

    with hold_standing_admission(tmp_path) as held:
        assert held == 4 and not any(free(q) for q in queues) and free(".claim-preview")
    assert all(free(q) for q in queues)
    # A lane inside one queue: the hold gives up after its timeout and keeps none of the others.
    with lock_pool_admission(tmp_path, shard=2, lanes=128):
        with pytest.raises(TimeoutError):
            with hold_standing_admission(tmp_path, timeout=0.3):
                pass
        assert free(".claim-admission") and free(".claim-admission-1") and free(".claim-admission-3")
    # Once that lane's claim is done, the whole set is taken.
    lane = lock_pool_admission(tmp_path, shard=2, lanes=128)
    lane.__enter__()
    threading.Timer(0.3, lane.__exit__, (None, None, None)).start()
    with hold_standing_admission(tmp_path, timeout=5) as held:
        assert held == 4 and not any(free(q) for q in queues)
    assert all(free(q) for q in queues)
    with pytest.raises(FileNotFoundError):
        with hold_standing_admission(tmp_path / ".claim-preview"):
            pass
    with pytest.raises(FileNotFoundError):
        standing_admission_queues(tmp_path / "missing")
    (tmp_path / ".claim-admission-3").chmod(0)
    try:
        if os.geteuid() != 0:
            with pytest.raises(PermissionError):
                standing_admission_queues(tmp_path)
    finally:
        (tmp_path / ".claim-admission-3").chmod(0o700)


def test_new_runs_need_todays_agent_but_export_keeps_the_frozen_one(monkeypatch):
    raw = research_spec().raw
    monkeypatch.setattr(pool, "PUBLIC_COMPANY_AGENT_REV", "f" * 40)
    with pytest.raises(ValueError, match="unapproved research agent"):
        pool.research_agent_revision(raw)
    assert pool.research_agent_revision(raw, historical=True) == raw["agent_revision"]
    for bad in ("main", "F" * 40, None):
        with pytest.raises(ValueError, match="unapproved research agent"):
            pool.research_agent_revision({**raw, "agent_revision": bad}, historical=True)
    with pytest.raises(ValueError, match="unapproved research agent"):
        pool.research_agent_revision({**raw, "payer_selection": None}, historical=True)


class Roster:
    def __init__(self, entries):
        self.entries, self.calls = entries, 0

    def rpc(self, function, params):
        assert function == "collection_research_export_jobs_v1"
        assert params == {"p_terms": sorted(exports.LIVE_RESEARCH_GRANT_HASHES)}
        self.calls += 1
        return self.entries


def entry(job, status):
    return {"batch_id": "pool-" + job, "job_id": job, "harness_commit": "c" * 40,
            "training_status": status, "finished_at": "2026-12-11T09:00:00+00:00"}


@pytest.fixture
def fake_export(monkeypatch):
    made, broken = [], set()

    def write(batch, database, objects, write_member, *, pack=None):
        job = batch.removeprefix("pool-")
        if job in broken:
            raise ValueError("research manifest differs from funded outcome")
        status = "code_rejected" if job.startswith("neg") else "accepted"
        metadata = {
            "run_id": job, "batch_id": batch, "training_status": status, "rows": 3,
            "source_manifest_sha256": "sha256:" + "d" * 64, "grant_sha256": "sha256:" + "e" * 64,
            "agent_revision": "c" * 40, "cost_microusd": 1, "price_microusd": 2}
        write_member("metadata.json", json.dumps(metadata))
        row = json.dumps({"run_id": job, "source_manifest_sha256": metadata["source_manifest_sha256"]})
        write_member("negative.jsonl" if status == "code_rejected" else "positive.jsonl", (row + "\n") * 3)
        write_member("provenance.json", json.dumps({
            "schema": "collection.research-index.v1", "complete": True,
            "grant_sha256": metadata["grant_sha256"], "event_hashes": ["sha256:" + "f" * 64]}))
        return metadata

    publish = pool.export_research_job

    def export(batch, database, objects, output):
        result = publish(batch, database, objects, output)
        made.append(result["run_id"])
        return result

    monkeypatch.setattr(pool, "write_verified_research_job", write)
    monkeypatch.setattr(pool, "export_research_job", export)
    return SimpleNamespace(made=made, broken=broken)


def test_sweep_files_each_labelled_job_once_into_its_dataset(tmp_path, fake_export):
    clock = Clock()
    db = Roster([entry("pos1", "accepted"), entry("neg1", "code_rejected"), entry("bad1", "accepted")])
    fake_export.broken.add("bad1")
    first = exports.sweep(tmp_path, db, None, limit=1, clock=clock)
    assert first["exported"] == ["pos1"] and first["pending"] == 2
    second = exports.sweep(tmp_path, db, None, limit=5, clock=clock)
    assert second["exported"] == ["neg1"] and second["failed"] == {"bad1": "ValueError"}
    research = tmp_path / "poet-training" / "research"
    index = json.loads((research / "index.json").read_text())
    assert {j: (r["dataset"], r["file"]) for j, r in index["jobs"].items()} == {
        "pos1": ("positive", "positive/pos1.zip"), "neg1": ("negative", "negative/neg1.zip")}
    assert index["errors"]["bad1"]["detail"] == "research manifest differs from funded outcome"
    assert (research / "positive" / "pos1.zip").stat().st_mode & 0o077 == 0
    # A failed job waits out its back-off, then is tried again; exported jobs are never redone.
    clock.sleep(exports.RETRY_SECONDS - 1)
    assert exports.sweep(tmp_path, db, None, limit=5, clock=clock)["failed"] == {}
    fake_export.broken.clear()
    clock.sleep(1)
    assert exports.sweep(tmp_path, db, None, limit=5, clock=clock)["exported"] == ["bad1"]
    assert fake_export.made == ["pos1", "neg1", "bad1"]


def test_sweep_indexes_an_archive_left_by_a_crash_and_refuses_a_mislabelled_one(tmp_path, fake_export):
    db = Roster([entry("pos1", "accepted")])
    exports.sweep(tmp_path, db, None)
    research = tmp_path / "poet-training" / "research"
    (research / "index.json").unlink()  # Crash after the archive was linked, before the index.
    assert exports.sweep(tmp_path, db, None)["exported"] == ["pos1"] and fake_export.made == ["pos1"]
    (research / "index.json").unlink()
    mislabelled = Roster([entry("pos1", "code_rejected")])
    (research / "negative").mkdir(exist_ok=True)
    (research / "positive" / "pos1.zip").rename(research / "negative" / "pos1.zip")
    assert exports.sweep(tmp_path, mislabelled, None)["failed"] == {"pos1": "ValueError"}


@pytest.mark.parametrize("damage", ["crc", "row_count", "row_identity", "missing_provenance", "grant", "incomplete",
                                     "changed_content", "extra_member"])
def test_corrupt_unindexed_archive_is_preserved_but_never_certified(tmp_path, fake_export, damage):
    db = Roster([entry("pos1", "accepted")])
    exports.sweep(tmp_path, db, None)
    root = tmp_path / "poet-training" / "research"
    path = root / "positive/pos1.zip"
    (root / "index.json").unlink()
    if damage == "crc":
        with ZipFile(path) as archive:
            info = archive.getinfo("provenance.json")
        data = bytearray(path.read_bytes())
        start = info.header_offset + 30 + len(info.filename) + len(info.extra)
        data[start + info.compress_size // 2] ^= 1
        path.write_bytes(data)
    else:
        with ZipFile(path) as archive:
            files = {name: archive.read(name) for name in archive.namelist()}
        if damage == "row_count":
            files["positive.jsonl"] = files["positive.jsonl"].splitlines(keepends=True)[0]
        elif damage == "row_identity":
            files["positive.jsonl"] = files["positive.jsonl"].replace(b"pos1", b"other")
        elif damage == "changed_content":
            files["positive.jsonl"] = files["positive.jsonl"].replace(b'{', b'{"changed": true, ')
        elif damage == "extra_member":
            files["unverified.json"] = b"{}"
        elif damage == "grant":
            files["provenance.json"] = files["provenance.json"].replace(b"e" * 64, b"b" * 64)
        elif damage == "incomplete":
            files["provenance.json"] = files["provenance.json"].replace(b"true", b"false")
        else:
            del files["provenance.json"]
        with ZipFile(path, "w") as archive:
            for name, content in files.items():
                archive.writestr(name, content)
    original = path.read_bytes()
    outcome = exports.sweep(tmp_path, db, None)
    assert not outcome["exported"] and "pos1" in outcome["failed"]
    assert not json.loads((root / "index.json").read_bytes())["jobs"]
    assert path.read_bytes() == original and fake_export.made == ["pos1"]


def test_wrong_label_is_rejected_before_linking_a_training_file(tmp_path, fake_export):
    outcome = exports.sweep(tmp_path, Roster([entry("pos1", "code_rejected")]), None)
    assert outcome["failed"] == {"pos1": "ValueError"}
    root = tmp_path / "poet-training" / "research"
    assert not (root / "negative/pos1.zip").exists()


def test_watch_tick_reads_the_roster_only_when_due_or_ready(tmp_path, fake_export, monkeypatch):
    monkeypatch.setattr("lab_arena.service.S3ObjectStore", lambda *a, **k: None)
    clock, env = Clock(), {"LAB_ARENA_BUCKET": "bucket"}
    db = Roster([entry("pos1", "accepted"), entry("neg1", "code_rejected"), entry("bad1", "accepted")])
    fake_export.broken.add("bad1")
    tick = lambda: exports.tick(tmp_path, db, env, budget=60, clock=clock)
    assert tick()["exported"] == ["pos1"]
    assert tick()["exported"] == ["neg1"]  # Ready: next tick.
    assert tick()["failed"] == {"bad1": "ValueError"}
    # A job in its back-off does not make every tick read the roster.
    assert tick() == {"skipped": "checked recently", "positive": 1, "negative": 1, "unresolved": 1}
    assert exports.tick(tmp_path, db, env, budget=14, clock=clock) == {
        "skipped": "checked recently", "positive": 1, "negative": 1, "unresolved": 1}
    assert db.calls == 3
    clock.sleep(300)
    assert tick()["exported"] == [] and db.calls == 4
    assert exports.tick(tmp_path, db, env, budget=14, clock=clock.sleep(300) or clock) == {
        "skipped": "no time left in this tick"}


def test_watch_checks_and_exports_from_one_locked_index_read(tmp_path, fake_export, monkeypatch):
    monkeypatch.setattr("lab_arena.service.S3ObjectStore", lambda *a, **k: None)
    db = Roster([entry("pos1", "accepted"), entry("pos2", "accepted")])
    exports.sweep(tmp_path, db, None)
    reads = []
    read_index = exports._read_index

    def read(path):
        reads.append(path)
        return read_index(path)

    monkeypatch.setattr(exports, "_read_index", read)
    result = exports.tick(tmp_path, db, {"LAB_ARENA_BUCKET": "b"}, budget=60)
    assert result["exported"] == ["pos2"] and result["positive"] == 2
    assert len(reads) == 1


def test_an_export_that_overruns_its_budget_backs_off_and_leaves_nothing_published(tmp_path, monkeypatch):
    import time

    monkeypatch.setattr("lab_arena.service.S3ObjectStore", lambda *a, **k: None)

    def slow(batch, database, objects, output):
        output.write_bytes(b"partial")  # A half-written private archive in staging.
        time.sleep(5)

    monkeypatch.setattr(pool, "export_research_job", slow)
    clock = Clock()
    result = exports.tick(tmp_path, Roster([entry("pos1", "accepted")]), {"LAB_ARENA_BUCKET": "b"}, budget=0.2, clock=clock)
    # A budget under 15 s skips; run the sweep itself under a short alarm instead.
    assert result == {"skipped": "no time left in this tick"}
    import signal

    def expired(*_):
        raise exports.ExportBudgetExpired("over budget")

    prior = signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, 0.2)
        result = exports.sweep(tmp_path, Roster([entry("pos1", "accepted")]), None, clock=clock)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, prior)
    assert result["failed"] == {"pos1": "ExportBudgetExpired"} and result["ready"] == 0
    research = tmp_path / "poet-training" / "research"
    assert not (research / "positive").exists() or not any((research / "positive").iterdir())
    # The next sweep clears what the interrupted attempt staged.
    clock.sleep(exports.RETRY_SECONDS)
    monkeypatch.setattr(pool, "export_research_job", lambda *a: (_ for _ in ()).throw(ValueError("x")))
    exports.sweep(tmp_path, Roster([entry("pos1", "accepted")]), None, clock=clock)
    assert list((research / "staging").iterdir()) == []
    assert sorted(p.name for p in research.iterdir()) == [".lock", "index.json", "positive", "staging"]


def test_compact_research_checkpoint_preserves_fields_and_survives_write_failure(tmp_path):
    path = tmp_path / "index.json"
    index = {"schema": exports.INDEX_SCHEMA, "errors": {"failed": {"detail": "broken\nfile"}},
             "jobs": {f'run-{i}': {"dataset": "positive", "file": 'é"\\.zip'} for i in range(15)},
             "ready": 0, "extra": {"kept": True}}
    expected = json.dumps(index, sort_keys=True, separators=(",", ":")).encode()
    exports._write_index(path, index)
    assert path.read_bytes() == expected
    assert exports._read_index(path) == index
    index["jobs"]["z"] = {"bad": object()}
    with pytest.raises(TypeError):
        exports._write_index(path, index)
    assert path.read_bytes() == expected
    assert list(tmp_path.iterdir()) == [path]
