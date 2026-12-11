import json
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
        "model": "qwen/model", "agent_revision": pool.PUBLIC_COMPANY_AGENT_REV,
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

    def export(batch, database, objects, output):
        job = batch.removeprefix("pool-")
        if job in broken:
            raise ValueError("research manifest differs from funded outcome")
        made.append(job)
        status = "code_rejected" if job.startswith("neg") else "accepted"
        with ZipFile(output, "x") as z:
            z.writestr("metadata.json", json.dumps({
                "run_id": job, "batch_id": batch, "training_status": status, "rows": 3,
                "agent_revision": "c" * 40, "cost_microusd": 1, "price_microusd": 2}))
            z.writestr("negative.jsonl" if status == "code_rejected" else "positive.jsonl", "{}\n")
        output.chmod(0o600)
        return {}

    monkeypatch.setattr(exports, "export_research_job", export)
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
    assert tick() == {"skipped": "checked recently", "positive": 1, "negative": 1}
    assert db.calls == 3
    clock.sleep(300)
    assert tick()["exported"] == [] and db.calls == 4
    assert exports.tick(tmp_path, db, env, budget=14, clock=clock.sleep(300) or clock) == {
        "skipped": "no time left in this tick"}


def test_an_export_that_overruns_its_budget_backs_off_and_leaves_nothing_published(tmp_path, monkeypatch):
    import time

    monkeypatch.setattr("lab_arena.service.S3ObjectStore", lambda *a, **k: None)

    def slow(batch, database, objects, output):
        output.write_bytes(b"partial")  # A half-written private archive in staging.
        time.sleep(5)

    monkeypatch.setattr(exports, "export_research_job", slow)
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
    monkeypatch.setattr(exports, "export_research_job", lambda *a: (_ for _ in ()).throw(ValueError("x")))
    exports.sweep(tmp_path, Roster([entry("pos1", "accepted")]), None, clock=clock)
    assert list((research / "staging").iterdir()) == []
    assert sorted(p.name for p in research.iterdir()) == [".lock", "index.json", "positive", "staging"]
