"""Serialize only the existing DB admission, never the funded execution."""
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, Lock
from types import SimpleNamespace
from pathlib import Path
import json
import os
import time

import pytest

from lab_arena.collection_governor import GovernedIntake
from scripts.prepare_collection_experiment import lock_pool_admission
from scripts.run_locked_collection import LaneDraining

MODEL = 'qwen/qwen3.8-27b'


def intake(tmp_path, rpc, *, epoch=lambda: 201, before=None):
    obj = GovernedIntake(SimpleNamespace(rpc=rpc), None, 201, {MODEL:'reviewed/route'}, epoch,
        admission_lock=lambda: lock_pool_admission(tmp_path), before_claim=before)
    obj._rpc = rpc
    return obj


def lease(obj, name='one', expected=MODEL):
    from lab_arena.collection_pool import POOL_TERMS_HASH
    return obj._lease('original-token', expected, terms_hash=POOL_TERMS_HASH, batch='pool-'+'a'*64, models=[MODEL], job=name)


def test_claims_use_one_connection_while_model_work_remains_parallel(tmp_path):
    guard=Lock(); active=0; peak=0; finished=[]; barrier=Barrier(4)
    def rpc(name, **args):
        nonlocal active,peak
        with guard:active+=1;peak=max(peak,active)
        time.sleep(.02)
        with guard:active-=1
        return {'job_id':args['job']}
    def worker(i):
        job=lease(intake(tmp_path,rpc),str(i))
        assert job['lease_token']=='original-token'
        barrier.wait(timeout=3)  # Execution is outside the admission lock.
        finished.append(job['job_id'])
    with ThreadPoolExecutor(4)as workers:list(workers.map(worker,range(4)))
    assert peak==1 and sorted(finished)==['0','1','2','3']


def test_waiting_actual_claim_rechecks_epoch_and_does_not_mark_dispatch(tmp_path):
    current=[201]; started=Event(); calls=[]
    obj=intake(tmp_path,lambda *a,**k:calls.append(k),epoch=lambda:current[0],before=lambda:calls.append('dispatch'))
    def queued():started.set();return lease(obj)
    with ThreadPoolExecutor(1)as workers:
        with lock_pool_admission(tmp_path):
            future=workers.submit(queued);assert started.wait(1)
            current[0]=202
        assert future.result(timeout=2) is None
    assert calls==[]


def test_waiting_claim_rechecks_drain_and_preview_does_not_mark_paid_work(tmp_path):
    drain=[False]; calls=[]
    def before():
        if drain[0]:raise LaneDraining()
        calls.append('dispatch')
    obj=intake(tmp_path,lambda *a,**k:calls.append(k) or {'model':MODEL},before=before)
    assert lease(obj,expected=None)=={'model':MODEL}
    assert 'dispatch' not in calls
    calls.clear()
    with ThreadPoolExecutor(1)as workers:
        with lock_pool_admission(tmp_path):
            future=workers.submit(lease,obj);drain[0]=True
        with pytest.raises(LaneDraining):future.result(timeout=2)
    assert calls==[]


@pytest.mark.parametrize("broken_output", [False, True])
def test_failed_rpc_releases_host_lock_without_retrying_the_request(tmp_path, monkeypatch, broken_output):
    if broken_output:
        from lab_arena import collection_governor as governor

        def unavailable(_):
            raise BrokenPipeError()

        monkeypatch.setattr(governor, "sys", SimpleNamespace(stderr=SimpleNamespace(write=unavailable)))
    calls=[]
    def fail(*a,**k):calls.append(k);raise RuntimeError('original ambiguous response')
    with pytest.raises(RuntimeError,match='original ambiguous'):
        lease(intake(tmp_path,fail))
    assert len(calls)==1
    assert lease(intake(tmp_path,lambda *a,**k:{'job_id':'later'}))['job_id']=='later'


def test_admission_timings_separate_wait_finality_and_dispatch(tmp_path, monkeypatch, capsys):
    from lab_arena import collection_governor as governor

    clock = iter([0, 11, 20, 32, 133])
    monkeypatch.setattr(governor, "time", SimpleNamespace(monotonic_ns=lambda: next(clock) * 1_000_000))
    obj = intake(tmp_path, lambda *a, **kw: {"job_id": "private"})
    lease(obj, expected=None)
    assert capsys.readouterr().err == ""
    assert lease(obj)["lease_token"] == "original-token"
    assert json.loads(capsys.readouterr().err) == {
        "event": "collection_funded_admission", "queue_ms": 11, "finality_ms": 9, "rpc_ms": 101,
    }


def _process_claim(directory, barrier, result):
    from scripts.run_locked_collection import _init_collection_process
    _init_collection_process()
    directory=Path(directory)
    def rpc(name, **params):
        marker=directory/'one-database-claim'
        fd=os.open(marker,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
        try:time.sleep(.05)
        finally:os.close(fd);marker.unlink()
        return {'job_id':str(os.getpid())}
    job=lease(intake(directory,rpc))
    barrier.wait(timeout=15)
    result.put(job['job_id'])


def test_spawned_workers_queue_admission_but_execute_together(tmp_path):
    from multiprocessing import get_context
    ctx=get_context('spawn');barrier=ctx.Barrier(4);result=ctx.Queue()
    workers=[ctx.Process(target=_process_claim,args=(str(tmp_path),barrier,result))for _ in range(4)]
    try:
        for process in workers:process.start()
        values=[result.get(timeout=20)for _ in workers]
        for process in workers:process.join(timeout=10)
        assert len(set(values))==4 and all(p.exitcode==0 for p in workers)
    finally:
        for process in workers:
            if process.is_alive():process.terminate();process.join(timeout=5)
        result.close();result.join_thread()

def test_queued_claim_leaves_verified_correction_publication_available(tmp_path, monkeypatch):
    import json
    from lab_arena import collection_programs as programs
    from scripts import collection_program_schedule as schedule
    from scripts import prepare_collection_experiment as publisher
    from tests.lab_arena.collection_overnight_throughput_test import _install_fake_p9_sources
    from tests.lab_arena.collection_judge_test import PROMPT

    entry, split = _install_fake_p9_sources(monkeypatch)
    source = {"scenario_id": "P9-s20000001", "student_model": MODEL,
              "checkpoint_sha256": "1" * 64, "rejected": {"role": "assistant", "content": "incorrect"}}
    case = programs.source_case(source)
    inputs = {case["source_sha256"]: source, entry["partition"]: split}
    panel = schedule._pack(programs.program("C4", "P9", "brief", source_kind="funded_failure"),
                           [case], list(schedule.FAST_C4_TEACHERS[:2]), schedule.RECOMMENDED_CAPS_MICROUSD)
    offers, source_dir = tmp_path / "offers", tmp_path / "inputs"
    queued = Event()
    calls = []
    original_store = publisher.store_private_json
    def observe_store(path, value):
        if path.parent == offers:
            for digest, document in inputs.items():
                assert json.loads((source_dir / (digest[7:] + ".json")).read_bytes()) == document
        return original_store(path, value)
    monkeypatch.setattr(publisher, "store_private_json", observe_store)
    def claim():
        queued.set()
        return lease(intake(offers, lambda *a, **kw: calls.append("claim") or {"job_id":"claimed"}))
    with ThreadPoolExecutor(2) as pool:
        with lock_pool_admission(offers):
            waiting = pool.submit(claim)
            assert queued.wait(1)
            published = pool.submit(schedule.publish, [panel], PROMPT, offers, (source_dir, inputs))
            result = published.result(timeout=3)
            assert result[0]["slots"] == 4 and len(list(offers.glob("pool-*.json"))) == 1
            assert not waiting.done() and not calls
        assert waiting.result(timeout=2)["job_id"] == "claimed"
    assert calls == ["claim"]


def test_sharded_preview_progresses_while_another_claim_checks_its_epoch(tmp_path):
    from scripts.prepare_collection_experiment import lock_pool_directory

    epoch_started, release_epoch, preview_returned = Event(), Event(), Event()
    dispatched = []

    def check_epoch():
        epoch_started.set()
        assert release_epoch.wait(5)
        return 201

    def rpc(_name, **params):
        if params["expected_model"] is None:
            preview_returned.set()
            return {"model": MODEL}
        dispatched.append(params["job"])
        return {"job_id": params["job"]}

    obj = intake(tmp_path, rpc, epoch=check_epoch)
    obj.preview_lock = lambda: lock_pool_directory(tmp_path / ".claim-preview")
    with ThreadPoolExecutor(2) as workers:
        actual = workers.submit(lease, obj, "paid")
        assert epoch_started.wait(3)
        preview = workers.submit(lease, obj, "preview", None)
        try:
            assert preview_returned.wait(1), "a no-spend model preview waited behind an external chain check"
            assert not dispatched
        finally:
            release_epoch.set()
        assert preview.result(timeout=2) == {"model": MODEL}
        assert actual.result(timeout=2)["job_id"] == "paid"
    assert dispatched == ["paid"]


def test_workers_on_the_same_admission_queue_serialize_their_claims(tmp_path):
    from scripts.prepare_collection_experiment import lock_pool_directory

    held = Lock()
    both = Event()
    counts = {True: 0, False: 0}
    peaks = counts.copy()
    preview_path = tmp_path / ".claim-preview"

    def rpc(_name, **kwargs):
        preview = kwargs["expected_model"] is None
        with held:
            counts[preview] += 1
            peaks[preview] = max(peaks[preview], counts[preview])
            if all(counts.values()):
                both.set()
        try:
            assert both.wait(4)
            time.sleep(.02)
        finally:
            with held:
                counts[preview] -= 1
        return {"model": MODEL} if preview else {"job_id": kwargs["job"]}

    def run(i):
        worker = GovernedIntake(SimpleNamespace(), None, 201, {MODEL:"reviewed/route"}, lambda:201,
                                admission_lock=lambda:lock_pool_admission(tmp_path),
                                preview_lock=lambda:lock_pool_directory(preview_path))
        worker._rpc = rpc
        return lease(worker, str(i), None if i % 2 else MODEL)

    with ThreadPoolExecutor(8) as workers:
        results = list(workers.map(run, range(8)))
    assert len(results) == 8 and peaks == {False: 1, True: 1}


def test_256_lanes_use_two_funding_queues_but_keep_four_previews(tmp_path, monkeypatch):
    from scripts import prepare_collection_experiment as prepare

    monkeypatch.setattr(prepare, "lock_pool_directory", lambda path: path.name)
    lanes = [(i % 8, i) for i in range(256)]
    queues = [lock_pool_admission(tmp_path, shard=shard, lanes=256) for shard, _ in lanes]
    assert queues == [".claim-admission", ".claim-admission-1"] * 128
    previews = [prepare.lock_pool_preview(tmp_path, shard, lane=i, lanes=256) for shard, i in lanes]
    assert previews == [".claim-preview", ".claim-preview-1", ".claim-preview-2", ".claim-preview-3"] * 64


@pytest.mark.parametrize("tier, queues", [(66, 2), (128, 4), (256, 2), (512, 2)])
def test_shards_overlap_funded_preflights_and_serialize_each_queue(tmp_path, tier, queues):
    from functools import partial

    active = 0
    peak = 0
    active_shards = set()
    lock = Lock()
    full = Event()

    def price_bound_claim(shard):
        nonlocal active, peak
        def current_epoch():
            nonlocal active, peak
            with lock:
                assert shard % queues not in active_shards
                active_shards.add(shard % queues)
                active += 1
                peak = max(active, peak)
                if active == queues:
                    full.set()
            try:
                assert full.wait(4)
                return 201
            finally:
                with lock:
                    active -= 1
                    active_shards.remove(shard % queues)
        obj = GovernedIntake(SimpleNamespace(), None, 201, {MODEL: "reviewed/route"}, current_epoch,
                             admission_lock=partial(lock_pool_admission, tmp_path, shard=shard, lanes=tier))
        obj._rpc = lambda name, **params: {"job_id": params["job"]}
        return lease(obj, str(shard), MODEL)
    with ThreadPoolExecutor(8) as workers:
        results = list(workers.map(price_bound_claim, range(8)))
    assert len(results) == 8 and peak == queues


@pytest.mark.parametrize("tier, queues", [(66, 2), (128, 3), (256, 4), (512, 4)])
def test_model_only_preview_bound_across_all_shards(tmp_path, tier, queues):
    from scripts.prepare_collection_experiment import lock_pool_preview

    active = set()
    lock = Lock()
    full = Event()

    def read(lane):
        shard = lane % (8 if tier >= 256 else 4)
        with lock_pool_preview(tmp_path, shard, lane=lane, lanes=tier):
            with lock:
                queue = lane % queues if tier >= 128 else shard % 2
                assert queue not in active
                active.add(queue)
                if len(active) == queues:
                    full.set()
            try:
                assert full.wait(3)
            finally:
                with lock:
                    active.remove(queue)
        return lane

    with ThreadPoolExecutor(8) as workers:
        assert list(workers.map(read, range(8))) == list(range(8))
