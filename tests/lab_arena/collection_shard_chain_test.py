"""Wide collection workers share the approved parent-shard chain transport."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import json
import os

import pytest

from lab_arena import chain


class _ReadyPipe:
    def __init__(self, packet):
        self.packet = packet
        self.replies = []

    def recv_bytes(self, _limit):
        packet, self.packet = self.packet, None
        return packet

    def send_bytes(self, payload):
        self.replies.append(json.loads(payload))

    def close(self):
        pass


def _boundary_packet(tag):
    return json.dumps([tag, 1.0, "boundary", None]).encode()


def test_pending_boundary_preparations_share_one_finalized_proof(monkeypatch):
    from lab_arena import collection_shard_chain as shard

    pipes = [_ReadyPipe(_boundary_packet(f"{i:016x}")) for i in range(33)]
    stop = object()
    snapshots = iter((tuple(pipes), (stop,)))
    monkeypatch.setattr(shard, "wait", lambda _ready: next(snapshots))
    reads = []

    def read(op, arg):
        assert all(pipe.packet is None for pipe in pipes)
        reads.append((op, arg))
        return (27100, 99123, "0x" + "12" * 32)

    shard._serve(pipes, stop, read)
    assert reads == [("boundary", None)]
    for i, pipe in enumerate(pipes):
        assert pipe.replies == [[f"{i:016x}", "ok", [27100, 99123, "0x" + "12" * 32]]]


def test_boundary_failure_is_not_cached_across_wait_snapshots(monkeypatch):
    from lab_arena import collection_shard_chain as shard
    from lab_arena.collection_chain_access import ChainHandshakeThrottled

    first = _ReadyPipe(_boundary_packet("a" * 16))
    second = _ReadyPipe(_boundary_packet("b" * 16))
    third = _ReadyPipe(_boundary_packet("c" * 16))
    stop = object()
    snapshots = iter(((first, second), (third,), (stop,)))
    monkeypatch.setattr(shard, "wait", lambda _ready: next(snapshots))
    reads = []

    def read(op, arg):
        reads.append((op, arg))
        if len(reads) == 1:
            raise ChainHandshakeThrottled("cooling")
        return (27101, 99124, "0x" + "34" * 32)

    shard._serve([first, second, third], stop, read)

    assert reads == [("boundary", None), ("boundary", None)]
    assert first.replies == [["a" * 16, "cooling", None]]
    assert second.replies == [["b" * 16, "cooling", None]]
    assert third.replies == [["c" * 16, "ok", [27101, 99124, "0x" + "34" * 32]]]


def test_distinct_worker_pipes_share_one_shard_and_preserve_each_fresh_read(tmp_path):
    from lab_arena.collection_shard_chain import shard_readers

    calls = []

    def read(op, arg):
        calls.append((op, arg))
        return len(calls)

    with shard_readers((1, 3, 7), tmp_path, read=read) as readers:
        with ThreadPoolExecutor(3) as pool:
            assert sorted(pool.map(lambda reader: reader.epoch(batch_storage=True), readers.values())) == [1, 2, 3]
        assert readers[1].epoch() == 4
    assert calls == [('epoch', True)] * 3 + [('epoch', False)]


def test_worker_cannot_send_a_claim_or_receive_another_lanes_answer(tmp_path):
    from lab_arena.collection_shard_chain import shard_readers

    seen = []

    def read(op, arg):
        seen.append((op, arg))
        return 123

    with shard_readers((0,1), tmp_path, read=read) as readers:
        with pytest.raises(ValueError):
            readers[0]._call('collection_governed_claim_v1', None)
        with pytest.raises(ValueError):
            readers[0]._call('owner','not-a-hotkey')
        assert readers[1].epoch() == 123
    assert seen == [('epoch',False)]
    with pytest.raises(chain.ArenaChainError):
        readers[0].epoch()


def _read_epoch(reader):
    return os.getpid(), reader.epoch(batch_storage=True)


def test_different_child_processes_use_the_parent_reader_and_native_outage_is_scoped(tmp_path):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    from threading import current_thread

    from lab_arena.collection_chain_access import ChainHandshakeThrottled
    from lab_arena.collection_shard_chain import shard_readers

    owner = os.getpid()
    calls = []

    def read(op, arg):
        assert os.getpid() == owner and current_thread().name == "funded-shard-chain"
        calls.append((op,arg))
        if len(calls) == 1:
            raise ChainHandshakeThrottled("cooling")
        if len(calls) == 2:
            raise OSError("socket interrupted")
        return 314

    with shard_readers((1,2),tmp_path,read=read) as readers:
        with ProcessPoolExecutor(max_workers=2,mp_context=get_context("spawn")) as workers:
            with pytest.raises(ChainHandshakeThrottled):
                workers.submit(_read_epoch,readers[1]).result(timeout=15)
            with pytest.raises(chain.ArenaChainError):
                workers.submit(_read_epoch,readers[2]).result(timeout=15)
            pid, epoch = workers.submit(_read_epoch,readers[1]).result(timeout=15)
    assert pid != owner and epoch == 314
    assert calls == [("epoch",True)] * 3


def test_epoch_funding_writes_stay_with_the_worker_and_require_an_observed_boundary(tmp_path):
    from types import SimpleNamespace
    from lab_arena.collection_shard_chain import shard_readers

    anchor = "0x"+"12"*32
    calls, ledger = [], []
    def read(op,arg):
        calls.append((op,arg))
        if op == "boundary":
            return 123, 99123, anchor
        assert (op,arg)==("valuation",99123)
        return {"price": 47}

    def rpc(name, params):
        if name == "collection_epoch_chain_values_v1":
            return None
        assert name=="collection_epoch_capacity_v1"
        assert (params["p_epoch"],params["p_boundary"],params["p_hash"])==(123,99123,anchor)
        ledger.append(params["p_valuation"])
        return bool(params["p_valuation"])

    with shard_readers((0,1),tmp_path,read=read)as r:
        with pytest.raises(chain.ArenaChainError):
            r[1]._call("valuation",99123)
        assert r[0].prepare(SimpleNamespace(rpc=rpc),nullcontext)==123
        with pytest.raises(chain.ArenaChainError):
            r[0]._call("valuation",500)
    assert calls==[("boundary",None),("valuation",99123)]
    assert ledger==[None,None,{"price":47}]


def _funded_reader_tick(args, lane, deadline):
    assert args.funded_worker_lanes == 256 and args.shard_chain_reader.epoch(batch_storage=True) == 921
    return 1


def test_normal_wide_worker_pool_passes_private_channels_to_spawned_lanes(tmp_path, monkeypatch):
    from argparse import Namespace
    from lab_arena import collection_shard_chain
    from scripts import run_locked_collection as worker

    calls = []
    def read(op,arg):
        calls.append((op,arg))
        return 921

    monkeypatch.setattr(collection_shard_chain, "_native_reads", lambda folder: read)
    monkeypatch.setattr(worker, "governed_lane_ids", lambda *_, **kw: range(3))
    args = Namespace(worker_shard=6,max_jobs=1,offer_directory=tmp_path)
    assert worker.run_governed_lanes(args,256,tick=_funded_reader_tick,timer_active=lambda:True)==3
    assert calls == [("epoch",True)] * 3


def test_each_read_proves_the_current_head_and_reuses_only_its_verified_fields(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from lab_arena import collection_shard_chain as shard

    monkeypatch.setenv("LAB_ARENA_CHAIN_ENDPOINT", "wss://finney.example.test")
    a, b = (chain.BlockRef(number=n, hash="0x"+c*64) for n,c in ((191,"a"), (192,"b")))
    proof = {"head": a, "reads": 0, "snapshots": [], "fail": False, "bad_snapshot": False}
    manifest = object()
    monkeypatch.setattr(chain, "load_arena_cutover", lambda: manifest)

    def head():
        proof["reads"] += 1
        if proof["fail"]:
            raise chain.ArenaChainError("native finality unavailable")
        return proof["head"]

    graph = SimpleNamespace(finalized_head=head, finalized_block_hash=lambda number, *, head: head.hash)
    monkeypatch.setattr(shard, "lane_chain", lambda config, folder: nullcontext(graph))

    def snapshot(g, *, batch_storage):
        assert g is graph and batch_storage
        h = head()
        proof["snapshots"].append(h)
        if proof["bad_snapshot"]:
            raise chain.ArenaChainError("malformed native storage at the new head")
        return SimpleNamespace(current_block=h.number, block_hash=h.hash, last_epoch_block=h.number-1,
                               settlement_epoch_id=lambda cut: {manifest: h.number-100}[cut])

    monkeypatch.setattr(chain, "finalized_epoch_snapshot", snapshot)
    monkeypatch.setattr(chain, "current_settlement_epoch", lambda g, cut, *, batch_storage:
                        snapshot(g, batch_storage=batch_storage).settlement_epoch_id(cut))
    read = shard._native_reads(tmp_path)
    assert read("boundary", None) == (91, 190, a.hash)
    assert read("epoch", True) == 91 and read("boundary", None) == (91, 190, a.hash)
    assert proof["snapshots"] == [a] and proof["reads"] >= 3
    proof["fail"] = True
    with pytest.raises(chain.ArenaChainError):
        read("epoch", False)
    proof.update(fail=False, head=b, bad_snapshot=True)
    with pytest.raises(chain.ArenaChainError):
        read("epoch", False)
    proof["bad_snapshot"] = False
    assert read("epoch", False) == 92 and read("boundary", None) == (92, 191, b.hash)
    assert proof["snapshots"] == [a, b, b]
    graph = SimpleNamespace(finalized_head=head, finalized_block_hash=lambda number, *, head: head.hash)
    assert read("epoch", True) == 92
    assert proof["snapshots"] == [a, b, b, b]


class _Clock:
    def __init__(self):
        self.now, self.sleeps = 0.0, []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def test_settlement_waits_out_the_shared_reader_cooldown_instead_of_stopping_the_lane(tmp_path, monkeypatch):
    # 2026-12-09 00:51 UTC: the shard reader answered "cooling" to every lane
    # finishing a job. Settlement must wait for the reader, then record the
    # original outcome once under the same lease.
    from functools import partial
    from types import SimpleNamespace

    from lab_arena import collection_experiment as xp
    from lab_arena.collection_chain_access import ChainHandshakeThrottled
    from lab_arena.collection_shard_chain import shard_readers

    clock = _Clock()
    monkeypatch.setattr(xp, "time", clock)
    reads, submitted = [], []

    def read(op, arg):
        reads.append(op)
        if clock.now < 300:
            raise ChainHandshakeThrottled("cooling")
        return 26881

    def complete(*args):
        submitted.append(args)
        return {"status": "accepted", "job_id": args[0]}

    job = {"job_id": "id", "lease_token": "lease", "batch_id": "pool"}
    with shard_readers((7,), tmp_path, read=read) as readers:
        epoch = partial(readers[7].epoch, batch_storage=True)
        assert xp.finish_pool_job(SimpleNamespace(complete=complete), None, job, "accepted",
                                  {"training_status": "accepted"}, "manifest", epoch) == {
            "status": "accepted", "job_id": "id"}
    assert submitted == [("id", "lease", "accepted", {"training_status": "accepted"}, "manifest", 26881)]
    assert len(reads) > 2 and set(reads) == {"epoch"} and clock.now >= 300
