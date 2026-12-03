"""Wide collection workers share the approved parent-shard chain transport."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import os

import pytest

from lab_arena import chain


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


def test_dispatch_and_completion_each_use_a_fresh_native_batch(tmp_path,monkeypatch):
    from lab_arena import collection_shard_chain as shard
    monkeypatch.setenv('LAB_ARENA_CHAIN_ENDPOINT','wss://finney.example.test')
    cutover=object()
    monkeypatch.setattr(chain,'load_arena_cutover',lambda:cutover)
    graph=object()
    monkeypatch.setattr(shard,'lane_chain',lambda config,directory:nullcontext(graph))
    called=[]
    def current(g,m,*,batch_storage):
        assert g is graph and m is cutover and batch_storage is True
        called.append(True)
        if len(called)==3:
            raise chain.ArenaChainError('malformed native finalized batch')
        return 121+len(called)
    monkeypatch.setattr(chain,'current_settlement_epoch',current)
    with shard.shard_readers((1,2),tmp_path) as readers:
        assert readers[1].epoch(batch_storage=True)==122
        assert readers[2].epoch()==123
        with pytest.raises(chain.ArenaChainError):
            readers[1].epoch()
    assert len(called)==3
