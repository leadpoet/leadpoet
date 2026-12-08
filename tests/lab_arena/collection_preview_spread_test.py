"""Exercise real Linux file locks and the governed finite poller."""
from contextlib import ExitStack
from types import SimpleNamespace

import pytest

from lab_arena.collection_experiment import load_experiment
from scripts import run_locked_collection as worker
from scripts.prepare_collection_experiment import store_private_json
from tests.lab_arena.collection_pool_worker_test import PROMPT, pool_raw


def offers(path, n):
    selected = set()
    for i in range(n):
        raw = pool_raw(family="P7", repeats=1)
        raw.pop("successor_seeds")
        raw["id"] = f"collision-{i}"
        batch = load_experiment(raw, PROMPT).batch_id
        store_private_json(path / (batch + ".json"), raw)
        selected.add(batch)
    return sorted(selected)


def test_busy_offers_do_not_consume_rpc_window_and_claim_releases_lock(tmp_path):
    batches = offers(tmp_path, 20)
    calls = []
    def state(name, params):
        calls.append(params["p_batch"])
        return "open"
    def run(raw, *, before_claim):
        path = tmp_path / (calls[-1] + ".json")
        with ExitStack() as other:
            assert not worker._reserve_preview(other, path)
        before_claim()
        with ExitStack() as other:
            assert worker._reserve_preview(other, path)
        return 1
    with ExitStack() as peers:
        for b in batches[:12]:
            assert worker._reserve_preview(peers, tmp_path / (b + ".json"))
        assert worker.poll_pool_experiments(PROMPT, tmp_path, SimpleNamespace(rpc=state),
                                            run, lane=0, selected=set(batches)) == 1
    assert calls == [batches[12]]


@pytest.mark.parametrize("outcome", ["idle", "running", "ambiguous"])
def test_release_on_all_exits_and_no_retry_after_ambiguous_claim(tmp_path, outcome):
    batches = offers(tmp_path, 10)
    calls = []
    def rpc(name, params):
        calls.append(params["p_batch"])
        return "running" if outcome == "running" else "open"
    def run(raw, *, before_claim):
        if outcome == "ambiguous":
            before_claim()
            raise RuntimeError("unconfirmed")
        return 0
    def poll():
        return worker.poll_pool_experiments(PROMPT, tmp_path, SimpleNamespace(rpc=rpc),
                                            run, lane=0, selected=set(batches))
    if outcome == "ambiguous":
        with pytest.raises(RuntimeError, match="unconfirmed"):
            poll()
        assert len(calls) == 1
    else:
        assert poll() == 0
        assert len(calls) == 8
    with ExitStack() as peers:
        for b in batches:
            assert worker._reserve_preview(peers, tmp_path / (b + ".json"))

def test_256_overlapping_previews_spread_across_32_offers(tmp_path):
    paths = [tmp_path / str(i) for i in range(32)]
    for path in paths:
        path.touch()
    winners = []
    with ExitStack() as active:
        for lane in range(256):
            for path in paths:
                with ExitStack() as attempt:
                    if worker._reserve_preview(attempt, path):
                        active.enter_context(attempt.pop_all())
                        winners.append(path)
                        break
    assert winners == paths
    with ExitStack() as retry:
        assert all(worker._reserve_preview(retry, path) for path in paths)
