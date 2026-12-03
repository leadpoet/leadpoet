"""A worker that scans long enough to cross an epoch still uses the live DB governor."""
from contextlib import nullcontext
from types import SimpleNamespace

from lab_arena import collection_governor
from scripts import run_locked_collection as worker


def test_long_standing_scan_revalidates_capacity_instead_of_reusing_expired_epoch(monkeypatch, tmp_path):
    clock = [1000.0]
    epoch = [21]
    calls = []

    def prepare(graph, cutover, database, lock):
        calls.append(epoch[0])
        return epoch[0]

    def run_options(args, parser, raw, *, epoch_for_tick, **callbacks):
        assert args.model_preview_lane == 1
        inputs = (object(), None, db, nullcontext)
        assert epoch_for_tick(*inputs) == 21
        assert epoch_for_tick(*inputs) == 21
        assert calls == [21]
        clock[0] += 301
        epoch[0] = 22
        assert epoch_for_tick(*inputs) == 22
        assert calls == [21, 22]
        return 0

    (tmp_path / "prompt.json").write_text("{}")
    db = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(collection_governor, "prepare_epoch", prepare)
    monkeypatch.setattr(worker.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(worker, "_worker_timer_active", lambda: True)
    monkeypatch.setattr(worker, "evidence_stores", lambda: (db, None))
    monkeypatch.setattr(worker, "_run_options", run_options)
    monkeypatch.setattr(worker, "poll_pool_experiments", lambda prompt, directory, database, run, **kw: run({}, before_claim=lambda: None))
    args = SimpleNamespace(prompt=tmp_path / "prompt.json", offer_directory=tmp_path, successor_first_model=None)
    assert worker.governed_tick(args, 1, clock[0] + 600, first_poll=(100000, {"batch"})) == 0
    assert not hasattr(args, "model_preview_lane")
