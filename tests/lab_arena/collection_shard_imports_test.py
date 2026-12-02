"""Exercise the actual shard executor, including its prefork boundary on Linux."""
import argparse
import multiprocessing
import os
from pathlib import Path
import sys

from lab_arena import collection_chain_access
from scripts import run_locked_collection as worker
from tests.lab_arena.collection_v3_workers_test import isolated_tick


def check_isolated_lane(args, lane, deadline):
    # A live chain client, hotkey or HTTP session in the shard parent must never
    # appear in another lane. Each process opens its own clients after startup.
    assert collection_chain_access._client is None
    if sys.platform == "linux":
        assert os.getppid() != args.shard_pid
        parent = Path("/proc", str(os.getppid()))
        assert len(list((parent / "task").iterdir())) == 1
    return isolated_tick(args, lane, deadline)


def test_shard_shares_imports_but_leases_run_in_separate_processes(tmp_path, monkeypatch):
    monkeypatch.setattr(collection_chain_access, "_client", object())
    assert worker.run_governed_lanes(
        argparse.Namespace(directory=tmp_path, max_jobs=1, worker_shard=0, shard_pid=os.getpid()),
        4, tick=check_isolated_lane, timer_active=lambda: True,
    ) == 4
    assert len({p.read_text() for p in tmp_path.glob("lane-*")}) == 4


def test_worker_context_keeps_original_unsharded_and_nonlinux_paths(monkeypatch):
    assert worker._worker_process_context(None).get_start_method() == "spawn"
    monkeypatch.setattr(worker.sys, "platform", "darwin")
    assert worker._worker_process_context(0).get_start_method() == "spawn"
    if "forkserver" in multiprocessing.get_all_start_methods():
        monkeypatch.setattr(worker.sys, "platform", "linux")
        assert worker._worker_process_context(0).get_start_method() == "forkserver"
