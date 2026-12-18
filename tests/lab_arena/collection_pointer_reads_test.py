from functools import partial
from hashlib import sha256
import json
import multiprocessing
import os
import signal
import time

import pytest

from lab_arena.collection_pointer_reads import POINTER_BYTES, ProcessPointerReads, pointer_digest
from lab_arena.service import LocalObjectStore


@pytest.fixture
def store(tmp_path):
    root = tmp_path / "objects"
    objects = LocalObjectStore(root)
    keys = []
    for index in range(60):
        key = f"collection/pool-{index % 3}/run-{index}/" + ("interruption.json" if index % 2 else "saved/quarantine.json")
        keys.append(key)
        if index % 5 == 0:
            objects.put(key, f"pointer {index}".encode())
        elif index % 17 == 0:
            objects.put(key, b"x" * (POINTER_BYTES + 1))  # oversized: isolated as "invalid"
    return root, objects, keys


def in_process(objects, seen):
    def fallback(keys):
        seen.append(list(keys))
        return [pointer_digest(objects, key) for key in keys]
    return fallback


def test_workers_return_the_in_process_digests_in_input_order(store):
    root, objects, keys = store
    expected = [pointer_digest(objects, key) for key in keys]
    assert "invalid" in expected and None in expected
    assert sha256(b"pointer 0").hexdigest() in expected
    seen = []
    reads = ProcessPointerReads(partial(LocalObjectStore, root), processes=2, threads=3, task_keys=7, minimum=1)
    assert reads(keys, in_process(objects, seen)) == expected
    assert seen == []  # no fallback
    assert multiprocessing.active_children() == []  # no worker outlives the call


def test_a_worker_read_error_discards_worker_results_and_repeats_every_read(store, capsys):
    root, objects, keys = store
    (root / keys[41]).mkdir(parents=True)  # a directory: the read raises, not "invalid"
    seen = []
    reads = ProcessPointerReads(partial(LocalObjectStore, root), processes=2, threads=3, task_keys=7, minimum=1)
    with pytest.raises(IsADirectoryError):
        reads(keys, in_process(objects, seen))
    # The in-process reader repeated every key and raised the original error type.
    assert seen == [keys]
    note = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert note == {"collection_export_pointer_reads": "in_process", "reason": "PointerReadError",
                    "detail": "IsADirectoryError"}
    assert multiprocessing.active_children() == []


def test_workers_that_cannot_start_fall_back_to_the_in_process_reader(store, tmp_path):
    root, objects, keys = store
    occupied = tmp_path / "not-a-directory"
    occupied.write_bytes(b"")
    seen = []
    reads = ProcessPointerReads(partial(LocalObjectStore, occupied), processes=2, threads=3, task_keys=7, minimum=1)
    assert reads(keys, in_process(objects, seen)) == [pointer_digest(objects, key) for key in keys]
    assert seen == [keys]
    assert multiprocessing.active_children() == []


def test_small_sets_stay_in_process(store):
    root, objects, keys = store
    seen = []
    reads = ProcessPointerReads(partial(LocalObjectStore, root), minimum=len(keys) + 1)
    assert reads(keys, in_process(objects, seen)) == [pointer_digest(objects, key) for key in keys]
    assert seen == [keys]


class SlowStore:
    """Picklable for spawned workers. Every read takes a while; the first one signals the parent."""

    def __init__(self, seconds, marker, parent):
        self.seconds, self.marker, self.parent = seconds, marker, parent

    def get_optional_bounded(self, key, limit):
        try:
            os.close(os.open(self.marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            os.kill(self.parent, signal.SIGALRM)  # the caller's deadline arrives mid-read
        except FileExistsError:
            pass
        time.sleep(self.seconds)
        return None


class Deadline(Exception):
    pass


def test_a_deadline_during_the_wait_stops_queued_reads_and_never_falls_back(tmp_path):
    keys = [f"collection/pool-0/run-{index}/interruption.json" for index in range(600)]
    seen, fired = [], []

    def alarm(*_):
        fired.append(time.monotonic())
        raise Deadline

    previous = signal.signal(signal.SIGALRM, alarm)
    factory = partial(SlowStore, 0.2, str(tmp_path / "first-read"), os.getpid())
    reads = ProcessPointerReads(factory, processes=2, threads=3, task_keys=30, minimum=1)
    try:
        with pytest.raises(Deadline):
            reads(keys, lambda keys: seen.append(keys))
        stopped = time.monotonic()
    finally:
        signal.signal(signal.SIGALRM, previous)
    assert len(fired) == 1 and seen == []
    # Each task holds 2 s of reads. Without the stop flag, the running and queued
    # tasks would hold the caller for several seconds after its deadline.
    assert stopped - fired[0] < 1.5
    assert multiprocessing.active_children() == []
