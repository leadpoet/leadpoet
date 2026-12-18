"""Check many small, optional S3 pointers in worker processes.

Every export tick reads each failed run's absent write-once pointers again, because
they may still appear (see ``observe`` in scripts/collection_export_snapshots.py).
Each S3 request costs about 1.5 ms of client CPU, and one Python process runs that
CPU one request at a time under its interpreter lock. That caps it at about 650
checks per second, roughly 30 s for the 19,500 checks of a December 2026 tick.
Worker processes each have their own interpreter and S3 client, so four of them do
the same checks about four times sooner. Workers read each key exactly as the
in-process reader does. The results keep the input order and are used only when
every key was read. Otherwise the caller's in-process reader repeats every read.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
import hashlib
import json
import multiprocessing

POINTER_BYTES = 8192
PROCESSES = 4
THREADS = 12
# Keys per task. Small tasks keep at most a few hundred reads in flight when the
# caller's deadline interrupts the wait; the remaining tasks are cancelled.
TASK_KEYS = 96
# Below this many keys, starting workers costs more than it saves.
MINIMUM_KEYS = 1000


class PointerReadError(RuntimeError):
    """A worker could not read a pointer; no worker result is used."""


def pointer_digest(objects, key):
    """The SHA-256 of a pointer's bytes, None when it is absent, or "invalid".

    An oversized or malformed pointer is "invalid": the exporter isolates that
    artifact to its own row. Any other error propagates.
    """
    try:
        pointer = objects.get_optional_bounded(key, POINTER_BYTES)
    except ValueError:
        return "invalid"
    return hashlib.sha256(pointer).hexdigest() if pointer is not None else None


_worker = None


def _start_worker(store_factory, threads):
    global _worker
    _worker = store_factory(), ThreadPoolExecutor(max_workers=threads)


def _read_keys(keys):
    objects, pool = _worker
    try:
        return list(pool.map(lambda key: pointer_digest(objects, key), keys))
    except Exception as exc:
        # Name the failure without sending client state or keys back to the parent.
        raise PointerReadError(type(exc).__name__) from None


class ProcessPointerReads:
    """Return ``pointer_digest`` for each key, in order, using worker processes.

    ``store_factory`` must be picklable and build an object store equivalent to the
    caller's, for example ``functools.partial(S3ObjectStore, bucket, prefix=...)``.
    """

    def __init__(self, store_factory, *, processes=PROCESSES, threads=THREADS,
                 task_keys=TASK_KEYS, minimum=MINIMUM_KEYS):
        self.store_factory = store_factory
        self.processes = processes
        self.threads = threads
        self.task_keys = task_keys
        self.minimum = minimum

    def __call__(self, keys, fallback):
        """``fallback(keys)`` returns the same values in-process. It serves small sets,
        and it repeats every read if a worker fails, so read errors surface from the
        in-process reader exactly as before."""
        keys = list(keys)
        if len(keys) < max(self.minimum, 1) or self.processes < 2:
            return fallback(keys)
        try:
            digests = self._read(keys)
        except (BrokenProcessPool, PointerReadError) as exc:
            print(json.dumps({"collection_export_pointer_reads": "in_process",
                              "reason": type(exc).__name__, "detail": str(exc)[:80]}), flush=True)
            return fallback(keys)
        if len(digests) != len(keys):
            raise ValueError("pointer reads returned an incomplete result")
        return digests

    def _read(self, keys):
        # Spawn, not fork: the exporter holds threads, locks and a large index.
        executor = ProcessPoolExecutor(
            max_workers=self.processes, mp_context=multiprocessing.get_context("spawn"),
            initializer=_start_worker, initargs=(self.store_factory, self.threads),
        )
        try:
            futures = [executor.submit(_read_keys, keys[i:i + self.task_keys])
                       for i in range(0, len(keys), self.task_keys)]
            digests = []
            for future in futures:
                digests.extend(future.result())
            return digests
        finally:
            # A deadline alarm can interrupt the wait: cancel queued tasks and let the
            # few running ones finish, so no worker outlives this call.
            executor.shutdown(wait=True, cancel_futures=True)
