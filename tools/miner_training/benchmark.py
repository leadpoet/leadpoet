"""Keyless worker. Operate only inside the independently controlled GPU lease."""

from contextlib import contextmanager
import json
import os
import time
from pathlib import Path

from .custody import fresh
from .replay import inventory
from .runtime import CHOICES, Runtime, RuntimeFailure
from .screen import canonical, digest, read, require
from .sponsor import ARMS, REPEATS, arm_order, verify_ticket

WARMUP = "Reply with A only. A. Ready B. Hold C. Cancel"


@contextmanager
def private_output(path):
    """Exclusive private write. Any torn record blocks grading and survives inspection."""
    with open(path, "x", encoding="utf-8", newline="\n",
              opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
        yield stream
        stream.flush()
        os.fsync(stream.fileno())


def write(path, value):
    with private_output(path) as stream:
        json.dump(value, stream, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def snapshot(path):
    """Hash a flat immutable local snapshot. Reject executable weights and links."""
    return canonical(inventory(path)[0])


def schedule(work, repeat):
    """Balance all six orders, reverse the order on a fresh second process."""
    require(type(repeat) is int and repeat in REPEATS, "bad pass")
    for arm in ARMS:
        yield "warmup", arm, "chat", WARMUP
    tasks = sorted(work["tasks"], key=lambda t: canonical([work["lease"]["plan"], t["id"]]))
    for index, task in enumerate(tasks):
        for arm in arm_order(index, repeat):
            yield task["id"], arm, task["lane"], task["prompt"]


def _deadline(lease):
    now = time.time()
    require(lease["issued"] <= now < lease["expires"], "expired or future lease")
    return now


def _start(work, ticket, spool, repeat):
    """Claim the pass before starting a worker, including when startup fails."""
    lease = work["lease"]
    require(type(repeat) is int and repeat in REPEATS, "unknown pass")
    started = _deadline(lease)
    root = Path(spool) / lease["lease"]
    if repeat == 0:
        fresh(ticket["proof"], started)
        root.mkdir(mode=0o700, exist_ok=False)
    else:
        require(not (root / "0" / "interruption.json").exists(), "prior pass interrupted")
        prior = read(root / "0" / "complete.json")
        require(prior["work"] == canonical(work), "prior run mismatch")
    folder = root / str(repeat)
    folder.mkdir(mode=0o700, exist_ok=False)
    write(folder / "start.json", dict(work=canonical(work), repeat=repeat, started=started))
    return folder, started


class _Progress:
    """Private append-only token events, surviving a worker kill without Python cleanup."""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.stream = open(self.path, "xb", buffering=0,
                           opener=lambda name, flags: os.open(name, flags, 0o600))
        return self

    def __call__(self, event, fields):
        data = (json.dumps(dict(event=event, **fields), separators=(",", ":"),
                           ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")
        while data:
            count = self.stream.write(data)
            if not count:
                raise OSError("incomplete progress write")
            data = data[count:]

    def __exit__(self, *exc):
        try:
            os.fsync(self.stream.fileno())
        finally:
            self.stream.close()


def execute(work, ticket, trust, spool, repeat, load, *, prepared=False):
    """The spool is an operator-controlled persistent write-once mount across boots."""
    verify_ticket(work, ticket, trust)
    lease = work["lease"]
    if prepared:
        require(type(repeat) is int and repeat in REPEATS, "unknown pass")
        folder = Path(spool) / lease["lease"] / str(repeat)
        start = read(folder / "start.json")
        started = start["started"]
        require(start == dict(work=canonical(work), repeat=repeat, started=started)
                and lease["issued"] <= started <= _deadline(lease)
                and sorted(p.name for p in folder.iterdir()) == ["start.json"], "invalid prepared pass")
    else:
        folder, started = _start(work, ticket, spool, repeat)
    index = -1
    try:
        runtime = load()
        require(runtime.hardware() == lease["gpu"], "unexpected GPU")
        receipts = []
        for index, (key, arm, lane, prompt) in enumerate(schedule(work, repeat)):
            _deadline(lease)
            request = dict(index=index, key=key, arm=arm, lane=lane, prompt=prompt)
            write(folder / f"{index}.request", request)
            progress_path = folder / f"{index}.progress"
            if isinstance(runtime, Runtime):
                with _Progress(progress_path) as progress:
                    before = time.monotonic_ns()
                    raw = runtime(arm, lane, prompt, progress=progress)
                    elapsed = time.monotonic_ns() - before
            else:
                before = time.monotonic_ns()
                raw = runtime(arm, lane, prompt)
                elapsed = time.monotonic_ns() - before
            response = dict(elapsed_ns=elapsed, raw=raw)
            write(folder / f"{index}.response", response)
            # The fsynced canonical response contains the complete progress trace.
            if progress_path.exists():
                progress_path.unlink()
            if raw["answer"] not in CHOICES:
                raise RuntimeFailure("malformed action", raw["trace"])
            _deadline(lease)
            receipts.append(canonical([request, response]))
        require(runtime.hardware() == lease["gpu"], "GPU changed")
        summary = dict(work=canonical(work), repeat=repeat, gpu=runtime.hardware(),
                       started=started, finished=_deadline(lease), receipts=receipts)
        write(folder / "complete.json", summary)
        return canonical(summary)
    except BaseException as error:
        write(folder / "failure.json", dict(index=index, error=type(error).__name__,
                                            message=str(error), trace=getattr(error, "trace", None)))
        raise


def _bind_supervisor(pid):
    """The measured worker must not outlive its sole supervising Linux process."""
    import ctypes
    import signal
    import sys

    require(sys.platform == "linux", "Linux worker required")
    # PR_SET_PDEATHSIG. Check for a death that raced the installation, before loading CUDA.
    require(ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) == 0 and os.getppid() == pid,
            "worker lost supervisor")


def run_gpu(work, ticket, trust, directory, spool, repeat, supervisor_pid):
    def load():
        from .runtime import Runtime

        root = Path(directory)
        base = root / "snapshots" / work["models"]["base"].split("@")[1]
        require(snapshot(base) == digest(trust["base_snapshot"]), "untrusted model snapshot")
        paths = [root / name / "adapter_model.safetensors" for name in ("candidate", "parent", "reference")]
        return Runtime(base, *paths, work["models"])

    try:
        _bind_supervisor(supervisor_pid)
        return execute(work, ticket, trust, spool, repeat, load, prepared=True)
    except BaseException:
        # multiprocessing otherwise prints chained exceptions to service stderr.
        # The private failure record and supervisor exit status carry the evidence.
        raise SystemExit(1) from None


def supervised_run(work, ticket, trust, directory, spool, repeat):
    """Keep a blocked CUDA call inside the authorized window, including startup."""
    from multiprocessing import get_context

    verify_ticket(work, ticket, trust)
    lease = work["lease"]
    _deadline(lease)
    # The operator image uses an immutable package and separate read-only assets.
    for path in (directory, Path(__file__).parent):
        require(os.statvfs(path).f_flag & os.ST_RDONLY, "worker code and assets must be read-only")
    folder, _ = _start(work, ticket, spool, repeat)
    child = None
    started = False
    worker_failure = False
    try:
        child = get_context("spawn").Process(target=run_gpu,
                                             args=(work, ticket, trust, directory, spool, repeat, os.getpid()))
        child.start()
        started = True
        child.join(max(0, lease["expires"] - time.time()))
        if child.is_alive():
            raise TimeoutError("lease expired during inference")
        worker_failure = child.exitcode != 0 and (folder / "failure.json").is_file()
        require(child.exitcode == 0, "worker failed, preserve the complete spool")
        require((folder / "complete.json").is_file(), "worker exited without completion")
    except BaseException as error:
        if started and child.is_alive():
            child.kill()
            child.join()
        if not worker_failure:
            write(folder / "interruption.json", dict(error=type(error).__name__,
                                                     exitcode=child.exitcode if started else None))
        raise
    finally:
        if child is not None:
            child.close()
