"""Keyless worker. Operate only inside the independently controlled GPU lease."""

import hashlib
import itertools
import json
import os
import time
from pathlib import Path

from .runtime import CHOICES, RuntimeFailure
from .screen import canonical, digest, read, require
from .sponsor import ARMS, REPEATS, verify_ticket

WARMUP = "Reply with A only. A. Ready B. Hold C. Cancel"


def write(path, value):
    """Exclusive private write. Any torn record blocks grading and survives inspection."""
    with open(path, "x", encoding="utf-8",
              opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
        json.dump(value, stream, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        stream.flush()
        os.fsync(stream.fileno())


def snapshot(path):
    """Hash a flat immutable local snapshot. Reject executable weights and links."""
    path = Path(path)
    require(path.is_dir() and not path.is_symlink(), "expected immutable model directory")
    files = {}
    for file in sorted(path.iterdir()):
        require(file.is_file() and not file.is_symlink() and
                file.suffix in (".json", ".safetensors", ".jinja", ".model", ".txt"),
                "unexpected base artifact")
        with file.open("rb") as stream:
            files[file.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    require("config.json" in files and any(n.endswith(".safetensors") for n in files),
            "missing base files")
    return canonical(files)


def schedule(work, repeat):
    """Balance all six orders, reverse the order on a fresh second process."""
    require(type(repeat) is int and repeat in REPEATS, "bad pass")
    for arm in ARMS:
        yield "warmup", arm, "chat", WARMUP
    permutations = tuple(itertools.permutations(ARMS))
    tasks = sorted(work["tasks"], key=lambda t: canonical([work["lease"]["plan"], t["id"]]))
    for index, task in enumerate(tasks):
        order = permutations[index % len(permutations)]
        for arm in (reversed(order) if repeat else order):
            yield task["id"], arm, task["lane"], task["prompt"]


def _deadline(lease):
    now = time.time()
    require(lease["issued"] <= now < lease["expires"], "expired or future lease")
    return now


def execute(work, ticket, trust, spool, repeat, load):
    """The spool is an operator-controlled persistent write-once mount across boots."""
    verify_ticket(work, ticket, trust)
    lease = work["lease"]
    require(type(repeat) is int and repeat in REPEATS, "unknown pass")
    started = _deadline(lease)
    root = Path(spool) / lease["lease"]
    if repeat == 0:
        root.mkdir(mode=0o700, exist_ok=False)
    else:
        prior = read(root / "0" / "complete.json")
        require(prior["work"] == canonical(work), "prior run mismatch")
    folder = root / str(repeat)
    folder.mkdir(mode=0o700, exist_ok=False)
    write(folder / "start.json", dict(work=canonical(work), repeat=repeat, started=started))
    index = -1
    try:
        runtime = load()
        require(runtime.hardware() == lease["gpu"], "unexpected GPU")
        receipts = []
        for index, (key, arm, lane, prompt) in enumerate(schedule(work, repeat)):
            _deadline(lease)
            request = dict(index=index, key=key, arm=arm, lane=lane, prompt=prompt)
            write(folder / f"{index}.request", request)
            before = time.monotonic_ns()
            raw = runtime(arm, lane, prompt)
            elapsed = time.monotonic_ns() - before
            response = dict(elapsed_ns=elapsed, raw=raw)
            write(folder / f"{index}.response", response)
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


def run_gpu(work, ticket, trust, directory, spool, repeat):
    def load():
        from .runtime import Runtime

        root = Path(directory)
        base = root / "snapshots" / work["models"]["base"].split("@")[1]
        require(snapshot(base) == digest(trust["base_snapshot"]), "untrusted model snapshot")
        paths = [root / name / "adapter_model.safetensors" for name in ("candidate", "parent", "reference")]
        return Runtime(base, *paths, work["models"])

    return execute(work, ticket, trust, spool, repeat, load)


def supervised_run(work, ticket, trust, directory, spool, repeat):
    """Keep a blocked CUDA call inside the authorized window, including startup."""
    from multiprocessing import get_context

    verify_ticket(work, ticket, trust)
    lease = work["lease"]
    _deadline(lease)
    # The operator image uses an immutable package and separate read-only assets.
    for path in (directory, Path(__file__).parent):
        require(os.statvfs(path).f_flag & os.ST_RDONLY, "worker code and assets must be read-only")
    child = get_context("spawn").Process(target=run_gpu,
                                         args=(work, ticket, trust, directory, spool, repeat))
    child.start()
    try:
        child.join(max(0, lease["expires"] - time.time()))
        if child.is_alive():
            raise TimeoutError("lease expired during inference")
        require(child.exitcode == 0, "worker failed, preserve the complete spool")
    finally:
        if child.is_alive():
            child.kill()
            child.join()
        child.close()
