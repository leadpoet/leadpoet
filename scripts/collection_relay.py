"""Connect the isolated validator and gateway workers via the operator's verified SSH aliases."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

from scripts.collection_review import read_file


def validate_command(command):
    if (
        not isinstance(command, list)
        or not command
        or not all(isinstance(s, str) and s and "\x00" not in s for s in command)
    ):
        raise ValueError("invalid worker command")


def run_peer(host, command, stdin, stdout):
    return subprocess.Popen(
        [
            "ssh",
            "-T",
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "ForwardAgent=no",
            "-o",
            "ConnectTimeout=12",
            host,
            shlex.join(command),
        ],
        stdin=stdin,
        stdout=stdout,
        close_fds=True,
    )


def relay(gateway_command, validator_command):
    # The operator shell never parses, logs or stores the private protocol.
    # Only the two children retain the pipe descriptors after launch.
    deadline = time.monotonic() + 2 * 3600
    with ExitStack() as workers:
        with ExitStack() as pipes:
            up, down = (os.pipe() for _ in range(2))
            for fd in (*up, *down):
                pipes.callback(os.close, fd)
            gateway = run_peer("leadpoet-gateway-ssm", gateway_command, up[0], down[1])
            workers.callback(_close, gateway)
            validator = run_peer(
                "leadpoet-validator-ssm", validator_command, down[0], up[1]
            )
            workers.callback(_close, validator)
        try:
            g = gateway.wait(timeout=max(1, deadline - time.monotonic()))
            v = validator.wait(timeout=max(1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            raise RuntimeError("collection relay timed out") from None
        if g or v:
            raise RuntimeError(f"collection relay failed (gateway={g}, validator={v})")


def _close(child):
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--worker-commands",
        type=Path,
        required=True,
        action="append",
        help="private gateway and validator argv file for one research run (repeat per case)",
    )
    p.add_argument("--workers", type=int, default=1, help="maximum simultaneous private relay pairs")
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")
    pairs = []
    for path in args.worker_commands:
        commands = json.loads(read_file(path))
        if not isinstance(commands, dict) or set(commands) != {"gateway", "validator"}:
            raise ValueError("both worker commands required")
        for command in commands.values():
            validate_command(command)
        pairs.append((commands["gateway"], commands["validator"]))
    if len(pairs) == 1:
        relay(*pairs[0])
        return
    # Each session owns both SSH connections and both pipes. No private frames
    # are multiplexed. A failed pack must not prevent other licensed work.
    with ThreadPoolExecutor(max_workers=min(args.workers, len(pairs))) as workers:
        pending = [workers.submit(relay, *pair) for pair in pairs]
        try:
            failed = [str(i) for i, future in enumerate(pending, 1) if future.exception() is not None]
        finally:
            for future in pending:
                future.cancel()  # Leave unstarted packs unclaimed on operator interruption.
    if failed:
        raise RuntimeError(f"{len(failed)} of {len(pairs)} collection relays failed (packs {', '.join(failed)})")


if __name__ == "__main__":
    main()
