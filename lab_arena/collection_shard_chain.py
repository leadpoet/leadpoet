"""Share the approved finalized-chain reader inside one wide worker shard.

Each logical lane receives a private pipe and has at most one running future.
The parent serves bounded JSON reads on those pipes. No listening socket,
miner credentials, SQL, submitted transactions or executable messages cross them.
"""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager, ExitStack
from dataclasses import asdict, dataclass
import json
import math
from multiprocessing import Pipe
from multiprocessing.connection import wait
import os
import secrets
from threading import Thread
import time

from lab_arena import chain
from lab_arena.collection_chain_access import ChainHandshakeThrottled, close_lane_chain, lane_chain
from lab_arena.collection_governor import register_epoch, verified_funding_boundary
from lab_arena.collection_rewards import emission_valuation
from lab_arena.collection_weight_gate import CachedRead, chain_reader
from lab_arena.contracts import require_hotkey
from lab_arena.owner_admission import OwnerAdmission, OwnerAdmissionError, resolve_finalized_owner

LIMIT = 16_384


def _validate(op, arg):
    if op == "owner":
        require_hotkey(arg)
    elif op == "epoch":
        if type(arg) is not bool:
            raise ValueError("invalid finalized epoch read")
    elif op == "valuation":
        if type(arg) is not int or not 0 <= arg < 2**63:
            raise ValueError("invalid epoch boundary")
    elif op not in ("boundary", "weight_age") or arg is not None:
        raise ValueError("unknown shard read")


@dataclass(frozen=True)
class LaneReader:
    connection: object

    def _call(self, op, arg):
        _validate(op, arg)
        tag = secrets.token_hex(8)
        try:
            self.connection.send_bytes(json.dumps([tag, time.monotonic(), op, arg]).encode())
            if not self.connection.poll(180):
                raise chain.ArenaChainError("shard chain reader did not respond")
            answer, status, value = json.loads(self.connection.recv_bytes(LIMIT))
        except (EOFError, OSError, ValueError) as exc:
            raise chain.ArenaChainError("shard chain reader unavailable") from exc
        if answer != tag:
            raise chain.ArenaChainError("shard chain response differs from the request")
        if status == "ok":
            return value
        if status == "cooling":
            raise ChainHandshakeThrottled("sandbox chain connection is cooling down")
        if status == "owner":
            raise OwnerAdmissionError(value)
        raise chain.ArenaChainError("shard finalized read failed")

    def epoch(self, *, batch_storage=False):
        return self._call("epoch", batch_storage)

    def weight_age(self):
        return self._call("weight_age", None)

    def owner(self, hotkey):
        return OwnerAdmission(**self._call("owner", hotkey))

    def prepare(self, database, directory_lock):
        epoch, block, anchor = self._call("boundary", None)
        return register_epoch(database, directory_lock, epoch, block, anchor,
                              lambda number: self._call("valuation", number))


def _native_reads(directory):
    config = chain.ArenaChainConfig(os.environ["LAB_ARENA_CHAIN_ENDPOINT"], 71, "finney", 15)
    cutover = chain.load_arena_cutover()

    previous_graph = previous_head = previous_boundary = None
    # One LastUpdate read per minute serves every lane in the shard.
    weight_age = CachedRead(lambda: _weight_age_now())

    def _weight_age_now():
        with lane_chain(config, directory) as graph:
            return chain_reader(graph)()

    def read(op, arg):
        nonlocal previous_graph, previous_head, previous_boundary
        if op == "weight_age":
            return weight_age()
        # Retain the existing endpoint-wide handshake lock and Retry-After.
        with lane_chain(config, directory) as graph:
            if op in ("epoch", "boundary"):
                # Reuse immutable fields only after this connection proves the
                # same finalized height and hash. No wall-clock freshness window.
                if graph is not previous_graph or graph.finalized_head() != previous_head:
                    previous_graph = None
                    previous_head, previous_boundary = verified_funding_boundary(graph, cutover)
                    previous_graph = graph
                return previous_boundary if op == "boundary" else previous_boundary[0]
            if op == "valuation":
                return emission_valuation(graph, arg)
            return asdict(resolve_finalized_owner(graph, arg))

    return read


def _serve(pipes, stop, read):
    counts = Counter()
    max_wait = 0.0
    report_at = time.monotonic()
    last_boundaries = {}

    def send(pipe, tag, reply):
        """Send one reply, isolating a lane whose pipe went away."""
        try:
            payload = json.dumps(reply, allow_nan=False).encode()
        except (TypeError, ValueError):
            payload = b""
        if not payload or len(payload) > LIMIT:
            payload = json.dumps([tag, "unavailable", None]).encode()
        try:
            pipe.send_bytes(payload)
        except (OSError, EOFError):
            pipe.close()
            if pipe in pipes:
                pipes.remove(pipe)

    while True:
        ready = wait([stop, *pipes])
        if stop in ready:
            return

        # Drain the complete wait() snapshot before proving a boundary. A
        # preparation boundary is the only read that can be shared safely:
        # every request in this batch asks for the same current finalized
        # boundary, while valuation, owner and weight reads stay per-lane.
        requests = []
        for pipe in ready:
            tag = None
            try:
                packet = pipe.recv_bytes(512)
            except (EOFError, OSError):
                pipe.close()
                if pipe in pipes:
                    pipes.remove(pipe)
                continue
            try:
                tag, sent, op, arg = json.loads(packet)
                if not isinstance(tag, str) or len(tag) != 16 or not math.isfinite(sent):
                    raise ValueError("invalid read identity")
                _validate(op, arg)
                if op == "valuation" and arg != last_boundaries.get(pipe):
                    raise ValueError("valuation differs from this lane's finalized boundary")
                max_wait = max(max_wait, time.monotonic() - sent)
                counts[op] += 1
                requests.append((pipe, tag, op, arg))
            except Exception:
                send(pipe, tag, [tag, "unavailable", None])

        boundary = None
        cooling = False
        for pipe, tag, op, arg in requests:
            try:
                if op == "boundary":
                    if cooling:
                        send(pipe, tag, [tag, "cooling", None])
                        continue
                    if boundary is None:
                        boundary = read(op, arg)
                    last_boundaries[pipe] = boundary[1]
                    result = boundary
                else:
                    result = read(op, arg)
                reply = [tag, "ok", result]
            except ChainHandshakeThrottled:
                cooling |= op == "boundary"
                reply = [tag, "cooling", None]
            except OwnerAdmissionError as exc:
                reply = [tag, "owner", exc.code]
            except Exception:
                reply = [tag, "unavailable", None]
            send(pipe, tag, reply)
        if time.monotonic() - report_at >= 60:
            print(json.dumps(dict(status="shard_chain_reads", calls=dict(counts), max_queue_seconds=round(max_wait, 3))),
                  flush=True)
            counts.clear()
            max_wait = 0.0
            report_at = time.monotonic()


@contextmanager
def shard_readers(lanes, directory, *, read=None):
    """One in-process reader thread with one private, disposable pipe per logical lane."""
    with ExitStack() as handles:
        parent_ends, children = [], {}
        for lane in lanes:
            parent, child = Pipe()
            handles.callback(parent.close)
            handles.callback(child.close)
            parent_ends.append(parent)
            children[lane] = LaneReader(child)
        stop_read, stop_write = Pipe(duplex=False)
        handles.callback(stop_read.close)
        handles.callback(stop_write.close)
        native = read is None
        if native:
            read = _native_reads(directory)

        def serve():
            try:
                _serve(parent_ends, stop_read, read)
            finally:
                if native:
                    close_lane_chain()

        thread = Thread(target=serve, name="funded-shard-chain", daemon=True)
        thread.start()
        try:
            yield children
        finally:
            stop_write.send_bytes(b"stop")
            thread.join()
