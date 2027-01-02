"""Bounded reads and ordered scans of the private export index."""

from collections import deque
from hashlib import sha256
from itertools import islice
import json

from scripts.collection_review import open_bounded_file, read_file

# 477k members occupied 128 MiB on Dec 12. The index grows across all draws;
# individual manifests and trajectories retain their original, smaller bounds.
MAX_INDEX_BYTES = 512 << 20
CHUNK_BYTES = 1 << 20


def read_index_bytes(path):
    return read_file(path, maximum=MAX_INDEX_BYTES)


def read_release_offers(path, digest, *, mismatch="release index changed"):
    """Read release decisions without holding the full per-run ledger for every group."""
    raw = read_index_bytes(path)
    if sha256(raw).hexdigest() != digest:
        raise ValueError(mismatch)

    def without_members(fields):
        # The decoder visits children first. Drop the ledger as each group
        # finishes, keeping released IDs, diagnostics and exclusions intact.
        if "members" in fields and ("released" in fields or "held" in fields or "queued" in fields):
            del fields["members"]
        return fields

    # Match json.loads(bytes) while releasing the input before allocating
    # the decoded offers. A full index can reach 512 MiB.
    text = raw.decode(json.detect_encoding(raw), "surrogatepass")
    del raw
    return json.loads(text, object_hook=without_members)["offers"]


def matches_index_file(path, candidate):
    """Compare a repeat publication without holding a second complete index in memory."""
    with open_bounded_file(path, maximum=MAX_INDEX_BYTES) as (saved, _):
        candidate.seek(0)
        while block := candidate.read(CHUNK_BYTES):
            if block != saved.read(len(block)):
                return False
        return not saved.read(1)


def scan_parts(offers, target, *, consume=False):
    """Group adjacent batches by released rows, never splitting an archive."""
    part = {}
    size = 0
    for batch in sorted(offers):
        cases = offers.pop(batch) if consume else offers[batch]
        part[batch] = cases
        # Empty batches still need identity checks and take space in the work queue.
        size += max(1, sum(len(group.get("released", ())) for group in cases.values()))
        if size >= target:
            yield part
            part = {}
            size = 0
    if part:
        yield part


def ordered_results(jobs, limit):
    """Consume lazy submissions in order. Executor.map on Python 3.11 queues the entire snapshot."""
    pending = deque(islice(jobs, limit))
    while pending:
        result = pending.popleft().result()
        pending.extend(islice(jobs, 1))
        yield result
