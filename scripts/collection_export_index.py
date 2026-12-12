"""Byte limits and reads for the cumulative, content-addressed private export index."""

from scripts.collection_review import open_bounded_file

# 477k members occupied 128 MiB on Dec 12. The index grows across all draws;
# individual manifests and trajectories retain their original, smaller bounds.
MAX_INDEX_BYTES = 512 << 20
CHUNK_BYTES = 1 << 20


def read_index_bytes(path):
    with open_bounded_file(path, maximum=MAX_INDEX_BYTES) as (stream, initial_size):
        # Allocate for the actual immutable file, not the maximum size of a future index.
        data = stream.read(initial_size + 1)
        if len(data) > initial_size:
            raise ValueError("private export index grew during read")
        return data


def matches_index_file(path, candidate):
    """Compare a repeat publication without holding a second complete index in memory."""
    with open_bounded_file(path, maximum=MAX_INDEX_BYTES) as (saved, _):
        candidate.seek(0)
        while block := candidate.read(CHUNK_BYTES):
            if block != saved.read(len(block)):
                return False
        return not saved.read(1)
