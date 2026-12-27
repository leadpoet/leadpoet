"""Small bounded binary reads that do not preallocate the entire limit."""

from __future__ import annotations

from typing import BinaryIO


READ_CHUNK_BYTES = 64 * 1024


def read_bounded(stream: BinaryIO, limit: int, *, error: str,
                 error_type: type[ValueError] = ValueError) -> bytearray:
    """Read through EOF, raising *error* if more than *limit* bytes arrive.

    Reading in fixed-size chunks keeps a small input from causing an allocation
    proportional to the configured limit. This works for both regular files
    and streams such as ``gzip.GzipFile`` whose decompressed size is unknown.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("invalid_read_limit")
    result = bytearray()
    while True:
        chunk = stream.read(min(READ_CHUNK_BYTES, limit + 1 - len(result)))
        if not chunk:
            return result
        result.extend(chunk)
        if len(result) > limit:
            raise error_type(error)
