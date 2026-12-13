"""Bounds and allocation sizes for private collection inputs."""

from contextlib import contextmanager
import io

import pytest

from scripts import collection_review as review


def test_small_input_does_not_request_the_entire_limit(monkeypatch):
    class SmallFile(io.BytesIO):
        def read(self, size=-1):
            assert 0 <= size <= 4
            return super().read(size)

    @contextmanager
    def opened(path, *, maximum, private):
        yield SmallFile(b"abc"), 3

    monkeypatch.setattr(review, "open_bounded_file", opened)
    assert review.read_file("small.json") == b"abc"


@pytest.mark.parametrize("suffix", [b"", b"d", b"de", b"def"])
def test_input_growing_after_stat_still_obeys_the_limit(tmp_path, monkeypatch, suffix):
    path = tmp_path / "input"
    path.write_bytes(b"abc")
    path.chmod(0o600)
    original = review.open_bounded_file

    @contextmanager
    def growing(*args, **kwargs):
        with original(*args, **kwargs) as opened:
            with path.open("ab") as stream:
                stream.write(suffix)
            yield opened

    monkeypatch.setattr(review, "open_bounded_file", growing)
    if len(suffix) > 2:
        with pytest.raises(ValueError, match="input too large"):
            review.read_file(path, maximum=5)
    else:
        assert review.read_file(path, maximum=5) == b"abc" + suffix
