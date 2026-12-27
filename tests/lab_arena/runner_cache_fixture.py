"""Allow unprivileged runners to evict their disposable read-only source trees."""

import os

from lab_arena import runner


def allow_source_eviction(tmp_path, monkeypatch):
    remove = runner._remove_cache_path
    root = tmp_path.resolve()

    def remove_as_owner(path):
        # The deployed runner can unlink files in read-only directories. Give
        # the test owner that ability only at eviction, never during a lease.
        if path.name.startswith("submission-") and not path.is_symlink():
            assert path.parent.resolve().is_relative_to(root)
            for directory, _, _ in os.walk(path, followlinks=False):
                os.chmod(directory, 0o700)
        remove(path)

    monkeypatch.setattr(runner, "_remove_cache_path", remove_as_owner)
