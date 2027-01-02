"""Repeated export proofs reuse local copies of content-addressed objects only."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from hashlib import sha256

from lab_arena.collection_journal import CACHE_MAX_OBJECT_BYTES, ExportReads, VerifiedObjectCache


class Store:
    def __init__(self, objects):
        self.objects = dict(objects)
        self.reads = []

    def get_bounded(self, ref, limit):
        self.reads.append(ref)
        data = self.objects[ref]
        if len(data) > limit:
            raise ValueError("object exceeds source size limit")
        return data

    def get_optional_bounded(self, ref, limit):
        self.reads.append(ref)
        return self.objects.get(ref)


def artifact(kind, data):
    return f"collection/batch/run/{kind}-{sha256(data).hexdigest()}.json"


def reader(store, cache):
    return ExportReads(store, ThreadPoolExecutor(max_workers=2), 2, cache=cache)


def test_a_second_proof_reads_a_content_addressed_object_from_the_cache(tmp_path):
    data = b'{"turn":1}'
    key = artifact("provider-0001", data)
    store = Store({key: data})
    cache = VerifiedObjectCache(tmp_path)

    assert reader(store, cache).get_bounded(key, 1024) == data
    assert reader(store, VerifiedObjectCache(tmp_path)).get_bounded(key, 1024) == data
    assert store.reads == [key]


def test_cache_reads_the_checked_file_size_and_rejects_an_appended_byte(tmp_path, monkeypatch):
    data = b'{"small":true}'
    key = artifact("provider", data)
    cache = VerifiedObjectCache(tmp_path)
    cache.put(key, data)
    path = cache._path(cache.today.isoformat(), key)
    original = type(path).open
    sizes = []
    append = False

    def opened(self, *args, **kwargs):
        stream = original(self, *args, **kwargs)
        if self == path and args == ("rb",):
            read = stream.read

            def measured(size=-1):
                sizes.append(size)
                if append:
                    with original(path, "ab") as writer:
                        writer.write(b"!")
                return read(size)

            stream.read = measured
        return stream

    monkeypatch.setattr(type(path), "open", opened)
    assert cache.get(key, CACHE_MAX_OBJECT_BYTES) == data
    assert sizes == [len(data) + 1]
    append = True
    assert cache.get(key, CACHE_MAX_OBJECT_BYTES) is None
    assert sizes == [len(data) + 1] * 2


def test_mutable_pointers_and_journal_events_are_always_read_from_s3(tmp_path):
    keys = ["collection/batch/run/saved/provider-0001.json", "collection/batch/run/events/00000.json",
            "collection/batch/run/events/index.json", "collection/batch/run/interruption.json"]
    store = Store({key: b"{}" for key in keys})
    cache = VerifiedObjectCache(tmp_path)

    for _ in range(2):
        for key in keys:
            reader(store, cache).get_optional_bounded(key, 1024)
    assert store.reads == keys + keys


def test_a_changed_cached_copy_is_ignored_and_the_original_is_read(tmp_path):
    data = b'{"turn":2}'
    key = artifact("wire-generate-2", data)
    store = Store({key: data})
    cache = VerifiedObjectCache(tmp_path)
    reader(store, cache).get_bounded(key, 1024)
    [copy] = (tmp_path / date.today().isoformat()).glob("*/*.json")
    copy.write_bytes(b'{"turn":3}')

    assert reader(store, cache).get_bounded(key, 1024) == data
    assert store.reads == [key, key]


def test_bytes_that_do_not_match_their_key_are_never_cached(tmp_path):
    key = "collection/batch/run/settings-" + "0" * 64 + ".json"
    store = Store({key: b"not the named bytes"})
    cache = VerifiedObjectCache(tmp_path)

    for _ in range(2):
        reader(store, cache).get_bounded(key, 1024)
    assert store.reads == [key, key]


def test_the_size_limit_still_comes_from_the_original_read(tmp_path):
    data = b"x" * 64
    key = artifact("packet", data)
    store = Store({key: data})
    cache = VerifiedObjectCache(tmp_path)
    reader(store, cache).get_bounded(key, 1024)

    try:
        reader(store, cache).get_bounded(key, 8)
    except ValueError:
        pass
    else:
        raise AssertionError("a cached copy bypassed the caller's size limit")
    assert store.reads == [key, key]


def test_read_only_cache_leaves_untrusted_and_oversized_copies_to_the_store(tmp_path):
    cache = VerifiedObjectCache(tmp_path / "copies", read_only=True)
    assert not cache.root.exists()
    large = b"x" * (CACHE_MAX_OBJECT_BYTES + 1)
    for data, copy in [(b"valid", b"changed"), (large, large)]:
        key = artifact("calls", data)
        store = Store({key: data})
        entry = cache._path(date.today().isoformat(), key)
        entry.parent.mkdir(parents=True, exist_ok=True)
        entry.write_bytes(copy)
        assert reader(store, cache).get_bounded(key, len(data) * 2) == data
        assert store.reads == [key]
        assert entry.read_bytes() == copy


def test_old_days_are_removed_and_a_reused_copy_moves_to_today(tmp_path):
    data = b'{"kept":true}'
    key = artifact("split", data)
    today = date(2026, 12, 9)
    VerifiedObjectCache(tmp_path, today=today - timedelta(days=5)).put(artifact("calls", b"old"), b"old")
    VerifiedObjectCache(tmp_path, today=today - timedelta(days=1)).put(key, data)

    cache = VerifiedObjectCache(tmp_path, today=today)
    assert not (tmp_path / (today - timedelta(days=5)).isoformat()).exists()
    assert cache.get(key, 1024) == data

    later = VerifiedObjectCache(tmp_path, today=today + timedelta(days=1))
    assert later.get(key, 1024) == data


def test_primed_manifest_documents_use_the_cache(tmp_path):
    data = b'{"settings":true}'
    digest = sha256(data).hexdigest()
    key = f"collection/batch/run/settings-{digest}.json"
    store = Store({key: data})
    manifest = {"settings": {"key": key, "sha256": "sha256:" + digest}}

    for _ in range(2):
        reads = reader(store, VerifiedObjectCache(tmp_path))
        reads.prime("batch", "run", manifest)
        assert reads.get_bounded(key, 1024) == data
    assert store.reads == [key]


def test_equal_bytes_under_another_run_key_are_not_served_from_the_cache(tmp_path):
    data = b'{"same":"settings"}'
    digest = sha256(data).hexdigest()
    first = f"collection/batch/run-a/settings-{digest}.json"
    missing = f"collection/batch/run-b/settings-{digest}.json"
    store = Store({first: data})
    cache = VerifiedObjectCache(tmp_path)
    reader(store, cache).get_bounded(first, 1024)

    assert reader(store, cache).get_optional_bounded(missing, 1024) is None
    try:
        reader(store, cache).get_bounded(missing, 1024)
    except KeyError:
        pass
    else:
        raise AssertionError("another run's copy stood in for a missing object")


def test_a_cache_that_cannot_be_created_leaves_reads_on_s3(tmp_path):
    blocked = tmp_path / "file"
    blocked.write_text("not a directory")
    assert VerifiedObjectCache.open(blocked / "cache") is None
