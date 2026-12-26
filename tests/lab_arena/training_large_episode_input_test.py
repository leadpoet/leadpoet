import gzip
import json
import weakref

import pytest

from scripts import prepare_arena_training_dataset as cli


def test_dataset_writer_streams_records_and_keeps_exact_private_bytes(tmp_path):
    import os
    import stat

    path = tmp_path / "train.jsonl"

    size = 1024 * 1024

    def rows():
        yield {"title": "Ω𐍈", "body": "x" * size}
        # A large first record must reach the file before requesting the next.
        assert path.stat().st_size >= size
        yield {"text": "two\nlines"}

    cli._write_private(path, rows())
    expected = '{"body":"' + "x" * size + '","title":"Ω𐍈"}\n{"text":"two\\nlines"}\n'
    encoded = expected.replace("\n", os.linesep).encode("utf-8")
    assert path.read_bytes() == encoded
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    with pytest.raises(FileExistsError):
        cli._write_private(path, [])
    assert path.read_bytes() == encoded
    empty = tmp_path / "eval.jsonl"
    cli._write_private(empty, [])
    assert empty.read_bytes() == b""


def test_dataset_writer_discards_only_its_interrupted_file(tmp_path):
    path = tmp_path / "train.jsonl"

    def interrupted():
        yield {"text": "private"}
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        cli._write_private(path, interrupted())
    assert not path.exists()


def test_gzip_input_preserves_complete_strings_and_stable_directory_order(tmp_path):
    documents = [{"text": "unchanged Ω\n" * 100}, {"text": "second"}]
    (tmp_path / "b.json").write_text(json.dumps(documents[1]))
    (tmp_path / "a.json.gz").write_bytes(gzip.compress(json.dumps(documents[0]).encode()))
    assert list(cli._examples([tmp_path], max_example_bytes=10000)) == documents


@pytest.mark.parametrize("compressed", [False, True])
def test_decompressed_limit_is_exact_and_source_untouched(tmp_path, compressed):
    raw = json.dumps({"text": "a" * 10000}).encode()
    path = tmp_path / ("example.json.gz" if compressed else "example.json")
    original = gzip.compress(raw) if compressed else raw
    path.write_bytes(original)
    assert list(cli._examples([path], max_example_bytes=len(raw))) == [json.loads(raw)]
    with pytest.raises(ValueError, match="example_too_large"):
        list(cli._examples([path], max_example_bytes=len(raw) - 1))
    assert path.read_bytes() == original


def test_review_decisions_read_incrementally_and_preserve_jsonl(tmp_path, monkeypatch):
    path = tmp_path / "review.jsonl"
    raw = b'{"review":"one"}\r\n\n' + b' ' * 70000 + b'{"review":"two"}'
    path.write_bytes(raw)
    original = type(path).open

    def open_review(*args, **kwargs):
        stream = original(*args, **kwargs)
        read = stream.read

        def bounded_read(size=-1):
            assert 0 < size <= 64 * 1024
            return read(size)

        stream.read = bounded_read
        return stream

    monkeypatch.setattr(type(path), "open", open_review)
    assert cli._review_decisions(path) == [{"review": "one"}, {"review": "two"}]
    monkeypatch.setattr(cli, "MAX_REVIEW_BYTES", len(raw) - 1)
    with pytest.raises(ValueError, match="review_decisions_too_large"):
        cli._review_decisions(path)


@pytest.mark.parametrize("payload", [b'{"text":', b'{} {}', b'[]'])
def test_rejects_incomplete_multiple_or_nonobject_json(tmp_path, payload):
    path = tmp_path / "example.json.gz"
    path.write_bytes(gzip.compress(payload))
    with pytest.raises(ValueError):
        list(cli._examples([path]))


def test_rejects_corrupt_gzip_and_compression_bomb(tmp_path):
    path = tmp_path / "example.json.gz"
    path.write_bytes(gzip.compress(b'{"text":"' + b'a' * 1000000 + b'"}'))
    with pytest.raises(ValueError, match="example_too_large"):
        list(cli._examples([path], max_example_bytes=1000))
    path.write_bytes(path.read_bytes()[:-5])
    with pytest.raises((EOFError, OSError)):
        list(cli._examples([path], max_example_bytes=2000000))


def test_multiple_episodes_release_previous_document_before_next_parse(tmp_path, monkeypatch):
    for index in range(3):
        (tmp_path / f'{index}.json').write_text(json.dumps({"index": index}))
    class TrackedDict(dict):
        pass

    refs = []
    loads = cli.json.loads

    def tracked_loads(raw):
        assert not any(ref() is not None for ref in refs)
        document = TrackedDict(loads(raw))
        refs.append(weakref.ref(document))
        return document

    monkeypatch.setattr(cli.json, "loads", tracked_loads)
    iterator = cli._examples([tmp_path], max_example_bytes=100)
    for index in range(3):
        document = next(iterator)
        assert document["index"] == index
        del document
    with pytest.raises(StopIteration):
        next(iterator)
    assert not any(ref() is not None for ref in refs)


@pytest.mark.parametrize("valid_final_source", [False, True])
def test_grouping_sources_release_before_next_parse_and_record_iteration(valid_final_source):
    from lab_arena import training_dataset
    from tests.lab_arena.training_dataset_test import example, row, claim

    class TrackedDict(dict):
        pass

    refs = []

    def grouping_sources():
        for index in range(3):
            assert not any(ref() is not None for ref in refs)
            source = TrackedDict(example(f"source-{index}", [row(0, claim(), "qualified")]))
            if index == 2 and not valid_final_source:
                source["example_hash"] = "invalid"
            refs.append(weakref.ref(source))
            yield source
            del source

    def record_sources():
        assert not any(ref() is not None for ref in refs)
        yield example("selected", [row(0, claim(), "qualified")])

    splits, _ = training_dataset.build(record_sources(), split_sources=grouping_sources())
    assert sum(len(splits[key]) for key in ("train", "eval")) == 1
    assert not any(ref() is not None for ref in refs)


def test_report_batch_limit_counts_decompressed_bytes(tmp_path):
    paths = []
    raw = json.dumps({"text": "a" * 1000}).encode()
    for index in range(2):
        path = tmp_path / f"{index}.json.gz"
        path.write_bytes(gzip.compress(raw))
        paths.append(path)
    with pytest.raises(ValueError, match="example_too_large"):
        list(cli._examples(paths, max_example_bytes=2 * len(raw), max_total_bytes=len(raw)))


@pytest.mark.parametrize("module_name", [
    "prepare_arena_training_dataset", "prepare_arena_agent_dataset",
    "prepare_arena_full_thinking_dataset", "report_arena_training",
])
def test_cli_later_corrupt_episode_leaves_source_and_no_partial_output(tmp_path, module_name):
    import importlib

    module = importlib.import_module("scripts." + module_name)
    source = tmp_path / "sources"
    source.mkdir()
    (source / "a.json").write_text('{}')
    bad = source / "b.json.gz"
    original = gzip.compress(b'{"incomplete":')
    bad.write_bytes(original)
    output = tmp_path / "output"
    assert module.main(["--examples", str(source), "--output", str(output),
                        "--max-example-bytes", "10000"]) == 1
    assert not output.exists()
    assert bad.read_bytes() == original


def test_full_thinking_multi_episode_global_split_and_manifest_golden():
    import copy
    from lab_arena import training_dataset, training_thinking
    from tests.lab_arena.training_thinking_test import full_example
    from tests.lab_arena.training_steps_test import seal
    from tests.lab_arena.training_thinking_reuse_test import historical_provenance_projection

    first = full_example()
    second = copy.deepcopy(first)
    second["round_id"] = "arena-20261028-000002"
    seal(second)
    splits, manifest = training_thinking.build(iter([first, second, first]))
    assert manifest['training_permission'] == training_dataset.TRAINING_PERMISSION
    assert manifest['training_permission']['scope'] == 'operator_authorization_only'
    # Bind the shared source graph, cross-source dedup, and coverage.
    with historical_provenance_projection():
        historical_splits, historical_manifest = training_thinking.build(iter([first, second, first]))
    assert historical_manifest["dataset_version"] == "sha256:4b8067822b5508c8c787facf305445b7d22d7af138859acba3598bd7a72693f5"
    projected = copy.deepcopy(splits)
    for split in ("train", "eval"):
        for row in projected[split]:
            for ref in row["source_refs"]:
                ref.pop("training_provenance")
    assert projected == historical_splits
    previous_manifest = copy.deepcopy(manifest)
    previous_manifest['training_permission'] = copy.deepcopy(historical_manifest['training_permission'])
    previous_manifest["source_dataset_version"] = historical_manifest["source_dataset_version"]
    previous_manifest.pop("dataset_version")
    from lab_arena import contracts
    previous_manifest["dataset_version"] = contracts.document_hash(previous_manifest)
    assert previous_manifest == historical_manifest
    assert manifest["coverage"]["distinct_verified_exports"] == 2
    assert not (splits["train"] and splits["eval"])
