import json
import stat

import pytest

from lab_arena import contracts, training_thinking
from scripts.render_arena_training_trace import main
from tests.lab_arena.training_thinking_test import full_example


def _example_file(tmp_path):
    source = tmp_path / "example.json"
    source.write_text(contracts.canonical_json(full_example()) + "\n", encoding="utf-8")
    return source


def test_renders_hash_verified_private_raw_and_readable_views(tmp_path):
    source = _example_file(tmp_path)
    output = tmp_path / "views"
    assert main(["--example", str(source), "--output", str(output)]) == 0
    assert stat.S_IMODE(output.stat().st_mode) == 0o700
    assert {path.name for path in output.iterdir()} == {
        "raw-export.json", "readable-trace.json", "readable-trace.md"}
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in output.iterdir())
    assert (output / "raw-export.json").read_bytes() == source.read_bytes()
    report = json.loads((output / "readable-trace.json").read_text())
    assert report["example_hash"] == json.loads(source.read_text())["example_hash"]
    markdown = (output / "readable-trace.md").read_text()
    assert "[Open the raw private export](<raw-export.json>)" in markdown
    assert "Inspect the retained page, then answer." in markdown


def test_streamed_trace_keeps_exact_bytes_without_building_a_markdown_copy(tmp_path, monkeypatch):
    source = _example_file(tmp_path)
    report = training_thinking.readable_trace(json.loads(source.read_bytes()))
    expected = training_thinking.readable_trace_markdown(report, raw_export_name="raw-export.json")

    def no_full_copy(*args, **kwargs):
        pytest.fail("CLI materialized the whole Markdown document")

    monkeypatch.setattr(training_thinking, "readable_trace_markdown", no_full_copy)
    output = tmp_path / "views"
    assert main(["--example", str(source), "--output", str(output)]) == 0
    assert (output / "readable-trace.md").read_bytes() == expected.encode("utf-8")
    assert (output / "readable-trace.json").read_bytes() == (contracts.canonical_json(report) + "\n").encode()


@pytest.mark.parametrize("failure", [ValueError, KeyboardInterrupt])
def test_late_trace_error_removes_only_new_outputs(tmp_path, monkeypatch, failure):
    source = _example_file(tmp_path)
    original = source.read_bytes()
    output = tmp_path / "views"

    def broken_lines(*args, **kwargs):
        yield "partial"
        raise failure()

    monkeypatch.setattr(training_thinking, "readable_trace_lines", broken_lines)
    args = ["--example", str(source), "--output", str(output)]
    if failure is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt):
            main(args)
    else:
        assert main(args) == 1
    assert not output.exists()
    assert source.read_bytes() == original


@pytest.mark.parametrize("width", [0, 1, 2, 3, 4, 32])
def test_trace_preserves_minimum_fence_and_exceeds_longest_run(width):
    value = "text ` " + "`" * width + " end"
    report = {"schema_version": "leadpoet.lab_arena.readable_trace.v1", "runtime": value}
    fence = "`" * max(3, width + 1)
    assert f"\n{fence}\n{value}\n{fence}\n" in training_thinking.readable_trace_markdown(report)


def test_rejects_tampered_export_before_creating_output(tmp_path):
    source = _example_file(tmp_path)
    example = json.loads(source.read_text())
    example["icp"]["industry"] = "tampered"
    source.write_text(contracts.canonical_json(example), encoding="utf-8")
    output = tmp_path / "views"
    assert main(["--example", str(source), "--output", str(output)]) == 1
    assert not output.exists()


def test_never_overwrites_existing_output_directory(tmp_path):
    source = _example_file(tmp_path)
    output = tmp_path / "views"
    output.mkdir()
    sentinel = output / "raw-export.json"
    sentinel.write_text("existing", encoding="utf-8")
    assert main(["--example", str(source), "--output", str(output)]) == 1
    assert sentinel.read_text() == "existing"
    assert list(output.iterdir()) == [sentinel]
