"""Check exact private receipt identity across the planning and operator interfaces."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os

import pytest

from scripts import collection_p_panel, collection_queue_receipts as receipts, collection_ranked_prospecting


@pytest.mark.parametrize("planner", ["ranked", "panel"])
def test_private_receipt_does_not_depend_on_operator_umask(tmp_path, capsys, planner):
    path = tmp_path / "private" / "canary.json"
    command, flags = (collection_ranked_prospecting.cli, []) if planner == "ranked" else (collection_p_panel.cli, ["--stage", "price_check"])
    old = os.umask(0o022)
    try:
        assert command(["plan", *flags, "--scope", "canary", "--receipt", str(path)]) == 0
    finally:
        os.umask(old)
    assert path.stat().st_mode & 0o077 == 0
    assert sha256(path.read_bytes()).hexdigest() == json.loads(capsys.readouterr().out)["scope_sha256"]


def test_review_reads_exact_bytes_and_exposes_only_totals_and_hashes(tmp_path, capsys):
    files = [tmp_path / "first", tmp_path / "rest"]
    for path, scope in zip(files, ("canary", "remainder")):
        collection_ranked_prospecting.preview(scope, path=path)
    # Reformatting a file changes its reviewed digest even if its slots are identical.
    files[1].write_bytes(files[1].read_bytes().rstrip())
    receipts.main(list(map(str, files)))
    assert json.loads(capsys.readouterr().out) == {
        "slot_count": 72, "max_spend_microusd": 419_760_000,
        "scopes": [{"scope_sha256": sha256(path.read_bytes()).hexdigest(), "slot_count": size,
                    "max_spend_microusd": cap}
                   for path, size, cap in zip(files, (2, 70), (11_660_000, 408_100_000))],
    }


def test_overlap_rejected_across_scopes_without_printing_private_data(tmp_path, capsys):
    files = [tmp_path / "private-canary", tmp_path / "private-full"]
    for path, scope in zip(files, ("canary", None)):
        collection_p_panel.preview("price_check", scope, path=path)
    with pytest.raises(SystemExit) as stopped:
        receipts.main(list(map(str, files)))
    output = capsys.readouterr()
    assert stopped.value.code == 2 and not output.out
    assert "overlapping" in output.err and "private-canary" not in output.err and "pool-" not in output.err


@pytest.mark.parametrize("index, value", [
    (0, ""), (1, True), (1, -1), (1, 4096), (2, None), (3, "bad\x00model"),
    (4, -1), (5, False), (5, 1.5), (5, 0), (5, 1 << 63),
])
def test_invalid_slot_never_published(tmp_path, index, value):
    row = ["batch", 0, "scenario", "model", 1, 5]
    row[index] = value
    with pytest.raises(ValueError):
        receipts.prepare("scope", [row], tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_two_planners_cannot_replace_or_mix_receipts(tmp_path):
    path = tmp_path / "scope"

    def publish(scope):
        try:
            return collection_ranked_prospecting.preview(scope, path=path)[1]["scope_sha256"]
        except ValueError as exc:
            assert "overwrite" in str(exc)
            return None

    with ThreadPoolExecutor(max_workers=2) as planners:
        results = list(planners.map(publish, ["canary", "remainder"]))
    assert results.count(None) == 1 and sha256(path.read_bytes()).hexdigest() in results
    assert list(tmp_path.iterdir()) == [path]


def test_refuse_ambiguous_or_nonprivate_receipts(tmp_path):
    path = tmp_path / "scope"
    collection_ranked_prospecting.preview("canary", path=path)
    path.chmod(0o644)
    with pytest.raises(ValueError):
        receipts.review([path])
    path.chmod(0o600)
    path.write_bytes(b'{"scope":"other",' + path.read_bytes()[1:])
    with pytest.raises(ValueError, match="ambiguous"):
        receipts.review([path])
