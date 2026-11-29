"""Retained partial evidence must not be reported as a complete training source."""
from scripts import freeze_sales_sandbox as freeze
from tests.lab_arena.sales_training_freeze_test import row


def test_freeze_separates_complete_sources_from_retained_incomplete(monkeypatch, tmp_path):
    passed = row("passed", freeze.CLOSE, 1, True)
    failed = row("failed", freeze.CLOSE, 2, False)
    partial = row("partial", freeze.CLOSE, 3, False)
    partial.update(verified_complete=False, verified_task_pass=None, partial=True,
                   final_turn_present=False, no_loss_turns=partial["label_turns"])
    monkeypatch.setattr(freeze, "packs", lambda *_: iter((r, None, "archive")
                        for r in (passed, failed, partial)))
    manifest = freeze.freeze(tmp_path, tmp_path / "frozen", snapshot="1" * 64)
    assert manifest["runs"] == 3
    assert manifest["training_eligible_runs"] == 2
    assert manifest["retained_incomplete_runs"] == 1
    assert manifest["verified_outcomes"] == {"pass": 1, "fail": 1, "incomplete": 1}
    for recipe in (tmp_path / "frozen" / "arms").glob("*.jsonl"):
        assert '"partial"' not in recipe.read_text()
