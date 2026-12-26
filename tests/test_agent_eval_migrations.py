"""Offline replay of migration-number collisions seen in SN71 history."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


HISTORICAL_RENUMBERINGS = (
    # 4291b07f3 moved the precedence-pair migration after a concurrent 1134 claim.
    (1134, 1135, "register-precedence-pair-opening.sql", "4291b07f3"),
    # ac94f5e10 moved the open-serving roster after main claimed 992.
    (992, 993, "open-serving-p9-screen-rosters.sql", "ac94f5e10"),
    # 31abf9e09 moved the round-run index after admission took 687.
    (687, 688, "lab-arena-round-run-index.sql", "31abf9e09"),
)


def _load_current_numbering_guard():
    """Load the repository's real numbering helper without copying its logic."""
    repo_root = Path(__file__).resolve().parents[1]
    guard_path = repo_root / "tests" / "lab_arena" / "test_lab_arena_migration_sql.py"
    spec = importlib.util.spec_from_file_location("sn71_current_migration_guard", guard_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load migration guard at {guard_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("claimed_number", "corrected_number", "candidate_stem", "revision"),
    HISTORICAL_RENUMBERINGS,
    ids=[revision for _, _, _, revision in HISTORICAL_RENUMBERINGS],
)
def test_current_guard_rejects_historical_collision_and_accepts_renumbered_candidate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    claimed_number: int,
    corrected_number: int,
    candidate_stem: str,
    revision: str,
) -> None:
    guard = _load_current_numbering_guard()
    # Keep this replay focused on the generic uniqueness rule. The source guard's
    # sealed historical exceptions are unrelated to these new migration numbers.
    monkeypatch.setattr(guard, "FROZEN_MIGRATION_COLLISIONS", {})

    scripts = tmp_path / "scripts"
    scripts.mkdir()
    existing = scripts / f"{claimed_number}-existing-main.sql"
    candidate = scripts / f"{claimed_number}-{candidate_stem}"
    existing.write_text("SELECT 1;\n", encoding="utf-8")
    candidate.write_text("SELECT 2;\n", encoding="utf-8")
    candidate_bytes = candidate.read_bytes()

    with pytest.raises(AssertionError) as collision:
        guard._assert_migration_numbering(scripts)
    message = str(collision.value)
    assert str(claimed_number) in message
    assert existing.name in message
    assert candidate.name in message

    corrected = candidate.with_name(f"{corrected_number}-{candidate_stem}")
    candidate.rename(corrected)
    numbered = guard._assert_migration_numbering(scripts)

    assert numbered[claimed_number] == [existing.name]
    assert numbered[corrected_number] == [corrected.name]
    assert corrected.read_bytes() == candidate_bytes
