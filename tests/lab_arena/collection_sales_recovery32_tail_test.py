"""The first-turn recovery release has no history continuations."""
from pathlib import Path
import re

from lab_arena.collection_sales_recovery_index import BATCHES


def test_exact_recovery_tail_scopes():
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    registration = (scripts / "1105-sales-1000-recovery32-disabled-registration.sql").read_text()
    release = (scripts / "1110-sales-1000-recovery32-first-turn-release.sql").read_text()
    expected = set(re.findall(
        r"\('([a-f0-9]{64})', (\d+), '(pool-[a-f0-9]{64})', 'tail', (\d+), (\d+)\)", registration
    ))
    actual = re.findall(r"\('([a-f0-9]{64})', '(pool-[a-f0-9]{64})', (\d+), (\d+), (\d+)\)", release)
    assert len(actual) == 5
    assert {(key, n, batch, count, cap) for key, batch, n, count, cap in actual} == {
        row for row in expected if row[2] in BATCHES
    }
    assert sum(int(row[3]) for row in actual) == 21
    assert sum(int(row[4]) for row in actual) == 261817
    assert "l.first_recovery_turn=0" in release
    assert "public.collection_evaluation_canary_complete_v1" in release
    assert "public.collection_verified_generator_bill_v1" in release
    assert "changed NOT IN (0,5)" in release
    assert "INSERT INTO" not in release
