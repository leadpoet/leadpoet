"""Cross-check immutable registration against the exact opening release."""
from pathlib import Path
import re


def test_only_registered_first_two_per_model_are_enabled():
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    registration = (scripts / "1105-sales-1000-recovery32-disabled-registration.sql").read_text()
    release = (scripts / "1108-sales-1000-recovery32-enable-openings.sql").read_text()
    expected = set(re.findall(
        r"\('([a-f0-9]{64})', (\d+), '(pool-[a-f0-9]{64})', 'opening', 2, (\d+)\)", registration
    ))
    actual = re.findall(r"\('([a-f0-9]{64})', '(pool-[a-f0-9]{64})', (\d+), (\d+)\)", release)
    assert len(actual) == len(expected) == 3
    assert {(key, n, batch, amount) for key, batch, n, amount in actual} == expected
    assert sum(int(amount) for *_, amount in actual) == 256114
    assert "UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=ANY(keys) AND NOT enabled" in release
    assert len(re.findall(r"\b(?:UPDATE|DELETE|INSERT|ALTER|GRANT|TRUNCATE)\b", release, re.I)) == 1
    for term in ("changed NOT IN (0,3)", "public.collection_selected_slots", "arena_ops.priority_audit",
                 "public.collection_jobs", "public.collection_evaluation_release_v1", "sales_recovery_link"):
        assert term in release
