"""Re-derive the EO000 opening and all commitments from the disabled registration."""
from hashlib import sha256
import json
from pathlib import Path

from scripts.collection_queue_receipts import prepare


def test_1209_is_bound_to_the_two_original_probes():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    registration = (scripts / "1208-register-muse-origins-disabled.sql").read_bytes()
    release = (scripts / "1209-approve-eo000-canary.sql").read_text()
    _, payload, _ = registration.split(b"$pins$")
    plan = json.loads(payload)
    assert sha256(payload).hexdigest() in release
    assert plan["source"] in release and plan["stem"] == "EO"
    batches, scopes = [], []
    for wave, row in enumerate(plan["batches"]):
        prefix = f"EO{wave:03d}"
        assert row["prefix"] == prefix
        batches.append(row["batch"])
        for kind, first, stop in (("canary", 0, 2), ("held", 2, 20)):
            _, summary = prepare(f"base-skills-muse-{prefix.lower()}-{first}-{stop}", [
                [row["batch"], i, f"{prefix}-s{i+1}", "meta/muse-glimmer-1.5", 1, 22500]
                for i in range(first, stop)
            ])
            assert all(row[kind][k] == v for k, v in summary.items())
            scopes.append(summary["scope_sha256"])
    assert len(set(batches)) == len(batches) == 96
    assert len(set(scopes)) == len(scopes) == 192
    assert f"opening constant text := '{scopes[0]}'" in release
    for items in (batches, scopes):
        assert sha256(",".join(items).encode()).hexdigest() in release


def test_opening_keeps_both_post_commit_readiness_checks():
    """1208 commits the roster before final constraint and restricted-mode checks."""
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    registration = (scripts / "1208-register-muse-origins-disabled.sql").read_text()
    opening = (scripts / "1209-approve-eo000-canary.sql").read_text()
    guard, write = opening.split("UPDATE arena_ops.approved_scopes")
    assert "SET enabled=true WHERE scope_sha256=opening AND NOT enabled" in write
    for check in ("conname='collection_synthetic_key_scope' AND contype='c' AND convalidated",
                  "NOT EXISTS (SELECT FROM public.collection_selected_slots)"):
        assert check in registration.split("DO $release$")[-1]
        assert check in guard
