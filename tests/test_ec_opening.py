"""Recompute the full EC inventory from the exact disabled registration, without any private requests."""
from hashlib import sha256
import json
from pathlib import Path

from scripts.collection_queue_receipts import prepare

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_ec000_opens_only_the_original_pair():
    registration, = SCRIPTS.glob("1240-*.sql")
    registration = registration.read_bytes()
    review = registration.split(b"$pins$")[1]
    plan = json.loads(review)
    opening = (SCRIPTS / "1241-open-ec000-economic.sql").read_text()
    assert plan["card"] == "glimmer-economic-complexity-2026-12-26"
    assert plan["stem"] == "EC" and plan["status"] == "review_only"
    assert sha256(registration).hexdigest() in opening and sha256(review).hexdigest() in opening
    assert plan["source"] in opening and plan["roster"] in opening

    batches, scopes = [], []
    for i, row in enumerate(plan["batches"]):
        prefix = f"EC{i:03d}"
        assert row["prefix"] == prefix and row["slots"] == 20 and row["repeat"] == 1
        assert row["model"] == "meta/muse-glimmer-1.5" and row["route"] == "deepinfra/fp4"
        batches.append(row["batch"])
        for part, start, stop in (("canary", 0, 2), ("held", 2, 20)):
            _, summary = prepare(f"base-skills-muse-{prefix.lower()}-{start}-{stop}", [
                [row["batch"], slot, f"{prefix}-s{slot+1}", row["model"], 1, 22500]
                for slot in range(start, stop)
            ])
            assert row[part] == dict(summary, start=start, stop=stop)
            scopes.append(summary["scope_sha256"])
    assert len(set(batches)) == len(batches) == 130
    assert len(set(scopes)) == len(scopes) == 260
    assert f"first_batch constant text := '{batches[0]}'" in opening
    assert f"opening constant text := '{scopes[0]}'" in opening
    for ids in (batches, scopes):
        assert sha256(",".join(ids).encode()).hexdigest() in opening
    guards, write = opening.split("UPDATE arena_ops.approved_scopes")
    assert "WHERE scope_sha256=opening AND purpose=label||'EC000 canary' AND NOT enabled" in write
    assert "slot_count=2 AND max_spend_microusd=45000" in write
    for proof in ("conname='collection_synthetic_key_scope' AND contype='c' AND convalidated",
                  "NOT EXISTS (SELECT FROM public.collection_selected_slots)",
                  "b6ed7e317025b210df07acc94c44ffdd52d2e2d29a00906c808a983ca48dd936",
                  "arena_ops.priority_audit", "public.collection_standing_route_slots",
                  "public.collection_governed_claim_v1", "public.collection_consume_evaluation_request_v2"):
        assert proof in guards and proof in registration.decode()
