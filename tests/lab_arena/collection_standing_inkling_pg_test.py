"""Standing governed allocator admits thinkingmachines/inkling-2-mini after migration 797."""

from pathlib import Path

import pytest

pytest.importorskip("psycopg2")

from lab_arena.collection_programs import INKLING_STUDENT
from tests.lab_arena.collection_pool_reward_rate_pg_test import NEW_TERMS, migrate
from tests.lab_arena.collection_restored_reward_rate_pg_test import apply, rows
from tests.lab_arena.collection_standing_pool_pg_test import db, digest, pool
from tests.lab_arena.collection_v3_governor_pg_test import capacity, claim, install_governor

ROOT = Path(__file__).resolve().parents[2] / "scripts"
ALLOWLIST = ROOT / "797-standing-inkling-student-allowlist.sql"


def test_standing_governed_claim_admits_inkling_student_after_797(pool):
    p = pool
    migrate(p)
    install_governor(p)
    p.activate()
    p.register(0, 0, 1_000_000, alter={"terms_sha256": NEW_TERMS})
    assert capacity(p)

    # Before 797, governed_claim rejects thinkingmachines/inkling-2-mini.
    before = claim(
        p,
        "inkling-c3-before",
        cost=500,
        models=(INKLING_STUDENT,),
        routes={INKLING_STUDENT: "primeintellect/fp4"},
    )
    assert before == {"error": "invalid_pool_experiment"}

    originals = {
        name: rows(p, name)
        for name in (
            "collection_jobs",
            "collection_registrations",
            "collection_calls",
            "collection_call_receipts",
        )
    }

    # Apply 797 (and verify idempotency on immediate re-apply).
    apply(p, ALLOWLIST)
    apply(p, ALLOWLIST)

    for name, prior in originals.items():
        assert rows(p, name) == prior

    # After 797, governed_claim leases thinkingmachines/inkling-2-mini cleanly,
    # while unapproved models remain rejected.
    assert claim(
        p, "inkling-wrong-route", cost=500, models=(INKLING_STUDENT,),
        routes={INKLING_STUDENT: "unapproved/host"},
    ) == {"error": "invalid_pool_experiment"}
    leased = claim(
        p,
        "inkling-c3-after",
        cost=500,
        models=(INKLING_STUDENT,),
        routes={INKLING_STUDENT: "primeintellect/fp4"},
    )
    assert leased is not None and leased.get("model") == INKLING_STUDENT

    rejected = claim(
        p,
        "unapproved-model",
        cost=500,
        models=("unapproved/other-model",),
        routes={"unapproved/other-model": "primeintellect/fp4"},
    )
    assert rejected == {"error": "invalid_pool_experiment"}
