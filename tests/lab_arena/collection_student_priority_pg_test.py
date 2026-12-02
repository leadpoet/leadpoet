"""Test the operator priority update against the native PostgreSQL uniqueness and eligibility rules."""

import pytest
from scripts.collection_student_priority import promote_original_slots
from tests.lab_arena.collection_ordered_fallback_pg_test import install, ordered, select
from tests.lab_arena.collection_provider_credit_pg_test import funded
from tests.lab_arena.collection_v3_governor_pg_test import db, gov, pool, digest


def test_exact_update_rolls_back_a_partly_stale_wave(ordered):
    p = ordered
    select(p, "priority-case", 0, 1, 100)
    select(p, "priority-case", 1, 2, 100)
    b = "pool-" + digest("priority-case")
    first = dict(b=b, i=0, prior=1, cap=100)
    with pytest.raises(ValueError, match="changed during promotion"):
        with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
            c.execute("set local role lab_arena_owner")
            promote_original_slots(c, [first, dict(b=b, i=1, prior=2, cap=110)])
    assert (
        p.sql(
            "select work_rank from collection_selected_slots where batch_id=%s and slot=0",
            (b,),
            owner=True,
        )
        == 1
    )
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("set local role lab_arena_owner")
        promote_original_slots(c, [first, dict(b=b, i=1, prior=2, cap=100)])
    assert (
        p.sql(
            "select count(*)from collection_selected_slots where batch_id=%s and work_rank=0 and draw_cap=100",
            (b,),
            owner=True,
        )
        == 2
    )
