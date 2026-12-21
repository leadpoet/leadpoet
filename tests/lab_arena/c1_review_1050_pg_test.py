"""Exercise the exact registered C1 receipts, including the split B7/B8 group."""

import pytest

from tests.lab_arena.collection_auto_refill_pg_test import (  # noqa: F401
    choice, current, db, pool, refill, install, reserve,
)


def test_c1_review_preserves_control_boundary_and_other_work(refill):
    p = refill
    for n in (1029, 1037, 1038):
        install(p, n)
    other = reserve(p, "independent", [0])
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
        cur.execute("SELECT scope_sha256 FROM arena_ops.approved_scopes "
                    "WHERE purpose LIKE 'auto-refill: C1 base Dec %' ORDER BY created_at,scope_sha256")
        original = [r[0] for r in cur]
        assert len(original) == 48
        cur.execute("INSERT INTO arena_ops.priority_audit(scope_sha256,applied,slot_count,changed_count,action_counts)"
                    " VALUES(%s,true,2500,2500,'{}')", (original[6],))
    for _ in range(2):
        install(p, 1050)
        with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
            cur.execute("SELECT scope_sha256 FROM arena_ops.approved_scopes WHERE NOT enabled")
            assert {x[0] for x in cur} == set(original[8:])
            cur.execute("SELECT enabled FROM arena_ops.approved_scopes WHERE scope_sha256=%s", (other,))
            assert cur.fetchone() == (True,)


def test_c1_review_refuses_changed_or_already_selected_tail(refill):
    p = refill
    for n in (1029, 1037, 1038):
        install(p, n)
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
        cur.execute("UPDATE arena_ops.approved_scopes SET slot_count=2499 "
                    "WHERE purpose LIKE 'auto-refill: C1 base Dec 20 window A,%'")
    with pytest.raises(p.driver.Error, match="receipt set"):
        install(p, 1050)
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
        cur.execute("UPDATE arena_ops.approved_scopes SET slot_count=2500 "
                    "WHERE purpose LIKE 'auto-refill: C1 base Dec 20 window A,%'")
        cur.execute("INSERT INTO arena_ops.priority_audit(scope_sha256,applied,slot_count,changed_count,action_counts)"
                    " SELECT scope_sha256,true,2500,2500,'{}' FROM arena_ops.approved_scopes "
                    "WHERE purpose LIKE 'auto-refill: C1 base Dec 19 window B,% 9/16,%'")
    with pytest.raises(p.driver.Error, match="already selected"):
        install(p, 1050)
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM arena_ops.approved_scopes WHERE NOT enabled")
        assert cur.fetchone() == (0,)
