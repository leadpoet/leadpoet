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


def test_transient_claim_queue_does_not_cost_an_entire_refill_cycle(ordered, tmp_path):
    from contextlib import closing
    from concurrent.futures import ThreadPoolExecutor
    from hashlib import sha256
    from threading import Event
    from psycopg2.extensions import cursor as NativeCursor
    from scripts.collection_student_priority import visit

    p = ordered
    path = tmp_path / "portfolio.json"
    scope = b'{"packs":{},"gates":{}}'
    path.write_bytes(scope)
    locked = Event()
    checks = []

    class RefillCursor(NativeCursor):
        def execute(self, sql, args=None):
            if sql.lstrip().startswith("select epoch,"):
                super().execute("select current_setting('lock_timeout')")
                checks.append(self.fetchone()[0])
            return super().execute(sql, args)

    def busy_claim():
        with closing(p.driver.connect(**p.dsn)) as other, other, other.cursor() as c:
            c.execute(
                "select pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0))"
            )
            locked.set()
            c.execute("select pg_sleep(5.5)")

    with ThreadPoolExecutor(max_workers=1) as executor:
        ongoing = executor.submit(busy_claim)
        assert locked.wait(timeout=5)
        with closing(p.driver.connect(**p.dsn, cursor_factory=RefillCursor)) as conn:
            result = visit(conn, path, sha256(scope).hexdigest(), apply=True)
        ongoing.result()
    assert result["promoted"] == 0
    assert result["eligible_groups"] == 0 and result["rows"] == []
    assert checks == ["4s"]


def test_queue_planning_across_enrollment_and_assignment_cutovers(tmp_path, ordered):
    """A newly published offer can coexist with older, still-assignable grants."""
    from contextlib import closing
    from hashlib import sha256
    from scripts.collection_student_priority import visit

    p = ordered
    for version in (791, 793, 807):
        install(p, version)
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cursor:
        cursor.execute("select registration_id::text, miner_hotkey from public.collection_registrations "
                       "where revoked_at is null and consent#>>'{body,task_scope}' = 'sales_sandbox'")
        (old,) = cursor.fetchall()
    # Only the offer changes in phase one. The old signed funding remains live.
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cursor:
        cursor.execute("create or replace function public.collection_pool_reward_rate_bps_v1() returns integer "
                       "language sql immutable set search_path=pg_catalog as 'select 13000'")
    scope = b'{"packs":{},"gates":{}}'
    path = tmp_path / "empty.json"
    path.write_bytes(scope)
    with closing(p.driver.connect(**p.dsn)) as conn:
        mixed = visit(conn, path, sha256(scope).hexdigest())
        assert mixed["reservation_rate_bps"] == 15000 and mixed["promoted"] == 0
        # Removing the last available high-rate source leaves the lower planning rate.
        assert p.rpc("revoke", old[0], old[1], "live")["status"] == "revoked"
        low = visit(conn, path, sha256(scope).hexdigest())
        assert low["reservation_rate_bps"] == 13000 and low["promoted"] == 0


def test_abandoned_catalogue_reader_releases_claim_lock(ordered, tmp_path):
    """A client that stops after reading the catalogue must not hold off native jobs."""
    from concurrent.futures import ThreadPoolExecutor
    from contextlib import closing
    from hashlib import sha256
    from threading import Event
    import time

    from psycopg2.extensions import cursor as NativeCursor
    from scripts.collection_student_priority import visit

    scope = b'{"packs":{},"gates":{}}'
    path = tmp_path / "portfolio.json"
    path.write_bytes(scope)
    paused, resume = Event(), Event()

    class StalledReader(NativeCursor):
        def execute(self, sql, args=None):
            result = super().execute(sql, args)
            if sql.lstrip().startswith("select s.batch_id,s.slot,s.work_rank,s.draw_cap"):
                paused.set()
                assert resume.wait(20)
            return result

    def select_work():
        with closing(ordered.driver.connect(**ordered.dsn, cursor_factory=StalledReader)) as conn:
            visit(conn, path, sha256(scope).hexdigest(), apply=True)

    lock = "select pg_try_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0))"
    with ThreadPoolExecutor(max_workers=1) as executor:
        selector = executor.submit(select_work)
        try:
            assert paused.wait(10)
            with closing(ordered.driver.connect(**ordered.dsn)) as observer, observer.cursor() as cursor:
                observer.autocommit = True
                cursor.execute(lock)
                assert cursor.fetchone() == (False,)
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    time.sleep(0.2)
                    cursor.execute(lock)
                    if cursor.fetchone() == (True,):
                        break
                else:
                    pytest.fail("discarded selector still holds the native claim lock")
        finally:
            resume.set()
        with pytest.raises(ordered.driver.Error):
            selector.result()
