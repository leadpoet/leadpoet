"""The online index contains original reservations and can be installed during funded writes."""

from contextlib import closing
from pathlib import Path

from tests.lab_arena.collection_single_cap_claim_pg_test import (
    acquire,
    current,
    db,
    pool,
)
from tests.lab_arena.collection_provider_credit_pg_test import register, proof
from tests.lab_arena.collection_standing_pool_pg_test import digest


def test_online_covering_index_keeps_each_original_amount(current):
    p = current
    register(p, 1, 1, 100_000, proof("normal", 100_000))
    token = "sha256:" + digest("active")
    j = acquire(p, "active-draw", cost=1000, token=token)
    assert p.reserve(j, token, "first", 250) == "reserved"
    p.record(j, token, "first", 90, "original")
    assert p.reserve(j, token, "uncertain", 180) == "reserved"
    sql = next((Path(__file__).parents[2] / "scripts").glob("821-*.sql")).read_text()
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as c:
        conn.autocommit = True
        c.execute("set role rate_test_migrator")
        for _ in range(2):
            c.execute(sql)
        c.execute(
            """select i.indisvalid,i.indisready,i.indisunique,pg_get_userbyid(x.relowner),
         pg_get_indexdef(x.oid) from pg_class x join pg_index i on i.indexrelid=x.oid
         where x.oid=to_regclass('public.collection_calls_payer_reservation_idx')"""
        )
        result = c.fetchone()
        assert result and result[:4] == (True, True, False, "lab_arena_owner")
        assert (
            "btree (key_id, reserved_microusd)" in result[4]
            and "WHERE (key_id IS NOT NULL)" in result[4]
        )
    assert (
        p.sql(
            "select sum(reserved_microusd) from collection_calls where job_id=%s",
            (j["job_id"],),
            owner=True,
        )
        == 430
    )
    assert p.reserve(j, token, "first", 250) == "already_reserved"
