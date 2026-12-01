"""Compare actual native grant balances, allocation, and ledger reads inside PostgreSQL."""

import pytest

from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_provider_credit_pg_test import funded, proof, register
from tests.lab_arena.collection_unpriced_route_pg_test import scoped
from tests.lab_arena.collection_v3_governor_pg_test import (
    NEW_TERMS,
    claim,
    db,
    digest,
    gov,
    pool,
)


@pytest.fixture
def grants(scoped):
    p, initial = scoped
    install(p, 793)
    p.original_grants_sql = p.sql(
        "select prosrc from pg_proc where oid='public.collection_funding_grants_v1(integer)'::regprocedure",
        owner=True,
    )
    install(p, 807)
    return p, initial


def limits(p, priority=None):
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as q:
        q.execute("set transaction isolation level repeatable read read only")
        q.execute("set local role lab_arena_owner")
        q.execute("select * from collection_funding_limits_v1(%s)", (priority,))
        actual = q.fetchone()
        q.execute(
            """select coalesce(max(room),0),coalesce(max(room) filter(where priority=1),0)
                     from collection_funding_grants_v1(%s)""",
            (priority,),
        )
        assert q.fetchone() == actual
        original = p.original_grants_sql.replace("p_priority", "%s::integer")
        q.execute(
            "with original as ("
            + original
            + """)
                  select coalesce(max(room),0),coalesce(max(room) filter(where priority=1),0) from original""",
            (priority, priority),
        )
        assert q.fetchone() == actual
        return actual


def test_prunes_only_grants_that_cannot_beat_a_verified_maximum(grants):
    p, _ = grants
    for i in range(2, 8):
        register(p, i, 1, 40_000 if i % 2 else 100_000)
    register(p, 8, 0, 250_000, proof("backup", 125_000))
    assert limits(p) == (125_000, 100_000)
    assert limits(p, 1) == (100_000, 100_000)
    assert limits(p, 0) == (125_000, 0)
    assert limits(p, 2) == (0, 0)
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as q:
        q.execute("set local track_functions='all'")
        q.execute("set local role lab_arena_owner")
        q.execute("select * from collection_funding_limits_v1(null)")
        assert q.fetchone() == (125_000, 100_000)
        q.execute(
            """select pg_stat_get_xact_function_calls(
            'public.collection_pool_available_v1(uuid,uuid)'::regprocedure)"""
        )
        assert q.fetchone() == (2,)


def test_live_hold_and_predecessor_bill_cannot_hide_a_better_grant(grants):
    p, initial = grants
    assert p.rpc("revoke", initial[0], initial[1], "live")["status"] == "revoked"
    assert limits(p) == (0, 0)
    first = register(p, 2, 1, 10_000, proof("first", 100_000))
    token = "sha256:" + digest("held")
    job = claim(p, "spending", cost=8_000, token=token)
    assert job["registration_id"] == first[0]
    assert p.reserve(job, token, "uncertain", 6_000) == "reserved"
    sibling = register(p, 3, 1, 6_000)
    assert limits(p) == (6_000, 6_000)
    assert p.rpc("revoke", first[0], first[1], "live")["status"] == "revoked"
    args = list(
        p.enrollment(
            4,
            1,
            10_000,
            fingerprint=first[6].adapted["fingerprint"],
            alter={"terms_sha256": NEW_TERMS},
        )
    )
    assert p.rpc("register", *args)["status"] == "enrolled"
    assert limits(p) == (6_000, 6_000)
    assert claim(p, "funded-draw", cost=5_000)["registration_id"] == sibling[0]
    assert limits(p) == (4_000, 4_000)
    p.record(job, token, "uncertain", 1700, "original-settled-receipt")
    assert limits(p) == (10_000, 10_000)


def test_declines_expired_proofs_and_query_permissions(grants):
    p, first = grants
    assert p.rpc("revoke", first[0], first[1], "live")["status"] == "revoked"
    a = register(p, 3, 1, 15_000, proof("a", 10_000))
    b = register(p, 4, 1, 18_000, proof("b", 7_000))
    token = "sha256:" + digest("declined")
    job = claim(p, "provider-decline", cost=300, token=token)
    assert job["registration_id"] == a[0]
    assert p.reserve(job, token, "call", 200) == "reserved"
    p.record(job, token, "call", 0, "decline", status=402)
    assert limits(p) == (7_000, 7_000)
    p.sql(
        "update collection_provider_credit set observed_at=now()-interval '20 minutes' where key_id=%s",
        (b[6].adapted["key_id"],),
        owner=True,
    )
    assert limits(p) == (18_000, 18_000)
    install(p, 807)
    assert limits(p) == (18_000, 18_000)
    fn = "public.collection_funding_candidates_v1(integer)"
    for role in ("anon", "authenticated", "service_role", "lab_arena_service"):
        assert not p.sql(
            "select has_function_privilege(%s,%s,'execute')", (role, fn), owner=True
        )
    assert p.sql(
        "select proowner='lab_arena_owner'::regrole and not prosecdef and provolatile='s' "
        "from pg_proc where oid=%s::regprocedure",
        (fn,),
        owner=True,
    )
