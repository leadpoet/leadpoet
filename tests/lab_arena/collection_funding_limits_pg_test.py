"""The combined funding pass reproduces native per-priority live balances."""

from pathlib import Path
import pytest
from tests.lab_arena.collection_provider_credit_pg_test import funded, proof, register
from tests.lab_arena.collection_v3_governor_pg_test import gov, db, pool, claim, digest
from tests.lab_arena.collection_ordered_fallback_pg_test import install


def test_combined_funding_pass_matches_original_for_all_priority_and_bill_states(
    funded,
):
    p = funded
    normal = register(p, 2, 1, 4000, proof("limited", 1400))
    reserve = register(p, 3, 0, 2800, proof("reserve", 2600))
    template = p.sql(
        "select prosrc from pg_proc where oid='public.collection_pool_fundable_v1(integer)'::regprocedure",
        owner=True,
    )

    def read_old(priority):
        return p.sql(
            template.replace(
                "p_priority", ("null" if priority is None else str(priority))
            ),
            owner=True,
        )

    def compare():
        for priority in (None, 1, 0, 3):
            assert p.rpc("pool_fundable", priority) == read_old(priority)

    compare()
    # The ordinary allocator still applies caps, signed-grant priority and the epoch limit.
    jt = "sha256:" + digest("normal-lease")
    j = claim(p, "first", cost=1300, token=jt)
    assert j["registration_id"] == normal[0]
    assert p.reserve(j, jt, "pending", 1100) == "reserved"
    install(p, 791)
    compare()
    assert p.rpc("pool_fundable", 1) == 100
    assert p.rpc("pool_fundable", 0) >= 2600
    assert (
        p.sql(
            "select has_function_privilege('lab_arena_service','public.collection_funding_limits_v1(integer)','execute')",
            owner=True,
        )
        is False
    )
    j2 = claim(p, "second", cost=2300)
    assert j2["registration_id"] == reserve[0]
    compare()
    p.record(j, jt, "pending", 700, "verified-source")
    compare()
    p.finish(j, jt)
    compare()


def test_latest_ordered_governor_uses_one_snapshot_and_preserves_spare_and_epoch_fences(
    funded,
):
    from tests.lab_arena.collection_ordered_fallback_pg_test import select

    for n in (777, 778, 783, 786, 787, 788, 789, 790):
        install(funded, n)
    p = funded
    affordable = register(p, 4, 1, 48, proof("limited", 80))
    high = register(p, 5, 1, 3000, proof("capable", 5000))
    select(p, "early", 0, 0, 1000)
    select(p, "later", 0, 1, 45)
    assert claim(p, "early", expected=None, cost=1000)["model"]
    install(p, 791)
    assert claim(p, "later", cost=45)["registration_id"] == affordable[0]
    assert claim(p, "early", cost=1000)["registration_id"] == high[0]
    source = p.sql(
        "select prosrc from pg_proc where oid='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure",
        owner=True,
    )
    assert source.count("FROM public.collection_funding_limits_v1()") == 1
    assert "public.collection_pool_fundable_v1(" not in source
    assert "gov_limit-public.collection_epoch_liability_v1(p_epoch)" in source
