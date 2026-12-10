"""The claim's funding read stops at the largest budget it compares (912).

collection_funding_limits_at_least_v1(E) must equal
(least(all_grants, E), least(normal_grants, E)) of collection_funding_limits_v1()
in every state, and the governed claim must decide exactly as before.
"""

from pathlib import Path
from uuid import UUID

from psycopg2.extras import Json

from lab_arena.collection_pool import POOL_TERMS_HASH
from tests.lab_arena.collection_ordered_fallback_pg_test import install, select
from tests.lab_arena.collection_rate_independent_pg_test import production_shape
from tests.lab_arena.collection_rate_migration_pg_test import enroll, read, stack
from tests.lab_arena.collection_v3_governor_pg_test import A, B, ROUTES, capacity, claim, digest
from tests.lab_arena.ranked_evaluation_vault_postgres_test import (  # noqa: F401 (pytest fixtures)
    current, db, pool, ranked_pool,
)

CLAIM = (
    "public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)"
)
# Every later migration that rewrites the governed claim, so 912 patches the current body.
LATER = (880, 882, 885, 888, 889, 890, 891, 892, 893, 894, 895, 896, 897, 898, 899, 900,
         901, 904, 905, 906, 908, 909)
THRESHOLDS = (None, -1, 0, 1, 100, 2_999_999, 3_000_000, 3_000_001, 4_000_000,
              5_000_000, 5_500_000, 6_000_000, 8_000_000, 10**12)


def compare(p, setup=None):
    """Compare the new read with the clipped full read in one snapshot, then roll back."""
    seen = {}
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as q:
        q.execute("set transaction isolation level repeatable read")
        if setup:
            q.execute(setup)
        q.execute("set local role lab_arena_owner")
        q.execute("select all_grants,normal_grants from public.collection_funding_limits_v1()")
        full = q.fetchone()
        for enough in THRESHOLDS:
            q.execute("select all_grants,normal_grants from public.collection_funding_limits_at_least_v1(%s)", (enough,))
            if enough is None or enough <= 0:
                expected = full
            else:
                expected = (min(full[0], enough), min(full[1], enough))
            assert q.fetchone() == expected, (enough, full)
        seen["full"] = full
        conn.rollback()
    return seen["full"]


def probes(p, enough):
    """Count full per-key ledger reads for one threshold read."""
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as q:
        q.execute("set local track_functions='all'")
        q.execute("set local role lab_arena_owner")
        q.execute("select * from public.collection_funding_limits_at_least_v1(%s)", (enough,))
        q.execute("select pg_stat_get_xact_function_calls('public.collection_pool_available_v1(uuid,uuid)'::regprocedure)")
        return q.fetchone()[0]


def decisions(p, cases, setup=None):
    """Run each claim and roll it back, keeping only the decision."""
    out = []
    for batch, costs, expected in cases:
        models = [A, B] * 2
        with p.driver.connect(**p.dsn) as conn, conn.cursor() as q:
            if setup:
                q.execute(setup)
            q.execute("set local role lab_arena_service")
            try:
                q.execute(
                "select " + CLAIM.split("(")[0] + "(" + ",".join(["%s"] * 13) + ")",
                (str(UUID(int=len(out) + 1)), "sha256:" + digest("token-%d" % len(out)), "pool-" + digest(batch),
                 "live", p.harness, Json(["P9-s1001"] * len(models)), Json(models), Json(dict.fromkeys(models, 0)),
                 Json(costs), POOL_TERMS_HASH, expected, 205, Json({m: ROUTES[m] for m in models})),
                )
                result = q.fetchone()[0]
            except p.driver.Error as error:
                result = ("error", error.pgcode, str(error).splitlines()[0])
            conn.rollback()
        if isinstance(result, dict):
            result = {k: v for k, v in result.items() if k in ("error", "model", "slot", "registration_id", "mode", "status")}
        out.append(result)
    return out


def test_threshold_read_matches_clipped_maxima_and_keeps_claim_decisions(ranked_pool):
    p = ranked_pool
    stack(p)
    production_shape(p)
    for migration in LATER:
        install(p, migration)
    assert capacity(p, epoch=205, amount=1_000_000_000)
    # Only this test's grants fund draws.
    for rid, hotkey in p.sql(
            "select coalesce(jsonb_agg(jsonb_build_array(registration_id,miner_hotkey)),'[]') "
            "from collection_registrations where revoked_at is null and mode='live'", owner=True):
        assert p.rpc("revoke", rid, hotkey, "live")["status"] == "revoked"
    seed = enroll(p, 3, 6_000_000, "seed-miner")
    other = enroll(p, 4, 5_000_000, "other-miner")
    reserve = enroll(p, 5, 8_000_000, "reserve-miner", priority=0)
    keys = [g[6].adapted["key_id"] for g in (seed, other, reserve)]
    for key, room in zip(keys, (6_000_000, 5_000_000, 8_000_000)):
        read(p, key, room)
    stale = "update collection_provider_credit set observed_at=now()-interval '2 days'"
    p0_only = stale + "; update collection_provider_credit set observed_at=now() where key_id='%s'" % keys[2]

    # The seed (largest signed cap) holds a 3M lease. With fresh readings its
    # debited reading moves it behind the other grant; without readings it stays
    # the seed with less room than the other grant.
    select(p, "threshold-seed-spend", 0, 0, 3_000_000)
    job = claim(p, "threshold-seed-spend", cost=3_000_000, epoch=205)
    assert job["registration_id"] == seed[0], {seed[0]: "seed", other[0]: "other", reserve[0]: "reserve"}.get(job["registration_id"], "funder")

    # A refused (402) call in the last hour removes the seed's key from the candidates.
    refused = ("insert into collection_calls(job_id,request_id,provider,key_id,request_hash,reserved_microusd,created_at) "
               "values('{job}','refused-912','openrouter','{key}','{hash}',1,now()-interval '5 minutes'); "
               "insert into collection_call_receipts(job_id,request_id,response_hash,http_status,cost_microusd) "
               "values('{job}','refused-912','{reply}',402,0)").format(
        job=job["job_id"], key=keys[0], hash=digest("refused-912"), reply=digest("refused-912-reply"))

    costs = ({A: 100, B: 100}, {A: 4_000_000, B: 100}, {A: 5_500_000, B: 100},
             {A: 7_000_000, B: 6_500_000}, {A: 9_000_000, B: 9_000_000})
    cases = []
    for index, cost in enumerate(costs):
        batch = "threshold-draws-%d" % index
        for slot, model in enumerate([A, B] * 2):
            # A slot's frozen cap is its model's budget.
            select(p, batch, slot, 0, cost[model])
        cases += [(batch, cost, None), (batch, cost, "*")]
    # A missing or malformed budget leaves no threshold, so the full read answers.
    for slot in range(4):
        select(p, "threshold-odd-budgets", slot, 0, 100)
    cases += [("threshold-odd-budgets", {A: 100}, None), ("threshold-odd-budgets", {A: 100}, "*"),
              ("threshold-odd-budgets", {A: 100, B: "1e3"}, None), ("threshold-odd-budgets", {A: 100, B: -5}, "*")]
    states = (None, stale, p0_only, refused)
    before = [decisions(p, cases, state) for state in states]
    # Affordable packs draw; a pack above every grant's room does not.
    assert all(before[0][:4]) and not any(before[0][8:10]), before[0]
    assert before[1] != before[0] and before[2] != before[0], before

    body = "select md5(prosrc) from pg_proc where oid=%s::regprocedure"
    original = p.sql(body, (CLAIM,), owner=True)
    install(p, 912)
    applied = p.sql(body, (CLAIM,), owner=True)
    install(p, 912)  # The guarded replacement is idempotent.
    assert p.sql(body, (CLAIM,), owner=True) == applied
    assert p.sql("select prosrc from pg_proc where oid=%s::regprocedure", (CLAIM,), owner=True).count(
        "public.collection_funding_limits_at_least_v1(") == 1
    assert [decisions(p, cases, state) for state in states] == before

    # The priority-1 seed reaches a small threshold after one ledger read.
    assert probes(p, 100) == 1
    # Fresh readings; no fresh readings (the seed is under 4M-5M while another
    # grant is over); only the priority-0 grant reaching the threshold; the seed
    # excluded by a recent refusal.
    for state in states:
        compare(p, state)

    # A later change to the 807 maxima turns the shortcut off at run time.
    drift = ("create or replace function public.collection_funding_limits_v1(p_priority integer default null) "
             "returns table(all_grants bigint, normal_grants bigint) language sql stable security definer "
             "set search_path=pg_catalog as $$ select 7::bigint, 3::bigint $$")
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as q:
        q.execute(drift)
        q.execute("select * from public.collection_funding_limits_at_least_v1(100)")
        assert q.fetchone() == (7, 3)
        q.execute("select * from public.collection_funding_limits_at_least_v1(5)")
        assert q.fetchone() == (5, 3)
        conn.rollback()

    # No candidates at all.
    assert compare(p, "update collection_keys set revoked_at=now() where provider='openrouter'") == (0, 0)

    for role in ("anon", "authenticated", "service_role", "lab_arena_service"):
        assert not p.sql("select has_function_privilege(%s,'public.collection_funding_limits_at_least_v1(bigint)','execute')",
                         (role,), owner=True)

    # The committed rollback restores the full read exactly, twice, and 912 re-applies.
    rollback = (Path(__file__).resolve().parents[2] / "scripts" /
                "912-claim-funding-limit-threshold-rollback.sql.template").read_text(encoding="utf-8")
    for _ in range(2):
        with p.driver.connect(**p.dsn) as conn, conn.cursor() as q:
            q.execute("set role rate_test_migrator")
            q.execute(rollback)
    assert p.sql(body, (CLAIM,), owner=True) == original
    assert p.sql("select to_regprocedure('public.collection_funding_limits_at_least_v1(bigint)') is null", owner=True)
    assert [decisions(p, cases, state) for state in states] == before
    install(p, 912)
    assert p.sql(body, (CLAIM,), owner=True) == applied
