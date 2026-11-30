"""Renewals carry the original holds across both standing and legacy jobs."""

from psycopg2.extras import Json

from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_pool_reward_rate_pg_test import NEW_TERMS
from tests.lab_arena.collection_v3_governor_pg_test import (
    capacity,
    claim,
    db,
    digest,
    gov,
    pool,
)


def test_renewed_funding_carries_only_unsettled_old_calls(gov):
    p = gov
    capacity(p)
    legacy = p.sql(
        """select jsonb_build_array(job_id, j.registration_id, j.miner_hotkey, k.fingerprint)
        from public.collection_jobs j join public.collection_keys k on k.key_id=j.openrouter_key_id
        where j.batch_id='measured-p7'""",
        owner=True,
    )
    job, registration, hotkey, fingerprint = legacy
    # This legacy program uses the original call/receipt ledger outside the standing index.
    p.sql(
        """insert into public.collection_calls(job_id,request_id,provider,key_id,request_hash,reserved_microusd)
        select job_id,'missing','openrouter',openrouter_key_id,%s,13 from public.collection_jobs where job_id=%s""",
        (digest("missing"), job),
        owner=True,
    )
    p.rpc("revoke", registration, hotkey, "pilot")
    terms = {"terms_sha256": NEW_TERMS}
    first = p.register(1, 1, 1000, fingerprint=fingerprint, alter=terms)
    token = "sha256:" + digest("renewed-holds")
    old = claim(p, "old", token=token)
    assert old["registration_id"] == first[0]
    for request, ceiling in [("unanswered", 7), ("unpriced", 11), ("free", 17)]:
        assert p.reserve(old, token, request, ceiling) == "reserved"
    p.record(old, token, "unpriced", None, "gen-renewed-late")
    p.record(old, token, "free", 0, "gen-renewed-free")
    p.rpc("finish", old["job_id"], token, "failed", Json({}), None, 201)
    p.rpc("revoke", first[0], first[1], "live")
    new = p.register(1, 1, 2000, fingerprint=fingerprint, alter=terms)

    def room(current=None):
        return p.sql(
            "select public.collection_pool_available_v1(%s,%s)",
            (new[6].adapted["key_id"], current),
            owner=True,
        )

    assert room() == 2000 - 13 - 7 - 11
    install(p, 799)
    assert room() == 2000 - 13 - 7 - 11
    leased = claim(p, "current", token=token)
    assert leased["registration_id"] == new[0]
    assert room() == 1969 - 100 and room(leased["job_id"]) == 1969
    p.rpc(
        "settle_generation",
        old["job_id"],
        "unpriced",
        "gen-renewed-late",
        digest("unpricedresponse"),
        digest("source-lookup"),
        2,
    )
    assert room() == 1980 - 100
    assert p.reserve(leased, token, "current", 23) == "reserved"
    assert room(leased["job_id"]) == 1980 - 23
    p.record(leased, token, "current", 15, "gen-current")
    assert room(leased["job_id"]) == 1980 - 15
    source = p.sql(
        "select prosrc from pg_proc where oid='public.collection_pool_available_v1(uuid,uuid)'::regprocedure",
        owner=True,
    )
    assert "public.collection_unsettled_standing_calls" in source
