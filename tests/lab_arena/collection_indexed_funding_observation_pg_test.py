from contextlib import closing
from datetime import datetime, timezone, timedelta
from pathlib import Path

from tests.lab_arena.collection_fresh_funded_wallet_pg_test import priced
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_native_wallet_debits_pg_test import compare
from tests.lab_arena.collection_provider_credit_pg_test import register, proof
from tests.lab_arena.collection_single_cap_claim_pg_test import current, db, pool
from tests.lab_arena.collection_standing_pool_pg_test import digest


def test_sparse_refusals_and_exact_observation_boundaries(priced):
    p, job, _ = priced
    a = job["openrouter_key_id"]
    b = register(p, 2, 1, 4000000, proof("other account", 3500000))[6].adapted["key_id"]
    before = p.sql(
        "select prosrc from pg_proc where oid='collection_funding_candidates_v1(integer)'::regprocedure",
        owner=True,
    )
    with closing(p.driver.connect(**p.dsn)) as con, con.cursor() as cur:
        con.autocommit = True
        cur.execute("set role rate_test_migrator")
        cur.execute(
            (
                Path(__file__).resolve().parents[2]
                / "scripts/843-index-original-funding-refusals.sql"
            ).read_text()
        )
    # Use the actual job and request pair and the funding key on the original
    # reservation. An unrelated failure, old request or old credential cannot deny b.
    with p.driver.connect(**p.dsn) as con, con.cursor() as cur:
        cur.execute("set local role lab_arena_owner")
        for req, key, age, status in [
            ("recent-denial", a, 5, 402),
            ("old-denial", b, 61, 401),
            ("ordinary-error", b, 1, 429),
        ]:
            cur.execute(
                """insert into collection_calls(job_id,request_id,provider,key_id,request_hash,reserved_microusd,created_at)
                           values(%s,%s,'openrouter',%s,%s,1,now()-(%s*interval '1 minute'))""",
                (job["job_id"], req, key, digest(req), age),
            )
            cur.execute(
                """insert into collection_call_receipts(job_id,request_id,response_hash,http_status,cost_microusd)
                           values(%s,%s,%s,%s,0)""",
                (job["job_id"], req, digest(req + "reply"), status),
            )
    install(p, 854)
    install(p, 854)
    with p.driver.connect(**p.dsn) as con, con.cursor() as cur:
        cur.execute("begin isolation level repeatable read read only")
        cur.execute("set local role lab_arena_owner")
        cur.execute("set local plan_cache_mode=force_generic_plan")
        cur.execute(
            "prepare old_candidates(integer) as " + before.replace("p_priority", "$1")
        )
        for priority in (None, 0, 1, 2):
            cur.execute("execute old_candidates(%s)", (priority,))
            expected = set(cur.fetchall())
            cur.execute(
                "select * from collection_funding_candidates_v1(%s)", (priority,)
            )
            actual = set(cur.fetchall())
            assert actual == expected
            if priority is None:
                assert a not in {x[0] for x in actual} and b in {x[0] for x in actual}
    now = datetime.now(timezone.utc)
    for t in (
        None,
        now + timedelta(seconds=2),
        now - timedelta(minutes=15, seconds=2),
        now - timedelta(minutes=14, seconds=58),
        now,
    ):
        compare(p, [a, b, a, None], t)
    # Credential rotation keeps the original denied key out; a replacement
    # registration gets precisely the eligibility returned by the previous rule.
    registration, hotkey, fingerprint, terms = p.sql(
        """select jsonb_build_array(en.registration_id,en.miner_hotkey,k.fingerprint,en.consent#>>'{body,terms_sha256}')
           from collection_keys k join collection_registrations en using(registration_id) where k.key_id=%s""",
        (a,),
        owner=True,
    )
    p.rpc("revoke", registration, hotkey, "live")
    replacement = p.enrollment(
        3, 1, 4000000, fingerprint=fingerprint, alter={"terms_sha256": terms}
    )
    assert p.rpc("register", *replacement)["status"] == "enrolled"
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("begin isolation level repeatable read read only")
        c.execute("set local role lab_arena_owner")
        c.execute("prepare original(integer) as " + before.replace("p_priority", "$1"))
        c.execute("execute original(1)")
        expected = set(c.fetchall())
        c.execute("select * from collection_funding_candidates_v1(1)")
        assert set(c.fetchall()) == expected
        assert a not in {r[0] for r in expected} and replacement[6].adapted[
            "key_id"
        ] in {r[0] for r in expected}
