"""Receipt bounds may avoid a full history read only when they prove the same clipped balance."""

from types import SimpleNamespace
from uuid import uuid4

from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_provider_credit_pg_test import proof, register
from tests.lab_arena.collection_pool_reward_rate_pg_test import NEW_TERMS
from tests.lab_arena.collection_standing_pool_pg_test import digest
from tests.lab_arena.collection_single_cap_claim_pg_test import (
    INKLING,
    acquire,
    current,
    db,
    first_paid,
    pool,
)


def history(p, job, count):
    # Original imported terminal rows can predate the governed-jobs index.
    history_name = "original-" + job["job_id"]
    assert acquire(p, history_name, models=(INKLING,) * count, expected=None) == {
        "model": INKLING
    }
    p.sql(
        """insert into collection_jobs
          (job_id,batch_id,mode,miner_hotkey,registration_id,openrouter_key_id,slot,collection_day,
           scenario_id,model,harness_commit,budget_microusd,price_microusd,status,lease_token_hash,lease_expires_at,finished_at)
          select gen_random_uuid(),%s,j.mode,j.miner_hotkey,j.registration_id,j.openrouter_key_id,i-1,
                 j.collection_day,j.scenario_id,j.model,j.harness_commit,j.budget_microusd,0,'failed',
                 j.lease_token_hash,j.lease_expires_at,now() from collection_jobs j cross join generate_series(1,%s)i
          where j.job_id=%s""",
        ("pool-" + digest(history_name), count, job["job_id"]),
        owner=True,
    )


def measured(p, expected):
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("set local track_functions='all'")
        c.execute("set local role lab_arena_service")

        def rpc(name, *values):
            assert name == "governed_claim"
            c.execute(
                "select public.collection_governed_claim_v1("
                + ",".join(["%s"] * len(values))
                + ")",
                values,
            )
            return c.fetchone()[0]

        job = acquire(SimpleNamespace(rpc=rpc, harness=p.harness), expected=expected)
        c.execute(
            "select coalesce(pg_stat_get_xact_function_calls('public.collection_pool_available_v1(uuid,uuid)'::regprocedure),0)"
        )
        return job, c.fetchone()[0]


def clipped(p, key, room):
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("set local track_functions='all'")
        c.execute("set local role lab_arena_owner")
        c.execute("select public.collection_clipped_signed_room_v1(%s,%s)", (key, room))
        result = c.fetchone()[0]
        c.execute(
            "select coalesce(pg_stat_get_xact_function_calls('public.collection_pool_available_v1(uuid,uuid)'::regprocedure),0)"
        )
        reads = c.fetchone()[0]
        c.execute(
            "select least(public.collection_pool_available_v1(%s,null),%s::bigint)",
            (key, room),
        )
        assert result == c.fetchone()[0]
        return result, reads


def test_dense_normal_claim_preserves_the_selected_grant_and_exact_preview(current):
    p = current
    install(p, 799)
    grant = register(p, 1, 1, 4_000_000, proof("dense", 10_000))
    original = first_paid(p)
    history(p, original, 1023)
    install(p, 811)
    assert measured(p, None) == ({"model": INKLING}, 1)
    install(p, 812)
    install(p, 812)
    assert measured(p, None) == ({"model": INKLING}, 0)
    job, reads = measured(p, INKLING)
    assert job["registration_id"] == grant[0] and job["slot"] == 1 and reads == 0


def test_sparse_null_and_unproved_rooms_keep_exact_accounting(current):
    p = current
    install(p, 799)
    grant = register(p, 1, 1, 4_000_000, proof("funded", 3_500_000))
    job = first_paid(p)
    key = job["openrouter_key_id"]
    history(p, job, 1022)
    install(p, 811)
    install(p, 812)
    assert clipped(p, key, 10_000) == (10_000, 1)  # 1,023 original jobs
    first_paid(p, "extra-paid")
    assert clipped(p, key, 10_000) == (10_000, 0)
    assert clipped(p, key, None) == (3_999_960, 1)
    assert clipped(p, key, -4) == (-4, 1)
    assert clipped(p, key, 4_000_001) == (3_999_960, 1)
    # PostgreSQL least ignores a NULL native ledger for a nonexistent key.
    assert clipped(p, str(uuid4()), 10_000) == (10_000, 1)
    active_token = "sha256:" + digest("overspend")
    j = acquire(p, "open", cost=2000, token=active_token)
    assert j["registration_id"] == grant[0]
    assert clipped(p, key, 3_999_960) == (3_997_960, 1)
    assert p.reserve(j, active_token, "generate-1", 80) == "reserved"
    p.record(j, active_token, "generate-1", 2_000_000, "original-oversized-bill")
    assert clipped(p, key, 3_000_000) == (1_999_960, 1)


def test_changed_native_ledger_and_deepline_use_the_native_fallback(current):
    p = current
    install(p, 799)
    register(p, 1, 1, 1_000_000, proof("normal", 200_000))
    job = first_paid(p)
    key = job["openrouter_key_id"]
    history(p, job, 1023)
    install(p, 811)
    install(p, 812)
    assert clipped(p, key, 10_000) == (10_000, 0)
    assert not p.sql(
        "select has_function_privilege('lab_arena_service','public.collection_clipped_signed_room_v1(uuid,bigint)','execute')"
    )
    assert p.sql(
        "select pg_get_userbyid(proowner)='lab_arena_owner' and not prosecdef from pg_proc where oid='public.collection_clipped_signed_room_v1(uuid,bigint)'::regprocedure"
    )
    # A prior tool credential, including a revoked one, carries its own historical holds.
    p.sql(
        """insert into collection_keys(key_id,registration_id,miner_hotkey,submission_id,provider,daily_cap_microusd,fingerprint,ciphertext_b64,revoked_at)
             select %s,registration_id,miner_hotkey,submission_id,'deepline',1000000,%s,'local-fixture',now()
             from collection_keys where key_id=%s""",
        (str(uuid4()), "sha256:" + digest("tool"), key),
        owner=True,
    )
    assert clipped(p, key, 10_000) == (10_000, 1)
    other = register(p, 2, 1, 2_000_000, proof("other", 1_500_000))
    second = first_paid(p, "next-owner")
    assert second["registration_id"] == other[0]
    history(p, second, 1023)
    assert clipped(p, second["openrouter_key_id"], 10_000) == (10_000, 0)
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("set role rate_test_migrator")
        c.execute("grant create on schema public to lab_arena_owner")
        c.execute(
            """create or replace function public.collection_pool_available_v1(p_key uuid,p_job uuid)
          returns bigint language sql stable security definer set search_path=pg_catalog as 'select 3::bigint'"""
        )
        c.execute("revoke create on schema public from lab_arena_owner")
    assert clipped(p, second["openrouter_key_id"], 10_000) == (3, 1)


def test_imported_predecessor_can_appear_in_both_native_holds(current):
    p = current
    install(p, 799)
    old_grant = register(p, 1, 1, 4_000_000, proof("old", 4_000_000))
    former = first_paid(p, "former")
    key = former["openrouter_key_id"]
    imported = str(uuid4())
    p.sql(
        """insert into collection_batches select (jsonb_populate_record(null::collection_batches,
         to_jsonb(b)||jsonb_build_object('batch_id','import-original','mode','pilot',
              'experiment_terms_hash',null,'models',b.models-7-6))).* from collection_batches b where b.batch_id=%s""",
        (former["batch_id"],),
        owner=True,
    )
    p.sql(
        """insert into collection_jobs
        (job_id,batch_id,mode,miner_hotkey,registration_id,openrouter_key_id,slot,collection_day,
         scenario_id,model,harness_commit,budget_microusd,price_microusd,status,lease_token_hash,lease_expires_at,finished_at)
        select %s,'import-original','pilot',miner_hotkey,registration_id,openrouter_key_id,0,collection_day,
         'P7-s1',model,harness_commit,1000,0,'failed',lease_token_hash,lease_expires_at,now()
        from collection_jobs where job_id=%s""",
        (imported, former["job_id"]),
        owner=True,
    )
    p.sql(
        """insert into collection_calls(job_id,request_id,provider,key_id,request_hash,reserved_microusd)
             values (%s,'unknown','openrouter',%s,%s,450)""",
        (imported, key, digest("unknown")),
        owner=True,
    )
    p.sql(
        "insert into collection_unsettled_standing_calls(job_id,request_id) values(%s,'unknown')",
        (imported,),
        owner=True,
    )
    p.rpc("revoke", old_grant[0], old_grant[1], "live")
    p.register(
        2,
        1,
        4_000_000,
        fingerprint=old_grant[6].adapted["fingerprint"],
        alter={"terms_sha256": NEW_TERMS},
    )
    other = first_paid(p)
    new_key = other["openrouter_key_id"]
    history(p, other, 1023)
    install(p, 811)
    install(p, 812)
    assert clipped(p, new_key, 3_999_300) == (3_999_080, 1)
    assert clipped(p, new_key, 10_000) == (10_000, 0)
    p.sql(
        """insert into collection_call_receipts(job_id,request_id,response_hash,provider_id,cost_microusd,http_status)
            values(%s,'unknown',%s,'original-provider-bill',850,200)""",
        (imported, digest("original")),
        owner=True,
    )
    assert clipped(p, new_key, 3_999_300) == (3_999_300, 1)
