"""Native SQL invariants for one-time linked Sales 1000 recovery slots."""

from pathlib import Path
from uuid import uuid4

from psycopg2.extras import Json
import pytest

from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.ranked_evaluation_vault_postgres_test import (
    current,
    db,
    pool,
    ranked_pool,
)
from tests.lab_arena.collection_standing_pool_pg_test import digest
from lab_arena.collection_pool import POOL_TERMS_HASH


MODEL = "mistralai/mistral-5-nano"
ROUTE = "mistral/zdr"
LINK_TABLE = "public.collection_evaluation_recovery_links"


def _install_links(p):
    install(p, 1104)


def _child(
    p,
    batch,
    *,
    depth=2,
    first_turn=0,
    caps=(100, 100),
    slot_count=1,
    models=None,
    scenarios=None,
    namespace="evaluation",
    purpose="evaluation_chat_v1",
    route=ROUTE,
):
    total = sum(caps)
    models = models or [MODEL] * slot_count
    scenarios = scenarios or [
        f"SalesRecovery32d{depth}t{first_turn}-s{index + 1}"
        for index in range(slot_count)
    ]
    p.sql(
        """INSERT INTO public.collection_evaluation_rosters
             (batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
           VALUES (%s,%s,%s,%s,%s,ARRAY[0,1],64)""",
        (batch, namespace, purpose, Json({MODEL: route}), Json({MODEL: total})),
        owner=True,
    )
    p.sql(
        """INSERT INTO public.collection_batches
             (batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
           VALUES (%s,'live',%s,%s,%s,%s,%s,%s)""",
        (
            batch,
            "1" * 40,
            Json(scenarios),
            Json(models),
            Json({MODEL: 0}),
            Json({MODEL: total}),
            POOL_TERMS_HASH,
        ),
        owner=True,
    )

def _failed_parent(p, *, model=MODEL, route=ROUTE):
    token = "sha256:" + "a" * 64
    scenario = "P9-s1001"
    batch = "pool-" + digest("sales-recovery-parent")
    template = p.sql("SELECT to_jsonb(j) FROM public.collection_jobs j LIMIT 1", owner=True)
    assert template
    p.sql(
        """INSERT INTO public.collection_batches
             (batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
           VALUES (%s,'live',%s,%s,%s,%s,%s,%s)""",
        (
            batch,
            "c" * 40,
            Json([scenario] * 6),
            Json([model] * 6),
            Json({model: 0}),
            Json({model: 200}),
            POOL_TERMS_HASH,
        ),
        owner=True,
    )
    p.sql(
        """INSERT INTO public.collection_selected_slots(batch_id,slot,work_rank,draw_cap)
           VALUES (%s,0,0,200)""",
        (batch,),
        owner=True,
    )
    job_id = str(uuid4())
    # A native failed parent is historical input to this registration-only test.
    # Seed it under the table owner while suppressing only the new-job admission
    # trigger; the migration guard itself still checks all of the resulting native
    # rows, and this disposable fixture never dispatches or claims work.
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
        cur.execute("SET LOCAL ROLE lab_arena_owner")
        cur.execute("ALTER TABLE public.collection_jobs DISABLE TRIGGER collection_approved_job_price")
        cur.execute(
            """INSERT INTO public.collection_jobs
                 (job_id,batch_id,mode,network,netuid,miner_hotkey,registration_id,
                  openrouter_key_id,deepline_key_id,slot,attempt,collection_day,scenario_id,
                  model,harness_commit,budget_microusd,price_microusd,lease_token_hash,
                  lease_expires_at,status,finished_at,accepted_epoch,artifact_sha256,quality,reward_rate_bps)
               VALUES (%s,%s,'live','finney',71,%s,%s,%s,%s,0,1,'2000-01-01',%s,
                       %s,%s,200,200,%s,clock_timestamp(),'failed',clock_timestamp(),NULL,NULL,'{}',13000)""",
            (
                job_id,
                batch,
                template["miner_hotkey"],
                template["registration_id"],
                template["openrouter_key_id"],
                template["deepline_key_id"],
                scenario,
                model,
                "c" * 40,
                token,
            ),
        )
        cur.execute("ALTER TABLE public.collection_jobs ENABLE TRIGGER collection_approved_job_price")
    p.sql(
        """INSERT INTO public.collection_governed_jobs
             (job_id,budget_epoch,model,route,route_map_sha256,tier,concurrent_claims)
           VALUES (%s,205,%s,%s,%s,4,1)""",
        (job_id, model, route, b"\x00" * 32),
        owner=True,
    )
    request_hash = "b" * 64
    p.sql(
        """INSERT INTO public.collection_calls
             (job_id,request_id,provider,key_id,request_hash,reserved_microusd)
           VALUES (%s,'eval-0','openrouter',%s,%s,100)""",
        (job_id, template["openrouter_key_id"], request_hash),
        owner=True,
    )
    p.sql(
        """INSERT INTO public.collection_call_receipts
             (job_id,request_id,response_hash,provider_id,cost_microusd,http_status)
           VALUES (%s,'eval-0',%s,'generation-failed',NULL,404)""",
        (job_id, "c" * 64),
        owner=True,
    )
    p.sql(
        """INSERT INTO public.collection_evaluation_rosters
             (batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
           VALUES (%s,'evaluation','evaluation_chat_v1',%s,%s,ARRAY[0,1],64)""",
        (batch, Json({model: route}), Json({model: 200})),
        owner=True,
    )
    return {
        "job_id": job_id,
        "batch_id": batch,
        "slot": 0,
        "attempt": 1,
        "openrouter_key_id": template["openrouter_key_id"],
        "scenario_id": scenario,
        "model": model,
    }, request_hash


def _dispatch_failure(p, job, request_hash, *, signature_length=142, response_hash="c" * 64):
    boot = str(uuid4())
    receipt = {
        "public_key": "02" + "0" * 64,
        "signature": "f" * signature_length,
        "document": {
            "boot_id": boot,
            "standing_job": str(job["job_id"]),
            "standing_request": "eval-0",
            "provider": "openrouter",
            "outcome": "response",
            "response_status": 404,
            "request_sha256": request_hash,
            "response_sha256": response_hash,
            "generation_id": "generation-failed",
        }
    }
    p.sql(
        """INSERT INTO public.collection_vault_dispatches(job_id,request_id,boot,receipt)
           VALUES (%s,'eval-0',%s,%s)""",
        (job["job_id"], boot, Json(receipt)),
        owner=True,
    )


def _link(job, request_hash, *, batch=None, slot=0, **changes):
    row = {
        "batch_id": batch or ("pool-" + "d" * 64),
        "slot": slot,
        "recovery_assignment_id": "sales-recovery-" + "e" * 64,
        "parent_batch_id": job["batch_id"],
        "parent_slot": job["slot"],
        "parent_job_id": job["job_id"],
        "parent_assignment_id": "f" * 64,
        "parent_attempt": job["attempt"],
        "parent_source_digest": "1" * 64,
        "parent_request_hash": request_hash,
        "first_recovery_turn": 0,
        "workflow_depth": 2,
        "per_turn_provider_caps_microusd": [100, 100],
    }
    row.update(changes)
    return row


def _insert(p, row):
    columns = (
        "batch_id,slot,recovery_assignment_id,parent_batch_id,parent_slot,parent_job_id,"
        "parent_assignment_id,parent_attempt,parent_source_digest,parent_request_hash,"
        "first_recovery_turn,workflow_depth,per_turn_provider_caps_microusd"
    )
    values = tuple(row[key] for key in (
        "batch_id", "slot", "recovery_assignment_id", "parent_batch_id", "parent_slot",
        "parent_job_id", "parent_assignment_id", "parent_attempt", "parent_source_digest",
        "parent_request_hash", "first_recovery_turn", "workflow_depth",
        "per_turn_provider_caps_microusd",
    ))
    p.sql(
        f"INSERT INTO {LINK_TABLE} ({columns}) VALUES (" + ",".join(["%s"] * len(values)) + ")",
        values,
        owner=True,
    )


def test_migration_is_empty_private_and_does_not_enable_or_select_work(ranked_pool):
    p = ranked_pool
    before = p.sql(
        """SELECT jsonb_build_array(
                  (SELECT count(*) FROM public.collection_jobs),
                  (SELECT count(*) FROM public.collection_selected_slots),
                  md5(pg_get_functiondef('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure)),
                  to_regprocedure('public.collection_evaluation_release_v1(text)') IS NOT NULL,
                  has_schema_privilege('lab_arena_owner','public','CREATE'))""",
        owner=True,
    )
    _install_links(p)
    after = p.sql(
        """SELECT jsonb_build_array(
                  (SELECT count(*) FROM public.collection_jobs),
                  (SELECT count(*) FROM public.collection_selected_slots),
                  md5(pg_get_functiondef('public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure)),
                  to_regprocedure('public.collection_evaluation_release_v1(text)') IS NOT NULL,
                  has_schema_privilege('lab_arena_owner','public','CREATE'))""",
        owner=True,
    )
    assert after == before
    assert p.sql(f"SELECT count(*) FROM {LINK_TABLE}", owner=True) == 0
    assert p.sql(
        """SELECT jsonb_build_array(c.relrowsecurity,
                  pg_get_userbyid(c.relowner),
                  has_table_privilege('lab_arena_service',c.oid,'SELECT'),
                  has_table_privilege('lab_arena_service',c.oid,'INSERT'),
                  has_table_privilege('lab_arena_owner',c.oid,'INSERT'))
             FROM pg_class c WHERE c.oid=%s::regclass""",
        (LINK_TABLE,),
        owner=True,
    ) == [True, "lab_arena_owner", False, False, True]
    assert p.sql(
        "SELECT has_function_privilege('lab_arena_service',"
        "'public.collection_evaluation_recovery_link_guard_v1()','EXECUTE')",
        owner=True,
    ) is False


def test_link_requires_exact_failed_parent_receipt_and_child_cap(ranked_pool):
    p = ranked_pool
    _install_links(p)
    parent, request_hash = _failed_parent(p)
    batch = "pool-" + "d" * 64
    _child(p, batch)

    good = _link(parent, request_hash, batch=batch)
    with pytest.raises(p.driver.Error):
        _insert(p, good)
    _dispatch_failure(p, parent, request_hash)
    _insert(p, good)
    assert p.sql(
        "SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=%s",
        (batch,),
        owner=True,
    ) == 0
    stored = p.sql(
        f"SELECT to_jsonb(x) FROM {LINK_TABLE} x WHERE batch_id=%s AND slot=0",
        (batch,),
        owner=True,
    )
    assert stored["parent_job_id"] == str(parent["job_id"])
    assert stored["parent_batch_id"] == parent["batch_id"]
    assert stored["parent_slot"] == parent["slot"]
    assert stored["parent_request_hash"] == request_hash

    # A second registered child batch cannot claim the same failed parent.
    duplicate_batch = "pool-" + "2" * 64
    _child(p, duplicate_batch)
    duplicate = _link(
        parent,
        request_hash,
        batch=duplicate_batch,
        recovery_assignment_id="sales-recovery-" + "2" * 64,
    )
    with pytest.raises(p.driver.Error):
        _insert(p, duplicate)

    with pytest.raises(p.driver.Error):
        p.sql(
            f"UPDATE {LINK_TABLE} SET parent_source_digest=%s WHERE batch_id=%s AND slot=0",
            ("2" * 64, batch),
            owner=True,
        )
    with pytest.raises(p.driver.Error):
        p.sql(
            f"DELETE FROM {LINK_TABLE} WHERE batch_id=%s AND slot=0",
            (batch,),
            owner=True,
        )


def test_wrong_parent_or_request_bindings_and_non_native_ids_are_rejected(ranked_pool):
    p = ranked_pool
    _install_links(p)
    parent, request_hash = _failed_parent(p)
    batch = "pool-" + "3" * 64
    _child(p, batch)
    _dispatch_failure(p, parent, request_hash)

    invalid = (
        _link(parent, "9" * 64, batch=batch),
        _link(parent, request_hash, batch="sales-recovery-batch-" + "4" * 64),
        _link(parent, request_hash, batch=batch, parent_slot=parent["slot"] + 1),
        _link(parent, request_hash, batch=batch, parent_attempt=2),
        _link(parent, request_hash, batch=batch, parent_source_digest="bad"),
        _link(parent, request_hash, batch=batch, workflow_depth=3),
        _link(parent, request_hash, batch=batch, per_turn_provider_caps_microusd=[100, None]),
    )
    for row in invalid:
        with pytest.raises(p.driver.Error):
            _insert(p, row)
    assert p.sql(f"SELECT count(*) FROM {LINK_TABLE}", owner=True) == 0


def test_selected_child_slot_cannot_be_registered_as_new_recovery(ranked_pool):
    p = ranked_pool
    _install_links(p)
    parent, request_hash = _failed_parent(p)
    _dispatch_failure(p, parent, request_hash)
    batch = "pool-" + "4" * 64
    _child(p, batch)
    p.sql(
        "INSERT INTO public.collection_selected_slots(batch_id,slot,work_rank,draw_cap) VALUES(%s,0,0,200)",
        (batch,),
        owner=True,
    )
    with pytest.raises(p.driver.Error):
        _insert(p, _link(parent, request_hash, batch=batch))
    assert p.sql(f"SELECT count(*) FROM {LINK_TABLE}", owner=True) == 0


def test_child_binding_uses_exact_slot_and_evaluation_scope(ranked_pool):
    p = ranked_pool
    _install_links(p)
    parent, request_hash = _failed_parent(p)
    _dispatch_failure(p, parent, request_hash)

    wrong_model_batch = "pool-" + "5" * 64
    _child(p, wrong_model_batch, slot_count=2, models=[MODEL, "unknown/model"])
    with pytest.raises(p.driver.Error):
        _insert(
            p,
            _link(
                parent,
                request_hash,
                batch=wrong_model_batch,
                slot=1,
                recovery_assignment_id="sales-recovery-" + "5" * 64,
            ),
        )

    wrong_scenario_batch = "pool-" + "6" * 64
    _child(
        p,
        wrong_scenario_batch,
        slot_count=2,
        scenarios=["SalesRecovery32d2t0-s1", "SalesRecovery32d2t0-s3"],
    )
    with pytest.raises(p.driver.Error):
        _insert(
            p,
            _link(
                parent,
                request_hash,
                batch=wrong_scenario_batch,
                slot=1,
                recovery_assignment_id="sales-recovery-" + "6" * 64,
            ),
        )

    wrong_route_batch = "pool-" + "7" * 64
    _child(p, wrong_route_batch, route="another-provider/zdr")
    with pytest.raises(p.driver.Error):
        _insert(
            p,
            _link(
                parent,
                request_hash,
                batch=wrong_route_batch,
                recovery_assignment_id="sales-recovery-" + "7" * 64,
            ),
        )

    valid_batch = "pool-" + "8" * 64
    _child(p, valid_batch, slot_count=2)
    valid = _link(
        parent,
        request_hash,
        batch=valid_batch,
        slot=1,
        recovery_assignment_id="sales-recovery-" + "8" * 64,
    )
    _insert(p, valid)
    assert p.sql(
        f"SELECT slot FROM {LINK_TABLE} WHERE batch_id=%s",
        (valid_batch,),
        owner=True,
    ) == 1


def test_unknown_parent_model_is_rejected(ranked_pool):
    p = ranked_pool
    _install_links(p)
    parent, request_hash = _failed_parent(p, model="vendor/not-approved", route="unknown/zdr")
    _dispatch_failure(p, parent, request_hash)
    batch = "pool-" + "9" * 64
    _child(p, batch)
    with pytest.raises(p.driver.Error):
        _insert(p, _link(parent, request_hash, batch=batch))
    assert p.sql(f"SELECT count(*) FROM {LINK_TABLE}", owner=True) == 0


def test_unrecognized_signed_receipt_length_is_rejected(ranked_pool):
    p = ranked_pool
    _install_links(p)
    parent, request_hash = _failed_parent(p)
    _dispatch_failure(p, parent, request_hash, signature_length=128)
    batch = "pool-" + "a" * 64
    _child(p, batch)
    with pytest.raises(p.driver.Error):
        _insert(p, _link(parent, request_hash, batch=batch))


def test_signed_response_hash_must_match_native_receipt(ranked_pool):
    p = ranked_pool
    _install_links(p)
    parent, request_hash = _failed_parent(p)
    _dispatch_failure(p, parent, request_hash, response_hash="9" * 64)
    batch = "pool-" + "b" * 64
    _child(p, batch)
    with pytest.raises(p.driver.Error):
        _insert(p, _link(parent, request_hash, batch=batch))


def test_migration_file_number_is_unique():
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    assert list(scripts.glob("1104-*.sql")) == [scripts / "1104-sales-1000-recovery-links.sql"]
