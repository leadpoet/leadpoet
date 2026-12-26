"""Prove exact conditional SP grants with a disposable ledger and synthetic receipts."""

from contextlib import closing
from hashlib import sha256
import json
import re

import pytest

from tests.lab_arena.sp_position_opening_pg_test import db, SCRIPTS, check_opening, TARGET

RELEASE = (SCRIPTS / "1212-sp-pilot-opening-checks.sql").read_text()
PIN = "f4e5e4b40fa7caba4db5e76165089af91a989039b2fb04ef5d45fbc77214f9e4"


def setup(c):
    c.execute(
        """
        ALTER TABLE arena_ops.priority_audit ADD applied boolean, ADD changed_count int,
            ADD slot_count int, ADD action_counts jsonb;
        ALTER TABLE public.collection_selected_slots ADD slot integer, ADD work_rank int, ADD draw_cap bigint;
        ALTER TABLE public.collection_jobs ADD job_id text, ADD slot integer, ADD attempt integer,
            ADD mode text, ADD harness_commit text, ADD model text, ADD scenario_id text, ADD status text,
            ADD finished_at timestamptz, ADD artifact_sha256 text, ADD quality jsonb, ADD deepline_key_id text,
            ADD budget_microusd bigint, ADD reward_rate_bps int, ADD openrouter_key_id text, ADD price_microusd bigint;
        CREATE TABLE public.collection_calls (job_id text,request_id text,provider text,key_id text,
            reserved_microusd bigint,request_hash text);
        CREATE TABLE public.collection_vault_dispatches(job_id text,request_id text,boot text,receipt jsonb);
        CREATE TABLE public.collection_call_receipts(job_id text,request_id text,provider_id text,http_status int,
            response_hash text,cost_microusd bigint);
        CREATE FUNCTION public.collection_evaluation_canary_complete_v1(text) RETURNS boolean LANGUAGE sql AS
            $$ SELECT count(*)=2 FROM public.collection_jobs WHERE batch_id=$1 AND slot<2 AND status='accepted' $$;
        CREATE FUNCTION public.collection_verified_generator_bill_v1(text) RETURNS jsonb LANGUAGE sql AS
            $$ SELECT jsonb_build_object('calls',1,'cost_microusd',cost_microusd)
               FROM public.collection_call_receipts WHERE job_id=$1 $$;
        CREATE FUNCTION public.collection_pool_target_v1(text) RETURNS bigint LANGUAGE sql AS
            $$ SELECT (cost_microusd*13000+9999)/10000 FROM public.collection_call_receipts WHERE job_id=$1 $$;
    """
    )


def insert_job(c, batch, slot, receipt, cost):
    doc = receipt["document"]
    job = doc["standing_job"]
    c.execute("INSERT INTO public.collection_selected_slots VALUES (%s,%s,0,22500)", (batch, slot))
    c.execute(
        """INSERT INTO public.collection_jobs
        SELECT batch_id,%s,%s,1,mode,harness_commit,models->>0,scenario_ids->>(%s::integer),'accepted',now(),
        'fixture','{"training_status":"evaluation_only","payment_rule":"verified_actual_cost_v1"}'::jsonb,
        NULL,22500,13000,'fixture',%s FROM public.collection_batches WHERE batch_id=%s""",
        (job, slot, slot, (cost * 13000 + 9999) // 10000, batch),
    )
    c.execute(
        "INSERT INTO public.collection_calls VALUES (%s,'eval-0','openrouter','fixture',22000,%s)",
        (job, doc["request_sha256"]),
    )
    c.execute(
        "INSERT INTO public.collection_vault_dispatches VALUES (%s,'eval-0',%s,%s)",
        (job, doc["boot_id"], json.dumps(receipt)),
    )
    c.execute(
        "INSERT INTO public.collection_call_receipts VALUES (%s,'eval-0',%s,200,%s,%s)",
        (job, doc["generation_id"], doc["response_sha256"], cost),
    )


def approved(c):
    c.execute("SELECT scope_sha256 FROM arena_ops.approved_scopes WHERE enabled")
    return {row[0] for row in c.fetchall()}


def rehearse(db, signed=None):
    (reg,) = SCRIPTS.glob("1206-*.sql")
    review = reg.read_bytes().split(b"$pins$")[1]
    blocks = json.loads(review)["batches"]
    check_opening(db, review)
    driver, dsn = db
    with closing(driver.connect(**dsn)) as conn, conn.cursor() as c:
        conn.autocommit = True
        setup(c)
        c.execute("""INSERT INTO arena_ops.priority_audit VALUES (%s,true,2,2,'{"add":2}')""", (TARGET,))
        bid = blocks[0]["batch"]
        if signed is None:
            signed = [
                (
                    slot,
                    dict(
                        document=dict(
                            standing_job=str(slot),
                            standing_request="eval-0",
                            boot_id="fixture",
                            provider="openrouter",
                            outcome="response",
                            request_sha256="request",
                            response_sha256="response",
                            response_status=200,
                            generation_id="generation-" + str(slot),
                        ),
                        signature="fixture",
                        public_key="fixture",
                    ),
                    cost,
                )
                for slot, cost in enumerate((1498, 2062))
            ]
        for slot, receipt, cost in signed:
            insert_job(c, bid, slot, receipt, cost)
        # Private originals use the actual batch and slot order from the migration.
        c.execute(
            """SELECT d.receipt::text FROM public.collection_vault_dispatches d
                     JOIN public.collection_jobs j USING(job_id) ORDER BY j.slot"""
        )
        test_pin = sha256(
            ",".join(sha256(x[0].encode()).hexdigest() for x in c.fetchall()).encode()
        ).hexdigest()
        if test_pin != PIN:
            with pytest.raises(driver.errors.RaiseException, match="SP signed"):
                c.execute(RELEASE)
            c.execute("ROLLBACK")
        sql = RELEASE.replace(PIN, test_pin)
        assert sql.count(test_pin) == 1
        before = approved(c)
        targets = {blocks[0]["held"]["scope_sha256"]} | {b["canary"]["scope_sha256"] for b in blocks[1:8]}
        assert set(re.findall("[0-9a-f]{64}", sql.split("next_scopes constant")[1].split("];")[0])) == targets
        for change in (
            "UPDATE public.collection_jobs SET attempt=2",
            "UPDATE public.collection_jobs SET price_microusd=0",
            "UPDATE public.collection_calls SET request_hash='changed'",
            "UPDATE public.collection_call_receipts SET http_status=429",
            "UPDATE public.collection_vault_dispatches SET receipt=receipt || '{\"other\":true}'::jsonb",
            "UPDATE arena_ops.priority_audit SET changed_count=0",
            "UPDATE arena_ops.approved_scopes SET enabled=true WHERE purpose LIKE '%SP008 canary'",
            "UPDATE arena_ops.approved_scopes SET enabled=true WHERE purpose LIKE '%SP001 canary'",
            "INSERT INTO public.collection_selected_slots SELECT batch_id,6,0,22500 FROM public.collection_batches LIMIT 1",
        ):
            c.execute("BEGIN")
            c.execute(change)
            with pytest.raises(driver.errors.RaiseException, match="SP "):
                c.execute(sql)
            c.execute("ROLLBACK")
            assert approved(c) == before
        for _ in range(2):
            c.execute(sql)
            assert approved(c) == before | targets
            c.execute("SELECT count(*) FROM public.collection_jobs")
            assert c.fetchone() == (2,)
        return test_pin


def test_sp_signed_windows(db):
    assert rehearse(db) != PIN
