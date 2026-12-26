"""Only the authorized PC windows. Never contact or release real jobs."""

from contextlib import closing
from hashlib import sha256
import json
import re
import pytest

from tests.lab_arena.pc_carry_release_pg_test import insert_job, approved, SCRIPTS
from tests.lab_arena.pc_carry_tail_pg_test import db, check_tail


def stage(db, body, before_n, new_windows, next_windows, digest, cost, target, missing, done):
    blocks = json.loads(
        (SCRIPTS / "1234-register-muse-carry-disabled.sql").read_bytes().split(b"$pins$")[1]
    )["batches"]
    driver, dsn = db
    with closing(driver.connect(**dsn)) as conn, conn.cursor() as c:
        conn.autocommit = True
        with pytest.raises(driver.errors.RaiseException, match="PC prior"):
            c.execute(body)
        c.execute("ROLLBACK")
        for index, kind in new_windows:
            block = blocks[index]
            grant = block[kind]
            count = grant["slot_count"]
            c.execute(
                "INSERT INTO arena_ops.priority_audit VALUES (%s,true,%s,%s,jsonb_build_object('add',%s))",
                (grant["scope_sha256"], count, count, count),
            )
            for slot in range(grant["start"], grant["stop"]):
                label = f"pc-{index}-{slot}"
                receipt = dict(
                    public_key="fixture",
                    signature="fixture",
                    document=dict(
                        boot_id="fixture",
                        standing_job=label,
                        standing_request="eval-0",
                        provider="openrouter",
                        outcome="response",
                        request_sha256="request",
                        response_sha256="response",
                        response_status=200,
                        generation_id=label,
                    ),
                )
                insert_job(c, block["batch"], slot, receipt, 1300 + index)
        c.execute(
            """SELECT d.receipt::text, bill.cost_microusd,j.price_microusd FROM public.collection_vault_dispatches d
                JOIN public.collection_jobs j USING(job_id)
                JOIN public.collection_call_receipts bill USING(job_id) ORDER BY j.batch_id COLLATE "C",j.slot"""
        )
        rows = c.fetchall()
        assert len(rows) == before_n
        pin = sha256(",".join(sha256(r[0].encode()).hexdigest() for r in rows).encode()).hexdigest()
        assert digest != pin and body.count(digest) == 1
        c.execute("SELECT count(*) FROM public.collection_selected_slots")
        prior = c.fetchone()[0]
        assert prior == before_n + 1
        # The substitute sums and digest bind the complete synthetic history. Check the untouched statement refuses it.
        with pytest.raises(driver.errors.RaiseException, match="PC signed"):
            c.execute(body)
        c.execute("ROLLBACK")
        sql = body.replace(digest, pin)
        for key, expected, total in [
            ("provider_sum", cost, sum(r[1] for r in rows)),
            ("target_sum", target, sum(r[2] for r in rows)),
        ]:
            match = f"{key} IS DISTINCT FROM {expected}::bigint"
            assert sql.count(match) == 1
            sql = sql.replace(match, f"{key} IS DISTINCT FROM {total}::bigint")
        before = approved(c)
        exact = {blocks[i][kind]["scope_sha256"] for i, kind in next_windows}
        assert set(re.findall("[0-9a-f]{64}", sql.split("next_scopes constant")[1].split("];")[0])) == exact
        for fault in [
            "UPDATE public.collection_jobs SET attempt=2 WHERE slot=1",
            "UPDATE public.collection_calls SET request_hash='drift'",
            "DELETE FROM public.collection_selected_slots WHERE slot=0",
            "UPDATE public.collection_call_receipts SET http_status=429",
            "UPDATE public.collection_vault_dispatches SET receipt=receipt || '{\"extra\":true}'::jsonb",
            f"UPDATE arena_ops.approved_scopes SET enabled=false WHERE purpose LIKE '%{missing}'",
            f"UPDATE arena_ops.approved_scopes SET enabled=true WHERE purpose LIKE '%{done}'",
            "UPDATE arena_ops.priority_audit SET changed_count=0",
            "INSERT INTO public.collection_batches(batch_id,scenario_ids) SELECT 'shadow',scenario_ids FROM public.collection_batches WHERE scenario_ids->>0='PC101-s1'",
        ]:
            c.execute("BEGIN")
            c.execute(fault)
            with pytest.raises(driver.errors.RaiseException, match="PC "):
                c.execute(sql)
            c.execute("ROLLBACK")
            assert approved(c) == before
        for _ in range(2):
            c.execute(sql)
            assert approved(c) == before | exact
            c.execute("SELECT count(*) FROM public.collection_selected_slots")
            assert c.fetchone() == (prior,)
            c.execute("SELECT count(*) FROM public.collection_jobs")
            assert c.fetchone() == (before_n,)


def first(db):
    check_tail(db)
    stage(
        db,
        (SCRIPTS / "1252-pc-main-opening.sql").read_text(),
        120,
        [(i, "held") for i in range(1, 6)],
        [(i, "canary") for i in range(6, 102)],
        "7e761fab128fea14f2413b60e2fe32de1512f2e69748231ab0bb5bb88b3e3110",
        133709,
        173872,
        "PC005 held",
        "PC101 canary",
    )


def test_pc_main_opening(db):
    first(db)
