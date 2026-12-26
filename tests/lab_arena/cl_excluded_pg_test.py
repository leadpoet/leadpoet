"""CL000 signed pair gates exactly 18 more plus four other excluded pairs."""

from contextlib import closing
from hashlib import sha256
import json

import pytest

from tests.lab_arena.sp_position_opening_pg_test import SCRIPTS, check_opening, db
from tests.lab_arena.sp_position_release_pg_test import setup, insert_job, approved

SQL = (SCRIPTS / "1242-cl-excluded-opening.sql").read_text()
SIGNED = "fe746d866d6bd1d7f3521f5342784f8d28133951290ba37fab642583b09002d4"


def rehearse_cl(db, signed=None):
    raw = (SCRIPTS / "1238-register-muse-contract-disabled.sql").read_bytes().split(b"$pins$")[1]
    batches = json.loads(raw)["batches"]
    target = batches[0]["canary"]["scope_sha256"]
    check_opening(db, raw, study="Muse CL (glimmer-contract-read-2026-12-26) ",
                  statement=(SCRIPTS / "1239-approve-cl000-canary.sql").read_text(),
                  target=target, last="CL029", first="CL000", failure="CL opening",
                  digest="ac705f26164cf8109a54a90480d8bbc4079736c9400d25e47643d00cdd084aba")
    driver, dsn = db
    with closing(driver.connect(**dsn)) as conn, conn.cursor() as c:
        conn.autocommit = True
        setup(c)
        c.execute("""INSERT INTO arena_ops.priority_audit VALUES (%s,true,2,2,'{"add":2}')""", (target,))
        if signed is None:
            signed = [(i, dict(signature="fixture", public_key="fixture", document=dict(
                standing_job=str(i), standing_request="eval-0", boot_id="lab", provider="openrouter",
                outcome="response", request_sha256="request", response_sha256="response",
                response_status=200, generation_id="gen-" + str(i))), cost)
                      for i, cost in enumerate((1677, 1216))]
        for i, receipt, cost in signed:
            insert_job(c, batches[0]["batch"], i, receipt, cost)
        c.execute("""SELECT receipt::text FROM public.collection_vault_dispatches
                     JOIN public.collection_jobs USING(job_id) ORDER BY slot""")
        pin = sha256(",".join(sha256(row[0].encode()).hexdigest() for row in c.fetchall()).encode()).hexdigest()
        if pin != SIGNED:
            with pytest.raises(driver.errors.RaiseException, match="CL signed"):
                c.execute(SQL)
            c.execute("ROLLBACK")
        assert SQL.count(SIGNED) == 1
        stmt = SQL.replace(SIGNED, pin)
        before = approved(c)
        for change in (
            "UPDATE public.collection_jobs SET attempt=2",
            "UPDATE public.collection_jobs SET price_microusd=0",
            "UPDATE public.collection_call_receipts SET cost_microusd=0",
            "UPDATE public.collection_calls SET request_hash='changed'",
            "UPDATE public.collection_vault_dispatches SET receipt=receipt-'signature'",
            "UPDATE arena_ops.priority_audit SET changed_count=1",
            "UPDATE arena_ops.approved_scopes SET enabled=true WHERE purpose LIKE '%CL001 canary'",
            "UPDATE arena_ops.approved_scopes SET enabled=true WHERE purpose LIKE '%CL005 canary'",
            "UPDATE public.collection_evaluation_rosters SET canary_slots=ARRAY[1,2]",
            "INSERT INTO public.collection_selected_slots SELECT batch_id,3,0,22500 FROM public.collection_batches LIMIT 1",
        ):
            c.execute("BEGIN")
            c.execute(change)
            with pytest.raises(driver.errors.RaiseException, match="CL "):
                c.execute(stmt)
            c.execute("ROLLBACK")
            assert approved(c) == before
        expected = {batches[0]["held"]["scope_sha256"]} | {r["canary"]["scope_sha256"] for r in batches[1:5]}
        for _ in range(2):
            c.execute(stmt)
            assert approved(c) == before | expected
            c.execute("SELECT count(*) FROM public.collection_jobs")
            assert c.fetchone() == (2,)
        return pin


def test_only_cl_excluded_openings(db):
    assert rehearse_cl(db) != SIGNED
