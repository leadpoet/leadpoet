"""Only the four remaining excluded CL windows, after the first 28 signed responses."""

from contextlib import closing
from hashlib import sha256
import json
import re

import pytest

from tests.lab_arena.cl_excluded_pg_test import db, rehearse_cl, approved, insert_job, SCRIPTS

TAIL = (SCRIPTS / "1243-cl-excluded-remaining.sql").read_text()
DIGEST = "2c174e0e7ecfb11ed2509bf624df2b6a29d0d2afab1c9169fb163607565fb89c"


def check_tail(db, originals=None):
    (registration,) = SCRIPTS.glob("1238-*.sql")
    blocks = json.loads(registration.read_bytes().split(b"$pins$")[1])["batches"]
    first = blocks[0]["batch"]
    if originals:
        opening = [
            (slot, r, cost) for (batch, slot), (r, cost) in originals.items() if batch == first and slot < 2
        ]
        rehearse_cl(db, opening)
    else:
        rehearse_cl(db)
    driver, dsn = db
    with closing(driver.connect(**dsn)) as conn, conn.cursor() as c:
        conn.autocommit = True
        with pytest.raises(driver.errors.RaiseException, match="CL prior"):
            c.execute(TAIL)
        c.execute("ROLLBACK")
        # Fictional charges reproduce only the two aggregate sums and rounding.
        costs = iter([1651] * 17 + [1650] * 8 + [1778])
        for i, block in enumerate(blocks[:5]):
            start, stop, key = (0, 2, "canary") if i else (2, 20, "held")
            c.execute(
                "INSERT INTO arena_ops.priority_audit VALUES (%s,true,%s,%s,jsonb_build_object('add',%s))",
                (block[key]["scope_sha256"], stop - start, stop - start, stop - start),
            )
            for slot in range(start, stop):
                batch = block["batch"]
                if originals:
                    receipt, cost = originals[batch, slot]
                else:
                    tag = f"job{i}-{slot}"
                    receipt = dict(
                        public_key="fixture",
                        signature="fixture",
                        document=dict(
                            boot_id="fixture",
                            standing_job=tag,
                            standing_request="eval-0",
                            provider="openrouter",
                            outcome="response",
                            request_sha256="request",
                            response_sha256="response",
                            response_status=200,
                            generation_id=tag,
                        ),
                    )
                    cost = next(costs)
                insert_job(c, batch, slot, receipt, cost)
        c.execute(
            """SELECT d.receipt::text FROM public.collection_vault_dispatches d
                     JOIN public.collection_jobs j USING(job_id) ORDER BY j.batch_id COLLATE "C",j.slot"""
        )
        pin = sha256(",".join(sha256(x[0].encode()).hexdigest() for x in c.fetchall()).encode()).hexdigest()
        if originals:
            assert pin == DIGEST
        else:
            with pytest.raises(driver.errors.RaiseException, match="CL signed"):
                c.execute(TAIL)
            c.execute("ROLLBACK")
        sql = TAIL.replace(DIGEST, pin)
        before = approved(c)
        extra = {x["held"]["scope_sha256"] for x in blocks[1:5]}
        assert set(re.findall("[0-9a-f]{64}", sql.split("next_scopes constant")[1].split("];")[0])) == extra
        for fault in (
            "UPDATE public.collection_jobs SET attempt=2 WHERE slot=19",
            "DELETE FROM public.collection_selected_slots WHERE slot=18",
            "UPDATE public.collection_call_receipts SET http_status=429",
            "UPDATE arena_ops.approved_scopes SET enabled=true WHERE purpose LIKE '%CL005 canary'",
            "UPDATE arena_ops.approved_scopes SET enabled=true WHERE purpose LIKE '%CL004 held'",
            "UPDATE arena_ops.priority_audit SET changed_count=1",
        ):
            c.execute("BEGIN")
            c.execute(fault)
            with pytest.raises(driver.errors.RaiseException, match="CL "):
                c.execute(sql)
            c.execute("ROLLBACK")
            assert approved(c) == before
        for _ in range(2):
            c.execute(sql)
            assert approved(c) == before | extra
            c.execute("SELECT count(*) FROM public.collection_jobs")
            assert c.fetchone() == (28,)


def test_cl_remaining(db):
    check_tail(db)
