"""920: the claim's per-batch phase grant map reads its batch through the primary key."""

import hashlib
import re
from contextlib import closing
from pathlib import Path

from tests.lab_arena.collection_ordered_fallback_pg_test import install, select
from tests.lab_arena.collection_rate_independent_pg_test import FIXED, OLD, production_shape
from tests.lab_arena.collection_rate_migration_pg_test import enroll, grants, read, stack
from tests.lab_arena.collection_v3_governor_pg_test import claim
from tests.lab_arena.ranked_evaluation_vault_postgres_test import (  # noqa: F401 (pytest fixtures)
    current, db, digest, pool, ranked_pool,
)

PHASE = "public.collection_phase_grant_map_v1(text)"
HINT = "public.collection_hint_lower_ranks_closed_v1()"
CLAIM = ("public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,"
         "jsonb,text,text,bigint,jsonb)")
MIGRATION = Path(__file__).resolve().parents[2] / "scripts" / "920-batch-scoped-phase-grant-ranks.sql"


def prosrc_hash(p, function):
    return p.sql(
        "select encode(sha256(convert_to(prosrc,'UTF8')),'hex') from pg_proc where oid=%s::regprocedure",
        (function,), owner=True,
    )


def seq_reads(p, call, batch):
    """Sequential scans and rows they returned on collection_selected_slots for one call."""
    with closing(p.driver.connect(**p.dsn)) as conn, conn, conn.cursor() as c:
        counters = ("select pg_stat_get_xact_numscans('public.collection_selected_slots'::regclass),"
                    "pg_stat_get_xact_tuples_returned('public.collection_selected_slots'::regclass)")
        c.execute(counters)
        before = c.fetchone()
        c.execute("select " + call + "(%s)", (batch,))
        c.execute(counters)
        after = c.fetchone()
    return after[0] - before[0], after[1] - before[1]


def test_migration_body_and_pins_are_exact():
    sql = MIGRATION.read_text(encoding="utf-8")
    body = sql.split("new_prosrc constant text:=$body$", 1)[1].split("$body$;", 1)[0]
    (pinned,) = re.findall(r"updated_phase constant text:='([0-9a-f]{64})'", sql)
    assert hashlib.sha256(body.encode()).hexdigest() == pinned
    prior = (Path(__file__).resolve().parents[2] / "scripts" / "890-fast-stale-credit-rank-floors.sql").read_text(
        encoding="utf-8").split("new_prosrc constant text:=$body$", 1)[1].split("$body$;", 1)[0]
    assert hashlib.sha256(prior.encode()).hexdigest() in sql
    # Only the ranks CTE changes; every other byte of the 890 body is kept.
    assert prior.replace(
        "   SELECT DISTINCT s.work_rank FROM public.collection_selected_slots s\n"
        "   WHERE (p_batch IS NULL OR s.batch_id=p_batch) AND s.work_rank>0\n",
        "   SELECT s.work_rank FROM public.collection_selected_slots s\n"
        "   WHERE p_batch IS NOT NULL AND s.batch_id=p_batch AND s.work_rank>0\n"
        "   UNION\n"
        "   SELECT s.work_rank FROM public.collection_selected_slots s\n"
        "   WHERE p_batch IS NULL AND s.work_rank>0\n",
    ) == body


def test_batch_phase_map_matches_890_without_scanning_other_batches(ranked_pool):
    p = ranked_pool
    stack(p)
    production_shape(p)
    for version in (880, 882, 885, 890):
        install(p, version)
    prior_prosrc = p.sql(
        "select prosrc from pg_proc where oid=%s::regprocedure", (PHASE,), owner=True,
    )
    original = prosrc_hash(p, PHASE)
    caller_before = {f: p.sql("select to_jsonb(p)-'prosrc' from pg_proc p where oid=%s::regprocedure", (f,),
                              owner=True) for f in (HINT, CLAIM)}
    # The 890 body as a SQL function, planned with p_batch as a parameter like production.
    with closing(p.driver.connect(**p.dsn)) as conn, conn, conn.cursor() as c:
        c.execute("create function public.test_phase_map_890(p_batch text) returns jsonb language sql stable "
                  "set search_path=pg_catalog as $q$" + prior_prosrc + "$q$")
    install(p, 920)
    install(p, 920)  # Idempotent.

    updated = prosrc_hash(p, PHASE)
    assert updated != original
    for caller in (HINT, CLAIM):
        src = p.sql("select prosrc from pg_proc where oid=%s::regprocedure", (caller,), owner=True)
        assert src.count(updated) == 1 and original not in src
        assert p.sql("select to_jsonb(p)-'prosrc' from pg_proc p where oid=%s::regprocedure", (caller,),
                     owner=True) == caller_before[caller]

    def check_equivalent(*batches):
        for batch in (None, *batches):
            expected = p.sql("select public.test_phase_map_890(%s)", (batch,), owner=True)
            actual = p.sql("select public.collection_phase_grant_map_v1(%s)", (batch,), owner=True)
            assert actual == expected

    (old,) = grants(p, OLD)
    (normal,) = grants(p, FIXED)
    spare = enroll(p, 3, 40, "small-spare-miner")
    select(p, "rank1-pack", 0, 1, 30)
    select(p, "rank2-pack", 0, 2, 20)
    b0, b1, b2 = ("pool-" + digest(n) for n in ("rank0-pack", "rank1-pack", "rank2-pack"))
    check_equivalent(b0, b1, b2)
    select(p, "rank0-pack", 0, 0, 100)
    check_equivalent(b0, b1, b2)

    # The re-pinned claim still trusts the map: a front-rank preview claim succeeds.
    read(p, old["key"], 20_000_000)
    read(p, normal["key"], 20_000_000)
    read(p, spare[6].adapted["key_id"], 40)
    assert claim(p, "rank0-pack", cost=100, epoch=205, expected=None) == {"model": "deepseek/deepseek-v4-pro-0813"}
    check_equivalent(b0, b1, b2)
    p.sql("update collection_provider_credit set observed_at=now()-interval '20 minutes'", owner=True)
    assert p.sql("select public.collection_hint_lower_ranks_closed_v1()", owner=True) is False
    check_equivalent(b0, b1, b2)

    # Production shape (Dec 10): ~10,000 other batches, about 27% of rows ranked above zero.
    p.sql(
        "insert into public.collection_selected_slots(batch_id,slot,work_rank,draw_cap) "
        "select 'pool-'||encode(sha256(convert_to('bulk-'||(i/4),'UTF8')),'hex'),mod(i,4),"
        "case when mod(i/4,10)<3 then 1+mod(i/4,3) else 0 end,100 "
        "from generate_series(0,39999) i",
        owner=True,
    )
    p.sql("analyze public.collection_selected_slots", owner=True)
    check_equivalent(b0, b1, b2)

    # 890 read the whole table for any named batch; 920 reads only that batch.
    # A batch with ranked rows still computes the global lower-rank floors.
    bulk = p.sql("select batch_id from public.collection_selected_slots where slot=3 and work_rank=0 order by batch_id limit 1",
                 owner=True)
    for batch in (b0, bulk):
        old_scans, old_rows = seq_reads(p, "public.test_phase_map_890", batch)
        assert old_scans >= 1 and old_rows >= 40000, (batch, old_scans, old_rows)
        scans, rows = seq_reads(p, "public.collection_phase_grant_map_v1", batch)
        assert (scans, rows) == (0, 0), (batch, scans, rows)
        assert p.sql("select public.collection_phase_grant_map_v1(%s)", (batch,), owner=True) is None
