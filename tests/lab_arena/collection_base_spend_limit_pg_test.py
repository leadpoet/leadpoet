"""Migration 1035: base jobs stop at 87% of the epoch limit and at $650 a UTC day."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
from pathlib import Path

from psycopg2.extras import Json
import pytest

from tests.lab_arena.collection_logging_forfeit817_postgres_test import _sign as publish_epoch
from tests.lab_arena.collection_ordered_fallback_pg_test import install, select
from tests.lab_arena.collection_rate_independent_pg_test import production_shape
from tests.lab_arena.collection_rate_migration_pg_test import stack
from tests.lab_arena.collection_standing_pool_pg_test import digest
from tests.lab_arena.collection_v3_governor_pg_test import A, capacity, claim as draw
from tests.lab_arena.ranked_evaluation_vault_postgres_test import (  # noqa: F401 (pytest fixtures)
    SONNET, _claim, current, db, pool, ranked_pool,
)

SCRIPTS = Path(__file__).parents[2] / "scripts"
CLAIM = ("public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,"
         "text,text,bigint,jsonb)")
TOKEN = "sha256:" + digest("base-limit")
BUDGET = 200
RESERVED = 260  # 200 at the job's own 1.30 rate, held while it runs
NEXT = 300  # 200 at the 1.50 top rate, needed before it starts
DAY = "(clock_timestamp() AT TIME ZONE 'UTC')::date"


@pytest.fixture
def before(ranked_pool):
    p = ranked_pool
    stack(p)
    production_shape(p)
    for version in (880, 882):
        install(p, version)
    for slot in range(12):
        select(p, "base", slot, 0, BUDGET)
    # The fixture's four lanes would stop concurrent claims before the limit does.
    p.sql("update collection_worker_limit set lanes=66, changed_at=clock_timestamp()", owner=True)
    # Three base jobs finished before the migration, at 30 x 1.30 each.
    assert p.sql("SELECT array_agg(price_microusd::int) FROM collection_jobs WHERE status='accepted' AND mode='live'"
                 " AND batch_id ~ '^pool-'", owner=True) == [39] * 3
    return p


@pytest.fixture
def limited(before):
    install(before, 1035)
    return before


def spend(p, following=NEXT):
    return p.rpc("base_spend", following)


def base(p, *, epoch=205, expected="*", token=TOKEN):
    return draw(p, "base", cost=BUDGET, models=(A,) * 12, token=token, epoch=epoch, expected=expected)


def leave_room(p, room, *, limit):
    """Record finished spend until exactly this much room is left under one limit."""
    now = spend(p)
    used = now[limit + "_limit_microusd"] - now[limit + "_spend_microusd"] - room
    day, epoch = (DAY, 1) if limit == "day" else (DAY + "-1", now["epoch"])
    p.sql("INSERT INTO collection_base_spend AS t VALUES(" + day + ",%s,%s) ON CONFLICT(collection_day,epoch)"
          " DO UPDATE SET settled_microusd=t.settled_microusd+excluded.settled_microusd", (epoch, used), owner=True)
    assert spend(p)["room_microusd"] == room


def as_superuser(p, query, args=()):
    with closing(p.driver.connect(**p.dsn)) as conn, conn, conn.cursor() as cur:
        cur.execute("SET LOCAL session_replication_role=replica")
        cur.execute(query, args)


def settled(p):
    return p.sql("SELECT coalesce(sum(settled_microusd),0)::bigint FROM collection_base_spend", owner=True)


@pytest.mark.parametrize("limit", ("epoch", "day"))
def test_base_stops_exactly_at_each_limit_and_evaluation_still_claims(limited, limit):
    p = limited
    now = spend(p)
    assert now["day_limit_microusd"] == 650_000_000
    assert now["epoch_limit_microusd"] == 90_000_000 * 87 // 100
    assert now["epoch"] == 205 and now["stopped"] is False
    # The first fill counted the jobs that finished before the migration.
    assert settled(p) == 3 * 39

    assert base(p, expected=None) == {"model": A}
    leave_room(p, NEXT, limit=limit)
    assert spend(p)["stopped"] is False
    job = base(p)
    assert job and "slot" in job
    after = spend(p)
    assert after["in_flight_jobs"] == 1
    assert after["in_flight_epoch_microusd"] == after["in_flight_day_microusd"] == RESERVED
    assert after["room_microusd"] == NEXT - RESERVED and after["stopped"] is True
    assert base(p) is None
    assert base(p, expected=None) is None

    evaluation = _claim(p, TOKEN, SONNET)
    assert evaluation and evaluation["slot"] == 0
    # An evaluation job is never base spend, running or finished.
    assert spend(p)["in_flight_jobs"] == 1
    total = settled(p)
    assert p.reserve(evaluation, TOKEN, "evaluation", 80) == "reserved"
    assert p.rpc("finish", evaluation["job_id"], TOKEN, "failed", Json({}), None, 205)["status"] == "failed"
    assert settled(p) == total


def test_one_micro_usd_short_stops_base(limited):
    leave_room(limited, NEXT - 1, limit="day")
    assert base(limited) is None
    assert spend(limited)["stopped"] is True


def test_finished_and_failed_jobs_move_from_reserved_to_spent_once(limited):
    p = limited
    start = settled(p)

    accepted = base(p)
    assert p.reserve(accepted, TOKEN, "generator", 80) == "reserved"
    p.record(accepted, TOKEN, "generator", 30, "gen-accepted")
    assert spend(p)["in_flight_epoch_microusd"] == RESERVED
    assert p.finish(accepted, TOKEN, passed=False, epoch=205)["status"] == "accepted"
    price = p.sql("SELECT price_microusd FROM collection_jobs WHERE job_id=%s", (accepted["job_id"],), owner=True)
    assert price == 39 and settled(p) == start + price
    assert spend(p)["in_flight_jobs"] == 0

    # A failed job costs its known calls plus the full reservation of unknown ones.
    failed = base(p)
    assert p.reserve(failed, TOKEN, "known", 80) == "reserved"
    p.record(failed, TOKEN, "known", 30, "gen-known")
    assert p.reserve(failed, TOKEN, "unknown", 50) == "reserved"
    assert p.rpc("finish", failed["job_id"], TOKEN, "failed", Json({}), None, 205)["status"] == "failed"
    assert settled(p) == start + price + 104  # (30+50)*1.30

    # Finishing twice, or failing before any call, adds nothing.
    p.rpc("finish", failed["job_id"], TOKEN, "failed", Json({}), None, 205)
    unused = base(p)
    assert p.rpc("finish", unused["job_id"], TOKEN, "failed", Json({}), None, 205)["status"] == "failed"
    assert settled(p) == start + price + 104
    assert spend(p)["in_flight_jobs"] == 0


def test_epoch_rollover_carries_reservations_and_not_finished_spend(limited):
    p = limited
    job = base(p)
    leave_room(p, 0, limit="epoch")
    assert base(p) is None
    day = spend(p)["day_spend_microusd"]
    publish_epoch((p.driver, p.dsn), 206, 206 * 360)
    assert capacity(p, epoch=206, amount=1_000_000_000)
    now = spend(p)
    assert now["epoch"] == 206 and now["epoch_spend_microusd"] == RESERVED
    assert now["day_spend_microusd"] == day and now["stopped"] is False
    assert base(p, epoch=206)
    assert p.reserve(job, TOKEN, "generator", 80) == "reserved"
    p.record(job, TOKEN, "generator", 30, "gen-rollover")
    assert p.finish(job, TOKEN, passed=False, epoch=206)["status"] == "accepted"
    assert spend(p)["epoch_spend_microusd"] == 39 + RESERVED


def test_day_rollover_keeps_a_job_on_the_day_it_was_claimed(limited):
    p = limited
    job = base(p)
    as_superuser(p, "UPDATE public.collection_jobs SET collection_day=collection_day-1 WHERE job_id=%s", (job["job_id"],))
    now = spend(p)
    assert now["in_flight_day_microusd"] == 0 and now["in_flight_epoch_microusd"] == RESERVED
    assert p.reserve(job, TOKEN, "generator", 80) == "reserved"
    p.record(job, TOKEN, "generator", 30, "gen-midnight")
    assert p.finish(job, TOKEN, passed=False, epoch=205)["status"] == "accepted"
    after = spend(p)
    assert after["day_spend_microusd"] == now["day_spend_microusd"]
    assert after["epoch_spend_microusd"] == now["epoch_spend_microusd"] - RESERVED + 39
    # A day that reached its limit does not stop the next day.
    leave_room(p, 0, limit="day")
    assert base(p) is None
    as_superuser(p, "UPDATE public.collection_base_spend SET collection_day=collection_day-1 WHERE epoch=1")
    assert base(p)


def test_lower_price_and_stale_capacity_stop_base(limited):
    p = limited
    leave_room(p, 10_000_000, limit="epoch")
    assert spend(p)["stopped"] is False
    assert capacity(p, epoch=205, amount=80_000_000)  # the price fell 20%
    now = spend(p)
    assert now["epoch_limit_microusd"] == 72_000_000 * 87 // 100
    assert now["stopped"] is True and base(p) is None
    assert _claim(p, TOKEN, SONNET)["slot"] == 0
    p.sql("DELETE FROM collection_base_spend", owner=True)
    assert spend(p)["stopped"] is False
    as_superuser(p, "UPDATE public.collection_epoch_capacity SET validated_at=clock_timestamp()-interval '6 minutes'")
    now = spend(p)
    assert now["epoch_limit_microusd"] is None and now["stopped"] is True and base(p) is None


def test_missing_values_and_a_disabled_counter_stop_base(limited):
    p = limited
    assert spend(p, None)["stopped"] is True
    as_superuser(p, "ALTER TABLE public.collection_jobs DISABLE TRIGGER collection_count_base_spend")
    assert spend(p)["stopped"] is True and base(p) is None
    assert _claim(p, TOKEN, SONNET)["slot"] == 0
    as_superuser(p, "ALTER TABLE public.collection_jobs ENABLE TRIGGER collection_count_base_spend")
    assert base(p)
    as_superuser(p, "DELETE FROM public.collection_epoch_capacity")
    assert spend(p)["stopped"] is True


def test_concurrent_claims_cannot_share_the_same_room(limited):
    p = limited
    assert base(p)  # the batch now takes the shared-lock admission path
    leave_room(p, NEXT + 2 * RESERVED, limit="epoch")
    with ThreadPoolExecutor(max_workers=8) as workers:
        jobs = [job for job in workers.map(lambda _: base(p), range(8)) if job]
    assert len(jobs) == 3 and all("slot" in job for job in jobs), jobs
    now = spend(p)
    assert now["in_flight_jobs"] == 4
    assert now["epoch_spend_microusd"] <= now["epoch_limit_microusd"]
    # The limit, not lanes or funding, refused the others.
    p.sql("DELETE FROM collection_base_spend", owner=True)
    assert base(p)


def test_only_the_service_function_is_exposed(limited):
    p = limited
    for query in ("SELECT count(*) FROM public.collection_base_spend",
                  "SELECT public.collection_is_base_batch_v1('x')",
                  "SELECT public.collection_finished_emissions_v1(gen_random_uuid(),'failed',0,0)"):
        with pytest.raises(p.driver.errors.InsufficientPrivilege):
            p.sql(query)
    assert p.sql("SELECT public.collection_base_spend_v1()->>'stopped'") == "false"


def test_rollback_restores_the_claim_and_an_unknown_claim_is_refused(before):
    p = before
    source = "SELECT prosrc FROM pg_proc WHERE oid=%s::regprocedure"
    original = p.sql(source, (CLAIM,), owner=True)
    install(p, 1035)
    assert p.sql(source, (CLAIM,), owner=True) != original
    with pytest.raises(p.driver.errors.DuplicateTable):
        install(p, 1035)
    with closing(p.driver.connect(**p.dsn)) as conn, conn, conn.cursor() as cur:
        cur.execute("SET ROLE rate_test_migrator")
        cur.execute((SCRIPTS / "1035-stop-base-jobs-at-spend-limit-rollback.sql.template").read_text(encoding="utf-8"))
    assert p.sql(source, (CLAIM,), owner=True) == original
    assert p.sql("SELECT to_regclass('public.collection_base_spend') IS NULL", owner=True)
    job = base(p)
    assert p.rpc("finish", job["job_id"], TOKEN, "failed", Json({}), None, 205)["status"] == "failed"

    definition = p.sql("SELECT pg_get_functiondef(%s::regprocedure)", (CLAIM,), owner=True)
    changed = definition.replace("IF open_lanes>=tier_count THEN RETURN NULL", "IF tier_count<=open_lanes THEN RETURN NULL")
    assert changed != definition
    p.sql(changed.replace("%", "%%"), owner=True)
    with pytest.raises(p.driver.Error, match="unexpected governed claim"):
        install(p, 1035)
    assert p.sql("SELECT to_regclass('public.collection_base_spend') IS NULL", owner=True)


def test_a_full_day_of_jobs_does_not_slow_the_check(before, capsys):
    """150,000 finished base jobs today and 256 running: the check must not read the day."""
    p = before
    job = base(p)
    assert p.reserve(job, TOKEN, "generator", 80) == "reserved"
    p.record(job, TOKEN, "generator", 30, "gen-size")
    assert p.finish(job, TOKEN, passed=False, epoch=205)["status"] == "accepted"
    copy = ("INSERT INTO public.collection_jobs SELECT (jsonb_populate_record(j,jsonb_build_object("
            "'job_id',gen_random_uuid(),'slot',%s+i) || %s)).* FROM public.collection_jobs j,"
            " generate_series(1,%s) i WHERE j.job_id=%s")
    as_superuser(p, copy, (1_000, Json({}), 150_000, job["job_id"]))
    running = {"status": "running", "finished_at": None, "accepted_epoch": None}
    as_superuser(p, copy, (500_000, Json(running), 256, job["job_id"]))
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
        conn.autocommit = True
        cur.execute("VACUUM ANALYZE public.collection_jobs")
    install(p, 1035)
    assert settled(p) == (150_000 + 1 + 3) * 39
    now = spend(p)
    assert now["in_flight_jobs"] == 256 and now["in_flight_epoch_microusd"] == 256 * RESERVED

    def measure(query):
        runs = []
        for _ in range(9):
            plan = p.sql("EXPLAIN (ANALYZE,BUFFERS,FORMAT JSON) " + query, owner=True)
            plan = (json.loads(plan) if isinstance(plan, str) else plan)[0]
            runs.append((plan["Execution Time"], plan["Plan"]["Shared Hit Blocks"] + plan["Plan"]["Shared Read Blocks"]))
        return sorted(runs)[len(runs) // 2]

    check = measure("SELECT public.collection_base_spend_v1(300)")
    scan = measure("SELECT sum(price_microusd) FROM public.collection_jobs WHERE mode='live' AND collection_day=" + DAY)
    with capsys.disabled():
        print("\nbase spend check: %.1f ms, %d pages; one scan of the day: %.1f ms, %d pages" % (*check, *scan))
    assert check[1] * 4 < scan[1]
