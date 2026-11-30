"""Collection capture summary: daily aggregates for the site's capture reader, on disposable PostgreSQL."""
import hashlib
from datetime import date, datetime, timedelta, timezone
from uuid import uuid4

import pytest

from tests.lab_arena.lab_arena_pg_harness import DEFAULT_MIGRATIONS, database_with_lab_arena_migration

READER = "leadpoet_capture_reader"
MIGRATIONS = (
    *DEFAULT_MIGRATIONS,
    "720-locked-collection-intake.sql",
    "722-collection-call-budget.sql",
    "593-lab-arena-capture-summary-reader.sql",
    "801-collection-capture-summary.sql",
)
TODAY = datetime.now(timezone.utc).date()
DAY = TODAY - timedelta(days=1)
POOL = "pool-" + "a" * 64
XP = "xp-" + "b" * 64
OLD = "batch-old"


@pytest.fixture(scope="module")
def database():
    yield from database_with_lab_arena_migration(MIGRATIONS)


def _job(cur, batch, day, model, status, scenario, calls):
    job = str(uuid4())
    started = datetime.combine(day, datetime.min.time(), timezone.utc) + timedelta(hours=1)
    cur.execute(
        "INSERT INTO public.collection_jobs (job_id,batch_id,mode,miner_hotkey,registration_id,openrouter_key_id,"
        "deepline_key_id,slot,collection_day,scenario_id,model,harness_commit,budget_microusd,price_microusd,status,"
        "lease_token_hash,created_at,lease_expires_at,finished_at,accepted_epoch,artifact_sha256) "
        "VALUES (%s,%s,'live',%s,%s,%s,%s,%s,%s,%s,%s,%s,1000,1,%s,%s,%s,%s,%s,%s,%s)",
        (job, batch, '5' + job, str(uuid4()), str(uuid4()), str(uuid4()), abs(hash(job)) % 10**9, day, scenario, model,
         "1" * 40, status, "sha256:" + "0" * 64, started, started + timedelta(hours=1),
         None if status == "running" else started + timedelta(minutes=30),
         1 if status == "accepted" else None, "sha256:" + "1" * 64 if status == "accepted" else None))
    for index, (provider, http_status, cost, *usage) in enumerate(calls):
        request = f"req-{index}"
        cur.execute(
            "INSERT INTO public.collection_calls (job_id,request_id,provider,key_id,request_hash,reserved_microusd,created_at) "
            "VALUES (%s,%s,%s,%s,%s,10,%s)",
            (job, request, provider, None if provider == "judge" else str(uuid4()), "a" * 64,
             started + timedelta(minutes=index)))
        if http_status is not None:
            cur.execute(
                "INSERT INTO public.collection_call_receipts (job_id,request_id,response_hash,cost_microusd,http_status) "
                "VALUES (%s,%s,%s,%s,%s)", (job, request, "b" * 64, cost, http_status))
        if usage:
            cur.execute(
                "INSERT INTO public.collection_call_usage (job_id,request_id,completion_tokens,reasoning_tokens) "
                "VALUES (%s,%s,%s,%s)", (job, request, 100, usage[0]))
    return job


@pytest.fixture(scope="module")
def seeded(database):
    psycopg2, dsn = database
    connection = psycopg2.connect(**dsn)
    connection.autocommit = True
    with connection, connection.cursor() as cur:
        cur.execute("SET session_replication_role = replica")
        # Pool: two jobs on one model, every call costed; a judge call never counts.
        _job(cur, POOL, DAY, "m/one", "accepted", "scenario-1",
             [("openrouter", 200, 100, 40), ("openrouter", 200, 50, 0), ("deepline", 200, 7), ("judge", 200, 999)])
        _job(cur, POOL, DAY, "m/one", "rejected", "scenario-2", [("openrouter", 502, 0)])
        # Experiment: one call is still unbilled, so its spend is unknown, not a partial sum.
        _job(cur, XP, DAY, "m/two", "running", "scenario-1", [("openrouter", 200, 30), ("openrouter", None, None)])
        _job(cur, XP, DAY, "m/three", "failed", "scenario-3", [])
        # Outside the 45-day window.
        _job(cur, OLD, TODAY - timedelta(days=60), "m/one", "accepted", "scenario-9", [("openrouter", 200, 1)])
        cur.execute("SET session_replication_role = origin")
    connection.close()


def _summary(database, since, role=READER):
    psycopg2, dsn = database
    with psycopg2.connect(**dsn) as connection, connection.cursor() as cur:
        cur.execute("SET ROLE " + role)
        cur.execute("SELECT to_jsonb(s) FROM public.collection_capture_summary_v1(%s) s", (since,))
        return {row[0]["batch_id"]: row[0] for row in cur.fetchall()}


def _key(scenario):
    return hashlib.sha256(scenario.encode()).hexdigest()[:16]


def test_pool_counts_completed_calls_and_full_spend(database, seeded):
    pool = _summary(database, TODAY - timedelta(days=400))[POOL]
    assert pool["run_day"] == DAY.isoformat() and pool["lane"] == "pool" and pool["mode"] == "live"
    assert (pool["jobs"], pool["finished_jobs"], pool["accepted_jobs"]) == (2, 2, 1)
    assert (pool["model_calls"], pool["completed_model_calls"], pool["cost_microusd"]) == (3, 2, 150)
    # One of the two completed calls reported reasoning tokens; the failed call is not counted.
    assert (pool["reasoning_calls"], pool["reasoning_tokens"]) == (1, 40)
    assert (pool["tool_calls"], pool["completed_tool_calls"], pool["tool_cost_microusd"]) == (1, 1, 7)
    assert pool["scenario_keys"] == sorted([_key("scenario-1"), _key("scenario-2")])
    assert pool["models"] == [
        {"model": "m/one", "jobs": 2, "completed_model_calls": 2, "cost_microusd": 150, "reasoning_tokens": 40}]


def test_unbilled_call_leaves_spend_unknown(database, seeded):
    xp = _summary(database, DAY)[XP]
    assert xp["lane"] == "experiment"
    assert (xp["jobs"], xp["finished_jobs"], xp["accepted_jobs"]) == (2, 1, 0)
    assert (xp["model_calls"], xp["completed_model_calls"], xp["cost_microusd"]) == (2, 1, None)
    # The completed call has no recorded usage, so reasoning is unknown, not zero.
    assert (xp["reasoning_calls"], xp["reasoning_tokens"]) == (None, None)
    assert (xp["tool_calls"], xp["tool_cost_microusd"]) == (0, 0)
    assert xp["models"] == [
        {"model": "m/two", "jobs": 1, "completed_model_calls": 1, "cost_microusd": None, "reasoning_tokens": None},
        {"model": "m/three", "jobs": 1, "completed_model_calls": 0, "cost_microusd": 0, "reasoning_tokens": 0},
    ]


def test_window_is_clamped_and_since_filters(database, seeded):
    assert OLD not in _summary(database, date(2000, 1, 1))
    assert _summary(database, TODAY) == {}


def test_reader_holds_only_aggregate_functions(database, seeded):
    psycopg2, dsn = database
    with psycopg2.connect(**dsn) as connection, connection.cursor() as cur:
        cur.execute("SET ROLE " + READER)
        for table in ("collection_jobs", "collection_calls", "collection_call_receipts"):
            with pytest.raises(psycopg2.errors.InsufficientPrivilege):
                cur.execute(f"SELECT 1 FROM public.{table} LIMIT 1")
            connection.rollback()
            cur.execute("SET ROLE " + READER)
    for role in ("anon", "authenticated", "service_role"):
        with psycopg2.connect(**dsn) as connection, connection.cursor() as cur:
            cur.execute("SELECT has_function_privilege(%s, 'public.collection_capture_summary_v1(date,date,text)', 'EXECUTE')",
                        (role,))
            assert cur.fetchone()[0] is False


def test_usage_is_recorded_once_by_the_lease_holder_for_a_completed_call(database, seeded):
    psycopg2, dsn = database
    connection = psycopg2.connect(**dsn)
    connection.autocommit = True
    lease = "sha256:" + "0" * 64
    with connection.cursor() as cur:
        cur.execute("SET session_replication_role = replica")
        job = _job(cur, "pool-" + "c" * 64, DAY, "m/one", "running", "scenario-4",
                   [("openrouter", 200, 5), ("openrouter", 429, 0)])
        cur.execute("SET session_replication_role = origin")
        cur.execute("SET ROLE lab_arena_service")
        record = "SELECT public.collection_record_call_usage_v1(%s,%s,%s,%s,%s)"
        cur.execute(record, (job, lease, "req-0", 120, 64))
        assert cur.fetchone()[0] == {"status": "recorded"}
        cur.execute(record, (job, lease, "req-0", 120, 64))  # a retry of the same record
        assert cur.fetchone()[0] == {"status": "recorded"}
        for args, error in (((job, lease, "req-0", 120, 65), "collection_usage_conflict"),
                            ((job, "sha256:" + "9" * 64, "req-0", 120, 64), "invalid_collection_lease"),
                            ((job, lease, "req-1", 120, 64), "collection_usage_without_completed_call")):
            with pytest.raises(psycopg2.Error, match=error):
                cur.execute(record, args)
        cur.execute("RESET ROLE")
        with pytest.raises(psycopg2.Error):
            cur.execute("UPDATE public.collection_call_usage SET reasoning_tokens = 0 WHERE job_id = %s", (job,))
    connection.close()
    assert _summary(database, DAY)["pool-" + "c" * 64]["reasoning_tokens"] == 64


def test_reapplying_is_idempotent(database, seeded):
    psycopg2, dsn = database
    script = (__import__("pathlib").Path(__file__).resolve().parents[2] / "scripts/801-collection-capture-summary.sql")
    connection = psycopg2.connect(**dsn)
    connection.autocommit = True
    with connection, connection.cursor() as cur:
        cur.execute("SELECT to_jsonb(p) - 'oid', p.proacl::text FROM pg_proc p "
                    "WHERE p.oid = 'public.collection_capture_summary_v1(date,date,text)'::regprocedure")
        before = cur.fetchone()
        # Managed images can grant additional roles by default on newly created objects.
        cur.execute("GRANT SELECT ON public.collection_call_usage TO leadpoet_capture_reader")
        cur.execute("GRANT EXECUTE ON FUNCTION public.collection_record_call_usage_v1(uuid,text,text,integer,integer) TO anon")
        cur.execute(script.read_text(encoding="utf-8"))
        cur.execute("SELECT to_jsonb(p) - 'oid', p.proacl::text FROM pg_proc p "
                    "WHERE p.oid = 'public.collection_capture_summary_v1(date,date,text)'::regprocedure")
        assert cur.fetchone() == before
    connection.close()


def test_reader_pages_past_rest_row_limit_without_duplicates(database):
    """POST calls cannot use Range headers. A page ends at its last (day, batch)."""
    psycopg2, dsn = database
    day = TODAY - timedelta(days=7)
    with psycopg2.connect(**dsn) as conn, conn.cursor() as cur:
        cur.execute("SET LOCAL session_replication_role = replica")
        sample = _job(cur, "page-0000", day, "m/page", "running", "scenario-page", [])
        cur.execute(
            """INSERT INTO public.collection_jobs
            SELECT (jsonb_populate_record(j, jsonb_build_object(
                'job_id', gen_random_uuid(), 'miner_hotkey','5-page-' || i, 'slot',10000+i, 'batch_id','page-' || lpad(i::text,4,'0')
            ))).* FROM public.collection_jobs j, generate_series(1,1003) i WHERE j.job_id=%s""",
            (sample,),
        )
        cur.execute("SET LOCAL session_replication_role = origin")
        cur.execute("SET LOCAL ROLE leadpoet_capture_reader")
        cur.execute("SELECT run_day,batch_id FROM public.collection_capture_summary_v1(%s)", (day,))
        first = cur.fetchall()
        assert len(first) == 1000
        assert first[0] == (day, "page-0000") and first[-1] == (day, "page-0999")
        cur.execute("SELECT run_day,batch_id FROM public.collection_capture_summary_v1(%s,%s,%s)",
                    (day, *first[-1]))
        second = cur.fetchall()
        combined = [b for d,b in first + second if d == day]
        assert combined == [f"page-{i:04d}" for i in range(1004)]
        conn.rollback()
