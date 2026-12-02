"""A stored prompt is recorded once, revokes the paying grant and bars the miner, on disposable PostgreSQL."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from time import monotonic, sleep
from pathlib import Path
from uuid import uuid4

import pytest

from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_provider_credit_pg_test import proof, register
from tests.lab_arena.collection_single_cap_claim_pg_test import acquire, current, db, first_paid, pool
from tests.lab_arena.collection_standing_pool_pg_test import digest
from tests.lab_arena.lab_arena_pg_harness import DEFAULT_MIGRATIONS, database_with_lab_arena_migration

SCRIPT = "815-collection-logging-findings.sql"
MIGRATIONS = (*DEFAULT_MIGRATIONS, "720-locked-collection-intake.sql",
              "721-locked-collection-reward-epoch.sql", "722-collection-call-budget.sql")
LEASE = "sha256:" + "1" * 64
REPORT = "SELECT public.collection_report_logging_v1(%s,%s,%s,%s)"
BARRED = "SELECT public.collection_logging_barred_v1(%s,%s,%s)"


def _address(letter):
    return "5" + letter * 47


class Miner:
    """One enrolled miner with an OpenRouter and a Deepline key, and a running job that called both."""

    def __init__(self, letter, mode="live", hotkey=None):
        self.mode, self.hotkey, self.owner = mode, hotkey or _address(letter), _address(letter.upper())
        self.registration, self.openrouter, self.deepline = str(uuid4()), str(uuid4()), str(uuid4())
        self.fingerprint, self.tool_fingerprint = "sha256:" + letter * 64, "sha256:" + letter * 63 + "0"
        self.jobs = []

    def seed(self, cur):
        cur.execute(
            "INSERT INTO public.collection_registrations (registration_id,miner_hotkey,owner_coldkey,mode,consent) "
            "VALUES (%s,%s,%s,%s,'{}')", (self.registration, self.hotkey, self.owner, self.mode))
        for key, provider, fingerprint in ((self.openrouter, "openrouter", self.fingerprint),
                                           (self.deepline, "deepline", self.tool_fingerprint)):
            cur.execute(
                "INSERT INTO public.collection_keys (key_id,registration_id,provider,miner_hotkey,submission_id,"
                "daily_cap_microusd,fingerprint,ciphertext_b64) VALUES (%s,%s,%s,%s,%s,1000,%s,'sealed')",
                (key, self.registration, provider, self.hotkey, "sub-" + key, fingerprint))
        return self

    def job(self, cur, day):
        job, started = str(uuid4()), datetime.now(timezone.utc)
        cur.execute(
            "INSERT INTO public.collection_jobs (job_id,batch_id,mode,miner_hotkey,registration_id,openrouter_key_id,"
            "deepline_key_id,slot,collection_day,scenario_id,model,harness_commit,budget_microusd,price_microusd,"
            "status,lease_token_hash,created_at,lease_expires_at) "
            "VALUES (%s,'pool-test',%s,%s,%s,%s,%s,%s,%s,'scenario','m/one',%s,1000,1,'running',%s,%s,%s)",
            (job, self.mode, self.hotkey, self.registration, self.openrouter, self.deepline, abs(hash(job)) % 10**9, day,
             "1" * 40, LEASE, started, started + timedelta(hours=1)))
        for request, provider, key in (("generate-1", "openrouter", self.openrouter),
                                       ("tool-1", "deepline", self.deepline), ("judge-1", "judge", None)):
            cur.execute(
                "INSERT INTO public.collection_calls (job_id,request_id,provider,key_id,request_hash,reserved_microusd) "
                "VALUES (%s,%s,%s,%s,%s,10)", (job, request, provider, key, "a" * 64))
            cur.execute(
                "INSERT INTO public.collection_call_receipts (job_id,request_id,response_hash,cost_microusd,http_status,provider_id) "
                "VALUES (%s,%s,%s,5,200,%s)", (job, request, "b" * 64, "gen-" + job if provider == "openrouter" else provider + "-" + job))
        self.jobs.append(job)
        return job


def _apply(psycopg2, dsn):
    """Apply the script the way the RDS migration login does: owner rights by membership, no superuser."""
    connection = psycopg2.connect(**dsn)
    connection.autocommit = True
    with connection.cursor() as cur:
        cur.execute("SELECT 1 FROM pg_roles WHERE rolname='logging_test_migrator'")
        if cur.fetchone() is None:
            if connection.server_version >= 160000:
                cur.execute("CREATE ROLE logging_test_migrator NOINHERIT")
                cur.execute("GRANT lab_arena_owner TO logging_test_migrator WITH INHERIT TRUE, SET TRUE")
            else:
                cur.execute("CREATE ROLE logging_test_migrator INHERIT")
                cur.execute("GRANT lab_arena_owner TO logging_test_migrator")
            cur.execute("GRANT USAGE, CREATE ON SCHEMA public TO logging_test_migrator WITH GRANT OPTION")
        cur.execute("SET ROLE logging_test_migrator")
        cur.execute((Path(__file__).parents[2] / "scripts" / SCRIPT).read_text())
    connection.close()


@pytest.fixture(scope="module")
def database():
    for psycopg2, dsn in database_with_lab_arena_migration(MIGRATIONS):
        _apply(psycopg2, dsn)
        yield psycopg2, dsn


@pytest.fixture(scope="module")
def miners(database):
    psycopg2, dsn = database
    connection = psycopg2.connect(**dsn)
    connection.autocommit = True
    caught, honest = Miner("a"), Miner("b")
    # The caught miner's second grant, on another key, with a run still in flight.
    caught.second = Miner("d", mode="pilot", hotkey=caught.hotkey)
    today = datetime.now(timezone.utc).date()
    with connection.cursor() as cur:
        cur.execute("SET session_replication_role = replica")
        cur.execute("INSERT INTO public.collection_reward_cutover(network,netuid,first_epoch) VALUES('finney',71,6)")
        for index, miner in enumerate((caught, honest, caught.second)):
            miner.seed(cur)
            miner.job(cur, today - timedelta(days=index))
        caught.job(cur, today - timedelta(days=5))
        caught.job(cur, today - timedelta(days=6))
        cur.execute("SET session_replication_role = origin")
    connection.close()
    return caught, honest


def _ask(database, sql, params, role="lab_arena_service"):
    psycopg2, dsn = database
    with psycopg2.connect(**dsn) as connection, connection.cursor() as cur:
        if role:
            cur.execute("SET ROLE " + role)
        cur.execute(sql, params)
        return cur.fetchone()[0] if cur.description else None


def _revoked(database, miner):
    return _ask(database,
                "SELECT (SELECT revoked_at IS NOT NULL FROM public.collection_registrations WHERE registration_id=%s)::int"
                " + (SELECT count(*) FROM public.collection_keys WHERE registration_id=%s AND revoked_at IS NOT NULL)::int",
                (miner.registration, miner.registration), role=None)


def test_only_the_lease_holder_reports_and_only_a_miner_key_openrouter_call(database, miners):
    psycopg2, _ = database
    caught, _ = miners
    job = caught.jobs[0]
    for lease, request, refusal in (
        ("sha256:" + "2" * 64, "generate-1", "invalid_collection_lease"),
        (LEASE, "tool-1", "collection_logging_without_miner_call"),
        (LEASE, "judge-1", "collection_logging_without_miner_call"),
        (LEASE, "generate-9", "collection_logging_without_miner_call"),
    ):
        with pytest.raises(psycopg2.errors.RaiseException, match=refusal):
            _ask(database, REPORT, (job, lease, request, "gen-" + job))
    # A real reservation alone is not evidence of a stored provider response.
    _ask(database, "INSERT INTO public.collection_calls(job_id,request_id,provider,key_id,request_hash,reserved_microusd) "
                   "VALUES (%s,'pending','openrouter',%s,%s,5)", (caught.jobs[1], caught.openrouter, "a" * 64), role=None)
    for checked_job, request, generation in ((caught.jobs[1], "pending", "gen-" + caught.jobs[1]),
                                            (job, "generate-1", "gen-other")):
        with pytest.raises(psycopg2.errors.RaiseException, match="collection_logging_without_miner_call"):
            _ask(database, REPORT, (checked_job, LEASE, request, generation))
    # Historical non-standing receipts can repeat a provider identifier. Never
    # attribute such a response to one payer while two calls claim it.
    with psycopg2.connect(**database[1]) as connection, connection.cursor() as cur:
        cur.execute("INSERT INTO public.collection_call_receipts(job_id,request_id,response_hash,provider_id,http_status) "
                    "VALUES (%s,'pending',%s,%s,0)", (caught.jobs[1], "a" * 64, "gen-" + job))
        with pytest.raises(psycopg2.errors.RaiseException, match="collection_logging_without_miner_call"):
            cur.execute(REPORT, (job, LEASE, "generate-1", "gen-" + job))
        connection.rollback()
    assert _revoked(database, caught) == 0 and _revoked(database, caught.second) == 0
    assert _ask(database, BARRED, (caught.hotkey, caught.owner, caught.fingerprint)) is False


def test_a_stored_prompt_revokes_the_grant_once_and_bars_the_miner_the_owner_and_the_key(database, miners):
    caught, honest = miners
    first = _ask(database, REPORT, (caught.jobs[0], LEASE, "generate-1", "gen-" + caught.jobs[0]))
    assert first == {"status": "revoked", "registration_id": caught.registration}
    assert _revoked(database, caught) == 3 and _revoked(database, honest) == 0
    # Every grant of that hotkey stops funding work, not only the one that paid for the stored call.
    assert _revoked(database, caught.second) == 3
    # The same call again, and another run on the same grant, change nothing but the record.
    assert _ask(database, REPORT, (caught.jobs[0], LEASE, "generate-1", "gen-" + caught.jobs[0])) == first
    assert _ask(database, REPORT, (caught.jobs[1], LEASE, "generate-1", "gen-" + caught.jobs[1])) == first
    assert _ask(database, "SELECT count(*) FROM public.collection_logging_findings", (), role=None) == 2
    stranger = _address("c")
    for identity in ((caught.hotkey, stranger, None), (stranger, caught.owner, None),
                     (stranger, stranger, caught.fingerprint)):
        assert _ask(database, BARRED, identity) is True
    assert _ask(database, BARRED, (honest.hotkey, honest.owner, honest.fingerprint)) is False
    assert _ask(database, BARRED, (stranger, stranger, None)) is False


ACCEPT = ("UPDATE public.collection_jobs SET status='accepted',accepted_epoch=7,finished_at=clock_timestamp(),"
          "artifact_sha256=%s WHERE job_id=%s RETURNING status")


def test_no_path_accepts_a_run_with_a_stored_prompt(database, miners):
    psycopg2, _ = database
    caught, honest = miners
    artifact = "sha256:" + "c" * 64
    # The operator's recovery tool updates the run directly; it is refused like the worker's finish.
    for role in (None, "lab_arena_owner"):
        with pytest.raises(psycopg2.errors.RaiseException, match="collection_prompt_stored"):
            _ask(database, ACCEPT, (artifact, caught.jobs[0]), role=role)
    # The miner's other runs still in flight had no stored call of their own. They are not accepted either.
    for sibling in (caught.jobs[2], caught.second.jobs[0]):
        with pytest.raises(psycopg2.errors.RaiseException, match="collection_prompt_stored"):
            _ask(database, ACCEPT, (artifact, sibling), role=None)
    assert _ask(database, "UPDATE public.collection_jobs SET status='failed',finished_at=clock_timestamp() "
                          "WHERE job_id=%s RETURNING status", (caught.jobs[0],), role=None) == "failed"
    assert _ask(database, ACCEPT, (artifact, honest.jobs[0]), role=None) == "accepted"

    quote = _ask(database, "SELECT public.collection_reward_quotes_v1(8)", ())
    assert quote["job_count"] == 1 and quote["quotes_microusd"] == {honest.hotkey: 1}


def test_findings_are_append_only_and_closed_to_every_api_role(database, miners):
    psycopg2, dsn = database
    for statement in ("UPDATE public.collection_logging_findings SET miner_hotkey=miner_hotkey",
                      "DELETE FROM public.collection_logging_findings"):
        with pytest.raises(psycopg2.Error):
            _ask(database, statement, (), role=None)
    for table in ("collection_logging_findings", "collection_logging_clearances"):
        with pytest.raises(psycopg2.errors.InsufficientPrivilege):
            _ask(database, f"SELECT 1 FROM public.{table} LIMIT 1", ())
    assert _ask(database, "SELECT has_function_privilege('lab_arena_service', "
                          "'public.collection_refuse_stored_prompt_v1()', 'EXECUTE')", (), role=None) is False
    for function in ("collection_report_logging_v1(uuid,text,text,text)", "collection_logging_barred_v1(text,text,text)",
                     "collection_refuse_stored_prompt_v1()"):
        for role in ("anon", "authenticated", "service_role", "public"):
            assert _ask(database, "SELECT has_function_privilege(%s, %s, 'EXECUTE')",
                        (role, "public." + function), role=None) is False
    assert _ask(database, "SELECT count(*) FROM public.collection_logging_findings", (), role=None) == 2


def test_an_operator_clearance_lifts_the_bar_and_the_script_applies_twice(database, miners):
    psycopg2, dsn = database
    caught, _ = miners
    _apply(psycopg2, dsn)
    _ask(database, "INSERT INTO public.collection_logging_clearances (job_id,request_id,reason) "
                   "VALUES (%s,'generate-1','test workspace, checked by hand')", (caught.jobs[0],),
         role="logging_test_migrator")
    # Every finding on the miner has to be cleared, not just one.
    assert _ask(database, BARRED, (caught.hotkey, caught.owner, caught.fingerprint)) is True
    _ask(database, "INSERT INTO public.collection_logging_clearances (job_id,request_id,reason) "
                   "VALUES (%s,'generate-1','second run of the same key')", (caught.jobs[1],), role=None)
    assert _ask(database, BARRED, (caught.hotkey, caught.owner, caught.fingerprint)) is False
    assert _ask(database, ACCEPT, ("sha256:" + "c" * 64, caught.jobs[2]), role=None) == "accepted"
    # Clearing lifts the bar only: the old grant stays revoked, so the miner enrolls again.
    assert _revoked(database, caught) == 3

    # A delayed duplicate report from the cleared job must not revoke the replacement.
    replacement = Miner("e", hotkey=caught.hotkey)
    with psycopg2.connect(**dsn) as connection, connection.cursor() as cur:
        replacement.seed(cur)
    _ask(database, REPORT, (caught.jobs[0], LEASE, "generate-1", "gen-" + caught.jobs[0]))
    assert _revoked(database, replacement) == 0


def test_registration_and_acceptance_see_a_finding_committed_while_they_wait(database):
    psycopg2, dsn = database
    miner = Miner("f")
    today = datetime.now(timezone.utc).date()
    with psycopg2.connect(**dsn) as connection, connection.cursor() as cur:
        cur.execute("SET LOCAL session_replication_role = replica")
        miner.seed(cur)
        job = miner.job(cur, today)
        sibling = miner.job(cur, today - timedelta(days=1))

    # Start both ordinary transactions before the report commits. Their existing
    # READ COMMITTED snapshots must still see the finding after the lock wait.
    with psycopg2.connect(**dsn) as report, psycopg2.connect(**dsn) as accept, psycopg2.connect(**dsn) as enroll:
        with report.cursor() as q, ThreadPoolExecutor(max_workers=2) as executor:
            q.execute("SET LOCAL ROLE lab_arena_service")
            q.execute(REPORT, (job, LEASE, "generate-1", "gen-" + job))

            def finish():
                with accept.cursor() as cur:
                    cur.execute("SET LOCAL lock_timeout='5s'")
                    cur.execute(ACCEPT, ("sha256:" + "c" * 64, sibling))

            def register():
                with enroll.cursor() as cur:
                    cur.execute("SET LOCAL ROLE lab_arena_service; SET LOCAL lock_timeout='5s'")
                    cur.execute("SELECT public.collection_register_v1(%s,%s,%s,'pilot','{}',1,NULL,NULL)",
                                (str(uuid4()), _address("g"), miner.owner))
                    return cur.fetchone()[0]

            completing, registering = executor.submit(finish), executor.submit(register)
            deadline = monotonic() + 3
            try:
                while True:
                    q.execute("SELECT pg_backend_pid() = ANY(pg_blocking_pids(%s)) AND "
                              "pg_backend_pid() = ANY(pg_blocking_pids(%s))",
                              (accept.get_backend_pid(), enroll.get_backend_pid()))
                    if q.fetchone()[0]:
                        break
                    assert monotonic() < deadline, "both writes must wait for the finding"
                    sleep(0.01)
            finally:
                report.commit()
            assert registering.result() == {"error": "collection_logging_barred"}
            with pytest.raises(psycopg2.errors.RaiseException, match="collection_prompt_stored"):
                completing.result()


def test_current_signed_price_keeps_the_earlier_target_and_refuses_new_earnings(current):
    p = current
    for number in (799, 800, 811, 812, 813, 815):
        install(p, number)
    grant = register(p, 1, 1, 200_000, proof("first-account", 200_000))
    initial = first_paid(p)
    earned = p.rpc("reward_quotes", 202)
    assert initial["miner_hotkey"] == grant[1]
    assert earned["quotes_microusd"] == {grant[1]: 30}  # 1.5 times a 20-micro-USD bill.
    token = "sha256:" + digest("current-reported")
    caught = acquire(p, "current-reported", token=token)
    assert p.reserve(caught, token, "paid", 40) == "reserved"
    p.record(caught, token, "paid", 20, "gen-current-ambiguous")
    assert p.reserve(caught, token, "clipped", 40) == "reserved"
    with pytest.raises(p.driver.Error, match="ambiguous collection provider generation"):
        p.record(caught, token, "clipped", None, "gen-current-ambiguous", status=0)
    p.record(caught, token, "clipped", None, "gen-current-unique", status=0)
    assert p.rpc("report_logging", caught["job_id"], token, "clipped", "gen-current-unique")["status"] == "revoked"
    assert p.finish(caught, token, status="failed")["status"] == "failed"
    assert p.rpc("register", *grant) == {"error": "collection_logging_barred"}
    assert p.rpc("reward_quotes", 202) == earned
