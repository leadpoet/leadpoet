"""A miner with an open stored-prompt finding loses every reward not yet in a signed epoch and is on the ban list, on disposable PostgreSQL."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace

import pytest
from bittensor_wallet import Keypair
from psycopg2.extras import Json

from lab_arena import collection_rewards, weight_state
from lab_arena.store import ArenaStore, PsycopgTransport
from leadpoet_canonical.arena_weights import derive_arena_weights
from tests.lab_arena.collection_logging_findings815_postgres_test import LEASE, REPORT, Miner
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_provider_credit_pg_test import proof, register
from tests.lab_arena.collection_rewards_test import BURN, GENESIS, SIGNER, insert_legacy_state, valuation
from tests.lab_arena.collection_single_cap_claim_pg_test import acquire, current, db, first_paid, pool
from tests.lab_arena.collection_standing_pool_pg_test import digest
from tests.lab_arena.lab_arena_pg_harness import DEFAULT_MIGRATIONS, database_with_lab_arena_migration

MIGRATIONS = (*DEFAULT_MIGRATIONS, *(name for number in (*range(720, 730), 743)
                                     for name in sorted(p.name for p in Path(__file__).parents[2].joinpath("scripts").glob(f"{number}-*.sql"))))
EPOCH = 26600
QUOTES = "SELECT public.collection_reward_quotes_v1(%s)"
STATEMENT = "SELECT public.collection_reward_statement_v1(%s)"
FORFEITS = "SELECT coalesce(jsonb_object_agg(job_id,jsonb_build_array(miner_hotkey,epoch,price_microusd)),'{}') FROM public.collection_forfeited_jobs"
CAUGHT, HONEST, CLEARED, LATE = [Keypair.create_from_uri("//Forfeit" + name).ss58_address
                                 for name in ("Caught", "Honest", "Cleared", "Late")]


def _apply(psycopg2, dsn, script, cutoff=None):
    """Apply a script the way the RDS migration login does: owner rights by membership, no superuser.

    ``cutoff`` moves 817's effective time so a test can apply it on either side of that time.
    """
    connection = psycopg2.connect(**dsn)
    connection.autocommit = True
    with connection.cursor() as cur:
        cur.execute("SELECT 1 FROM pg_roles WHERE rolname='forfeit_test_migrator'")
        if cur.fetchone() is None:
            if connection.server_version >= 160000:
                cur.execute("CREATE ROLE forfeit_test_migrator NOINHERIT")
                cur.execute("GRANT lab_arena_owner TO forfeit_test_migrator WITH INHERIT TRUE, SET TRUE")
            else:
                cur.execute("CREATE ROLE forfeit_test_migrator INHERIT")
                cur.execute("GRANT lab_arena_owner TO forfeit_test_migrator")
            cur.execute("GRANT USAGE, CREATE ON SCHEMA public TO forfeit_test_migrator WITH GRANT OPTION")
        cur.execute("SET ROLE forfeit_test_migrator")
        (path,) = Path(__file__).parents[2].joinpath("scripts").glob(script + "-*.sql")
        sql = path.read_text()
        if cutoff is not None:
            assert sql.count("'2026-12-03 20:00:00+00'") == 1
            sql = sql.replace("'2026-12-03 20:00:00+00'", "'" + cutoff + "'")
        cur.execute(sql)
    connection.close()


def _ask(database, sql, params=(), role="lab_arena_service"):
    psycopg2, dsn = database
    with psycopg2.connect(**dsn) as connection, connection.cursor() as cur:
        if role:
            cur.execute("SET ROLE " + role)
        cur.execute(sql, params)
        return cur.fetchone()[0] if cur.description else None


CUTOFF = datetime(2026, 12, 3, 20, tzinfo=timezone.utc)


def _test_cutoff(database, expression):
    # Only on the disposable database, set the policy clock boundary so tests
    # exercise both sides on every calendar date. No production override exists.
    _ask(database, "CREATE OR REPLACE FUNCTION public.collection_logging_enforce_from_v1()"
         " RETURNS timestamptz LANGUAGE sql IMMUTABLE SET search_path=pg_catalog AS $$ SELECT "
         + expression + " $$", role=None)


def _banned(database):
    """The gateway's ban list, read the way the gateway reads it."""
    psycopg2, dsn = database
    return ArenaStore(PsycopgTransport(lambda: psycopg2.connect(**dsn))).collection_logging_banned_hotkeys()


def _earn(cur, miner, day, epoch, price):
    """One run of the miner, accepted in `epoch` for `price`. It is quoted in the epoch after."""
    job = miner.job(cur, day)
    cur.execute("UPDATE public.collection_jobs SET status='accepted',accepted_epoch=%s,price_microusd=%s,"
                "finished_at=clock_timestamp(),artifact_sha256=%s WHERE job_id=%s",
                (epoch, price, "sha256:" + "c" * 64, job))
    return job


@pytest.fixture(scope="module")
def database():
    for psycopg2, dsn in database_with_lab_arena_migration(MIGRATIONS):
        _apply(psycopg2, dsn, "815")
        _apply(psycopg2, dsn, "817")
        assert _ask((psycopg2, dsn), "SELECT public.collection_logging_enforce_from_v1()") == CUTOFF
        _test_cutoff((psycopg2, dsn), "'2000-01-01 00:00:00+00'::timestamptz")
        yield psycopg2, dsn


@pytest.fixture(scope="module")
def miners(database):
    """Four miners who each earned in the epoch before EPOCH. Each also has a run still in flight."""
    psycopg2, dsn = database
    today = datetime.now(timezone.utc).date()
    with psycopg2.connect(**dsn) as connection, connection.cursor() as cur:
        insert_legacy_state(cur, EPOCH - 1)
    connection = psycopg2.connect(**dsn)
    connection.autocommit = True
    found = {}
    with connection.cursor() as cur:
        cur.execute("SET session_replication_role = replica")
        cur.execute("INSERT INTO public.collection_reward_cutover VALUES ('finney',71,%s,'{}')", (EPOCH,))
        for index, (letter, hotkey, price) in enumerate((("a", CAUGHT, 200_000), ("b", HONEST, 300_000),
                                                         ("c", CLEARED, 100_000), ("d", LATE, 50_000))):
            miner = found[hotkey] = Miner(letter, hotkey=hotkey).seed(cur)
            miner.earned = _earn(cur, miner, today - timedelta(days=10 + index), EPOCH - 1, price)
            miner.running = miner.job(cur, today - timedelta(days=index))
        # The late miner also earned in EPOCH itself, to be quoted in the next epoch.
        found[LATE].next = _earn(cur, found[LATE], today - timedelta(days=20), EPOCH, 70_000)
        cur.execute("SET session_replication_role = origin")
    connection.close()
    return SimpleNamespace(caught=found[CAUGHT], honest=found[HONEST], cleared=found[CLEARED], late=found[LATE])


def _report(database, miner):
    job = miner.running
    return _ask(database, REPORT, (job, LEASE, "generate-1", "gen-" + job))


def _sign(database, epoch, first_block):
    psycopg2, dsn = database
    store = ArenaStore(PsycopgTransport(lambda: psycopg2.connect(**dsn)))
    chain = SimpleNamespace(accepted_weight_epoch_scope=lambda: {
        "epoch": epoch, "genesis_hash": GENESIS, "valid_from_block": first_block, "valid_until_block": first_block + 359})
    return collection_rewards.epoch_state(store, chain, SIGNER, epoch=epoch, burn_hotkey=BURN, valuation_source=valuation)


@pytest.mark.parametrize("applied", ["before", "after"])
def test_815_and_817_apply_the_same_before_or_after_the_effective_time(applied):
    """Applying the migrations has no deadline. The effective time only decides which calls can be penalized."""
    cutoff = "2100-01-01 00:00:00+00" if applied == "before" else "2000-01-01 00:00:00+00"
    for psycopg2, dsn in database_with_lab_arena_migration(MIGRATIONS):
        database = (psycopg2, dsn)
        _apply(psycopg2, dsn, "815")
        assert _banned(database) == []  # a gateway already on this release keeps admitting without 817
        for _ in range(2):
            _apply(psycopg2, dsn, "817", cutoff=cutoff)
        policy = _ask(database, "SELECT public.collection_logging_enforcement_status_v1()", role=None)
        assert policy["enforcing"] is (applied == "after")
        assert policy["early_forfeits"] == 0 and _banned(database) == []


def test_reservation_cutoff_is_prospective_and_cannot_be_claimed_by_a_worker(database):
    psycopg2, dsn = database
    miner = Miner("f", hotkey=Keypair.create_from_uri("//ForfeitGrace").ss58_address)
    try:
        with psycopg2.connect(**dsn) as conn, conn.cursor() as cur:
            cur.execute("SET LOCAL session_replication_role=replica")
            miner.seed(cur)
            miner.running = miner.job(cur, datetime.now(timezone.utc).date())
            cur.execute("SELECT created_at FROM public.collection_calls WHERE job_id=%s AND request_id='generate-1'",
                        (miner.running,))
            reserved = cur.fetchone()[0]
        blocked = {"status": "cleared", "reason": "before_logging_enforcement"}
        for cutoff in (reserved + timedelta(days=1), reserved + timedelta(microseconds=1)):
            _test_cutoff(database, "'" + cutoff.isoformat() + "'::timestamptz")
            result = _report(database, miner)
            assert {k: result[k] for k in blocked} == blocked
            assert _ask(database, "SELECT count(*) FROM public.collection_logging_findings WHERE miner_hotkey=%s",
                        (miner.hotkey,), role=None) == 0
            assert _ask(database, "SELECT revoked_at FROM public.collection_registrations WHERE registration_id=%s",
                        (miner.registration,), role=None) is None
            assert miner.hotkey not in _banned(database)
            with pytest.raises(psycopg2.Error, match="collection_logging_without_miner_call"):
                _ask(database, REPORT, (miner.running, LEASE, "generate-1", "gen-wrong"))
        _test_cutoff(database, "'" + reserved.isoformat() + "'::timestamptz")
        assert _report(database, miner)["status"] == "revoked"
        assert miner.hotkey in _banned(database)
    finally:
        _ask(database, "INSERT INTO public.collection_logging_clearances (job_id,request_id,reason)"
             " SELECT job_id,request_id,'boundary fixture complete' FROM public.collection_logging_findings"
             " WHERE miner_hotkey=%s", (miner.hotkey,), role=None)
        _test_cutoff(database, "'2000-01-01 00:00:00+00'::timestamptz")


def test_grace_period_finding_from_an_old_release_is_never_an_active_violation(database):
    psycopg2, dsn = database
    miner = Miner("f", hotkey=Keypair.create_from_uri("//ForfeitGrandfathered").ss58_address)
    # Avoid sharing the same key fingerprint/owner with another fixture.
    miner.owner = Keypair.create_from_uri("//GrandfatheredCold").ss58_address
    miner.fingerprint = "sha256:" + "abcd" * 16
    today = datetime.now(timezone.utc).date()
    with psycopg2.connect(**dsn) as conn, conn.cursor() as cur:
        cur.execute("SET LOCAL session_replication_role=replica")
        miner.seed(cur)
        job = miner.job(cur, today)
        cur.execute("UPDATE public.collection_calls SET created_at='1999-12-31T23:59:59.999999Z'"
                    " WHERE job_id=%s AND request_id='generate-1'", (job,))
        cur.execute("INSERT INTO public.collection_logging_findings"
                    "(job_id,request_id,registration_id,key_id,miner_hotkey,owner_coldkey,fingerprint) "
                    "VALUES(%s,'generate-1',%s,%s,%s,%s,%s)",
                    (job,miner.registration,miner.openrouter,miner.hotkey,miner.owner,miner.fingerprint))
    assert miner.hotkey not in _banned(database)
    assert _ask(database, "SELECT public.collection_logging_barred_v1(%s,%s,%s)",
                (miner.hotkey, miner.owner, miner.fingerprint)) is False
    assert _ask(database, "SELECT count(*) FROM public.collection_logging_findings WHERE job_id=%s",
                (job,), role=None) == 1  # keep the original audit evidence
    assert _ask(database, REPORT, (job, LEASE, "generate-1", "gen-" + job))["status"] == "cleared"
    assert _ask(database, "SELECT revoked_at IS NULL FROM public.collection_registrations WHERE registration_id=%s",
                (miner.registration,), role=None)


def test_an_open_finding_withdraws_the_unsigned_quote_and_a_cleared_one_does_not(database, miners):
    everyone = {CAUGHT: 200_000, HONEST: 300_000, CLEARED: 100_000, LATE: 50_000}
    before = _ask(database, QUOTES, (EPOCH,))
    assert before["quotes_microusd"] == everyone and before["job_count"] == 4
    assert _banned(database) == []
    assert [row["quote_microusd"] for row in _ask(database, STATEMENT, (CAUGHT,))] == [200_000]

    assert _report(database, miners.caught)["status"] == "revoked"
    assert _report(database, miners.cleared)["status"] == "revoked"
    _ask(database, "INSERT INTO public.collection_logging_clearances (job_id,request_id,reason) "
                   "VALUES (%s,'generate-1','test workspace, checked by hand')", (miners.cleared.running,), role=None)

    after = _ask(database, QUOTES, (EPOCH,))
    assert after["quotes_microusd"] == {HONEST: 300_000, CLEARED: 100_000, LATE: 50_000} and after["job_count"] == 3
    assert after["job_set_sha256"] != before["job_set_sha256"]
    assert _ask(database, STATEMENT, (CAUGHT,)) == []
    assert [row["quote_microusd"] for row in _ask(database, STATEMENT, (CLEARED,))] == [100_000]
    # Only the open finding bans its hotkey.
    assert _banned(database) == [CAUGHT]
    # Nothing is recorded until the epoch is signed: a clearance before then restores the quote.
    assert _ask(database, FORFEITS, role=None) == {}


def test_a_state_built_before_the_finding_waits_for_it_and_is_refused(database, miners):
    """The late miner is reported while a state that still pays them is being published."""
    psycopg2, dsn = database
    basis = dict(_ask(database, QUOTES, (EPOCH,)), valuation=valuation(50))
    assert LATE in basis["quotes_microusd"]
    stale = weight_state.build_accepted_weight_state(
        SIGNER, network="finney", genesis_hash=GENESIS, netuid=71, epoch=EPOCH, valid_from_block=50,
        valid_until_block=409, reward_basis=basis, burn_hotkey=BURN, issued_at="2026-11-23T00:01:00Z")
    # A second grant of the late miner's hotkey, with its own run in flight.
    late = Miner("e", mode="pilot", hotkey=LATE)
    with psycopg2.connect(**dsn) as connection, connection.cursor() as cur:
        cur.execute("SET LOCAL session_replication_role = replica")
        late.seed(cur)
        late.running = late.job(cur, datetime.now(timezone.utc).date() - timedelta(days=30))
    with psycopg2.connect(**dsn) as report, psycopg2.connect(**dsn) as publish:
        with report.cursor() as q, ThreadPoolExecutor(max_workers=1) as executor:
            q.execute("SET LOCAL ROLE lab_arena_service")
            q.execute(REPORT, (late.running, LEASE, "generate-1", "gen-" + late.running))

            def sign():
                with publish.cursor() as cur:
                    cur.execute("SET LOCAL lock_timeout='5s'")
                    cur.execute("SELECT public.lab_arena_publish_weight_state_v1('finney',71,%s,%s,%s)",
                                (EPOCH, stale["state_hash"], Json(stale)))

            publishing = executor.submit(sign)
            deadline = monotonic() + 3
            try:
                while True:
                    q.execute("SELECT pg_backend_pid() = ANY(pg_blocking_pids(%s))", (publish.get_backend_pid(),))
                    if q.fetchone()[0]:
                        break
                    assert monotonic() < deadline, "the state must wait for the finding"
                    sleep(0.01)
            finally:
                report.commit()
            with pytest.raises(psycopg2.Error, match="collection epoch quote mismatch"):
                publishing.result()
            publish.rollback()
    # The refused insert left no state and no forfeit behind.
    assert _ask(database, "SELECT count(*) FROM public.lab_arena_accepted_weight_states WHERE epoch=%s", (EPOCH,), role=None) == 0
    assert _ask(database, FORFEITS, role=None) == {}
    # This finding was a mistake. Cleared before the epoch is signed, it costs the miner nothing.
    _ask(database, "INSERT INTO public.collection_logging_clearances (job_id,request_id,reason) "
                   "VALUES (%s,'generate-1','reported in a test race')", (late.running,), role=None)
    assert _ask(database, QUOTES, (EPOCH,))["quotes_microusd"][LATE] == 50_000


def test_uncommitted_clearance_blocks_signing_and_restores_the_quote_on_commit(database, miners):
    psycopg2, dsn = database
    late = Miner("c", mode="pilot", hotkey=LATE)
    with psycopg2.connect(**dsn) as conn, conn.cursor() as cur:
        cur.execute("SET LOCAL session_replication_role=replica")
        late.seed(cur)
        late.running = late.job(cur, datetime.now(timezone.utc).date() - timedelta(days=40))
    assert _report(database, late)["status"] == "revoked"
    basis = dict(_ask(database, QUOTES, (EPOCH,)), valuation=valuation(50))
    assert LATE not in basis["quotes_microusd"]
    stale = weight_state.build_accepted_weight_state(
        SIGNER, network="finney", genesis_hash=GENESIS, netuid=71, epoch=EPOCH, valid_from_block=50,
        valid_until_block=409, reward_basis=basis, burn_hotkey=BURN, issued_at="2026-11-23T00:01:00Z")
    with psycopg2.connect(**dsn) as clear, psycopg2.connect(**dsn) as publish, clear.cursor() as cur:
        cur.execute("INSERT INTO public.collection_logging_clearances (job_id,request_id,reason) "
                    "VALUES (%s,'generate-1','verified operator clearance')", (late.running,))

        def sign():
            with publish.cursor() as q:
                q.execute("SET LOCAL lock_timeout='5s'")
                q.execute("SELECT public.lab_arena_publish_weight_state_v1('finney',71,%s,%s,%s)",
                          (EPOCH, stale["state_hash"], Json(stale)))
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(sign)
            try:
                deadline = monotonic() + 3
                while True:
                    cur.execute("SELECT pg_backend_pid() = ANY(pg_blocking_pids(%s))", (publish.get_backend_pid(),))
                    if cur.fetchone()[0]:
                        break
                    assert monotonic() < deadline, "the signer must wait for the clearance"
                    sleep(0.01)
            finally:
                clear.commit()
            with pytest.raises(psycopg2.Error, match="collection epoch quote mismatch"):
                future.result()
            publish.rollback()
    assert _ask(database, QUOTES, (EPOCH,))["quotes_microusd"][LATE] == 50_000
    assert _ask(database, FORFEITS, role=None) == {}


def test_signing_the_epoch_records_the_forfeit_and_pays_the_miner_nothing(database, miners):
    state = _sign(database, EPOCH, 50)
    basis = state["reward_basis"]
    assert basis["quotes_microusd"] == {HONEST: 300_000, CLEARED: 100_000, LATE: 50_000} and basis["job_count"] == 3
    assert _ask(database, FORFEITS, role=None) == {miners.caught.earned: [CAUGHT, EPOCH, 200_000]}
    hotkeys = [CAUGHT, HONEST, CLEARED, LATE, BURN]
    vector = derive_arena_weights(state, hotkeys)
    assert 0 not in vector["sparse_uids"] and {1, 2, 3} <= set(vector["sparse_uids"])
    # Reading the signed epoch again, and a replayed publish, record nothing more.
    assert _sign(database, EPOCH, 50) == state
    _ask(database, "SELECT public.lab_arena_publish_weight_state_v1('finney',71,%s,%s,%s)",
         (EPOCH, state["state_hash"], Json(state)), role=None)
    assert len(_ask(database, FORFEITS, role=None)) == 1


def test_a_closed_epoch_recomputes_to_what_was_signed_whatever_happens_later(database, miners):
    psycopg2, dsn = database
    signed = _ask(database, "SELECT state_doc->'reward_basis' FROM public.lab_arena_accepted_weight_states WHERE epoch=%s",
                  (EPOCH,), role=None)
    closed = {k: v for k, v in signed.items() if k != "valuation"}
    # A later clearance does not restore a recorded forfeit.
    _ask(database, "INSERT INTO public.collection_logging_clearances (job_id,request_id,reason) "
                   "VALUES (%s,'generate-1','cleared after the epoch closed')", (miners.caught.running,), role=None)
    assert _ask(database, QUOTES, (EPOCH,)) == closed
    assert _ask(database, STATEMENT, (CAUGHT,)) == []
    # A miner found after the epoch was signed keeps that epoch and loses the next one.
    assert _report(database, miners.late)["status"] == "revoked"
    assert _ask(database, QUOTES, (EPOCH,)) == closed
    assert _ask(database, QUOTES, (EPOCH + 1,))["quotes_microusd"] == {}
    assert _banned(database) == [LATE]
    assert [(row["epoch"], row["quote_microusd"]) for row in _ask(database, STATEMENT, (LATE,))] == [(EPOCH, 50_000)]
    following = _sign(database, EPOCH + 1, 410)
    assert following["reward_basis"]["job_count"] == 0
    assert _ask(database, FORFEITS, role=None) == {miners.caught.earned: [CAUGHT, EPOCH, 200_000],
                                                   miners.late.next: [LATE, EPOCH + 1, 70_000]}
    assert derive_arena_weights(following, [LATE, BURN])["sparse_uids"] == [1]
    _apply(psycopg2, dsn, "817")
    assert _ask(database, QUOTES, (EPOCH,)) == closed


def test_forfeits_are_append_only_and_closed_to_every_api_role(database, miners):
    psycopg2, _ = database
    for statement in ("UPDATE public.collection_forfeited_jobs SET epoch=epoch", "DELETE FROM public.collection_forfeited_jobs"):
        with pytest.raises(psycopg2.Error):
            _ask(database, statement, role=None)
    with pytest.raises(psycopg2.errors.InsufficientPrivilege):
        _ask(database, "SELECT 1 FROM public.collection_forfeited_jobs LIMIT 1")
    for role in ("anon", "authenticated", "service_role", "public", "lab_arena_service"):
        assert _ask(database, "SELECT has_function_privilege(%s,'public.collection_open_logging_findings_v1()','EXECUTE')",
                    (role,), role=None) is False
    # The service reads the ban list. The replaced RPCs keep the grants they had.
    for function in ("collection_logging_banned_hotkeys_v1()", "collection_reward_quotes_v1(bigint)",
                     "collection_reward_statement_v1(text)"):
        assert _ask(database, "SELECT has_function_privilege('lab_arena_service',%s,'EXECUTE')",
                    ("public." + function,), role=None) is True
        for role in ("anon", "authenticated", "service_role", "public"):
            assert _ask(database, "SELECT has_function_privilege(%s,%s,'EXECUTE')",
                        (role, "public." + function), role=None) is False
    assert len(_ask(database, FORFEITS, role=None)) == 2


def test_the_current_schema_withdraws_a_target_earned_before_the_finding(current):
    """The same run as the 815 test, on every migration to date: with 817 the earlier target is forfeited."""
    p = current
    for number in (799, 800, 811, 812, 813, 814, 815, 816, 817):
        install(p, number)
    _test_cutoff((p.driver, p.dsn), "'2000-01-01 00:00:00+00'::timestamptz")
    grant = register(p, 1, 1, 200_000, proof("first-account", 200_000))
    paid = first_paid(p)
    def paid_statement():
        return next(job for job in p.rpc("statement", grant[1], "live")["jobs"]
                    if job["job_id"] == paid["job_id"])
    assert "logging_reward" not in paid_statement()
    earned = p.rpc("reward_quotes", 202)
    assert earned["quotes_microusd"] == {grant[1]: 30}
    page = lambda: [row["epochs"] for row in p.rpc("public_miners", None) if row["hotkey"] == grant[1]]
    assert page() == [{"202": 30}]
    token = "sha256:" + digest("forfeit-reported")
    caught = acquire(p, "forfeit-reported", token=token)
    assert p.reserve(caught, token, "paid", 40) == "reserved"
    p.record(caught, token, "paid", 20, "gen-forfeit-unique")
    assert p.rpc("report_logging", caught["job_id"], token, "paid", "gen-forfeit-unique")["status"] == "revoked"
    assert p.finish(caught, token, status="failed")["status"] == "failed"
    withdrawn = p.rpc("reward_quotes", 202)
    assert withdrawn["quotes_microusd"] == {} and withdrawn["job_count"] == 0
    job = paid_statement()
    assert job["price_microusd"] == 30 and job["confirmed_miner_cost_microusd"] == 20
    assert job["logging_reward"] == {"status": "withheld", "amount_microusd": 30, "epoch": 202}
    # The public contributors page no longer shows it as earned. Applying the script again changes nothing.
    assert page() == [{}]
    install(p, 817)
    assert p.rpc("logging_enforce_from") == CUTOFF
    _test_cutoff((p.driver, p.dsn), "'2000-01-01 00:00:00+00'::timestamptz")
    assert page() == [{}]
    _sign((p.driver, p.dsn), 202, 50)
    assert paid_statement()["logging_reward"] == {"status": "forfeited", "amount_microusd": 30, "epoch": 202}
    p.sql("INSERT INTO public.collection_logging_clearances (job_id,request_id,reason)"
          " VALUES(%s,'paid','reviewed after epoch signature')", (caught["job_id"],), owner=True)
    assert paid_statement()["logging_reward"]["status"] == "forfeited"
    assert page() == [{}]
