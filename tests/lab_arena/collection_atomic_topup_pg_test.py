"""Real registration/claim/settlement transactions for a one-grant replacement."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

from psycopg2.extras import Json
import pytest

from lab_arena.collection_pool import POOL_TERMS_BY_RATE, POOL_TERMS_PUBLISHED_RATE_HASH
from tests.lab_arena.collection_v3_governor_pg_test import A, capacity, claim, db, digest, gov, pool

TERMS = POOL_TERMS_BY_RATE[13000][1]


@pytest.fixture
def replace_db(gov):
    p = gov
    directory = Path(__file__).resolve().parents[2] / "scripts"
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
        cur.execute("SET ROLE rate_test_migrator")
        for number in (776, 779, 780, 794, 800):
            cur.execute(next(directory.glob(str(number) + "-*.sql")).read_text())
    assert capacity(p)
    return p


def enroll(p, index=1, priority=1, limit=10000, *, fingerprint=None, old=None):
    fields = {"terms_sha256": TERMS}
    if old is not None:
        fields["replaces_registration_id"] = old[0]
    return p.enrollment(index, priority, limit, fingerprint=fingerprint, alter=fields)


def document(p, rid):
    return p.sql("select (select to_jsonb(r) from public.collection_registrations r where registration_id=%s)", (rid,), owner=True)


def test_atomic_replacement_keeps_siblings_history_and_idempotent_response(replace_db):
    p = replace_db
    old = enroll(p)
    sibling = enroll(p)
    assert p.rpc("register", *old)["status"] == p.rpc("register", *sibling)["status"] == "enrolled"
    prior = document(p, old[0])
    sibling_prior = document(p, sibling[0])
    new = enroll(p, priority=0, limit=20000, fingerprint=old[6].adapted["fingerprint"], old=old)
    result = p.rpc("register", *new)
    assert result == {"status": "enrolled", "registration_id": new[0]}
    after = document(p, old[0])
    assert after["revoked_at"] is not None
    assert {k: v for k, v in after.items() if k != "revoked_at"} == {k: v for k, v in prior.items() if k != "revoked_at"}
    assert document(p, sibling[0]) == sibling_prior
    assert p.rpc("register", *new) == result  # lost HTTP response reuses exact signed request
    assert p.sql("select count(*) from public.collection_registrations where registration_id=%s", (new[0],), owner=True) == 1
    assert p.rpc("pool_reward_rate_bps") == 13000
    assert document(p, new[0])["consent"] == new[4].adapted


def test_invalid_consent_or_duplicate_key_rolls_back_revocation(replace_db):
    p = replace_db
    old = enroll(p)
    other = enroll(p, index=2)
    assert p.rpc("register", *old)["status"] == p.rpc("register", *other)["status"] == "enrolled"
    prior = document(p, old[0])
    bad = list(enroll(p, old=old))
    bad[4] = Json({**bad[4].adapted, "body": {**bad[4].adapted["body"], "unknown": True}})
    assert p.rpc("register", *bad)["error"] == "collection_consent_invalid"
    assert document(p, old[0]) == prior
    duplicate = enroll(p, old=old, fingerprint=other[6].adapted["fingerprint"])
    assert p.rpc("register", *duplicate)["error"] == "registration_conflict"
    assert document(p, old[0]) == prior
    assert document(p, duplicate[0]) is None


def test_invalid_provider_credit_rolls_back_all_changes(replace_db):
    p = replace_db
    old = enroll(p)
    assert p.rpc("register", *old)["status"] == "enrolled"
    prior = document(p, old[0])
    new = list(enroll(p, old=old))
    new[6] = Json({**new[6].adapted, "provider_credit": {"untrusted": True}})
    with pytest.raises(p.driver.Error):
        p.rpc("register", *new)
    assert document(p, old[0]) == prior and document(p, new[0]) is None


def test_other_hotkey_owner_and_revoked_target_are_not_replaced(replace_db):
    p = replace_db
    old = enroll(p)
    assert p.rpc("register", *old)["status"] == "enrolled"
    for new in (list(enroll(p, index=2, old=old)), list(enroll(p, old=old))):
        if new[1] == old[1]:
            new[2] = "another-owner"
        assert p.rpc("register", *new)["error"] == "collection_replacement_conflict"
        assert document(p, old[0])["revoked_at"] is None
    p.rpc("revoke", old[0], old[1], "live")
    assert p.rpc("register", *enroll(p, old=old))["error"] == "collection_replacement_conflict"


def test_running_paid_job_finishes_before_replacement_and_keeps_its_reward(replace_db):
    p = replace_db
    old = enroll(p, limit=100000)
    assert p.rpc("register", *old)["status"] == "enrolled"
    token = "sha256:" + digest("atomic-topup")
    job = claim(p, "paid-original", cost=5000, models=(A,), token=token)
    assert job["registration_id"] == old[0] and job["reward_rate_bps"] == 13000
    assert p.reserve(job, token, "paid", 500) == "reserved"
    new = enroll(p, old=old, fingerprint=old[6].adapted["fingerprint"])
    assert p.rpc("register", *new)["error"] == "collection_replacement_busy"
    assert document(p, old[0])["revoked_at"] is None
    p.record(job, token, "paid", 101, "generation-preserved")
    assert p.finish(job, token, passed=False)["status"] == "accepted"
    accepted = p.rpc("batch_jobs", job["batch_id"])
    reward = p.rpc("reward_quotes", 202)
    assert p.rpc("register", *new)["status"] == "enrolled"
    assert p.rpc("batch_jobs", job["batch_id"]) == accepted
    assert p.rpc("reward_quotes", 202) == reward
    assert accepted[0]["price_microusd"] == 132


def test_concurrent_replacements_select_only_one_successor(replace_db):
    p = replace_db
    old = enroll(p)
    assert p.rpc("register", *old)["status"] == "enrolled"
    attempts = [enroll(p, old=old) for _ in range(6)]
    with ThreadPoolExecutor(6) as workers:
        results = list(workers.map(lambda args: p.rpc("register", *args), attempts))
    assert sum(r.get("status") == "enrolled" for r in results) == 1
    assert sum(r.get("error") == "collection_replacement_conflict" for r in results) == 5
    assert p.sql("select count(*) from public.collection_registrations where miner_hotkey=%s and revoked_at is null", (old[1],), owner=True) == 1


def test_claim_and_replacement_serialize_without_cancelling_new_work(replace_db):
    p = replace_db
    old = enroll(p, limit=100000)
    assert p.rpc("register", *old)["status"] == "enrolled"
    new = enroll(p, old=old, limit=100000)
    with ThreadPoolExecutor(2) as workers:
        a = workers.submit(claim, p, "claim-replace-race", cost=5000, models=(A,))
        b = workers.submit(p.rpc, "register", *new)
        job, replacement = a.result(), b.result()
    if job["registration_id"] == old[0]:
        assert replacement["error"] == "collection_replacement_busy"
        assert document(p, old[0])["revoked_at"] is None
    else:
        assert replacement["status"] == "enrolled"
        assert job["registration_id"] == new[0]
    assert p.rpc("batch_jobs", job["batch_id"])[0]["status"] == "running"


def test_replacement_still_rejects_provider_validation_before_database_mutation(replace_db):
    from lab_arena import contracts, collection_intake as intake, store
    from lab_arena.credentials import CredentialError
    p = replace_db
    old = enroll(p)
    assert p.rpc('register', *old)['status'] == 'enrolled'
    before = document(p, old[0])
    creds = {'openrouter_api_key': 'fixture-runtime-key', 'openrouter_management_key': 'fixture-management-key'}
    new = enroll(p, old=old)
    signed = contracts.build_signed_request(scope=intake.SCOPE['register'], round_id=intake.scope_id('live'),
        hotkey=old[1], body={**new[4].adapted['body'], 'terms_sha256': POOL_TERMS_PUBLISHED_RATE_HASH,
                             'credentials_sha256': contracts.document_hash(creds)},
        timestamp=1, sign_message=lambda _: 'a' * 128)
    class Manager:
        def validate_openrouter_funding(self, *args, **kwargs):
            raise CredentialError('openrouter_api_key_invalid')
    def connect():
        conn = p.driver.connect(**p.dsn); conn.autocommit = True; return conn
    transport = store.PsycopgTransport(connect, role='lab_arena_service')
    try:
        service = intake.CollectionIntake(transport, Manager(), 'live')
        with pytest.raises(CredentialError, match='openrouter_api_key_invalid'):
            service.register(signed, old[2], creds, published=intake.terms('live', intake.POOL_SCOPE, reward_rate_bps=13000))
        assert document(p, old[0]) == before
    finally:
        transport.close()


def test_grandfathered_reward_and_existing_function_privileges_unchanged(replace_db):
    p = replace_db
    token = 'sha256:' + digest('grandfathered')
    job = claim(p, 'grandfathered-original', models=(A,), token=token)
    assert job['reward_rate_bps'] == 15000
    assert p.reserve(job, token, 'gen', 99) == 'reserved'
    p.record(job, token, 'gen', 41, 'gen-grandfathered')
    p.finish(job, token, passed=False)
    basis = p.rpc('reward_quotes', 202)
    assert p.rpc('batch_jobs', job['batch_id'])[0]['price_microusd'] == 62
    old = (job['registration_id'],)
    new = enroll(p, index=0, priority=0, old=old)
    assert p.rpc('register', *new)['status'] == 'enrolled'
    assert p.rpc('reward_quotes', 202) == basis
    for role in ('anon', 'authenticated', 'service_role'):
        assert not p.sql("select has_function_privilege(%s,'public.collection_register_v1(uuid,text,text,text,jsonb,bigint,jsonb,jsonb)','EXECUTE')", (role,))


def test_uncommitted_replacement_never_falls_through_to_reserve(replace_db):
    from time import monotonic, sleep
    from contextlib import closing

    p = replace_db
    old = enroll(p, limit=100000)
    assert p.rpc("register", *old)["status"] == "enrolled"
    new = enroll(p, limit=100000, old=old)
    with closing(p.driver.connect(**p.dsn)) as replacing, replacing.cursor() as c:
        c.execute("SET LOCAL ROLE lab_arena_service")
        c.execute("SELECT public.collection_register_v1(%s,%s,%s,%s,%s,%s,%s,%s)", new)
        assert c.fetchone()[0]["registration_id"] == new[0]
        with ThreadPoolExecutor(1) as workers:
            worker = workers.submit(claim, p, "pending-renewal", cost=5000, models=(A,))
            deadline = monotonic() + 10
            try:
                while not p.sql(
                    "select exists(select from pg_stat_activity where %s=any(pg_blocking_pids(pid)))",
                    (replacing.get_backend_pid(),),
                    owner=True,
                ):
                    assert (
                        monotonic() < deadline
                    ), "claim did not encounter the uncommitted replacement"
                    sleep(0.02)
            finally:
                replacing.commit()
            assert worker.result(timeout=10)["registration_id"] == new[0]
