"""Owner-only acceptance evidence. Tests insert a synthetic version in disposable PostgreSQL."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_reservation_room_pg_test import funded_job
from tests.lab_arena.collection_single_cap_claim_pg_test import current, db, pool


def bind(p, job, *, owner=True, amount=100, offset=0):
    return p.sql("""
        insert into public.collection_reimbursement_acceptances(
            job_id,registration_id,miner_hotkey,provider_key_id,provider,terms_sha256,
            reward_rate_bps,max_reimbursement_microusd,agreement_request_id,agreement_sha256,signed_at)
        select job_id,registration_id,miner_hotkey,openrouter_key_id,'openrouter','sha256:'||repeat('a',64),
            reward_rate_bps,%s,'signed-test','sha256:'||repeat('b',64),ceil(extract(epoch from created_at)) + %s
        from public.collection_jobs where job_id=%s returning accepted_at_unix_us
    """, (amount, offset, job["job_id"]), owner=owner)


def fixture(p):
    install(p, 1092)
    install(p, 1092)
    p.sql("insert into public.collection_reimbursement_versions(terms_sha256) "
          "values ('sha256:'||repeat('a',64))", owner=True)
    job, token = funded_job(p, 4000000)
    # Signed envelopes have whole-second timestamps. Move to the first
    # representable second after the synthetic claim.
    p.sql("select pg_sleep(greatest(0,ceil(extract(epoch from created_at)) "
          "- extract(epoch from clock_timestamp()))) from public.collection_jobs where job_id=%s",
          (job["job_id"],), owner=True)
    return job, token


def test_only_one_native_binding_before_first_reservation(current):
    p = current
    job, token = fixture(p)
    with pytest.raises(p.driver.errors.InsufficientPrivilege):
        bind(p, job, owner=False)
    with pytest.raises(p.driver.errors.RaiseException):
        bind(p, job, amount=1000)
    with pytest.raises(p.driver.errors.RaiseException):
        bind(p, job, amount=None)
    with pytest.raises(p.driver.errors.RaiseException):
        bind(p, job, offset=-1)

    def competing(_):
        try:
            return bind(p, job)
        except p.driver.errors.UniqueViolation:
            return None

    with ThreadPoolExecutor(2) as executor:
        stamps = list(executor.map(competing, range(2)))
    assert sum(bool(s) for s in stamps) == 1
    evidence = p.sql("select public.collection_reimbursement_acceptance_v1(%s)",
                     (job["job_id"],), owner=True)
    assert evidence["accepted_at_unix_us"] in stamps and evidence["status"] == "accepted"
    assert evidence["schema"] == "leadpoet.collection.job_reimbursement_acceptance.v1"
    assert "signed_at" not in evidence
    query = "select public.collection_reimbursement_job_v1(%s)"
    prior = p.sql(query, (job["job_id"],), owner=True)
    assert prior["first_dispatch_at_unix_us"] is None
    assert all(value == evidence[key] for key, value in prior.items() if key != "first_dispatch_at_unix_us")
    assert p.reserve(job, token, "original", 30) == "reserved"
    after = p.sql(query, (job["job_id"],), owner=True)
    assert after["first_dispatch_at_unix_us"] > evidence["accepted_at_unix_us"]
    p.record(job, token, "original", 25, "gen-original")
    with pytest.raises(p.driver.errors.InsufficientPrivilege):
        p.sql("delete from public.collection_reimbursement_acceptances", owner=True)
    assert p.sql("select max_reimbursement_microusd from public.collection_reimbursement_acceptances",
                 owner=True) == 100


def test_no_cap_after_dispatch_or_on_existing_version(current):
    p = current
    job, token = fixture(p)
    assert p.reserve(job, token, "existing", 30) == "reserved"
    with pytest.raises(p.driver.errors.RaiseException):
        bind(p, job)
    assert p.sql("select count(*) from public.collection_reimbursement_acceptances", owner=True) == 0


def test_no_binding_for_a_job_before_terms_cutover(current):
    p = current
    job, _ = funded_job(p, 4000000)
    install(p, 1092)
    p.sql("insert into public.collection_reimbursement_versions(terms_sha256) "
          "values ('sha256:'||repeat('a',64))", owner=True)
    with pytest.raises(p.driver.errors.RaiseException):
        bind(p, job)
