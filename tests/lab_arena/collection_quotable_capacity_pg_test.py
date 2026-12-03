"""A funded tier must cover its original bills with targets the reward quote still owes."""
import pytest

from tests.lab_arena.collection_accounted_capacity_pg_test import fund
from tests.lab_arena.collection_costly_outcome_admission_pg_test import setup_grant
from tests.lab_arena.collection_logging_forfeit817_postgres_test import _sign, _test_cutoff
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_provider_credit_pg_test import proof, register
from tests.lab_arena.collection_single_cap_claim_pg_test import INKLING, acquire, current, db, pool
from tests.lab_arena.collection_v3_governor_pg_test import capacity, digest


@pytest.mark.parametrize("already_signed", [False, True])
def test_capacity_uses_targets_still_owed_after_a_logging_report(current, already_signed):
    p = current
    grant = setup_grant(p)
    install(p, 838)
    install(p, 841)
    install(p, 841)
    _test_cutoff((p.driver, p.dsn), "'2000-01-01'::timestamptz")
    p.sql("update collection_worker_limit set lanes=66, changed_at=clock_timestamp()", owner=True)
    assert capacity(p)
    token = "sha256:" + digest("tier-with-held-rewards")
    jobs = []
    for _ in range(66):
        job = acquire(p, "wide-withholder", models=(INKLING,) * 66, cost=1000, token=token)
        assert job
        fund(p, job, token, 20)
        jobs.append(job)
    for job in jobs:
        p.finish(job, token, passed=False)

    def witnesses():
        return p.sql("select count(*) from collection_worker_cohorts_v1(66,"
                     "(select changed_at from collection_worker_limit))", owner=True)

    def quote():
        return p.rpc("reward_quotes", 202)["quotes_microusd"]

    assert quote() == {grant[1]: 1980} and witnesses()
    # The complete overlap belongs to an unaffected payer. Only the newer
    # terminal-job economics can stop this particular promotion.
    p.rpc("revoke", grant[0], grant[1], "live")
    later = register(p, 2, 1, 1_000_000, proof("other-physical-account", 1_000_000))
    extra = acquire(p, "new-payer", cost=1000, token=token)
    fund(p, extra, token, 800)
    p.finish(extra, token, passed=False)
    assert quote() == {grant[1]: 1980, later[1]: 1200} and witnesses()
    bad = acquire(p, "logging-report", cost=1000, token=token)
    fund(p, bad, token, 20)
    if already_signed:
        _sign((p.driver, p.dsn), 202, 50)
    assert p.rpc("report_logging", bad["job_id"], token, "generate-1",
                 "gen-" + bad["job_id"])["status"] == "revoked"
    if already_signed:
        assert quote() == {grant[1]: 1980, later[1]: 1200}
        assert witnesses() and p.sql("select count(*) from collection_forfeited_jobs", owner=True) == 0
        return
    assert quote() == {grant[1]: 1980}
    withheld = witnesses()
    _sign((p.driver, p.dsn), 202, 50)
    assert p.sql("select sum(price_microusd) from collection_forfeited_jobs", owner=True) == 1200
    p.sql("insert into collection_logging_clearances(job_id,request_id,reason) "
          "values(%s,'generate-1','review after signed epoch')", (bad["job_id"],), owner=True)
    assert quote() == {grant[1]: 1980}
    assert (withheld, witnesses()) == (0, 0)
