"""Limit concurrent new draws only after a payer's measured outcomes lose money."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import time

import pytest

from psycopg2.extras import Json

from tests.lab_arena.collection_live_gtm_research_pg_test import (
    _claim_research,
    _research_enrollment,
)
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_provider_credit_pg_test import proof, register
from tests.lab_arena.collection_single_cap_claim_pg_test import current, db, pool
from tests.lab_arena.collection_standing_pool_pg_test import digest
from tests.lab_arena.collection_v3_governor_pg_test import A, B, ROUTES, claim


def draw(p, label, model=A, *, expected="*", route=None):
    token = "sha256:" + digest(label)
    return (
        claim(
            p,
            label,
            models=[model],
            token=token,
            expected=expected,
            routes={model: route or ROUTES[model]},
        ),
        token,
    )


def finish(p, name, cost, *, paid=False):
    job, token = draw(p, name)
    assert job and p.reserve(job, token, "generate-1", 90) == "reserved"
    p.record(job, token, "generate-1", cost, "gen-" + name)
    if paid:  # Complete wrong-answer examples still earn their normal target.
        return p.finish(job, token, passed=False)
    return p.rpc("finish", job["job_id"], token, "failed", Json({}), None, 201)


def age_losses(p, minutes):
    # Advance only the disposable fixture clock; live rows stay immutable.
    with p.driver.connect(**p.dsn) as c, c.cursor() as q:
        q.execute("set local session_replication_role=replica")
        q.execute(
            "update collection_jobs set finished_at=finished_at-%s*interval '1 minute' where model=%s and status='failed'",
            (minutes, A),
        )


def setup_grant(p):
    reg = register(p, 1, 1, 10_000_000, proof("original-account", 10_000_000))
    for n in (
        799,
        800,
        811,
        812,
        813,
        814,
        815,
        816,
        817,
        818,
        819,
        820,
        822,
        823,
        827,
        828,
        830,
    ):
        install(p, n)
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
        conn.autocommit = True
        cur.execute("set role rate_test_migrator")
        cur.execute(
            (
                Path(__file__).resolve().parents[2]
                / "scripts/833-index-terminal-standing-draws.sql"
            ).read_text()
        )
    return reg


def test_concurrent_claims_after_repeated_settled_losses_leave_one_probe(current):
    p = current
    grant = setup_grant(p)
    for i in range(3):
        finish(p, "loss-" + str(i), 20)
    install(p, 834)
    install(p, 834)
    install(p, 835)
    install(p, 845)
    assert draw(p, "cooling")[0] is None
    age_losses(p, 6)
    with ThreadPoolExecutor(6) as workers:
        candidates = list(
            workers.map(lambda i: draw(p, "next-" + str(i), expected=A), range(6))
        )
    issued = [(j, t) for j, t in candidates if j]
    assert len(issued) == 1
    job, token = issued[0]
    assert job["registration_id"] == grant[0]
    assert draw(p, "preview", expected=None)[0] is None
    for sibling, lease in (
        draw(p, "sibling", B),
        draw(p, "alternate", route="deepinfra/fp8"),
    ):
        assert sibling
        p.rpc("finish", sibling["job_id"], lease, "failed", Json({}), None, 201)
    # A separately enrolled key on the same provider account is independent.
    other = register(p, 2, 1, 50000, proof("original-account", 50000))
    assert draw(p, "other")[0]["registration_id"] == other[0]
    p.rpc("revoke", other[0], other[1], "live")
    # Failure evidence may be out-earned by complete but code-rejected runs.
    assert p.reserve(job, token, "generate-1", 100) == "reserved"
    p.record(job, token, "generate-1", 100, "gen-recovery")
    p.finish(job, token, passed=False)
    newer, next_token = draw(p, "new-probe")
    assert newer and draw(p, "still-negative")[0] is None
    assert p.reserve(newer, next_token, "generate-1", 100) == "reserved"
    p.record(newer, next_token, "generate-1", 100, "gen-recovery-2")
    p.finish(newer, next_token, passed=False)
    normal, _ = draw(p, "normal-a")
    assert normal and draw(p, "normal-b")[0]
    # A final forfeit removes only the affected payer's surplus. It does
    # not reclassify an accepted negative training example as an incomplete job.
    p.sql(
        "insert into collection_forfeited_jobs(job_id,miner_hotkey,epoch,price_microusd) "
        "select job_id,miner_hotkey,201,price_microusd from collection_jobs where job_id=%s",
        (newer["job_id"],),
        owner=True,
    )
    assert draw(p, "forfeited-target")[0] is None


def test_unknown_zero_and_expired_costs_do_not_suppress_draws(current):
    p = current
    setup_grant(p)
    finish(p, "priced-one", 10)
    finish(p, "priced-two", 10)
    finish(p, "still-unpriced", None)
    finish(p, "zero", 0)
    install(p, 834)
    install(p, 845)
    first, _ = draw(p, "free-a")
    assert first and draw(p, "free-b")[0]
    finish(p, "priced-three", 10)
    assert draw(p, "held")[0] is None
    # Clock fixture only. Old outcomes expire without an operator action.
    age_losses(p, 61)
    assert draw(p, "expired")[0]


def test_renewed_fingerprint_and_licensed_research_use_generator_cost_only(current):
    p = current
    old = setup_grant(p)
    for i in range(3):
        finish(p, f"initial-loss-{i}", 15)
    install(p, 834)
    install(p, 845)
    assert p.rpc("revoke", old[0], old[1], "live")["status"] == "revoked"
    grant = list(_research_enrollment(p, 5, 1, 1000000))
    grant[6] = Json(dict(grant[6].adapted, fingerprint=old[6].adapted["fingerprint"]))
    assert p.rpc("register", *grant)["status"] == "enrolled"

    def licensed(label):
        token = "sha256:" + digest(label)
        return (
            _claim_research(
                p,
                label,
                models=(A,),
                scenarios=("research-test",),
                cost=10000,
                token=token,
                licensed_registration=grant[0],
            ),
            token,
        )

    assert licensed("renewed-during-cooldown")[0] is None
    age_losses(p, 6)
    first, token = licensed("original-probe")
    assert first["registration_id"] == grant[0]
    assert licensed("overlap")[0] is None
    assert p.reserve(first, token, "generate-1", 90) == "reserved"
    p.record(first, token, "generate-1", 20, "gen-model")
    assert (
        p.rpc(
            "reserve_call",
            first["job_id"],
            token,
            "tool-1",
            "deepline",
            digest("tool-1"),
            1000,
        )["status"]
        == "reserved"
    )
    p.record(first, token, "tool-1", 1000, "exec-tool")
    # A legitimate combined 1.5x target includes 1,500 for the tool payer;
    # its margin cannot subsidize another failing model purchase.
    # Seed the target shape validated separately by the signed licensed flow.
    with p.driver.connect(**p.dsn) as c, c.cursor() as q:
        q.execute("set local session_replication_role=replica")
        q.execute(
            "update collection_jobs set status='accepted',accepted_epoch=201,finished_at=now(),artifact_sha256=%s,price_microusd=1530 where job_id=%s",
            ("sha256:" + digest("graded"), first["job_id"]),
        )
    assert licensed("probe-b")[0]
    assert licensed("still-limited-after-tool-quote")[0] is None

@pytest.mark.parametrize("bounded", [False, True], ids=["original", "bounded"])
def test_funded_claim_waiting_on_lock_sees_a_newly_completed_loss(current, bounded):
    p = current
    setup_grant(p)
    install(p, 834)
    install(p, 835)
    if bounded:
        install(p, 836)
        install(p, 842)
    install(p, 845)
    install(p, 845)
    finish(p, "earlier-loss-a", 20)
    finish(p, "earlier-loss-b", 20)
    third, token = draw(p, "third-loss")
    assert p.reserve(third, token, "generate-1", 90) == "reserved"
    p.record(third, token, "generate-1", 20, "gen-third-loss")

    with ThreadPoolExecutor(1) as workers, closing(p.driver.connect(**p.dsn)) as blocker, blocker.cursor() as cur:
        cur.execute("SELECT pg_backend_pid(),pg_advisory_xact_lock(hashtextextended('lab-arena-claim-control',0))")
        blocker_pid = cur.fetchone()[0]
        waiting = workers.submit(draw, p, "already-waiting")
        # Wait for the native claim's actual statement and lock waiter rather than
        # assuming the worker was scheduled in a particular amount of wall time.
        with closing(p.driver.connect(**p.dsn)) as observer, observer.cursor() as q:
            observer.autocommit = True
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                q.execute("SELECT EXISTS (SELECT FROM pg_stat_activity WHERE %s=ANY(pg_blocking_pids(pid))"
                          " AND query LIKE '%%collection_governed_claim%%')", (blocker_pid,))
                if q.fetchone()[0]:
                    break
                time.sleep(0.02)
            else:
                pytest.fail("funded claim did not wait on the existing admission lock")
        cur.execute("SET LOCAL ROLE lab_arena_service")
        cur.execute("SELECT public.collection_finish_v1(%s,%s,'failed','{}',NULL,201)", (third["job_id"], token))
        assert cur.fetchone()[0]["status"] == "failed"
        blocker.commit()
        assert waiting.result(timeout=8)[0] is None
    assert draw(p, "later-same-route")[0] is None
    assert draw(p, "different-model", B)[0] is not None
