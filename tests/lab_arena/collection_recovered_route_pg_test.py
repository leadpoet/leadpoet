"""Only fresh normal work ramps a throttled route's new assignments back up."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from psycopg2.errors import NoDataFound
from tests.lab_arena.collection_pool_reward_rate_pg_test import NEW_TERMS
from tests.lab_arena.collection_v3_governor_pg_test import (
    A,
    B,
    ROUTES,
    capacity,
    claim,
    db,
    digest,
    gov,
    pool,
)


@pytest.fixture
def recovered(gov):
    with gov.driver.connect(**gov.dsn) as cn, cn.cursor() as cur:
        cur.execute("SET ROLE rate_test_migrator")
        path = (
            Path(__file__).resolve().parents[2]
            / "scripts/786-standing-throttled-route-admission.sql"
        )
        cur.execute(path.read_text())
        cur.execute(path.with_name("792-revoked-unspent-route-recovery.sql").read_text())
    assert capacity(gov)
    return gov


def expire(p):
    p.sql(
        "update public.collection_route_backoff set unavailable_until=clock_timestamp()-interval '1 millisecond' where model=%s and route=%s",
        (A, ROUTES[A]),
        owner=True,
    )


def settled(p, j, token):
    assert p.reserve(j, token, "gen", 70) == "reserved"
    p.record(j, token, "gen", 40, "gen-" + j["job_id"])
    assert p.finish(j, token)["status"] == "accepted"


def test_throttle_recovery_is_serial_across_packs_then_reopens_on_verified_success(
    recovered,
):
    p = recovered
    tk = "sha256:" + digest("throttle-recovery")
    prior = claim(p, "original", models=(A,), token=tk)
    p.rpc("route_backoff", A, ROUTES[A], 30)
    assert claim(p, "after", models=(A,), token=tk) is None
    assert claim(p, "original", models=(A,), job=prior["job_id"], token=tk) == prior
    expire(p)
    # Already-running work occupies the recovering route. Other routes stay available.
    assert claim(p, "after", models=(A,), token=tk) is None
    unaffected = claim(p, "balanced", models=(A, B), expected=None)
    assert unaffected == {"model": B}
    settled(p, prior, tk)  # pre-cooldown dispatch is not evidence of recovered capacity
    with ThreadPoolExecutor(4) as threads:
        attempts = list(
            threads.map(
                lambda i: claim(p, "first" + str(i), models=(A,), token=tk), range(4)
            )
        )
    first = [j for j in attempts if j]
    assert len(first) == 1
    assert claim(
        p, "alternate-pinned", models=(A,), routes={A: "deepinfra/fp8"}, token=tk
    )
    settled(p, first[0], tk)
    with ThreadPoolExecutor(4) as threads:
        later = list(
            threads.map(
                lambda i: claim(p, "ramp" + str(i), models=(A,), token=tk), range(4)
            )
        )
    assert len([j for j in later if j]) == 2
    p.rpc("route_backoff", A, ROUTES[A], 30)
    assert claim(p, "throttled-again", models=(A,), token=tk) is None
    assert claim(p, "healthy", models=(B,), token=tk)


def test_failed_recovery_does_not_increase_budget_and_long_clear_route_is_normal(
    recovered,
):
    p = recovered
    tk = "sha256:" + digest("failed-probe")
    p.rpc("route_backoff", A, ROUTES[A], 30)
    expire(p)
    j = claim(p, "first", models=(A,), token=tk)
    assert p.finish(j, tk, status="failed")["status"] == "failed"
    assert claim(p, "replacement", models=(A,), token=tk)
    assert claim(p, "not-two", models=(A,), token=tk) is None
    p.sql(
        "update public.collection_route_backoff set observed_at=clock_timestamp()-interval '20 minutes',unavailable_until=clock_timestamp()-interval '16 minutes'",
        owner=True,
    )
    assert claim(p, "unrestricted-again", models=(A,), token=tk)


@pytest.mark.parametrize("reserved", [False, True])
def test_revoked_lease_only_blocks_route_recovery_if_it_could_have_dispatched(recovered, reserved):
    token = "sha256:" + digest("old-recovery-worker")
    old = claim(recovered, "before-throttle", models=(A,), token=token)
    if reserved:
        assert recovered.reserve(old, token, "inflight", 50) == "reserved"
    recovered.rpc("revoke", old["registration_id"], old["miner_hotkey"], "live")
    new_grant = recovered.register(2, 1, 1_000_000, alter={"terms_sha256": NEW_TERMS})
    recovered.rpc("route_backoff", A, ROUTES[A], 30)
    assert claim(recovered, "new-probe", models=(A,)) is None
    expire(recovered)

    probe = claim(recovered, "new-probe", models=(A,))
    if reserved:
        assert probe is None
    else:
        assert probe is not None and probe["registration_id"] == new_grant[0]
        assert claim(recovered, "second-probe", models=(A,)) is None
    [history] = recovered.rpc("batch_jobs", old["batch_id"])
    assert history["status"] == "running" and history["price_microusd"] == 0
    with pytest.raises(NoDataFound):
        recovered.rpc("reserve_call", old["job_id"], token, "late", "openrouter", digest("late"), 50)
    counted = recovered.sql(
        "select count(*) from public.collection_calls where job_id=%s", (old["job_id"],), owner=True
    )
    assert counted == int(reserved)
