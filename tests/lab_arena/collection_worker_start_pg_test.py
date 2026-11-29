from datetime import datetime, timezone
from pathlib import Path
import time
import pytest
from tests.lab_arena.collection_v3_governor_pg_test import (
    A,
    capacity,
    claim,
    db,
    digest,
    gov,
    pool,
)

TOKEN = "sha256:" + digest("worker-start-lease")


def migrate(p):
    with p.driver.connect(**p.dsn) as cn, cn.cursor() as c:
        c.execute("SET ROLE rate_test_migrator")
        c.execute(
            (
                Path(__file__).resolve().parents[2]
                / "scripts/787-standing-worker-start.sql"
            ).read_text()
        )


def window(p, j):
    return p.sql(
        "select startup_expires_at from public.collection_governed_jobs where job_id=%s",
        (j["job_id"],),
        owner=True,
    )


def set_window(p, j, seconds):
    return p.sql(
        "update public.collection_governed_jobs set startup_expires_at=clock_timestamp()+%s*interval '1 second' where job_id=%s returning startup_expires_at",
        (seconds, j["job_id"]),
        owner=True,
    )


def leased(p, label):
    return claim(p, label, models=(A,), token=TOKEN)


def test_new_start_deadline_preserves_old_leases_and_only_authenticates_the_live_key(
    gov,
):
    p = gov
    assert capacity(p)
    old = leased(p, "old")
    migrate(p)
    assert window(p, old) is None
    assert claim(p, "old", models=(A,), token=TOKEN, job=old["job_id"]) == old
    new = leased(p, "new")
    provisional = window(p, new)
    assert 295 < (provisional - datetime.now(timezone.utc)).total_seconds() <= 301
    assert not p.rpc(
        "working_credential", new["job_id"], "sha256:" + digest("wrong"), "openrouter"
    )
    assert not p.rpc("working_credential", new["job_id"], TOKEN, "deepline")
    assert window(p, new) == provisional
    readonly = p.rpc("credential", new["job_id"], TOKEN, "openrouter")
    assert readonly and window(p, new) == provisional
    assert p.rpc("working_credential", new["job_id"], TOKEN, "openrouter") == readonly
    assert window(p, new) is None
    assert claim(p, "new", models=(A,), token=TOKEN, job=new["job_id"]) == new
    assert p.reserve(new, TOKEN, "gen", 90) == "reserved"
    p.record(new, TOKEN, "gen", 70, "gen-worker-start")
    assert p.finish(new, TOKEN)["status"] == "accepted"
    assert p.rpc("reward_quotes", 202)["quotes_microusd"][new["miner_hotkey"]] == 105


def test_stale_unstarted_lease_cannot_replay_decrypt_charge_or_be_crowned(gov):
    p = gov
    migrate(p)
    assert capacity(p)
    j = leased(p, "never-started")
    set_window(p, j, -1)
    assert not p.rpc("credential", j["job_id"], TOKEN, "openrouter")
    assert not p.rpc("working_credential", j["job_id"], TOKEN, "openrouter")
    assert "error" in claim(
        p, "never-started", models=(A,), token=TOKEN, job=j["job_id"]
    )
    with pytest.raises(p.driver.Error, match="inactive_collection_lease"):
        p.reserve(j, TOKEN, "late", 10)
    p.rpc("worker_funding")
    [finished] = p.rpc("batch_jobs", j["batch_id"])
    assert finished["status"] == "failed" and finished["price_microusd"] == 0
    assert not p.sql(
        "select exists(select from public.collection_calls where job_id=%s)",
        (j["job_id"],),
        owner=True,
    )
    assert (
        p.sql(
            "select finished_epoch from public.collection_governed_jobs where job_id=%s",
            (j["job_id"],),
            owner=True,
        )
        == 201
    )
    assert leased(p, "genuine-next")["slot"] == 0
    assert not p.rpc("working_credential", j["job_id"], TOKEN, "openrouter")


def test_start_checks_revocation_and_monetary_bounds_before_fallback(gov):
    p = gov
    migrate(p)
    assert capacity(p)
    j = leased(p, "cap-limited")
    w = window(p, j)
    assert (
        p.reserve(j, TOKEN, "too-large", 400) == "budget_exhausted"
        and window(p, j) == w
    )
    assert (
        p.rpc("revoke", j["registration_id"], j["miner_hotkey"], "live")["status"]
        == "revoked"
    )
    assert (
        not p.rpc("working_credential", j["job_id"], TOKEN, "openrouter")
        and window(p, j) == w
    )
    with pytest.raises(p.driver.Error):
        p.reserve(j, TOKEN, "revoked", 5)
    assert window(p, j) == w


def test_a_valid_first_reservation_racing_with_cleanup_keeps_its_entire_paid_lease(gov):
    p = gov
    migrate(p)
    assert capacity(p)
    j = leased(p, "reserve-before-startup-deadline")
    w = set_window(p, j, 1.5)
    with p.driver.connect(**p.dsn) as cn, cn.cursor() as c:
        c.execute("SET LOCAL ROLE lab_arena_service")
        c.execute(
            "select public.collection_reserve_call_v1(%s,%s,'first','openrouter',%s,50)",
            (j["job_id"], TOKEN, digest("first")),
        )
        assert c.fetchone()[0]["status"] == "reserved"
        time.sleep(max(0, (w - datetime.now(timezone.utc)).total_seconds() + 0.05))
        p.rpc("worker_funding")
    assert window(p, j) is None
    assert (
        p.rpc("worker_funding")
        and p.rpc("batch_jobs", j["batch_id"])[0]["status"] == "running"
    )
    assert p.reserve(j, TOKEN, "first", 50) == "already_reserved"
    assert (
        p.sql(
            "select count(*) from public.collection_calls where job_id=%s",
            (j["job_id"],),
            owner=True,
        )
        == 1
    )


def test_startup_cleanup_winning_the_race_blocks_a_waiting_paid_call(gov):
    from concurrent.futures import ThreadPoolExecutor

    p = gov
    migrate(p)
    assert capacity(p)
    j = leased(p, "cleanup-first")
    set_window(p, j, -1)
    with ThreadPoolExecutor(max_workers=1) as executor:
        with p.driver.connect(**p.dsn) as cn, cn.cursor() as cur:
            cur.execute("SET LOCAL ROLE lab_arena_service")
            cur.execute("SELECT public.collection_worker_funding_v1()")
            future = executor.submit(p.reserve, j, TOKEN, "never-charged", 25)
            time.sleep(0.1)
            assert not future.done()
        with pytest.raises(p.driver.Error, match="inactive_collection_lease"):
            future.result(timeout=5)
    assert not p.sql(
        "select exists(select from public.collection_calls where job_id=%s)",
        (j["job_id"],),
        owner=True,
    )
    assert not p.sql(
        "select has_function_privilege(current_user,'public.collection_ack_worker_start_v1(uuid)','execute')"
    )
    assert not p.sql(
        "select has_table_privilege(current_user,'public.collection_governed_jobs','update')"
    )
