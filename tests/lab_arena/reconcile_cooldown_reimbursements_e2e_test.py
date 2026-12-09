"""Exercise the operator command against signed PostgreSQL and private objects."""

from datetime import timedelta
import json

import pytest
from psycopg2.extras import Json

from scripts import reconcile_cooldown_reimbursements as cli
from tests.lab_arena.collection_incomplete_test import source
from tests.lab_arena.collection_logging_forfeit817_postgres_test import _sign as publish_epoch
from tests.lab_arena.collection_ordered_fallback_pg_test import install, select
from tests.lab_arena.collection_v3_governor_pg_test import A, B, capacity, claim, digest
from tests.lab_arena.ranked_evaluation_vault_postgres_test import (  # noqa: F401
    BATCH,
    current,
    db,
    pool,
    ranked_pool,
)


def _job_window(pool, job_id):
    with pool.driver.connect(**pool.dsn) as connection, connection.cursor() as cursor:
        cursor.execute(
            "SELECT created_at FROM public.collection_jobs WHERE job_id=%s",
            (job_id,),
        )
        since = cursor.fetchone()[0]
    return since, since + timedelta(minutes=5)


def _run_main(monkeypatch, pool, objects, args):
    class Session:
        def client(self, *_args, **_kwargs):
            return object()

    monkeypatch.setattr(cli, "gateway_iam_session", lambda profile: Session())
    monkeypatch.setattr(cli, "S3ObjectStore", lambda *_args, **_kwargs: objects)
    monkeypatch.setattr(
        cli,
        "connect",
        lambda _port, _ca, profile: pool.driver.connect(**pool.dsn),
    )
    cli.main(args)


@pytest.mark.parametrize("pending", [False, True])
def test_cli_reconciles_real_13000_job_with_local_objects(
    ranked_pool, tmp_path, monkeypatch, capsys, pending
):
    pool = ranked_pool
    for migration in (785, 825, 851):
        install(pool, migration)
    # Ranked evaluation's selected slots are a separate experiment. Remove
    # them, then draw an ordinary sandbox pack using the real 1.30x grant.
    pool.sql(
        "DELETE FROM collection_selected_slots WHERE batch_id=%s",
        (BATCH,),
        owner=True,
    )
    token = "sha256:" + digest("reconcile-cli-13000")
    select(pool, "cli-reimbursement", 0, 1, 600)
    job = claim(pool, "cli-reimbursement", cost=600, models=(A, A), token=token, epoch=205)
    assert job and job["reward_rate_bps"] == 13000

    objects, _, ref = source(
        tmp_path, batch=job["batch_id"], job=job["job_id"], cause="CollectionCallError"
    )
    proof = ref["sha256"]

    assert pool.reserve(job, token, "e2e-paid", 150) == "reserved"
    pool.record(job, token, "e2e-paid", 100, "provider-success", status=200)
    assert pool.reserve(job, token, "e2e-429", 250) == "reserved"
    pool.record(job, token, "e2e-429", 200, "provider-429", status=429)
    assert pool.rpc(
        "finish",
        job["job_id"],
        token,
        "failed",
        Json({"incomplete_generator_sha256": proof}),
        None,
        205,
    )["status"] == "failed"

    # Publish the signed close for the job's original epoch before releasing
    # its old hold.  This is the same governor gate used by production RPCs.
    assert capacity(pool, epoch=206)
    publish_epoch((pool.driver, pool.dsn), 206, 206 * 360)
    install(pool, 866)

    since, until = _job_window(pool, job["job_id"])
    common = [
        "--since",
        since.isoformat().replace("+00:00", "Z"),
        "--until",
        until.isoformat().replace("+00:00", "Z"),
        "--local-port",
        "0",
        "--ca-file",
        str(tmp_path / "unused-ca.pem"),
        "--aws-profile",
        "leadpoet-admin",
        "--workers",
        "1",
    ]
    if pending:
        common.extend(["--pending-state", str(tmp_path / "pending.json")])
    _run_main(monkeypatch, pool, objects, common)
    preview = json.loads(capsys.readouterr().out)
    assert preview["candidates"] == 1
    assert preview["verified"] == 1
    assert preview["database"] == {
        "amount_microusd": 390,
        "eligible": 1,
        "known_microusd": 300,
        "recorded": 0,
        "reimbursed": 0,
        "skipped": 0,
        "unpriced_calls": 0,
        "already_recorded": 0,
    }

    _run_main(monkeypatch, pool, objects, common + ["--apply"])
    applied = json.loads(capsys.readouterr().out)
    assert applied["recorded"] == 2
    assert pool.sql(
        "SELECT sum(cost_microusd) FROM public.collection_interrupted_reimbursements "
        "WHERE job_id=%s",
        (job["job_id"],),
        owner=True,
    ) == 300
    assert pool.sql(
        "SELECT sum(reward_microusd) FROM public.collection_interrupted_reimbursements "
        "WHERE job_id=%s",
        (job["job_id"],),
        owner=True,
    ) == 390

    _run_main(monkeypatch, pool, objects, common)
    replay = json.loads(capsys.readouterr().out)
    assert replay["recorded"] == 0
    if pending:
        assert replay["candidates"] == 0 and replay["sweep_complete"]
    else:
        assert replay["database"]["amount_microusd"] == 0
        assert replay["database"]["already_recorded"] == 1


def test_pending_sweep_skips_jobs_that_can_never_be_reimbursed(
    ranked_pool, tmp_path, monkeypatch, capsys
):
    pool = ranked_pool
    for migration in (785, 825, 851):
        install(pool, migration)
    pool.sql("DELETE FROM collection_selected_slots WHERE batch_id=%s", (BATCH,), owner=True)
    jobs = {}
    # name: (cause, calls, model). The budget job uses its own route so its 429 is
    # not held by the payable job's cooldown.
    cases = (
        ("payable", "CollectionCallError", (200, 429), A),
        ("final-200", "CollectionCallError", (200, 200), A),
        ("budget", "ReservationExceedsBudget", (200, 429), B),
    )
    leases = {}
    # Claim every job before any 429 puts the route into cooldown.
    for name, _, _, model in cases:
        token = "sha256:" + digest("never-" + name)
        select(pool, "never-" + name, 0, 1, 300)
        leases[name] = (claim(pool, "never-" + name, cost=300, models=(model, model), token=token, epoch=205), token)
        assert leases[name][0] and leases[name][0]["reward_rate_bps"] == 13000
    # Every 200 lands before any 429 starts the route's cooldown.
    for final in (False, True):
        for name, _, calls, _ in cases:
            job, token = leases[name]
            for turn, status in enumerate(calls):
                if (status == 429) == final:
                    assert pool.reserve(job, token, f"{name}-{turn}", 120) == "reserved"
                    pool.record(job, token, f"{name}-{turn}", 100, f"provider-{name}-{turn}", status=status)
    for name, cause, _, _ in cases:
        job, token = leases[name]
        objects, _, ref = source(tmp_path, batch=job["batch_id"], job=job["job_id"], cause=cause)
        assert pool.rpc("finish", job["job_id"], token, "failed",
                        Json({"incomplete_generator_sha256": ref["sha256"]}), None, 205)["status"] == "failed"
        jobs[name] = (job["job_id"], ref["sha256"])
    assert capacity(pool, epoch=206)
    publish_epoch((pool.driver, pool.dsn), 206, 206 * 360)
    install(pool, 866)

    since, _ = _job_window(pool, jobs["payable"][0])
    state = tmp_path / "pending.json"
    args = [
        "--since", since.isoformat().replace("+00:00", "Z"),
        "--until", (since + timedelta(minutes=5)).isoformat().replace("+00:00", "Z"),
        "--local-port", "0", "--ca-file", str(tmp_path / "unused-ca.pem"),
        "--workers", "1", "--pending-state", str(state), "--apply",
    ]
    _run_main(monkeypatch, pool, objects, args)
    first = json.loads(capsys.readouterr().out)
    assert (first["candidates"], first["verified"], first["never_eligible"]) == (3, 1, 2)
    assert first["recorded"] == 2 and first["sweep_complete"]
    assert json.loads(state.read_text())["settled"] == sorted(
        f"{job}/{proof}" for name, (job, proof) in jobs.items() if name != "payable"
    )
    assert pool.sql(
        "SELECT array_agg(DISTINCT job_id::text) FROM public.collection_interrupted_reimbursements",
        owner=True,
    ) == [jobs["payable"][0]]

    # The next sweep no longer re-reads the two jobs that can never be paid.
    _run_main(monkeypatch, pool, objects, args)
    second = json.loads(capsys.readouterr().out)
    assert (second["candidates"], second["recorded"], second["sweep_complete"]) == (0, 0, True)
    assert len(json.loads(state.read_text())["settled"]) == 2

    # Without the saved list, both are candidates again and still never paid.
    state.unlink()
    _run_main(monkeypatch, pool, objects, args)
    rebuilt = json.loads(capsys.readouterr().out)
    assert (rebuilt["candidates"], rebuilt["never_eligible"], rebuilt["recorded"]) == (2, 2, 0)
