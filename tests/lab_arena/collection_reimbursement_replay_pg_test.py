"""Existing signed targets and their evidence remain reproducible after rollout."""

import pytest
from psycopg2.errors import LockNotAvailable
from psycopg2.extras import Json

from tests.lab_arena.collection_logging_forfeit817_postgres_test import _sign
from tests.lab_arena.collection_ordered_fallback_pg_test import install, select
from tests.lab_arena.collection_v3_governor_pg_test import A, capacity, claim, digest
from tests.lab_arena.ranked_evaluation_vault_postgres_test import (
    BATCH, current, db, pool, ranked_pool,  # noqa: F401 - pytest fixtures
)


def test_replaying_signed_epochs_after_reimbursement_migration(ranked_pool):
    p = ranked_pool
    epochs = (202, 203, 204)
    before = [p.rpc("reward_quotes", epoch) for epoch in epochs]
    assert all(quote["job_count"] > 0 for quote in before)
    for epoch, quote in zip(epochs, before):
        basis = p.sql(
            "SELECT state_doc->'reward_basis' FROM lab_arena_accepted_weight_states "
            "WHERE network='finney' AND netuid=71 AND epoch=%s", (epoch,), owner=True,
        )
        assert basis["job_set_sha256"] == quote["job_set_sha256"]
        assert basis["quotes_microusd"] == quote["quotes_microusd"]

    # Reapplying a reviewed migration must also leave every historical digest intact.
    install(p, 866)
    install(p, 866)
    assert [p.rpc("reward_quotes", epoch) for epoch in epochs] == before


def test_current_grant_pays_same_rate_to_interrupted_and_completed_jobs(ranked_pool):
    p = ranked_pool
    for migration in (785, 825, 851, 866, 867):
        install(p, migration)
    p.sql("DELETE FROM collection_selected_slots WHERE batch_id=%s", (BATCH,), owner=True)
    proof = "sha256:" + digest("interruption")
    token = "sha256:" + digest("1.30x-lease")
    for name in ("completed", "interrupted"):
        select(p, name, 0, 1, 200)
        job = claim(p, name, cost=200, models=(A, A), token=token, epoch=205)
        assert job["reward_rate_bps"] == 13_000
        assert p.reserve(job, token, "generate-1", 120) == "reserved"
        p.record(job, token, "generate-1", 101, "gen-" + name)
        if name == "completed":
            p.finish(job, token, passed=False, epoch=205)
        else:
            assert p.reserve(job, token, "generate-2", 15) == "reserved"
            p.record(job, token, "generate-2", None, "gen-late")
            p.rpc("finish", job["job_id"], token, "failed",
                  Json({"incomplete_generator_sha256": proof}), None, 205)

    assert capacity(p, epoch=206)
    _sign((p.driver, p.dsn), 206, 206 * 360)
    receipts = [{"job": job["job_id"], "batch": job["batch_id"], "proof": proof,
                 "cause": "CollectionRouteBackoff"}]
    def reconcile(apply):
        return p.sql("SELECT public.collection_reimburse_verified_interruption_v1(%s,%s)",
                     (Json(receipts), apply), owner=True)

    assert reconcile(False)["amount_microusd"] == 132
    with p.driver.connect(**p.dsn) as signer, signer.cursor() as signing:
        signing.execute("SELECT pg_advisory_xact_lock(hashtextextended('collection_reward_epoch:207',0))")
        with pytest.raises(LockNotAvailable), p.driver.connect(**p.dsn) as writer, writer.cursor() as cur:
            cur.execute("SET LOCAL ROLE lab_arena_owner")
            cur.execute("SET LOCAL lock_timeout='250ms'")
            cur.execute("SELECT public.collection_reimburse_verified_interruption_v1(%s,true)", (Json(receipts),))
    assert reconcile(True)["known_microusd"] == 101
    assert reconcile(True)["recorded"] == 0
    hotkey = job["miner_hotkey"]
    for quote_epoch in (206, 207):
        assert p.rpc("reward_quotes", quote_epoch)["quotes_microusd"] == {hotkey: 132}
    _sign((p.driver, p.dsn), 207, 207 * 360)
    assert p.rpc("reward_quotes", 207)["quotes_microusd"] == {hotkey: 132}
    target = next(row for row in p.rpc("reward_statement", hotkey) if row["epoch"] == 207)
    assert target["quote_microusd"] == target["reimbursement_target_microusd"] == 132
    assert target["reimbursement_cost_microusd"] == 101
    public = next(row for row in p.rpc("public_miners", None) if row["hotkey"] == hotkey)
    assert public["epochs"]["207"] == 132

    # The delayed bill enters a new epoch and earns only the remaining rounded
    # target. Replaying the earlier signed quote still yields the original 132.
    assert capacity(p, epoch=207)
    p.rpc("settle_generation", job["job_id"], "generate-2", "gen-late",
          digest("generate-2response"), digest("billing-read"), 1)
    assert reconcile(True)["amount_microusd"] == 1
    assert p.rpc("reward_quotes", 208)["quotes_microusd"] == {hotkey: 1}
    assert p.rpc("reward_quotes", 207)["quotes_microusd"] == {hotkey: 132}
