"""Drive the finite release policy through native governed claims on a disposable ledger."""
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

from psycopg2.extras import Json

from lab_arena.collection_icp_fit import SOURCE
from lead_order_vault import icp_fit
from tests.lab_arena.collection_ordered_fallback_pg_test import install, select
from tests.lab_arena.collection_v3_governor_pg_test import A, claim as draw
from tests.lab_arena.ranked_evaluation_vault_postgres_test import (
    BATCH, OPUS, SONNET, _claim, _settle_original, current, db, pool, ranked_pool,
)


def state(p, batch, model):
    return p.sql(
        "SELECT to_jsonb(r) FROM public.collection_evaluation_release_v1(%s) r WHERE model=%s",
        (batch, model), owner=True,
    )


def test_bounded_prompt_gets_two_separate_leases(ranked_pool):
    from lab_arena.collection_ranked_spec import batch_id
    p = ranked_pool
    for migration in (865, 868, 870, 870):
        install(p, migration)
    batch = batch_id(bounded_actions=True)
    assert p.sql("select count(*) from collection_selected_slots where batch_id=%s", (batch,), owner=True) == 0
    token = "sha256:" + "e" * 64
    for slot, (model, cap) in enumerate(((SONNET, 3_890_000), (OPUS, 7_770_000))):
        p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,%s)",
              (batch, slot, cap), owner=True)
        job = _claim(p, token, model, batch=batch)
        assert (job["batch_id"], job["slot"]) == (batch, slot)
        _settle_original(p, job, token, model.split("/")[1], continuation=True, expected_batch=batch)
    assert state(p, batch, SONNET)["measured"] == 1


def test_public_action_pair_has_separate_release_and_billing(ranked_pool):
    from lab_arena.collection_ranked_spec import batch_id
    p = ranked_pool
    revised = batch_id(True)
    install(p, 865)
    install(p, 868)
    install(p, 868)
    assert p.sql("select count(*) from collection_selected_slots where batch_id=%s", (revised,), owner=True) == 0
    for slot, cap in enumerate([3_890_000, 7_770_000, 3_890_000]):
        p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,%s)",
              (revised, slot, cap), owner=True)
    token = "sha256:" + "f" * 64
    for model in (SONNET, OPUS):
        job = _claim(p, token, model, batch=revised)
        assert job["batch_id"] == revised and job["slot"] == (0 if model == SONNET else 1)
        assert _claim(p, token, SONNET, batch=revised) is None
        _settle_original(p, job, token, model.split("/")[1], continuation=True, by_job=True)
    assert state(p, revised, SONNET)["eligible_slots"] == [2]
    assert state(p, BATCH, SONNET)["eligible_slots"] == [0]
    assert _claim(p, token, SONNET, batch=revised)["slot"] == 2


def elapse_cooldown(p, batch, model):
    # Move only the local fixture's historical timestamps, leaving the installed
    # policy clock, duration and original claim/finish code intact.
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
        cur.execute("SET LOCAL session_replication_role=replica")
        cur.execute("UPDATE collection_jobs SET created_at=created_at-interval '16 minutes', "
                    "finished_at=finished_at-interval '16 minutes' WHERE batch_id=%s AND model=%s",
                    (batch, model))


def test_ranked_original_canary_and_release_windows(ranked_pool):
    p = ranked_pool
    install(p, 865)
    install(p, 865)
    assert not p.sql("SELECT has_function_privilege('lab_arena_service', "
                     "'public.collection_evaluation_release_v1(text)', 'execute')")
    assert state(p, BATCH, SONNET)["eligible_slots"] == [0]
    token = "sha256:" + "b" * 64
    first = _claim(p, token, SONNET)
    assert first["slot"] == 0
    assert _claim(p, token, SONNET) is None
    _settle_original(p, first, token, "first")
    second = _claim(p, token, OPUS)
    _settle_original(p, second, token, "second")
    assert state(p, BATCH, SONNET)["measured"] == 1
    assert state(p, BATCH, SONNET)["eligible_slots"] == list(range(2, 20, 2))
    # The score itself is private and can be zero. Original accepted evidence opens the wave.
    for slot in range(2, 20, 2):
        job = _claim(p, token, SONNET)
        assert job["slot"] == slot
        if slot != 18:
            _settle_original(p, job, token, "ranked-" + str(slot))
    assert state(p, BATCH, SONNET)["reason"] == "awaiting_wave"
    assert _claim(p, token, SONNET) is None
    _settle_original(p, job, token, "last")
    for slot in (20, 22, 24):
        job = _claim(p, token, SONNET)
        assert job["slot"] == slot
        assert p.rpc("finish", job["job_id"], token, "failed", Json({}), None, 205)["status"] == "failed"
    elapse_cooldown(p, BATCH, SONNET)
    probe = _claim(p, token, SONNET)
    assert probe["slot"] == 26
    _settle_original(p, probe, token, "recovered")
    resumed = state(p, BATCH, SONNET)
    assert resumed["reason"] == "wave_open" and resumed["interrupted"] == 3
    assert resumed["measured"] == 11 and resumed["eligible_slots"] == list(range(28, 40, 2))


def test_icp_isolated_errors_cooldown_one_funded_probe_and_sibling(ranked_pool):
    p = ranked_pool
    install(p, 865)
    raw = icp_fit.manifest()
    batch = icp_fit.batch_id()
    mini, jev = icp_fit.ROUTES
    models = list(icp_fit.ROUTES) * len(raw["cases"])
    cases = [case["scenario_id"] for case in raw["cases"] for _ in icp_fit.ROUTES]
    token = "sha256:" + "c" * 64
    p.sql("INSERT INTO collection_selected_slots(batch_id,slot,work_rank,draw_cap) "
          "SELECT %s,i,0,%s FROM generate_series(0,95) i", (batch, icp_fit.CAP), owner=True)

    def claim(model):
        return p.rpc("governed_claim", str(uuid4()), token, batch, "live", SOURCE, Json(cases),
                     Json(models), Json(dict.fromkeys(models, 0)), Json(dict.fromkeys(models, icp_fit.CAP)),
                     raw["terms_sha256"], model, 205, Json(icp_fit.ROUTES))

    def fail(job):
        assert p.rpc("finish", job["job_id"], token, "failed", Json({}), None, 205)["status"] == "failed"

    for slot in (0, 2, 4):
        job = claim(mini)
        assert job["slot"] == slot
        fail(job)
        result = state(p, batch, mini)
        assert result["interrupted"] == slot // 2 + 1
        assert result["reason"] == ("cooldown" if slot == 4 else "wave_open")
    assert result["failure_kind"] == "no_dispatch"
    assert claim(mini) is None
    sibling = claim(jev)
    assert sibling["slot"] == 1

    elapse_cooldown(p, batch, mini)
    result = state(p, batch, mini)
    assert result["reason"] == "one_probe" and result["eligible_slots"] == [6]
    with ThreadPoolExecutor(max_workers=2) as workers:
        claims = list(workers.map(claim, [mini, mini]))
    assert sum(job is not None for job in claims) == 1
    probe = next(job for job in claims if job)
    assert probe["slot"] == 6 and state(p, batch, mini)["reason"] == "draining_or_probing"
    fail(probe)
    assert state(p, batch, mini)["reason"] == "probe_failed_review" and claim(mini) is None

    # A terminal job with a reservation and no priced receipt holds immediately.
    assert p.reserve(sibling, token, "icp-ICP-s1", 80) == "reserved"
    fail(sibling)
    assert state(p, batch, jev)["reason"] == "unsettled_charge"
    assert claim(jev) is None
    assert not p.sql("SELECT EXISTS(SELECT FROM public.collection_hint_slots_v1() WHERE batch_id=%s)",
                     (batch,), owner=True)
    assert p.sql("SELECT (public.collection_held_evaluation_draws_v1()->%s) ? '8'", (batch,), owner=True)

    # Remove the independent ranked selection. A new funded sandbox draw at a
    # lower rank can now claim despite the two held rank-zero ICP arms.
    p.sql("DELETE FROM collection_selected_slots WHERE batch_id=%s", (BATCH,), owner=True)
    select(p, "healthy-fallback", 0, 1, 200)
    assert draw(p, "healthy-fallback", cost=200, models=(A, A), token=token, epoch=205)["slot"] == 0
