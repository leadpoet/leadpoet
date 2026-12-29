"""Drive the finite release policy through native governed claims on a disposable ledger."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import json
from uuid import uuid4

from psycopg2 import errors as pg_errors
from psycopg2.extras import Json
import pytest

from lab_arena.collection_icp_fit import SOURCE
from lead_order_vault import icp_fit
from tests.lab_arena.collection_ordered_fallback_pg_test import install, select
from tests.lab_arena.collection_v3_governor_pg_test import A, capacity, claim as draw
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


def test_capacity_reports_both_failed_probes_and_unsettled_charges(ranked_pool):
    p = ranked_pool
    for version in (865, 866, 907, 980, 1134):
        install(p, version)
    token = "sha256:" + "9" * 64
    for model, label in ((SONNET, "first"), (OPUS, "second")):
        _settle_original(p, _claim(p, token, model), token, label)

    def fail(job):
        assert p.rpc("finish", job["job_id"], token, "failed", Json({}), None, 205)["status"] == "failed"

    for _ in range(3):
        fail(_claim(p, token, SONNET))
    elapse_cooldown(p, BATCH, SONNET)
    fail(_claim(p, token, SONNET))
    assert state(p, BATCH, SONNET)["reason"] == "probe_failed_review"
    sibling = _claim(p, token, OPUS)
    assert p.reserve(sibling, token, "eval-0", 80) == "reserved"
    fail(sibling)
    assert state(p, BATCH, OPUS)["reason"] == "unsettled_charge"

    def observed():
        return p.sql("SELECT public.collection_capacity_v1()")

    before = observed()
    assert [r["model"] for r in before["held_failures"] if r["batch_id"] == BATCH] == [SONNET]
    quote = p.rpc("reward_quotes", 206)
    install(p, 1266)
    install(p, 1266)
    after = observed()
    assert after["inventory"] == before["inventory"]
    assert after["hour"] == before["hour"]
    assert p.rpc("reward_quotes", 206) == quote
    for role in ("anon", "authenticated", "service_role"):
        assert not p.sql("SELECT has_function_privilege(%s,'public.collection_capacity_v1()','execute')", (role,))
    held = {r["model"]: r for r in after["held_failures"] if r["batch_id"] == BATCH}
    assert set(held) == {SONNET, OPUS}
    assert held[SONNET] in before["held_failures"]
    assert held[SONNET]["failed_attempts"] == 4 and held[SONNET]["unresolved_calls"] == 0
    assert held[OPUS] == dict(batch_id=BATCH, model=OPUS, failed_attempts=1, dispatched_calls=0,
                             unresolved_calls=1, reserved_microusd=80, billed_microusd=0)
    assert _claim(p, token, SONNET) is None and _claim(p, token, OPUS) is None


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


@pytest.fixture
def roster_pool(ranked_pool):
    # Thousands of serial queries can share a backend. Each SQL call still gets
    # its own transaction and local role. Migrations keep separate connections.
    with closing(ranked_pool.driver.connect(**ranked_pool.dsn)) as conn:
        ranked_pool.sql_connection = conn
        # Each canary rechecks both original bills against a growing list of
        # frozen batch IDs. Bound the planner's frequency comparisons on this
        # disposable column while retaining the full ledger and every check.
        ranked_pool.sql("ALTER TABLE public.collection_jobs ALTER COLUMN batch_id SET STATISTICS 5", owner=True)
        yield ranked_pool


# The stopped #561 history is too long for one CI partition. Each part replays the
# shared history through 1133, then runs its own later stages on that ledger.
# Sales arms: label, registration migration, wave-1 release migration, model, route, cap.
SALES_ARMS = {
    "sales-1": (
        ("Luna", 1147, 1151, "openai/gpt-6-luna", "azure", 7521),
        ("Astra", 1150, 1155, "openai/gpt-6.3-astra", "openai", 384369),
        ("Kimi", 1157, 1160, "moonshotai/kimi-k3.1-pro", "deepinfra/bf16", 99226),
        ("GLM", 1158, 1162, "z-ai/glm-5.4", "primeintellect", 45540),
        ("GLM2", 1179, 1180, "z-ai/glm-5.4", "primeintellect", 45540),
        ("Mistral", 1159, 1164, "mistralai/mistral-5-flash", "mistral/zdr", 3165),
        ("Sol", 1170, 1171, "openai/gpt-6.2-sol", "openai", 150406),
    ),
    "sales-2": (
        ("Opus", 1173, 1174, "anthropic/claude-opus-5.6", "google-vertex/global", 192185),
        ("Fable", 1176, 1177, "anthropic/claude-fable-5.2", "google-vertex/global", 384369),
        ("Qwen4", 1182, 1183, "qwen/qwen4-35b-a3b", "coreweave/bf16", 3385),
        ("GLM-Flash", 1185, 1186, "z-ai/glm-5.3-flash", "hyperbolic/zdr/bf16", 4095),
    ),
}
STOPPED_561_PARTS = ("paired", *SALES_ARMS, "studies", "sales-1-withdrawal")


@pytest.mark.parametrize("stop_561", [None, *STOPPED_561_PARTS],
                         ids=["complete", *(f"stopped-561-{part}" for part in STOPPED_561_PARTS)])
def test_gate0_and_frontier_icp_rosters_end_to_end(roster_pool, stop_561):
    from lab_arena import collection_icp_fit as icp_measure, ranked_campaign
    from lab_arena.collection_pool import POOL_TERMS_BY_RATE
    from lab_arena.collection_ranked_spec import batch_id, plan
    from tests.lab_arena.collection_rate_independent_pg_test import production_shape
    from tests.lab_arena.collection_rate_migration_pg_test import stack
    from tests.lab_arena.collection_standing_pool_pg_test import digest

    p = roster_pool
    stack(p)
    production_shape(p)
    if stop_561:
        # The later stopped-study history includes paid, length-limited calls.
        for migration in (785, 825, 851, 866, 907, 960):
            install(p, migration)
    for migration in (880, 882, 885, 888, 888):
        install(p, migration)
    token = "sha256:" + "9" * 64

    # 1. Gate 0 v1 (888): canary gates slot 2 until slots 0 & 1 settle.
    gate0 = plan(gate0=True, cohort="gate0_mini_sol_v1")[1]
    g0_models = [m for _ in range(36) for m in ranked_campaign.GATE0_MODELS]
    g0_cases = [f"RP-s{i}" for i in range(1, 37) for _ in ranked_campaign.GATE0_MODELS]
    g0_caps = {m: ranked_campaign.CAPS_MICROUSD[m] for m in ranked_campaign.GATE0_MODELS}
    for slot in range(4):
        p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,%s)",
              (gate0, slot, g0_caps[g0_models[slot]]), owner=True)

    def claim_eval(batch, commit, cases, models, caps, routes, expected):
        # As in the worker, validate the same epoch before issuing a lease.
        # A long migration run can outlive the fixture's five-minute valuation.
        assert capacity(p, epoch=205, amount=1_000_000_000)
        return p.rpc("governed_claim", str(uuid4()), token, batch, "live", commit,
                     Json(cases), Json(models), Json(dict.fromkeys(routes, 0)), Json(caps),
                     POOL_TERMS_BY_RATE[12500][1], expected, 205, Json(routes))

    def settle_eval(job, route, label, *, extra_turn_blocked=False, extra_turn_allowed=False, roster=None,
                    other_roster=None, plain_refused=False, refused=(), probe_then_accept=False, length_stop=False):
        req_hash = digest("req-" + label)
        sealed = "lov1.ranked-evaluation-fixture"
        env_hash = digest(sealed)
        boot = str(uuid4())
        assert p.rpc("reserve_call", job["job_id"], token, "eval-0", "openrouter", req_hash, 80)["status"] == "reserved"
        core = (job["job_id"], token, "eval-0", req_hash, env_hash, job["miner_hotkey"], job["model"], route, 50, boot)
        sql = "select public.collection_consume_evaluation_request_v2(" + ",".join(["%s"] * 13) + ")"
        for model, other_route, scenario in refused:  # another model, route or unit never passes on this job
            assert p.sql(sql, (*core[:6], model, other_route, *core[8:], scenario, None, None)) is None
        if roster:  # the gateway names the roster itself for a request only the checked loop can make
            named = "select public.collection_consume_evaluation_request_v1(" + ",".join(["%s"] * 14) + ")"
            if plain_refused:  # the job-row path refuses this roster's jobs
                assert p.sql(sql, (*core, job["scenario_id"], None, None)) is None
            assert p.sql(named, (*core, other_roster, job["scenario_id"], None, None)) is None
            receipt = p.sql(named, (*core, roster, job["scenario_id"], None, None))
        else:
            receipt = p.sql(sql, (*core, job["scenario_id"], None, None))
        assert receipt and receipt.get("authorized")
        gen = "gen-" + label
        resp_hash = digest("resp-" + label)
        doc = {"boot_id": boot, "standing_job": job["job_id"], "standing_request": "eval-0",
               "provider": "openrouter", "outcome": "response", "request_sha256": req_hash,
               "response_sha256": resp_hash, "response_status": 200, "generation_id": gen,
               "transcript_prefix_sha256": "sha256:" + "1" * 64, "assistant_content_sha256": "sha256:" + "2" * 64}
        assert p.rpc("record_vault_call", job["job_id"], token, "eval-0", resp_hash, gen, 40, 200,
                     Json({"signature": "12" * 64, "public_key": "02" + "4" * 64, "document": doc}))
        if length_stop:
            artifact = "sha256:" + digest("length-" + label)
            assert p.rpc("finish", job["job_id"], token, "failed", Json({}), artifact, 205)["status"] == "failed"
            return receipt
        if extra_turn_blocked:
            assert p.rpc("reserve_call", job["job_id"], token, "eval-1", "openrouter",
                         digest("req2-" + label), 80)["status"] == "reserved"
            core2 = (job["job_id"], token, "eval-1", digest("req2-" + label), env_hash,
                     job["miner_hotkey"], job["model"], route, 50, str(uuid4()))
            assert p.sql(sql, (*core2, job["scenario_id"], "sha256:" + "1" * 64, "sha256:" + "2" * 64)) is None
            if roster:
                assert p.sql(named, (*core2, roster, job["scenario_id"],
                                     "sha256:" + "1" * 64, "sha256:" + "2" * 64)) is None
            return
        if probe_then_accept:
            req2 = digest("req2-" + label)
            core2 = (job["job_id"], token, "eval-1", req2, env_hash,
                     job["miner_hotkey"], job["model"], route, 50, str(uuid4()))
            # Probe the denied request in a rolled-back local transaction so a
            # rejected pre-dispatch probe does not leave an unsettled call receipt.
            with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
                cur.execute("SET LOCAL ROLE lab_arena_service")
                cur.execute("SELECT public.collection_reserve_call_v1(%s,%s,%s,%s,%s,%s)",
                            (job["job_id"], token, "eval-1", "openrouter", req2, 80))
                assert cur.fetchone()[0]["status"] == "reserved"
                cur.execute(sql, (*core2, job["scenario_id"], "sha256:" + "1" * 64, "sha256:" + "2" * 64))
                assert cur.fetchone()[0] is None
                if roster:
                    cur.execute(named, (*core2, roster, job["scenario_id"],
                                        "sha256:" + "1" * 64, "sha256:" + "2" * 64))
                    assert cur.fetchone()[0] is None
                conn.rollback()
            return
        if extra_turn_allowed:
            # Multi-turn roster: the second request, chained on the first receipt, is authorized.
            req2 = digest("req2-" + label)
            assert p.rpc("reserve_call", job["job_id"], token, "eval-1", "openrouter", req2, 80)["status"] == "reserved"
            boot2 = str(uuid4())
            core2 = (job["job_id"], token, "eval-1", req2, env_hash, job["miner_hotkey"], job["model"], route, 50, boot2)
            if roster:  # a roster the gateway names keeps naming it on every later request
                receipt2 = p.sql(named, (*core2, roster, job["scenario_id"], "sha256:" + "1" * 64, "sha256:" + "2" * 64))
            else:
                receipt2 = p.sql(sql, (*core2, job["scenario_id"], "sha256:" + "1" * 64, "sha256:" + "2" * 64))
            assert receipt2 and receipt2.get("authorized")
            gen2, resp2 = "gen2-" + label, digest("resp2-" + label)
            doc2 = dict(doc, boot_id=boot2, standing_request="eval-1", request_sha256=req2,
                        response_sha256=resp2, generation_id=gen2,
                        transcript_prefix_sha256="sha256:" + "3" * 64, assistant_content_sha256="sha256:" + "4" * 64)
            assert p.rpc("record_vault_call", job["job_id"], token, "eval-1", resp2, gen2, 40, 200,
                         Json({"signature": "12" * 64, "public_key": "02" + "4" * 64, "document": doc2}))
        quality = {"training_status": "evaluation_only", "payment_rule": "verified_actual_cost_v1"}
        assert p.rpc("finish", job["job_id"], token, "accepted", Json(quality),
                     "sha256:" + digest("artifact-" + label), 205)["status"] == "accepted"
        return receipt

    j_mini = claim_eval(gate0, "eb6e0f79399c87782ad12f0c1749a2e66efb9736", g0_cases, g0_models,
                        g0_caps, ranked_campaign.GATE0_ROUTES, ranked_campaign.MINI)
    assert j_mini["slot"] == 0
    # Slot 2 cannot open while canary slot 1 (Sol) is unfinished.
    settle_eval(j_mini, "primeintellect/flex", "g0-mini-0")
    assert claim_eval(gate0, "eb6e0f79399c87782ad12f0c1749a2e66efb9736", g0_cases, g0_models,
                      g0_caps, ranked_campaign.GATE0_ROUTES, ranked_campaign.MINI) is None
    # Simulate a slow runner crossing the valuation window between two funded canaries.
    p.sql("UPDATE collection_epoch_capacity SET validated_at=now()-interval '6 minutes' WHERE epoch=205",
          owner=True)
    assert capacity(p, epoch=205, read=True) is False
    j_sol = claim_eval(gate0, "eb6e0f79399c87782ad12f0c1749a2e66efb9736", g0_cases, g0_models,
                       g0_caps, ranked_campaign.GATE0_ROUTES, ranked_campaign.SOL)
    assert j_sol["slot"] == 1
    settle_eval(j_sol, "azure", "g0-sol-1")
    # Now wave 0 opens slot 2!
    j_mini_2 = claim_eval(gate0, "eb6e0f79399c87782ad12f0c1749a2e66efb9736", g0_cases, g0_models,
                          g0_caps, ranked_campaign.GATE0_ROUTES, ranked_campaign.MINI)
    assert j_mini_2["slot"] == 2
    settle_eval(j_mini_2, "primeintellect/flex", "g0-mini-2")

    # 2. Frontier ICP (Sol + Sonnet on ICP-s1..48): single-turn eval-0 allowed, eval-1 blocked.
    icp_f = icp_measure.frontier_batch_id()
    f_models = [m for _ in range(48) for m in ranked_campaign.ICP_FRONTIER_MODELS]
    f_cases = [f"ICP-s{i}" for i in range(1, 49) for _ in ranked_campaign.ICP_FRONTIER_MODELS]
    f_caps = dict.fromkeys(ranked_campaign.ICP_FRONTIER_MODELS, ranked_campaign.ICP_FRONTIER_CAP_MICROUSD)
    for slot in range(2):
        p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,15000)",
              (icp_f, slot), owner=True)
    jf_sol = claim_eval(icp_f, SOURCE, f_cases, f_models, f_caps, ranked_campaign.ICP_FRONTIER_ROUTES, ranked_campaign.SOL)
    assert jf_sol["slot"] == 0
    settle_eval(jf_sol, "azure", "icp-sol-0")
    jf_sonnet = claim_eval(icp_f, SOURCE, f_cases, f_models, f_caps, ranked_campaign.ICP_FRONTIER_ROUTES, SONNET)
    assert jf_sonnet["slot"] == 1
    settle_eval(jf_sonnet, "google-vertex/global", "icp-sonnet-1", extra_turn_blocked=True)

    # 3. Migration 889 (GTM workflow Gate 0 Mini+Sol and Frontier Mini+Sonnet, 160 slots each).
    from lab_arena import collection_gtm_workflows as gtm_measure
    install(p, 889)
    install(p, 889)
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s", ("SN71 %",), owner=True) == 8
    install(p, 890)
    install(p, 890)
    install(p, 891)
    install(p, 891)
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s", ("SN71 %",), owner=True) == 14
    install(p, 892)
    install(p, 892)
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s", ("SN71 %",), owner=True) == 22

    # Gate 0 v3 (892) and Ranked Sol+Sonnet (892) claim and settle cleanly.
    gate0_v3 = plan(gate0=True, cohort="gate0_mini_sol_v3")[1]
    for slot in range(2):
        p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,%s)",
              (gate0_v3, slot, g0_caps[g0_models[slot]]), owner=True)
    jm_v3 = claim_eval(gate0_v3, "eb6e0f79399c87782ad12f0c1749a2e66efb9736", g0_cases, g0_models,
                       g0_caps, ranked_campaign.GATE0_ROUTES, ranked_campaign.MINI)
    assert jm_v3["slot"] == 0
    settle_eval(jm_v3, "primeintellect/flex", "g0-v3-mini-0")

    rss_batch = batch_id(sol_sonnet=True)
    rss_models = [m for _ in range(36) for m in ranked_campaign.RANKED_SOL_SONNET_MODELS]
    rss_caps = {m: ranked_campaign.CAPS_MICROUSD[m] for m in ranked_campaign.RANKED_SOL_SONNET_MODELS}
    for slot in range(2):
        p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,%s)",
              (rss_batch, slot, rss_caps[rss_models[slot]]), owner=True)
    jr_sol = claim_eval(rss_batch, "eb6e0f79399c87782ad12f0c1749a2e66efb9736", g0_cases, rss_models,
                        rss_caps, ranked_campaign.RANKED_SOL_SONNET_ROUTES, ranked_campaign.SOL)
    assert jr_sol["slot"] == 0
    settle_eval(jr_sol, "azure", "rss-sol-0")

    for roster, first_model, first_route, second_model, second_route in (
        ("gate0", ranked_campaign.MINI, "primeintellect/flex", ranked_campaign.SOL, "azure"),
        ("sonnet", ranked_campaign.MINI, "primeintellect/flex", SONNET, "google-vertex/global"),
        ("sol_sonnet", ranked_campaign.SOL, "azure", SONNET, "google-vertex/global"),
        ("open27b", ranked_campaign.QWEN27B, "deepinfra/fp8", ranked_campaign.DEEPSEEK_V4_PRO, "deepinfra/fp8"),
    ):
        g_batch = gtm_measure.batch_id(roster)
        _, r_models, r_routes = gtm_measure.roster_config(roster)
        all_models = [m for _ in range(80) for m in r_models]
        all_cases = [f"GTM-s{i}" for i in range(1, 81) for _ in r_models]
        caps = dict.fromkeys(r_models, ranked_campaign.GTM_WORKFLOW_CAP_MICROUSD)
        for slot in range(3):
            p.sql(
                "insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,50000)",
                (g_batch, slot),
                owner=True,
            )
        jm = claim_eval(g_batch, gtm_measure.SOURCE, all_cases, all_models, caps, r_routes, first_model)
        assert jm["slot"] == 0
        settle_eval(jm, first_route, f"gtm-{roster}-first-0")
        assert claim_eval(g_batch, gtm_measure.SOURCE, all_cases, all_models, caps, r_routes, first_model) is None
        js = claim_eval(g_batch, gtm_measure.SOURCE, all_cases, all_models, caps, r_routes, second_model)
        assert js["slot"] == 1
        settle_eval(js, second_route, f"gtm-{roster}-second-1")
        jm2 = claim_eval(g_batch, gtm_measure.SOURCE, all_cases, all_models, caps, r_routes, first_model)
        assert jm2["slot"] == 2
        settle_eval(jm2, first_route, f"gtm-{roster}-first-2", extra_turn_blocked=(roster in ("gate0", "open27b")))

    # 4. Migration 893: untuned Mini twice per campaign, the second run behind the submit checks.
    install(p, 893)
    install(p, 893)
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s", ("SN71 %",), owner=True) == 24
    checks = plan(submit_checks=True, cohort="mini_submit_checks_v1")[1]
    sc_models = [ranked_campaign.MINI] * 72
    sc_cases = [f"RP-s{i}" for i in range(1, 37) for _ in range(2)]
    sc_caps = {ranked_campaign.MINI: ranked_campaign.CAPS_MICROUSD[ranked_campaign.MINI]}
    for slot in range(3):
        p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,150000)",
              (checks, slot), owner=True)

    def claim_checks():
        return claim_eval(checks, "eb6e0f79399c87782ad12f0c1749a2e66efb9736", sc_cases, sc_models, sc_caps,
                          ranked_campaign.SUBMIT_CHECKS_ROUTES, ranked_campaign.MINI)

    control = claim_checks()
    assert (control["slot"], control["scenario_id"], control["budget_microusd"]) == (0, "RP-s1", 150_000)
    settle_eval(control, "primeintellect/flex", "checks-control-0")
    checked = claim_checks()
    assert (checked["slot"], checked["scenario_id"]) == (1, "RP-s1")
    # Both arms are Mini, so slot 2 stays shut until the checked canary has settled too.
    assert claim_checks() is None
    settle_eval(checked, "primeintellect/flex", "checks-arm-1", roster=checks, other_roster=gate0_v3)
    third = claim_checks()
    assert third["slot"] == 2
    settle_eval(third, "primeintellect/flex", "checks-control-2")

    # 5. The rosters 892 registered still claim and settle after 893.
    v3_sol = claim_eval(gate0_v3, "eb6e0f79399c87782ad12f0c1749a2e66efb9736", g0_cases, g0_models,
                        g0_caps, ranked_campaign.GATE0_ROUTES, ranked_campaign.SOL)
    assert v3_sol["slot"] == 1
    settle_eval(v3_sol, "azure", "g0-v3-sol-1")
    rss_sonnet = claim_eval(rss_batch, "eb6e0f79399c87782ad12f0c1749a2e66efb9736", g0_cases, rss_models,
                            rss_caps, ranked_campaign.RANKED_SOL_SONNET_ROUTES, SONNET)
    assert rss_sonnet["slot"] == 1
    settle_eval(rss_sonnet, "google-vertex/global", "rss-sonnet-1")
    g_batch = gtm_measure.batch_id("sol_sonnet")
    _, r_models, r_routes = gtm_measure.roster_config("sol_sonnet")
    p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,3,0,50000)",
          (g_batch,), owner=True)
    gtm_sonnet = claim_eval(g_batch, gtm_measure.SOURCE, [f"GTM-s{i}" for i in range(1, 81) for _ in r_models],
                            [m for _ in range(80) for m in r_models],
                            dict.fromkeys(r_models, ranked_campaign.GTM_WORKFLOW_CAP_MICROUSD), r_routes, SONNET)
    assert gtm_sonnet["slot"] == 3
    settle_eval(gtm_sonnet, "google-vertex/global", "gtm-sol_sonnet-second-3")

    # 6. Migration 894: Gate 0 v4 (Mini 8192 + Sol), Ranked Open-27B, and GTM Kimi+Mistral.
    install(p, 894)
    install(p, 894)
    assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id=%s", (gate0_v3,), owner=True) == 0
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s", ("SN71 %",), owner=True) == 30

    gate0_v4 = plan(gate0=True, cohort="gate0_mini_sol_v4")[1]
    for slot in range(2):
        p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,%s)",
              (gate0_v4, slot, g0_caps[g0_models[slot]]), owner=True)
    jm_v4 = claim_eval(gate0_v4, "eb6e0f79399c87782ad12f0c1749a2e66efb9736", g0_cases, g0_models,
                       g0_caps, ranked_campaign.GATE0_ROUTES, ranked_campaign.MINI)
    assert jm_v4["slot"] == 0
    settle_eval(jm_v4, "primeintellect/flex", "g0-v4-mini-0")

    ro27_batch = batch_id(open27b=True)
    ro27_models = [m for _ in range(36) for m in ranked_campaign.RANKED_OPEN27B_MODELS]
    ro27_caps = {m: ranked_campaign.CAPS_MICROUSD[m] for m in ranked_campaign.RANKED_OPEN27B_MODELS}
    for slot in range(2):
        p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,%s)",
              (ro27_batch, slot, ro27_caps[ro27_models[slot]]), owner=True)
    jr_q27 = claim_eval(ro27_batch, "eb6e0f79399c87782ad12f0c1749a2e66efb9736", g0_cases, ro27_models,
                        ro27_caps, ranked_campaign.RANKED_OPEN27B_ROUTES, ranked_campaign.QWEN27B)
    assert jr_q27["slot"] == 0
    settle_eval(jr_q27, "deepinfra/fp8", "ro27-qwen-0")

    g_km = gtm_measure.batch_id("kimi_mistral")
    _, km_models, km_routes = gtm_measure.roster_config("kimi_mistral")
    km_all_models = [m for _ in range(80) for m in km_models]
    km_all_cases = [f"GTM-s{i}" for i in range(1, 81) for _ in km_models]
    km_caps = dict.fromkeys(km_models, ranked_campaign.GTM_WORKFLOW_CAP_MICROUSD)
    for slot in range(2):
        p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,50000)",
              (g_km, slot), owner=True)
    j_kimi = claim_eval(g_km, gtm_measure.SOURCE, km_all_cases, km_all_models, km_caps, km_routes,
                        ranked_campaign.KIMI_K31_PRO)
    assert j_kimi["slot"] == 0
    settle_eval(j_kimi, "deepinfra/bf16", "gtm-km-kimi-0")
    j_mistral = claim_eval(g_km, gtm_measure.SOURCE, km_all_cases, km_all_models, km_caps, km_routes,
                           ranked_campaign.MISTRAL_LARGE_4)
    assert j_mistral["slot"] == 1
    settle_eval(j_mistral, "mistral/zdr", "gtm-km-mistral-1")

    # 7. Migration 895: Gate 0 v5, Ranked Qwen+Sol, and GTM Sol+Opus 5.5.
    install(p, 895)
    install(p, 895)
    assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id IN (%s,%s,%s)",
                 (gate0_v4, ro27_batch, checks), owner=True) == 0
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s", ("SN71 %",), owner=True) == 36

    gate0_v5 = batch_id(gate0=True)
    for slot in range(2):
        p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,%s)",
              (gate0_v5, slot, g0_caps[g0_models[slot]]), owner=True)
    jm_v5 = claim_eval(gate0_v5, "eb6e0f79399c87782ad12f0c1749a2e66efb9736", g0_cases, g0_models,
                       g0_caps, ranked_campaign.GATE0_ROUTES, ranked_campaign.MINI)
    assert jm_v5["slot"] == 0
    settle_eval(jm_v5, "primeintellect/flex", "g0-v5-mini-0")

    rqs_batch = batch_id(qwen_sol=True)
    rqs_models = [m for _ in range(36) for m in ranked_campaign.RANKED_QWEN_SOL_MODELS]
    rqs_caps = {m: ranked_campaign.CAPS_MICROUSD[m] for m in ranked_campaign.RANKED_QWEN_SOL_MODELS}
    for slot in range(2):
        p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,%s)",
              (rqs_batch, slot, rqs_caps[rqs_models[slot]]), owner=True)
    jr_qs = claim_eval(rqs_batch, "eb6e0f79399c87782ad12f0c1749a2e66efb9736", g0_cases, rqs_models,
                       rqs_caps, ranked_campaign.RANKED_QWEN_SOL_ROUTES, ranked_campaign.QWEN27B)
    assert jr_qs["slot"] == 0
    settle_eval(jr_qs, "deepinfra/fp8", "rqs-qwen-0")

    g_os = gtm_measure.batch_id("opus_sol")
    _, os_models, os_routes = gtm_measure.roster_config("opus_sol")
    os_all_models = [m for _ in range(80) for m in os_models]
    os_all_cases = [f"GTM-s{i}" for i in range(1, 81) for _ in os_models]
    os_caps = dict.fromkeys(os_models, ranked_campaign.GTM_WORKFLOW_CAP_MICROUSD)
    for slot in range(2):
        p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,50000)",
              (g_os, slot), owner=True)
    j_os_sol = claim_eval(g_os, gtm_measure.SOURCE, os_all_cases, os_all_models, os_caps, os_routes,
                          ranked_campaign.SOL)
    assert j_os_sol["slot"] == 0
    settle_eval(j_os_sol, "azure", "gtm-os-sol-0")
    j_os_opus = claim_eval(g_os, gtm_measure.SOURCE, os_all_cases, os_all_models, os_caps, os_routes,
                           ranked_campaign.OPUS)
    assert j_os_opus["slot"] == 1
    settle_eval(j_os_opus, "google-vertex/global", "gtm-os-opus-1")

    # An unbilled pre-generation OpenRouter 429 refusal counts as http_429 (3-of-10
    # circuit breaker) rather than freezing the evaluation lane on unsettled_charge.
    for slot in (2, 4):
        p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,50000)",
              (g_os, slot), owner=True)
    j_429 = claim_eval(g_os, gtm_measure.SOURCE, os_all_cases, os_all_models, os_caps, os_routes, ranked_campaign.SOL)
    assert j_429["slot"] == 2
    req_429, resp_429, boot_429 = digest("req-429"), digest("resp-429"), str(uuid4())
    env_429 = digest("lov1.ranked-evaluation-fixture")
    assert p.rpc("reserve_call", j_429["job_id"], token, "eval-0", "openrouter", req_429, 80)["status"] == "reserved"
    consume_sql = "select public.collection_consume_evaluation_request_v2(" + ",".join(["%s"] * 13) + ")"
    assert p.sql(consume_sql, (j_429["job_id"], token, "eval-0", req_429, env_429, j_429["miner_hotkey"],
                               j_429["model"], "azure", 50, boot_429, j_429["scenario_id"], None, None))["authorized"]
    doc_429 = {"boot_id": boot_429, "standing_job": j_429["job_id"], "standing_request": "eval-0",
               "provider": "openrouter", "outcome": "response", "request_sha256": req_429,
               "response_sha256": resp_429, "response_status": 429, "generation_id": "gen-429"}
    assert p.rpc("record_vault_call", j_429["job_id"], token, "eval-0", resp_429, "gen-429", None, 429,
                 Json({"signature": "12" * 64, "public_key": "02" + "4" * 64, "document": doc_429}))
    assert p.rpc("finish", j_429["job_id"], token, "failed", Json({}), None, 205)["status"] == "failed"
    sol_state = state(p, g_os, ranked_campaign.SOL)
    assert sol_state["reason"] == "wave_open" and sol_state["eligible_slots"] == [4]

    # 8. Migration 897: Ranked Mini+Qwen, GTM Nemotron+Flash, and GTM Inkling-Small+Mini.
    install(p, 896)
    install(p, 897)
    install(p, 897)
    assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id IN (%s,%s)",
                 (gate0_v5, rqs_batch), owner=True) == 0
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s", ("SN71 %",), owner=True) == 42

    rmq_batch = plan(mini_qwen=True, cohort="mini_qwen_v1")[1]
    rmq_models = [m for _ in range(36) for m in ranked_campaign.RANKED_MINI_QWEN_MODELS]
    rmq_caps = {m: ranked_campaign.CAPS_MICROUSD[m] for m in ranked_campaign.RANKED_MINI_QWEN_MODELS}
    for slot in range(2):
        p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,%s)",
              (rmq_batch, slot, rmq_caps[rmq_models[slot]]), owner=True)
    jr_mq_mini = claim_eval(rmq_batch, "eb6e0f79399c87782ad12f0c1749a2e66efb9736", g0_cases, rmq_models,
                            rmq_caps, ranked_campaign.RANKED_MINI_QWEN_ROUTES, ranked_campaign.MINI)
    assert jr_mq_mini["slot"] == 0
    settle_eval(jr_mq_mini, "primeintellect/flex", "rmq-mini-0")
    jr_mq_qwen = claim_eval(rmq_batch, "eb6e0f79399c87782ad12f0c1749a2e66efb9736", g0_cases, rmq_models,
                            rmq_caps, ranked_campaign.RANKED_MINI_QWEN_ROUTES, ranked_campaign.QWEN27B)
    assert jr_mq_qwen["slot"] == 1
    settle_eval(jr_mq_qwen, "deepinfra/fp8", "rmq-qwen-1")

    p.sql("UPDATE collection_worker_limit SET park_flash_flex=false", owner=True)
    for roster_name, m0, r0, m1, r1 in (
        ("nemotron_flash", ranked_campaign.NEMOTRON_SUPER, "deepinfra/fp4",
         ranked_campaign.DEEPSEEK_V41_FLASH, "particle-ai/us/flex"),
        ("small_mini", ranked_campaign.INKLING_SMALL, "deepinfra/fp4",
         ranked_campaign.MINI, "primeintellect/flex"),
    ):
        gb = gtm_measure.batch_id(roster_name)
        _, gm, gr = gtm_measure.roster_config(roster_name)
        g_all_models = [m for _ in range(80) for m in gm]
        g_all_cases = [f"GTM-s{i}" for i in range(1, 81) for _ in gm]
        g_caps = dict.fromkeys(gm, ranked_campaign.GTM_WORKFLOW_CAP_MICROUSD)
        for slot in range(2):
            p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,50000)",
                  (gb, slot), owner=True)
        jg0 = claim_eval(gb, gtm_measure.SOURCE, g_all_cases, g_all_models, g_caps, gr, m0)
        assert jg0["slot"] == 0
        settle_eval(jg0, r0, f"gtm-{roster_name}-0")
        jg1 = claim_eval(gb, gtm_measure.SOURCE, g_all_cases, g_all_models, g_caps, gr, m1)
        assert jg1["slot"] == 1
        settle_eval(jg1, r1, f"gtm-{roster_name}-1")

    # 9. Migration 898: 900s open-weight Ranked Prospecting (Mini+Qwen v2, Kimi+Flash, Small+Nemotron)
    # and open-weight Counterfactual ICP Fit (Qwen+Kimi, Small+Flash).
    from lab_arena import collection_icp_fit as icp_measure
    install(p, 898)
    install(p, 898)
    assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id=%s", (rmq_batch,), owner=True) == 0
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s", ("SN71 %",), owner=True) == 52

    rmq2_batch = plan(mini_qwen=True, cohort="mini_qwen_v2")[1]
    rkf1_batch = plan(kimi_flash=True, cohort="kimi_flash_v1")[1]
    rsn1_batch = plan(small_nemotron=True, cohort="small_nemotron_v1")[1]
    for rb, r_models_pair, r_routes_map, tag in (
        (rmq2_batch, ranked_campaign.RANKED_MINI_QWEN_MODELS, ranked_campaign.RANKED_MINI_QWEN_ROUTES, "rmq2"),
        (rkf1_batch, ranked_campaign.RANKED_KIMI_FLASH_MODELS, ranked_campaign.RANKED_KIMI_FLASH_ROUTES, "rkf"),
        (rsn1_batch, ranked_campaign.RANKED_SMALL_NEMOTRON_MODELS, ranked_campaign.RANKED_SMALL_NEMOTRON_ROUTES, "rsn"),
    ):
        rm = [m for _ in range(36) for m in r_models_pair]
        rc = {m: ranked_campaign.CAPS_MICROUSD[m] for m in r_models_pair}
        for slot in range(2):
            p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,%s)",
                  (rb, slot, rc[rm[slot]]), owner=True)
        j0 = claim_eval(rb, "eb6e0f79399c87782ad12f0c1749a2e66efb9736", g0_cases, rm, rc, r_routes_map, r_models_pair[0])
        assert j0["slot"] == 0
        settle_eval(j0, r_routes_map[r_models_pair[0]], f"{tag}-0")
        j1 = claim_eval(rb, "eb6e0f79399c87782ad12f0c1749a2e66efb9736", g0_cases, rm, rc, r_routes_map, r_models_pair[1])
        assert j1["slot"] == 1
        settle_eval(j1, r_routes_map[r_models_pair[1]], f"{tag}-1")

    for icp_roster in ("open_qwen_kimi", "small_flash"):
        ib = icp_measure.frontier_batch_id(icp_roster)
        _, im_pair, ir_map, icap = icp_measure.frontier_roster_config(icp_roster)
        i_all_models = [m for _ in range(48) for m in im_pair]
        i_all_cases = [f"ICP-s{i}" for i in range(1, 49) for _ in im_pair]
        i_caps = dict.fromkeys(im_pair, icap)
        for slot in range(2):
            p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,%s)",
                  (ib, slot, icap), owner=True)
        ji0 = claim_eval(ib, icp_measure.SOURCE, i_all_cases, i_all_models, i_caps, ir_map, im_pair[0])
        assert ji0["slot"] == 0
        settle_eval(ji0, ir_map[im_pair[0]], f"icp-{icp_roster}-0")
        ji1 = claim_eval(ib, icp_measure.SOURCE, i_all_cases, i_all_models, i_caps, ir_map, im_pair[1])
        assert ji1["slot"] == 1
        settle_eval(ji1, ir_map[im_pair[1]], f"icp-{icp_roster}-1")

    # 10. Migration 899: 900s Ranked Prospecting v3/v2 rosters after run_case contract + allowlist fix.
    install(p, 899)
    install(p, 899)
    assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id IN (%s,%s,%s)",
                 (rmq2_batch, rkf1_batch, rsn1_batch), owner=True) == 0
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s", ("SN71 %",), owner=True) == 58

    rmq3_batch = plan(mini_qwen=True, cohort="mini_qwen_v3")[1]
    rkf2_batch = plan(kimi_flash=True, cohort="kimi_flash_v2")[1]
    rsn2_batch = plan(small_nemotron=True, cohort="small_nemotron_v2")[1]
    for rb, r_models_pair, r_routes_map, tag in (
        (rmq3_batch, ranked_campaign.RANKED_MINI_QWEN_MODELS, ranked_campaign.RANKED_MINI_QWEN_ROUTES, "rmq3"),
        (rkf2_batch, ranked_campaign.RANKED_KIMI_FLASH_MODELS, ranked_campaign.RANKED_KIMI_FLASH_ROUTES, "rkf2"),
        (rsn2_batch, ranked_campaign.RANKED_SMALL_NEMOTRON_MODELS, ranked_campaign.RANKED_SMALL_NEMOTRON_ROUTES, "rsn2"),
    ):
        rm = [m for _ in range(36) for m in r_models_pair]
        rc = {m: ranked_campaign.CAPS_MICROUSD[m] for m in r_models_pair}
        for slot in range(2):
            p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,%s)",
                  (rb, slot, rc[rm[slot]]), owner=True)
        j0 = claim_eval(rb, "eb6e0f79399c87782ad12f0c1749a2e66efb9736", g0_cases, rm, rc, r_routes_map, r_models_pair[0])
        assert j0["slot"] == 0
        settle_eval(j0, r_routes_map[r_models_pair[0]], f"{tag}-0")
        j1 = claim_eval(rb, "eb6e0f79399c87782ad12f0c1749a2e66efb9736", g0_cases, rm, rc, r_routes_map, r_models_pair[1])
        assert j1["slot"] == 1
        settle_eval(j1, r_routes_map[r_models_pair[1]], f"{tag}-1")

    # 11. Migration 900: a fresh submit-checks roster after the 893 canary was lost before dispatch.
    for slot in range(3, 6):
        p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,150000)",
              (checks, slot), owner=True)
    install(p, 900)
    install(p, 900)
    assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id=%s", (checks,), owner=True) == 0
    assert p.sql("SELECT count(*) FROM collection_jobs WHERE batch_id=%s", (checks,), owner=True) == 3
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s", ("SN71 %",), owner=True) == 60
    checks_v2 = plan(submit_checks=True, cohort="mini_submit_checks_v2")[1]
    assert checks_v2 != checks
    for slot in range(3):
        p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,150000)",
              (checks_v2, slot), owner=True)

    def claim_checks_v2():
        return claim_eval(checks_v2, "eb6e0f79399c87782ad12f0c1749a2e66efb9736", sc_cases, sc_models, sc_caps,
                          ranked_campaign.SUBMIT_CHECKS_ROUTES, ranked_campaign.MINI)

    control = claim_checks_v2()
    assert (control["slot"], control["scenario_id"], control["budget_microusd"]) == (0, "RP-s1", 150_000)
    settle_eval(control, "primeintellect/flex", "checks-v2-control-0")
    checked = claim_checks_v2()
    assert (checked["slot"], checked["scenario_id"]) == (1, "RP-s1")
    # The same rule as 893: slot 2 stays shut until both canary arms have settled.
    assert claim_checks_v2() is None
    settle_eval(checked, "primeintellect/flex", "checks-v2-arm-1", roster=checks_v2, other_roster=gate0_v3)
    third = claim_checks_v2()
    assert third["slot"] == 2
    settle_eval(third, "primeintellect/flex", "checks-v2-control-2")

    # 12. Migration 905: fresh 900s Ranked Prospecting rosters (v4/v3/v3) after per-call timeout + gateway cutover.
    install(p, 905)
    install(p, 905)
    assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id IN (%s,%s,%s)",
                 (rmq3_batch, rkf2_batch, rsn2_batch), owner=True) == 0
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s", ("SN71 %",), owner=True) == 66

    for r_kwargs, r_models_pair, r_routes_map, tag in (
        ({"mini_qwen": True, "cohort": "mini_qwen_v4"}, ranked_campaign.RANKED_MINI_QWEN_MODELS, ranked_campaign.RANKED_MINI_QWEN_ROUTES, "rmq4"),
        ({"kimi_flash": True}, ranked_campaign.RANKED_KIMI_FLASH_MODELS, ranked_campaign.RANKED_KIMI_FLASH_ROUTES, "rkf3"),
        ({"small_nemotron": True}, ranked_campaign.RANKED_SMALL_NEMOTRON_MODELS, ranked_campaign.RANKED_SMALL_NEMOTRON_ROUTES, "rsn3"),
    ):
        rb = plan(**r_kwargs)[1]
        rm = [m for _ in range(36) for m in r_models_pair]
        rc = {m: ranked_campaign.CAPS_MICROUSD[m] for m in r_models_pair}
        for slot in range(2):
            p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,%s)",
                  (rb, slot, rc[rm[slot]]), owner=True)
        j0 = claim_eval(rb, "eb6e0f79399c87782ad12f0c1749a2e66efb9736", g0_cases, rm, rc, r_routes_map, r_models_pair[0])
        assert j0["slot"] == 0
        settle_eval(j0, r_routes_map[r_models_pair[0]], f"{tag}-0")
        j1 = claim_eval(rb, "eb6e0f79399c87782ad12f0c1749a2e66efb9736", g0_cases, rm, rc, r_routes_map, r_models_pair[1])
        assert j1["slot"] == 1
        settle_eval(j1, r_routes_map[r_models_pair[1]], f"{tag}-1")

    # 13. Migration 906: Inkling-2-Mini + GPT-6 Luna on the 80 v1 GTM cases, default and reasoning-off Mini.
    install(p, 906)
    install(p, 906)
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s", ("SN71 %",), owner=True) == 70
    gml = gtm_measure.batch_id("mini_luna")
    _, gml_models, gml_routes = gtm_measure.roster_config("mini_luna")
    assert gml_routes == {ranked_campaign.MINI: "primeintellect/flex", ranked_campaign.LUNA: "azure"}
    gml_all_models = [m for _ in range(80) for m in gml_models]
    gml_all_cases = [f"GTM-s{i}" for i in range(1, 81) for _ in gml_models]
    gml_caps = dict.fromkeys(gml_models, ranked_campaign.GTM_WORKFLOW_CAP_MICROUSD)
    for slot in range(3):
        p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,50000)",
              (gml, slot), owner=True)
    jl0 = claim_eval(gml, gtm_measure.SOURCE, gml_all_cases, gml_all_models, gml_caps, gml_routes, ranked_campaign.MINI)
    assert (jl0["slot"], jl0["scenario_id"], jl0["budget_microusd"]) == (0, "GTM-s1", 50_000)
    settle_eval(jl0, "primeintellect/flex", "gtm-mini-luna-0")
    jl1 = claim_eval(gml, gtm_measure.SOURCE, gml_all_cases, gml_all_models, gml_caps, gml_routes, ranked_campaign.LUNA)
    assert (jl1["slot"], jl1["scenario_id"]) == (1, "GTM-s1")
    settle_eval(jl1, "azure", "gtm-mini-luna-1")

    gmo = gtm_measure.batch_id("mini_off_luna")
    assert gtm_measure.roster_config("mini_off_luna")[2] == gml_routes
    for slot in range(2):
        p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,50000)",
              (gmo, slot), owner=True)
    jo0 = claim_eval(gmo, gtm_measure.SOURCE, gml_all_cases, gml_all_models, gml_caps, gml_routes, ranked_campaign.MINI)
    assert (jo0["batch_id"], jo0["slot"]) == (gmo, 0)
    # Mini's reasoning-off request is bound to this batch by the gateway (v1); the job-row path (v2) refuses it,
    # and so does v1 named with the default-reasoning roster.
    settle_eval(jo0, "primeintellect/flex", "gtm-mini-off-luna-0", roster=gmo, other_roster=gml, plain_refused=True)
    jo1 = claim_eval(gmo, gtm_measure.SOURCE, gml_all_cases, gml_all_models, gml_caps, gml_routes, ranked_campaign.LUNA)
    assert (jo1["batch_id"], jo1["slot"]) == (gmo, 1)
    settle_eval(jo1, "azure", "gtm-mini-off-luna-1")

    # 14. Migration 908: 900s submit_checks_v3 and 2400s mini_qwen_v5 rosters.
    rmq4_batch = plan(mini_qwen=True, cohort="mini_qwen_v4")[1]
    install(p, 908)
    install(p, 908)
    assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id IN (%s,%s)",
                 (checks_v2, rmq4_batch), owner=True) == 0
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s", ("SN71 %",), owner=True) == 74
    checks_v3 = batch_id(submit_checks=True)
    for slot in range(2):
        p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,150000)",
              (checks_v3, slot), owner=True)
    c3_0 = claim_eval(checks_v3, "eb6e0f79399c87782ad12f0c1749a2e66efb9736", sc_cases, sc_models, sc_caps,
                      ranked_campaign.SUBMIT_CHECKS_ROUTES, ranked_campaign.MINI)
    assert c3_0["slot"] == 0
    settle_eval(c3_0, "primeintellect/flex", "checks-v3-control-0")
    c3_1 = claim_eval(checks_v3, "eb6e0f79399c87782ad12f0c1749a2e66efb9736", sc_cases, sc_models, sc_caps,
                      ranked_campaign.SUBMIT_CHECKS_ROUTES, ranked_campaign.MINI)
    assert c3_1["slot"] == 1
    settle_eval(c3_1, "primeintellect/flex", "checks-v3-arm-1", roster=checks_v3, other_roster=gate0_v3)

    rmq5_batch = batch_id(mini_qwen=True)
    rmq5_models = [m for _ in range(36) for m in ranked_campaign.RANKED_MINI_QWEN_MODELS]
    rmq5_caps = {m: ranked_campaign.CAPS_MICROUSD[m] for m in ranked_campaign.RANKED_MINI_QWEN_MODELS}
    for slot in range(2):
        p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,%s)",
              (rmq5_batch, slot, rmq5_caps[rmq5_models[slot]]), owner=True)
    q5_0 = claim_eval(rmq5_batch, "eb6e0f79399c87782ad12f0c1749a2e66efb9736", g0_cases, rmq5_models, rmq5_caps,
                      ranked_campaign.RANKED_MINI_QWEN_ROUTES, ranked_campaign.MINI)
    assert q5_0["slot"] == 0
    settle_eval(q5_0, "primeintellect/flex", "rmq5-0")
    q5_1 = claim_eval(rmq5_batch, "eb6e0f79399c87782ad12f0c1749a2e66efb9736", g0_cases, rmq5_models, rmq5_caps,
                      ranked_campaign.RANKED_MINI_QWEN_ROUTES, ranked_campaign.QWEN27B)
    assert q5_1["slot"] == 1
    settle_eval(q5_1, "deepinfra/fp8", "rmq5-1")

    # 15. Migration 909: ICP Mini+Luna, Ranked Mini+Luna (900s), and Qwen3.8-27B submit checks (2400s).
    install(p, 909)
    install(p, 909)
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s", ("SN71 %",), owner=True) == 80

    iml_batch = icp_measure.frontier_batch_id("mini_luna")
    _, iml_pair, iml_map, iml_cap = icp_measure.frontier_roster_config("mini_luna")
    iml_all_models = [m for _ in range(48) for m in iml_pair]
    iml_all_cases = [f"ICP-s{i}" for i in range(1, 49) for _ in iml_pair]
    iml_caps = dict.fromkeys(iml_pair, iml_cap)
    for slot in range(2):
        p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,%s)",
              (iml_batch, slot, iml_cap), owner=True)
    iml_0 = claim_eval(iml_batch, icp_measure.SOURCE, iml_all_cases, iml_all_models, iml_caps, iml_map, ranked_campaign.MINI)
    assert iml_0["slot"] == 0
    settle_eval(iml_0, "primeintellect/flex", "icp-mini-luna-0")
    iml_1 = claim_eval(iml_batch, icp_measure.SOURCE, iml_all_cases, iml_all_models, iml_caps, iml_map, ranked_campaign.LUNA)
    assert iml_1["slot"] == 1
    settle_eval(iml_1, "azure", "icp-mini-luna-1")

    rml_batch = batch_id(mini_luna=True)
    rml_models = [m for _ in range(36) for m in ranked_campaign.RANKED_MINI_LUNA_MODELS]
    rml_caps = {m: ranked_campaign.CAPS_MICROUSD[m] for m in ranked_campaign.RANKED_MINI_LUNA_MODELS}
    for slot in range(2):
        p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,%s)",
              (rml_batch, slot, rml_caps[rml_models[slot]]), owner=True)
    rml_0 = claim_eval(rml_batch, "eb6e0f79399c87782ad12f0c1749a2e66efb9736", g0_cases, rml_models, rml_caps,
                       ranked_campaign.RANKED_MINI_LUNA_ROUTES, ranked_campaign.MINI)
    assert rml_0["slot"] == 0
    settle_eval(rml_0, "primeintellect/flex", "ranked-mini-luna-0")
    rml_1 = claim_eval(rml_batch, "eb6e0f79399c87782ad12f0c1749a2e66efb9736", g0_cases, rml_models, rml_caps,
                       ranked_campaign.RANKED_MINI_LUNA_ROUTES, ranked_campaign.LUNA)
    assert rml_1["slot"] == 1
    settle_eval(rml_1, "azure", "ranked-mini-luna-1")

    qsc_batch = batch_id(qwen_submit_checks=True)
    qsc_models = [ranked_campaign.QWEN27B] * 72
    qsc_caps = {ranked_campaign.QWEN27B: ranked_campaign.CAPS_MICROUSD[ranked_campaign.QWEN27B]}
    for slot in range(2):
        p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,1000000)",
              (qsc_batch, slot), owner=True)
    qsc_0 = claim_eval(qsc_batch, "eb6e0f79399c87782ad12f0c1749a2e66efb9736", sc_cases, qsc_models, qsc_caps,
                       ranked_campaign.QWEN_SUBMIT_CHECKS_ROUTES, ranked_campaign.QWEN27B)
    assert qsc_0["slot"] == 0
    settle_eval(qsc_0, "deepinfra/fp8", "qwen-checks-control-0")
    qsc_1 = claim_eval(qsc_batch, "eb6e0f79399c87782ad12f0c1749a2e66efb9736", sc_cases, qsc_models, qsc_caps,
                       ranked_campaign.QWEN_SUBMIT_CHECKS_ROUTES, ranked_campaign.QWEN27B)
    assert qsc_1["slot"] == 1
    settle_eval(qsc_1, "deepinfra/fp8", "qwen-checks-arm-1", roster=qsc_batch, other_roster=rmq5_batch)

    # 16. Migration 910: the P-panel price check, Sonnet 5.5 on even slots and untuned Mini on odd slots,
    # one Poet unit per pair. Both arms claim, pass the v2 consume check and settle on a native lease.
    from lab_arena import collection_p_panel_spec, p_panel_campaign, p_panel_cases
    install(p, 910)
    install(p, 910)
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s", ("SN71 %",), owner=True) == 82
    _, pp_batch, pp_slots = collection_p_panel_spec.plan("price_check")
    pp_cases = [slot[2] for slot in pp_slots]
    pp_models = [slot[3] for slot in pp_slots]
    pp_caps = dict(p_panel_campaign.CAPS_MICROUSD)
    for slot in range(2):
        p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,%s)",
              (pp_batch, slot, pp_caps[pp_models[slot]]), owner=True)
    pp_0 = claim_eval(pp_batch, p_panel_cases.HARNESS_COMMIT, pp_cases, pp_models, pp_caps, p_panel_campaign.ROUTES,
                      ranked_campaign.SONNET)
    assert (pp_0["slot"], pp_0["scenario_id"], pp_0["budget_microusd"]) == (0, pp_cases[0], 3_890_000)
    settle_eval(pp_0, "google-vertex/global", "p-panel-sonnet-0")
    pp_1 = claim_eval(pp_batch, p_panel_cases.HARNESS_COMMIT, pp_cases, pp_models, pp_caps, p_panel_campaign.ROUTES,
                      ranked_campaign.MINI)
    assert (pp_1["slot"], pp_1["scenario_id"], pp_1["budget_microusd"]) == (1, pp_cases[1], 150_000)
    settle_eval(pp_1, "primeintellect/flex", "p-panel-mini-1")

    # 17. Migration 911: six single-model email RL rosters (600 anchor or 200 closed-eval briefs each).
    from lab_arena import collection_email_rl as email_rl
    install(p, 911)
    install(p, 911)
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s", ("SN71 %",), owner=True) == 94
    for cell in ("mini", "kimi", "mistral", "flash", "luna", "sol"):
        er_batch = email_rl.batch_id(cell)
        er_model = email_rl.CELLS[cell][2]
        er_routes = email_rl.routes(cell)
        er_cases = [email_rl.scenario_for(b) for b in email_rl.slot_briefs(cell)]
        er_models = [er_model] * len(er_cases)
        er_caps = {er_model: email_rl.CAP_MICROUSD}
        for slot in range(3):
            p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,50000)",
                  (er_batch, slot), owner=True)

        def claim_email():
            return claim_eval(er_batch, email_rl.SOURCE, er_cases, er_models, er_caps, er_routes, er_model)

        if cell == "sol":
            # Verify the earlier 429 created a real hold on this exact route.
            # Its 30 seconds can elapse across migrations, so renew it for the denial check.
            assert p.sql(
                "SELECT h.unavailable_until >= h.observed_at + interval '30 seconds' "
                "FROM collection_jobs j JOIN collection_governed_jobs g USING(job_id) "
                "JOIN collection_call_receipts r USING(job_id) "
                "JOIN collection_route_backoff h ON (h.model,h.route)=(g.model,g.route) "
                "WHERE j.job_id=%s AND r.request_id='eval-0' AND r.http_status=429 AND r.cost_microusd IS NULL "
                "AND (h.model,h.route)=(%s,%s) AND h.observed_at BETWEEN j.created_at AND j.finished_at",
                (j_429["job_id"], er_model, er_routes[er_model]), owner=True,
            )
            p.rpc("route_backoff", er_model, er_routes[er_model], 300)
            assert claim_email() is None
            p.sql("UPDATE collection_route_backoff SET unavailable_until=clock_timestamp()-interval '1 hour' "
                  "WHERE model=%s AND route=%s", (er_model, er_routes[er_model]), owner=True)
        e0 = claim_email()
        assert (e0["slot"], e0["scenario_id"], e0["budget_microusd"]) == (0, er_cases[0], 50_000)
        settle_eval(e0, er_routes[er_model], f"email-{cell}-0")
        e1 = claim_email()
        assert (e1["slot"], e1["scenario_id"]) == (1, er_cases[1])
        # Slot 2 stays shut until both canary slots of the cell settle.
        assert claim_email() is None
        settle_eval(e1, er_routes[er_model], f"email-{cell}-1")
        e2 = claim_email()
        assert (e2["slot"], e2["scenario_id"]) == (2, er_cases[2])
        # Single-turn: a second request on the same job is refused.
        settle_eval(e2, er_routes[er_model], f"email-{cell}-2", extra_turn_blocked=True)
        # Close the job so the next cell is not held by the live running-job cap.
        assert p.rpc("finish", e2["job_id"], token, "failed", Json({}), None, 205)["status"] == "failed"

    # Migration 931 patches the grant map installed by 920. Use the same
    # predecessor as the production hint projection verified in 978.
    install(p, 920)

    # 18. Migration 922: the P-panel remainder, 760 more units on the same arms. The 1,520-slot
    # roster stays multi-turn: Sonnet's second request is authorized. Both canary arms settle.
    install(p, 922)
    install(p, 922)
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s", ("SN71 %",), owner=True) == 96
    _, pr_batch, pr_slots = collection_p_panel_spec.plan("remainder")
    assert len(pr_slots) == 1520
    pr_cases = [slot[2] for slot in pr_slots]
    pr_models = [slot[3] for slot in pr_slots]
    for slot in range(2):
        p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,%s)",
              (pr_batch, slot, pp_caps[pr_models[slot]]), owner=True)
    pr_0 = claim_eval(pr_batch, p_panel_cases.HARNESS_COMMIT, pr_cases, pr_models, pp_caps, p_panel_campaign.ROUTES,
                      ranked_campaign.SONNET)
    assert (pr_0["slot"], pr_0["scenario_id"], pr_0["budget_microusd"]) == (0, pr_cases[0], 3_890_000)
    settle_eval(pr_0, "google-vertex/global", "p-panel-remainder-sonnet-0", extra_turn_allowed=True)
    pr_1 = claim_eval(pr_batch, p_panel_cases.HARNESS_COMMIT, pr_cases, pr_models, pp_caps, p_panel_campaign.ROUTES,
                      ranked_campaign.MINI)
    assert (pr_1["slot"], pr_1["scenario_id"], pr_1["budget_microusd"]) == (1, pr_cases[1], 150_000)
    settle_eval(pr_1, "primeintellect/flex", "p-panel-remainder-mini-1")

    # 19. Migration 923: reasoning-off Kimi and Mistral rosters on the same anchor briefs. The
    # gateway binds each request to the roster it names through v1; the job-row v2 path and the
    # 911 roster of the same model both refuse these jobs.
    install(p, 923)
    install(p, 923)
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s", ("SN71 %",), owner=True) == 100

    def refuse_eval(job, route, label, roster, http_status, cost):
        """The named roster authorizes the call; OpenRouter answers with an error and no reply."""
        req_hash, resp_hash, boot = digest("req-" + label), digest("resp-" + label), str(uuid4())
        assert p.rpc("reserve_call", job["job_id"], token, "eval-0", "openrouter", req_hash, 80)["status"] == "reserved"
        named = "select public.collection_consume_evaluation_request_v1(" + ",".join(["%s"] * 14) + ")"
        assert p.sql(named, (job["job_id"], token, "eval-0", req_hash, digest("lov1.ranked-evaluation-fixture"),
                             job["miner_hotkey"], job["model"], route, 50, boot, roster, job["scenario_id"],
                             None, None))["authorized"]
        doc = {"boot_id": boot, "standing_job": job["job_id"], "standing_request": "eval-0",
               "provider": "openrouter", "outcome": "response", "request_sha256": req_hash,
               "response_sha256": resp_hash, "response_status": http_status, "generation_id": "gen-" + label}
        assert p.rpc("record_vault_call", job["job_id"], token, "eval-0", resp_hash, "gen-" + label, cost, http_status,
                     Json({"signature": "12" * 64, "public_key": "02" + "4" * 64, "document": doc}))
        assert p.rpc("finish", job["job_id"], token, "failed", Json({}), None, 205)["status"] == "failed"
        p.sql("UPDATE collection_route_backoff SET unavailable_until=clock_timestamp()-interval '1 hour' "
              "WHERE model=%s AND route=%s", (job["model"], route), owner=True)

    # Slot 0 of each reasoning-off roster fails as it did in production on 2026-12-11: Kimi's
    # with an unbilled OpenRouter 429, Mistral's with a settled HTTP 400. Slot 1 passes in
    # full. A live slot never runs twice, so before 926 both remainders stay shut.
    held = {}
    for cell, old, refusal in (("kimi_off", "kimi", (429, None)), ("mistral_off", "mistral", (400, 0))):
        er_batch = email_rl.batch_id(cell)
        er_model = email_rl.CELLS[cell][2]
        er_routes = email_rl.routes(cell)
        er_cases = [email_rl.scenario_for(b) for b in email_rl.slot_briefs(cell)]
        er_models = [er_model] * len(er_cases)
        er_caps = {er_model: email_rl.CAP_MICROUSD}
        for slot in range(3):
            p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,50000)",
                  (er_batch, slot), owner=True)

        def claim_off(er_batch=er_batch, er_cases=er_cases, er_models=er_models, er_caps=er_caps,
                      er_routes=er_routes, er_model=er_model):
            return claim_eval(er_batch, email_rl.SOURCE, er_cases, er_models, er_caps, er_routes, er_model)

        e0 = claim_off()
        assert (e0["slot"], e0["scenario_id"], e0["budget_microusd"]) == (0, er_cases[0], 50_000)
        refuse_eval(e0, er_routes[er_model], f"email-{cell}-0", er_batch, *refusal)
        e1 = claim_off()
        assert (e1["slot"], e1["scenario_id"]) == (1, er_cases[1])
        assert claim_off() is None
        settle_eval(e1, er_routes[er_model], f"email-{cell}-1", roster=er_batch,
                    other_roster=email_rl.batch_id(old), plain_refused=True)
        assert claim_off() is None
        assert state(p, er_batch, er_model)["reason"] == "required_canary"
        held[cell] = (claim_off, er_batch, er_cases, e0["job_id"])

    # 20. Migration 926: one canary slot may be an unbilled OpenRouter 403/429 refusal when the
    # other passed in full. Kimi's remainder opens; Mistral's HTTP 400 still holds its roster.
    install(p, 926)
    install(p, 926)
    canary_sql = "select public.collection_evaluation_canary_complete_v1(%s)"
    claim_kimi, kimi_batch, kimi_cases, kimi_refused = held["kimi_off"]
    claim_mistral, mistral_batch, _, _ = held["mistral_off"]
    assert p.sql(canary_sql, (kimi_batch,), owner=True) is True
    assert p.sql(canary_sql, (mistral_batch,), owner=True) is False

    def complete_if(change):
        """Kimi's canary completeness after a fixture change that is rolled back. Ledger
        triggers are off only while the change is written, so the probe reads raw rows."""
        with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
            cur.execute("SET LOCAL session_replication_role=replica")
            cur.execute(change)
            cur.execute("SET LOCAL session_replication_role=origin")
            cur.execute(canary_sql, (kimi_batch,))
            result = cur.fetchone()[0]
            conn.rollback()
        return result

    refused_receipt = "UPDATE collection_call_receipts SET cost_microusd=%s WHERE job_id='" + kimi_refused + "'"
    # Whatever the refusal settles at after a day must be zero to count; a charge never counts.
    assert complete_if(refused_receipt % 0)
    assert not complete_if(refused_receipt % 1)
    assert not complete_if("UPDATE collection_call_receipts SET http_status=400 WHERE job_id='" + kimi_refused + "'")
    assert not complete_if("UPDATE collection_call_receipts SET http_status=200 WHERE job_id='" + kimi_refused + "'")
    # Two refused canary slots, or a refusal whose model never passed a canary, never count.
    passed_slot = "(SELECT job_id FROM collection_jobs WHERE batch_id='" + kimi_batch + "' AND slot=1)"
    assert not complete_if("UPDATE collection_jobs SET status='failed',artifact_sha256=NULL,price_microusd=0,"
                           "accepted_epoch=NULL,quality='{}' "
                           "WHERE job_id=" + passed_slot + "; UPDATE collection_call_receipts SET http_status=429,"
                           "cost_microusd=NULL WHERE job_id=" + passed_slot)
    assert not complete_if("ALTER TABLE collection_jobs DROP CONSTRAINT collection_synthetic_key_scope; "
                           "UPDATE collection_batches SET models=jsonb_set(models,'{1}','\"other/model\"') "
                           "WHERE batch_id='" + kimi_batch + "'; UPDATE collection_jobs SET model='other/model' "
                           "WHERE job_id=" + passed_slot)
    assert claim_mistral() is None
    e2 = claim_kimi()
    assert (e2["slot"], e2["scenario_id"]) == (2, kimi_cases[2])
    assert p.rpc("finish", e2["job_id"], token, "failed", Json({}), None, 205)["status"] == "failed"
    # Every roster whose two canary slots passed in full is still complete.
    for cell in ("mini", "kimi", "mistral", "flash", "luna", "sol"):
        assert p.sql(canary_sql, (email_rl.batch_id(cell),), owner=True) is True
    assert p.sql(canary_sql, (pr_batch,), owner=True) is True

    # 21. Migration 928: a low-reasoning Mistral roster for the same GLM-5.3 Poet cell. Its
    # requests bind to it through v1; the job-row v2 path and the held 923 roster refuse them.
    install(p, 928)
    install(p, 928)
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s", ("SN71 %",), owner=True) == 102
    ml_batch = email_rl.batch_id("mistral_low")
    ml_model = email_rl.CELLS["mistral_low"][2]
    ml_routes = email_rl.routes("mistral_low")
    ml_cases = [email_rl.scenario_for(b) for b in email_rl.slot_briefs("mistral_low")]
    for slot in range(3):
        p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,50000)",
              (ml_batch, slot), owner=True)

    def claim_low():
        return claim_eval(ml_batch, email_rl.SOURCE, ml_cases, [ml_model] * len(ml_cases),
                          {ml_model: email_rl.CAP_MICROUSD}, ml_routes, ml_model)

    m0 = claim_low()
    assert (m0["slot"], m0["scenario_id"], m0["budget_microusd"]) == (0, ml_cases[0], 50_000)
    settle_eval(m0, ml_routes[ml_model], "email-mistral_low-0", roster=ml_batch, other_roster=mistral_batch,
                plain_refused=True)
    m1 = claim_low()
    assert (m1["slot"], m1["scenario_id"]) == (1, ml_cases[1])
    assert claim_low() is None
    settle_eval(m1, ml_routes[ml_model], "email-mistral_low-1", roster=ml_batch, other_roster=mistral_batch,
                plain_refused=True)
    m2 = claim_low()
    assert (m2["slot"], m2["scenario_id"]) == (2, ml_cases[2])
    assert p.rpc("finish", m2["job_id"], token, "failed", Json({}), None, 205)["status"] == "failed"
    assert claim_mistral() is None

    # 22. Migration 929: the open-teacher ceiling read price check. Three two-arm rosters run the six
    # open teachers on the units of step 16. Only the canary receipts (slots 0 and 1) are approved:
    # every arm claims, passes the job-row consume check on its own route and settles. A roster's
    # other 78 slots stay unapproved, so they cannot be selected even after both canaries pass;
    # opening them takes a later migration sized from the canaries' settled costs.
    from scripts.collection_p_panel import preview
    install(p, 929)
    install(p, 929)
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s", ("SN71 %",), owner=True) == 105
    assert p.sql("SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) FROM arena_ops.approved_scopes "
                 "WHERE enabled AND purpose LIKE %s", ("SN71 P-panel open-teacher ceiling price check %",),
                 owner=True) == [3, 6, 8_000_000]

    def prioritize(stage, scope, apply):
        """The receipt bytes `scripts/collection_p_panel.py plan --receipt` writes, through the operator's function."""
        receipt = json.dumps(preview(stage, scope)[0], indent=2, sort_keys=True) + "\n"
        return p.sql("SELECT arena_ops.prioritize_registered_draws(%s,%s)", (receipt, apply), owner=True)

    teacher_canaries = {}
    for pair, (even, odd) in p_panel_campaign.TEACHER_PAIRS.items():
        stage = f"{pair}_price_check"
        _, ot_batch, ot_slots = collection_p_panel_spec.plan(stage)
        ot_cases = [slot[2] for slot in ot_slots]
        ot_models = [slot[3] for slot in ot_slots]
        ot_routes = {model: ranked_campaign.ALL_ROUTES[model] for model in (even, odd)}
        ot_caps = {model: ranked_campaign.CAPS_MICROUSD[model] for model in (even, odd)}
        assert ot_cases == pp_cases and ot_models == [even, odd] * 40 and ot_batch != pp_batch
        assert ot_routes in ranked_campaign.EVALUATION_ROUTE_SETS

        def claim_teacher(model, ot_batch=ot_batch, ot_cases=ot_cases, ot_models=ot_models, ot_caps=ot_caps,
                          ot_routes=ot_routes):
            return claim_eval(ot_batch, p_panel_cases.HARNESS_COMMIT, ot_cases, ot_models, ot_caps, ot_routes, model)

        # Nothing is selected until an approved receipt is applied, so nothing can be claimed.
        assert claim_teacher(even) is None and claim_teacher(odd) is None
        if pair == "nemotron_flash":
            # While Flash on flex is parked, its canary slot is held and only Nemotron's would be added.
            p.sql("UPDATE collection_worker_limit SET park_flash_flex=true", owner=True)
            assert prioritize(stage, "canary", False)["action_counts"] == {"add": 1, "provider_hold": 1}
            p.sql("UPDATE collection_worker_limit SET park_flash_flex=false", owner=True)
        # The remainder receipt (slots 2 to 79) is not approved, so it selects nothing.
        rest_digest = preview(stage, "remainder")[1]["scope_sha256"]
        assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=%s",
                     (rest_digest,), owner=True) == 0
        with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
            prioritize(stage, "remainder", True)
        canary = prioritize(stage, "canary", True)
        assert (canary["applied"], canary["slot_count"], canary["action_counts"]) == (True, 2, {"add": 2})
        assert p.sql("SELECT jsonb_build_array(count(*),sum(draw_cap)) FROM collection_selected_slots WHERE batch_id=%s",
                     (ot_batch,), owner=True) == [2, sum(ot_caps.values())]
        t0 = claim_teacher(even)
        assert (t0["slot"], t0["scenario_id"], t0["model"], t0["budget_microusd"]) == (0, pp_cases[0], even, ot_caps[even])
        # Multi-turn like the gap read: the second request, chained on the first receipt, is authorized.
        settle_eval(t0, ot_routes[even], f"open-teacher-{pair}-0", extra_turn_allowed=True)
        # Slot 2 is not selected, and the even arm's next claim waits for the odd canary.
        assert claim_teacher(even) is None
        assert p.sql(canary_sql, (ot_batch,), owner=True) is False
        t1 = claim_teacher(odd)
        assert (t1["slot"], t1["scenario_id"], t1["model"], t1["budget_microusd"]) == (1, pp_cases[1], odd, ot_caps[odd])
        # The job row binds its own arm, route and unit: the pair's other arm, a gap-read arm, a route
        # outside the roster and another unit are each refused before the leased request is authorized.
        sonnet_route = p_panel_campaign.ROUTES[ranked_campaign.SONNET]
        assert sonnet_route not in ot_routes.values() and pp_cases[2] != t1["scenario_id"]
        settle_eval(t1, ot_routes[odd], f"open-teacher-{pair}-1", refused=[
            (even, ot_routes[even], t1["scenario_id"]), (ranked_campaign.SONNET, sonnet_route, t1["scenario_id"]),
            (odd, sonnet_route, t1["scenario_id"]), (odd, ot_routes[odd], pp_cases[2])])
        assert p.sql(canary_sql, (ot_batch,), owner=True) is True
        # Both canaries settled accepted, yet slot 2 still cannot be selected or claimed: its
        # receipt stays unapproved until a later migration approves it.
        with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
            prioritize(stage, "remainder", True)
        assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id=%s AND slot>=2",
                     (ot_batch,), owner=True) == 0
        assert claim_teacher(even) is None and claim_teacher(odd) is None
        teacher_canaries[pair] = t0["job_id"]
    # The gap-read rosters keep their own canary state and batches.
    assert p.sql(canary_sql, (pp_batch,), owner=True) is True and p.sql(canary_sql, (pr_batch,), owner=True) is True

    # No remainder slot of the open-teacher read can be claimed or paid. Migration 929 registers none
    # of the three 1,520-slot rosters: opening one takes a later migration that adds its roster, batch,
    # job scope and approved receipts. Until then every layer refuses it on its own.
    for pair, (even, odd) in p_panel_campaign.TEACHER_PAIRS.items():
        stage = f"{pair}_remainder"
        _, rest_batch, rest_slots = collection_p_panel_spec.plan(stage)
        rest_cases = [slot[2] for slot in rest_slots]
        rest_models = [slot[3] for slot in rest_slots]
        rest_routes = {model: ranked_campaign.ALL_ROUTES[model] for model in (even, odd)}
        rest_caps = {model: ranked_campaign.CAPS_MICROUSD[model] for model in (even, odd)}
        assert len(rest_slots) == 1520 and rest_cases == pr_cases and not set(rest_cases) & set(pp_cases)

        def unregistered(rest_batch=rest_batch):
            return p.sql(
                "SELECT (SELECT count(*) FROM collection_evaluation_rosters WHERE batch_id=%(b)s)"
                " + (SELECT count(*) FROM collection_batches WHERE batch_id=%(b)s)"
                " + (SELECT count(*) FROM collection_jobs WHERE batch_id=%(b)s)"
                " + (SELECT count(*) FROM pg_proc WHERE strpos(prosrc,%(b)s)>0)"
                " + (SELECT count(*) FROM pg_constraint WHERE strpos(pg_get_constraintdef(oid),%(b)s)>0)",
                {"b": rest_batch}, owner=True) == 0

        assert unregistered()
        # 1. No receipt for it is approved, so the operator's function selects none of its slots.
        for scope in ("canary", "remainder", None):
            assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=%s",
                         (preview(stage, scope)[1]["scope_sha256"],), owner=True) == 0
            with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
                prioritize(stage, scope, True)
        assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id=%s", (rest_batch,), owner=True) == 0
        # 2. Even with its slots selected by hand, a claim opens no job and registers no batch.
        for slot in range(2):
            p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,%s)",
                  (rest_batch, slot, rest_caps[rest_models[slot]]), owner=True)
        for model in (even, odd, None):
            assert claim_eval(rest_batch, p_panel_cases.HARNESS_COMMIT, rest_cases, rest_models, rest_caps,
                              rest_routes, model) == {"error": "collection_synthetic_scope_required"}
        p.sql("DELETE FROM collection_selected_slots WHERE batch_id=%s", (rest_batch,), owner=True)
        assert unregistered()
        # 3. With every trigger off, the job table itself still refuses a row of that batch, and
        # without a job row no request can be reserved, authorized, billed or rewarded.
        with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
            cur.execute("SET LOCAL session_replication_role=replica")
            cur.execute("UPDATE collection_jobs SET slot=slot WHERE job_id=%s", (teacher_canaries[pair],))
            assert cur.rowcount == 1
            with pytest.raises(pg_errors.CheckViolation, match="collection_synthetic_key_scope"):
                cur.execute("UPDATE collection_jobs SET batch_id=%s WHERE job_id=%s", (rest_batch, teacher_canaries[pair]))
            conn.rollback()
        assert unregistered()

    # 23. Migration 931 approves each teacher roster's remainder receipt (slots 2 to 79) with every slot
    # capped at 150,000 micro-USD. The operator's function now selects those 78 slots at that cap, and
    # each arm's next claim is the unit after the canary, written, reserved and billed within 0.15 USD.
    # The whole-stage receipt, a full-cap remainder and the 760-unit stages stay closed.
    # Production never applied 872. Give the claim production's shape first: drop 872's correction-pair
    # draw-cap check, so 931 patches the claim's single generator draw-cap check, as it must there.
    pair_check = ("\n IF training_pair.teacher IS NOT NULL AND NOT EXISTS (\n"
                  "   SELECT FROM public.collection_selected_slots s WHERE s.batch_id=p_batch AND s.slot=n\n"
                  "     AND s.draw_cap=(p_budgets->>generator)::bigint\n"
                  " ) THEN RETURN NULL; END IF;")
    claim_sig = ("public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,"
                 "text,text,bigint,jsonb)")
    claim_body = p.sql("SELECT pg_get_functiondef(%s::regprocedure)", (claim_sig,), owner=True)
    assert claim_body.count(pair_check) == 1 and claim_body.count("draw_cap=(p_budgets->>generator)::bigint") == 2
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
        cur.execute("SET ROLE rate_test_migrator")
        cur.execute(claim_body.replace(pair_check, ""))
        conn.commit()
    assert p.sql("SELECT pg_get_functiondef(%s::regprocedure)", (claim_sig,), owner=True).count(
        "draw_cap=(p_budgets->>generator)::bigint") == 1
    install(p, 931)
    install(p, 931)
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s", ("SN71 %",), owner=True) == 108
    assert p.sql("SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) FROM arena_ops.approved_scopes "
                 "WHERE enabled AND purpose LIKE %s", ("SN71 P-panel open-teacher ceiling price check %",),
                 owner=True) == [6, 240, 8_000_000 + 35_100_000]
    assert p.sql("SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) FROM arena_ops.approved_scopes "
                 "WHERE enabled AND purpose LIKE %s", ("SN71 P-panel open-teacher ceiling price check % remainder %",),
                 owner=True) == [3, 234, 35_100_000]
    # Rank floors read the slot cap too, and the claim and lower-rank hint still pin their current source.
    assert p.sql("SELECT jsonb_build_array(strpos(g.prosrc,'arena_ops.slot_cap_override_v1')>0,"
                 " strpos(c.prosrc,d.digest)>0, strpos(h.prosrc,d.digest)>0) FROM pg_proc g"
                 " CROSS JOIN LATERAL (SELECT encode(sha256(convert_to(g.prosrc,'UTF8')),'hex') digest) d"
                 " JOIN pg_proc c ON c.oid='public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,"
                 "jsonb,jsonb,text,text,bigint,jsonb)'::regprocedure"
                 " JOIN pg_proc h ON h.oid='public.collection_hint_lower_ranks_closed_v1()'::regprocedure"
                 " WHERE g.oid='public.collection_phase_grant_map_v1(text)'::regprocedure", owner=True) == [True, True, True]
    for pair, (even, odd) in p_panel_campaign.TEACHER_PAIRS.items():
        stage = f"{pair}_price_check"
        _, ot_batch, ot_slots = collection_p_panel_spec.plan(stage)
        ot_cases = [slot[2] for slot in ot_slots]
        ot_models = [slot[3] for slot in ot_slots]
        ot_routes = {model: ranked_campaign.ALL_ROUTES[model] for model in (even, odd)}
        ot_caps = {model: ranked_campaign.CAPS_MICROUSD[model] for model in (even, odd)}
        # The full-cap remainder receipt no longer matches the registered slots: every slot mismatches.
        full_cap = dict(preview(stage, "remainder")[0])
        full_cap["slots"] = [row[:5] + [ot_caps[row[3]]] for row in full_cap["slots"]]
        assert p.sql("SELECT jsonb_object_agg(action,n) FROM (SELECT action,count(*) n FROM "
                     "arena_ops.classify_registered_draws(%s) GROUP BY action) c", (Json(full_cap),),
                     owner=True) == {"identity_mismatch": 78}
        rest = prioritize(stage, "remainder", True)
        assert (rest["applied"], rest["slot_count"], rest["action_counts"]) == (True, 78, {"add": 78})
        assert p.sql("SELECT jsonb_build_array(count(*),sum(draw_cap),count(*) FILTER (WHERE slot>=2 AND draw_cap=150000)) "
                     "FROM collection_selected_slots WHERE batch_id=%s",
                     (ot_batch,), owner=True) == [80, sum(ot_caps.values()) + 78 * 150_000, 78]
        for slot, model in ((2, even), (3, odd)):
            job = claim_eval(ot_batch, p_panel_cases.HARNESS_COMMIT, ot_cases, ot_models, ot_caps, ot_routes, model)
            assert job is not None, (pair, slot, model)
            assert (job["slot"], job["scenario_id"], job["model"], job["budget_microusd"]) == (
                slot, ot_cases[slot], model, 150_000)
            # No reservation past the slot's 0.15 USD is accepted though the key has room for it, and the
            # job row cannot be raised to the model cap even with every trigger off.
            assert p.sql("SELECT public.collection_clipped_signed_room_v1(%s,%s,%s)",
                         (job["openrouter_key_id"], 150_001, job["job_id"]), owner=True) >= 150_001
            assert p.rpc("reserve_call", job["job_id"], token, "eval-0", "openrouter", digest(f"cap-{pair}-{slot}"),
                         150_001)["status"] == "budget_exhausted"
            with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
                cur.execute("SET LOCAL session_replication_role=replica")
                with pytest.raises(pg_errors.CheckViolation, match="collection_synthetic_key_scope"):
                    cur.execute("UPDATE collection_jobs SET budget_microusd=%s WHERE job_id=%s",
                                (ot_caps[model], job["job_id"]))
                conn.rollback()
            settle_eval(job, ot_routes[model], f"open-teacher-{pair}-{slot}", extra_turn_allowed=True)
        # The canary pair keeps its model caps.
        assert p.sql("SELECT jsonb_agg(budget_microusd ORDER BY slot) FROM collection_jobs WHERE batch_id=%s AND slot<2",
                     (ot_batch,), owner=True) == [ot_caps[even], ot_caps[odd]]
        with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
            prioritize(stage, None, True)
        for scope in ("canary", "remainder", None):
            with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
                prioritize(f"{pair}_remainder", scope, True)
        assert unregistered(collection_p_panel_spec.batch_id(f"{pair}_remainder"))

    # 24. Migration 939 withdraws the remainder's unissued Sonnet V3-BRIEF-REVIEW-DEV draws (even slots
    # 380 to 758), which a protocol v2 rerun replaces. A draw that already has a job, every Mini draw and
    # the Sonnet draws of the other panels stay selected, at any work rank; no job changes.
    assert {pr_cases[slot].split("-s")[0] for slot in range(380, 760)} == {"PBR"}
    assert pr_cases[380].startswith("PBR-") and not pr_cases[379].startswith("PBR-")
    assert not pr_cases[760].startswith("PBR-")
    p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,380,0,%s)",
          (pr_batch, pp_caps[ranked_campaign.SONNET]), owner=True)
    issued = claim_eval(pr_batch, p_panel_cases.HARNESS_COMMIT, pr_cases, pr_models, pp_caps, p_panel_campaign.ROUTES,
                        ranked_campaign.SONNET)
    assert (issued["slot"], issued["scenario_id"]) == (380, pr_cases[380])
    for slot, rank in ((100, 0), (381, 0), (382, 0), (384, 1), (758, 0), (760, 0)):
        p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,%s,%s)",
              (pr_batch, slot, rank, pp_caps[pr_models[slot]]), owner=True)
    # While slot 100's wave is the open one, the BRIEF draws read as held: 939 withdraws them anyway,
    # as it must in production, where the frozen batch holds every unissued draw.
    held = p.sql("SELECT public.collection_held_evaluation_draws_v1()->%s", (pr_batch,), owner=True)
    assert {"382", "384", "758"} <= set(held)
    # 940 refuses to register the rerun while those draws are still selected.
    with pytest.raises(p.driver.Error, match="migration 940 requires migration 939"):
        install(p, 940)
    jobs_sql = "SELECT jsonb_agg(jsonb_build_array(job_id,slot,status) ORDER BY slot) FROM collection_jobs WHERE batch_id=%s"
    jobs = p.sql(jobs_sql, (pr_batch,), owner=True)
    install(p, 939)
    install(p, 939)  # a second apply removes nothing and still finds none left
    assert p.sql("SELECT jsonb_agg(slot ORDER BY slot) FROM collection_selected_slots WHERE batch_id=%s AND slot>=2",
                 (pr_batch,), owner=True) == [100, 380, 381, 760]
    assert p.sql(jobs_sql, (pr_batch,), owner=True) == jobs
    settle_eval(issued, "google-vertex/global", "p-panel-remainder-sonnet-380")
    p.sql("DELETE FROM collection_selected_slots WHERE batch_id=%s AND slot IN (100,381,760)", (pr_batch,), owner=True)

    # 25. Migration 940: the gap-read rerun under action protocol v2, all of heldout-P8 and
    # V3-BRIEF-REVIEW-DEV (400 units, 800 slots) on the same two arms and caps. Its canary receipt
    # selects slots 0 and 1; both arms claim and settle multi-turn through the named-batch check. The
    # job-row path, which v1 requests use, refuses this batch, and its jobs refuse the remainder's name.
    install(p, 940)
    install(p, 940)
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s", ("SN71 %",), owner=True) == 110
    assert p.sql("SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) FROM arena_ops.approved_scopes "
                 "WHERE enabled AND purpose LIKE %s", ("SN71 P-panel component gap rerun %",),
                 owner=True) == [2, 800, 1_616_000_000]
    _, rr_batch, rr_slots = collection_p_panel_spec.plan("rerun")
    rr_cases = [slot[2] for slot in rr_slots]
    rr_models = [slot[3] for slot in rr_slots]
    assert len(rr_slots) == 800 and rr_batch not in (pp_batch, pr_batch)
    assert set(rr_cases) == {case for case in pp_cases + pr_cases if case.startswith(("PH8-", "PBR-"))}
    assert claim_eval(rr_batch, p_panel_cases.HARNESS_COMMIT, rr_cases, rr_models, pp_caps, p_panel_campaign.ROUTES,
                      ranked_campaign.SONNET) is None
    with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
        prioritize("rerun", None, True)
    canary = prioritize("rerun", "canary", True)
    assert (canary["applied"], canary["slot_count"], canary["action_counts"]) == (True, 2, {"add": 2})
    r0 = claim_eval(rr_batch, p_panel_cases.HARNESS_COMMIT, rr_cases, rr_models, pp_caps, p_panel_campaign.ROUTES,
                    ranked_campaign.SONNET)
    assert (r0["slot"], r0["scenario_id"], r0["budget_microusd"]) == (0, "PH8-s40000000", 3_890_000)
    settle_eval(r0, "google-vertex/global", "p-panel-rerun-sonnet-0", extra_turn_allowed=True,
                roster=rr_batch, other_roster=pr_batch, plain_refused=True)
    r1 = claim_eval(rr_batch, p_panel_cases.HARNESS_COMMIT, rr_cases, rr_models, pp_caps, p_panel_campaign.ROUTES,
                    ranked_campaign.MINI)
    assert (r1["slot"], r1["scenario_id"], r1["budget_microusd"]) == (1, "PH8-s40000000", 150_000)
    settle_eval(r1, "primeintellect/flex", "p-panel-rerun-mini-1", extra_turn_allowed=True,
                roster=rr_batch, other_roster=pr_batch, plain_refused=True)
    assert p.sql(canary_sql, (rr_batch,), owner=True) is True
    rest = prioritize("rerun", "remainder", True)
    assert (rest["applied"], rest["slot_count"], rest["action_counts"]) == (True, 798, {"add": 798})

    # 26. Migration 938: an OpenRouter charge still unpriced a day after its job finished stops holding
    # its roster arm. Production lost both gap-read remainder arms this way on 2026-12-12: a call that
    # dropped, or a 502 whose generation OpenRouter no longer finds, is never priced. The reservation
    # keeps standing and the receipt keeps its NULL cost, and a fourth such job holds the arm again.
    for slot in range(2, 12):
        p.sql("insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,%s)",
              (pr_batch, slot, pp_caps[pr_models[slot]]), owner=True)

    def unpriced(job, label, status=502):
        """The call is authorized and dispatched; its provider receipt stays unpriced."""
        req_hash, resp_hash, boot = digest("req-" + label), digest("resp-" + label), str(uuid4())
        assert p.rpc("reserve_call", job["job_id"], token, "eval-0", "openrouter", req_hash, 80)["status"] == "reserved"
        assert p.sql(consume_sql, (job["job_id"], token, "eval-0", req_hash, digest("lov1.ranked-evaluation-fixture"),
                                   job["miner_hotkey"], job["model"], "google-vertex/global", 50, boot,
                                   job["scenario_id"], None, None))["authorized"]
        doc = {"boot_id": boot, "standing_job": job["job_id"], "standing_request": "eval-0",
               "provider": "openrouter", "outcome": "response", "request_sha256": req_hash,
               "response_sha256": resp_hash, "response_status": status, "generation_id": "gen-" + label}
        assert p.rpc("record_vault_call", job["job_id"], token, "eval-0", resp_hash, "gen-" + label, None, status,
                     Json({"signature": "12" * 64, "public_key": "02" + "4" * 64, "document": doc}))
        assert p.rpc("finish", job["job_id"], token, "failed", Json({}), None, 205)["status"] == "failed"

    def elapse(hours):
        """Let time pass for the Sonnet arm: its fixture jobs' own timestamps move back together, so
        their order and gaps are kept. The installed policy clock is untouched."""
        with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
            cur.execute("SET LOCAL session_replication_role=replica")
            cur.execute("UPDATE collection_jobs SET created_at=created_at-make_interval(hours=>%s),"
                        " finished_at=finished_at-make_interval(hours=>%s) WHERE batch_id=%s AND model=%s",
                        (hours, hours, pr_batch, ranked_campaign.SONNET))
            conn.commit()

    def sonnet_state():
        result = state(p, pr_batch, ranked_campaign.SONNET)
        return result["reason"], result["eligible_slots"]

    def sonnet_state_if(change):
        """The Sonnet arm's release state after a fixture change that is rolled back."""
        with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
            cur.execute("SET LOCAL session_replication_role=replica")
            cur.execute(change)
            cur.execute("SET LOCAL session_replication_role=origin")
            cur.execute("SELECT reason FROM public.collection_evaluation_release_v1(%s) WHERE model=%s",
                        (pr_batch, ranked_campaign.SONNET))
            result = cur.fetchone()[0]
            conn.rollback()
        return result

    def claim_sonnet():
        return claim_eval(pr_batch, p_panel_cases.HARNESS_COMMIT, pr_cases, pr_models, pp_caps,
                          p_panel_campaign.ROUTES, ranked_campaign.SONNET)

    unpriced_receipts = ("SELECT jsonb_build_array(count(*),count(u.job_id)) FROM collection_jobs j "
                         "JOIN collection_call_receipts r USING(job_id) "
                         "LEFT JOIN collection_unsettled_standing_calls u USING(job_id,request_id) "
                         "WHERE j.batch_id=%s AND r.http_status IN (429,502) AND r.cost_microusd IS NULL")
    first = claim_sonnet()
    assert first["slot"] == 2
    unpriced(first, "p-panel-remainder-sonnet-2")
    install(p, 938)
    install(p, 938)
    assert sonnet_state() == ("unsettled_charge", [])
    assert claim_sonnet() is None
    elapse(23)
    assert sonnet_state() == ("unsettled_charge", [])
    elapse(2)
    assert sonnet_state() == ("wave_open", [4, 6, 8, 10])
    # Nothing was settled: the receipt keeps its NULL cost and its reservation still stands.
    assert p.sql(unpriced_receipts, (pr_batch,), owner=True) == [1, 1]
    job_2 = "'" + first["job_id"] + "'"
    # A day-old unpriced call to any other provider still holds.
    assert sonnet_state_if("UPDATE collection_calls SET provider='deepline' WHERE job_id=" + job_2) == "unsettled_charge"
    # A funded call with no receipt at all is unpriced too: it holds while under a day old, and a
    # day-old one stops holding like any other unpriced OpenRouter call.
    no_receipt = "DELETE FROM collection_call_receipts WHERE job_id=" + job_2
    assert sonnet_state_if(no_receipt) == "wave_open"
    assert sonnet_state_if(no_receipt + "; UPDATE collection_jobs SET created_at=clock_timestamp()-interval '1 minute',"
                           " finished_at=clock_timestamp() WHERE job_id=" + job_2) == "unsettled_charge"
    # A second day-old unpriced job keeps the wave open.
    job = claim_sonnet()
    assert job["slot"] == 4
    unpriced(job, "p-panel-remainder-sonnet-4")
    assert sonnet_state() == ("unsettled_charge", [])
    elapse(25)
    assert sonnet_state() == ("wave_open", [6, 8, 10])
    # A third trips the 865 circuit breaker (three unsettled charges in the last ten), which still
    # releases its one probe once the cooldown has passed.
    job = claim_sonnet()
    assert job["slot"] == 6
    unpriced(job, "p-panel-remainder-sonnet-6")
    assert sonnet_state() == ("unsettled_charge", [])
    elapse(25)
    assert sonnet_state() == ("one_probe", [8])
    # The probe fails the same way. A day later it is the fourth day-old unpriced job, and the arm holds
    # on the charges themselves; without 938's bound it would wait for a probe review instead.
    probe = claim_sonnet()
    assert probe["slot"] == 8
    unpriced(probe, "p-panel-remainder-sonnet-8")
    assert sonnet_state() == ("unsettled_charge", [])
    elapse(25)
    assert sonnet_state() == ("unsettled_charge", [])
    assert claim_sonnet() is None
    assert p.sql(unpriced_receipts, (pr_batch,), owner=True) == [4, 4]
    # Mini is a separate arm in the same batch. Its own release stays open and
    # the one-dispatch claim can proceed while Sonnet's arm remains held.
    assert state(p, pr_batch, ranked_campaign.MINI)["reason"] == "wave_open"
    independent = claim_eval(pr_batch, p_panel_cases.HARNESS_COMMIT, pr_cases, pr_models, pp_caps,
                             p_panel_campaign.ROUTES, ranked_campaign.MINI)
    assert independent is not None and independent["model"] == ranked_campaign.MINI
    settle_eval(independent, "primeintellect/flex", "p-panel-independent-mini")
    assert p.sql(unpriced_receipts, (pr_batch,), owner=True) == [4, 4]
    assert sonnet_state() == ("unsettled_charge", [])

    # 27. Migration 953: six named-batch P-panel rosters. The frontier arm (Opus 5.5 alone, one slot
    # per unit, one panel per roster, contact-P10 and contact-P9 under v1 and heldout-P8 under v2;
    # multi-turn although each roster holds 200 slots, a size otherwise single-turn) and the three
    # reasoning-off open-teacher pairs on all contact-P9 and contact-P10 units. Only four canary
    # receipts are approved: each frontier roster's first two units, and the first unit of each panel
    # on the DeepSeek-V4-Pro+Kimi roster. All claim and settle through the named-batch check only.
    install(p, 953)
    install(p, 953)
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s", ("SN71 %",), owner=True) == 114
    assert p.sql("SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) FROM arena_ops.approved_scopes "
                 "WHERE enabled AND (purpose LIKE %s OR purpose LIKE %s)",
                 ("SN71 P-panel Opus-5.5 %", "SN71 P-panel reasoning-off %"), owner=True) == [4, 10, 3_600_000]
    named_rosters = {}
    for stage in collection_p_panel_spec.FRONTIER_STAGES + collection_p_panel_spec.OFF_STAGES:
        _, nb_batch, nb_slots = collection_p_panel_spec.plan(stage)
        nb_routes = collection_p_panel_spec.stage_routes(stage)
        assert nb_routes in ranked_campaign.EVALUATION_ROUTE_SETS
        named_rosters[stage] = (nb_batch, [slot[2] for slot in nb_slots], [slot[3] for slot in nb_slots],
                                collection_p_panel_spec.stage_caps(stage), nb_routes)

    def claim_named(stage, model):
        nb_batch, nb_cases, nb_models, nb_caps, nb_routes = named_rosters[stage]
        return claim_eval(nb_batch, p_panel_cases.HARNESS_COMMIT, nb_cases, nb_models, nb_caps, nb_routes, model)

    for stage in named_rosters:
        assert claim_named(stage, collection_p_panel_spec.stage_models(stage)[0]) is None
    # Wave 2 of the open-teacher read has no approved receipt yet.
    for stage in ("qwen_flash_p9p10_off", "mistral_nemotron_p9p10_off"):
        with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
            prioritize(stage, "canary", True)
    for stage in collection_p_panel_spec.FRONTIER_STAGES:
        with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
            prioritize(stage, "slots:2-102", True)
        canary = prioritize(stage, "canary", True)
        assert (canary["applied"], canary["slot_count"]) == (True, 2)
        nb_batch, nb_cases = named_rosters[stage][:2]
        for slot in (0, 1):
            job = claim_named(stage, ranked_campaign.OPUS)
            assert (job["batch_id"], job["slot"], job["scenario_id"], job["budget_microusd"]) == (
                nb_batch, slot, nb_cases[slot], 500_000)
            route = "google-vertex/global"
            settle_eval(job, route, f"p-panel-{stage}-{slot}", extra_turn_allowed=True,
                        roster=nb_batch, other_roster=rr_batch, plain_refused=True)
        assert p.sql(canary_sql, (nb_batch,), owner=True) is True
    off_batch, off_cases = named_rosters["pro_kimi_p9p10_off"][:2]
    canary = prioritize("pro_kimi_p9p10_off", "canary", True)
    assert (canary["applied"], canary["slot_count"]) == (True, 4)
    assert off_cases[0].startswith("PC9-") and off_cases[2].startswith("PC10-")
    for slot, (model, route) in enumerate(((ranked_campaign.DEEPSEEK_V4_PRO, "deepinfra/fp8"),
                                           (ranked_campaign.KIMI_K31_PRO, "baseten/fp8")) * 2):
        job = claim_named("pro_kimi_p9p10_off", model)
        assert (job["batch_id"], job["slot"], job["scenario_id"], job["budget_microusd"]) == (
            off_batch, slot, off_cases[slot], 150_000)
        settle_eval(job, route, f"p-panel-off-{slot}", extra_turn_allowed=True,
                    roster=off_batch, other_roster=named_rosters["opus_p10"][0], plain_refused=True)
    assert claim_named("pro_kimi_p9p10_off", ranked_campaign.DEEPSEEK_V4_PRO) is None

    # 28. Migration 954: the three GPT-6.2 Sol rosters (sol_p10, sol_p9, sol_p8), one slot per unit on
    # the Opus rosters' units, 300,000 micro-USD per job on Sol's azure route, multi-turn by name,
    # reached only through the named-batch check. Only one canary per panel is approved (first two
    # units), and each approved scope says safety retention was in effect.
    install(p, 954)
    install(p, 954)
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s", ("SN71 %",), owner=True) == 117
    assert p.sql("SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) FROM arena_ops.approved_scopes "
                 "WHERE enabled AND purpose LIKE %s AND purpose LIKE %s",
                 ("SN71 P-panel GPT-6.2-Sol %", "%safety retention in effect%"), owner=True) == [3, 6, 1_800_000]
    for stage in ("sol_p10", "sol_p9", "sol_p8"):
        _, nb_batch, nb_slots = collection_p_panel_spec.plan(stage)
        nb_routes = collection_p_panel_spec.stage_routes(stage)
        assert nb_routes == {ranked_campaign.SOL: "azure"} and nb_routes in ranked_campaign.EVALUATION_ROUTE_SETS
        named_rosters[stage] = (nb_batch, [slot[2] for slot in nb_slots], [slot[3] for slot in nb_slots],
                                collection_p_panel_spec.stage_caps(stage), nb_routes)
        assert named_rosters[stage][1] == named_rosters["opus_" + stage.removeprefix("sol_")][1]
        assert claim_named(stage, ranked_campaign.SOL) is None
        with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
            prioritize(stage, "slots:2-52", True)
        canary = prioritize(stage, "canary", True)
        assert (canary["applied"], canary["slot_count"]) == (True, 2)
        nb_cases = named_rosters[stage][1]
        for slot in (0, 1):
            job = claim_named(stage, ranked_campaign.SOL)
            assert (job["batch_id"], job["slot"], job["scenario_id"], job["budget_microusd"]) == (
                nb_batch, slot, nb_cases[slot], 300_000)
            settle_eval(job, "azure", f"p-panel-{stage}-{slot}", extra_turn_allowed=True,
                        roster=nb_batch, other_roster=rr_batch, plain_refused=True)
        assert p.sql(canary_sql, (nb_batch,), owner=True) is True
        assert claim_named(stage, ranked_campaign.SOL) is None

    # 29. Migration 963: eight single-model open-teacher rosters, one slot per unit, 150,000 micro-USD per
    # job, multi-turn by name, reached only through the named-batch check. Roster A (DeepSeek V4 Pro
    # reasoning off, contact-P10 and contact-P9) approves its first two units per roster; DeepSeek V4.1
    # Flash 1214 (Cloudflare; reasoning off and provider default; P10, P9, P8) approves one unit per roster.
    install(p, 963)
    install(p, 963)
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s", ("SN71 %",), owner=True) == 125
    assert p.sql("SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) FROM arena_ops.approved_scopes "
                 "WHERE enabled AND (purpose LIKE %s OR purpose LIKE %s)",
                 ("SN71 P-panel DeepSeek-V4-Pro reasoning-off %", "SN71 P-panel DeepSeek-V4.1-Flash-1214 %"),
                 owner=True) == [8, 10, 1_500_000]

    def run_solo_canaries(stages):
        for stage in stages:
            _, nb_batch, nb_slots = collection_p_panel_spec.plan(stage)
            nb_routes = collection_p_panel_spec.stage_routes(stage)
            (model, route), = nb_routes.items()
            assert nb_routes in ranked_campaign.EVALUATION_ROUTE_SETS
            named_rosters[stage] = (nb_batch, [slot[2] for slot in nb_slots], [slot[3] for slot in nb_slots],
                                    collection_p_panel_spec.stage_caps(stage), nb_routes)
            assert claim_named(stage, model) is None
            size = collection_p_panel_spec.canary_size(stage)
            with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
                prioritize(stage, f"slots:{size}-52", True)
            canary = prioritize(stage, "canary", True)
            assert (canary["applied"], canary["slot_count"]) == (True, size)
            nb_cases = named_rosters[stage][1]
            for slot in range(size):
                job = claim_named(stage, model)
                assert (job["batch_id"], job["slot"], job["scenario_id"], job["budget_microusd"]) == (
                    nb_batch, slot, nb_cases[slot], 150_000)
                settle_eval(job, route, f"p-panel-{stage}-{slot}", extra_turn_allowed=True,
                            roster=nb_batch, other_roster=rr_batch, plain_refused=True)
            assert claim_named(stage, model) is None

    run_solo_canaries(collection_p_panel_spec.SOLO_STAGES[:8])
    # Roster A runs beside pro_kimi_p9p10_off, whose remaining DeepSeek V4 Pro slots stay unapproved.
    assert claim_named("pro_kimi_p9p10_off", ranked_campaign.DEEPSEEK_V4_PRO) is None

    # 30. Migration 965: Flash 1214 reruns on parasail/fp8 (six rosters, one canary unit each, Poet PR 704)
    # and wave 1, roster B runs Kimi K3.1 Pro alone on deepinfra/bf16 with reasoning off (two rosters, two
    # canary units each, Poet PR 687). The Cloudflare rosters and their approvals are unchanged.
    install(p, 965)
    install(p, 965)
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s", ("SN71 %",), owner=True) == 133
    assert p.sql("SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) FROM arena_ops.approved_scopes "
                 "WHERE enabled AND (purpose LIKE %s OR purpose LIKE %s)",
                 ("SN71 P-panel DeepSeek-V4.1-Flash-1214 parasail/fp8 %", "SN71 P-panel Kimi-K3.1-Pro %"),
                 owner=True) == [8, 10, 1_500_000]
    assert collection_p_panel_spec.SOLO_STAGES[8:16] == (
        "flash1214_parasail_p10_off", "flash1214_parasail_p9_off", "flash1214_parasail_p8_off",
        "flash1214_parasail_p10", "flash1214_parasail_p9", "flash1214_parasail_p8", "kimi_p10_off", "kimi_p9_off")
    run_solo_canaries(collection_p_panel_spec.SOLO_STAGES[8:16])
    # Kimi's pair-stage slots stay unapproved and unclaimed beside roster B.
    assert claim_named("pro_kimi_p9p10_off", ranked_campaign.KIMI_K31_PRO) is None

    # 31. Migration 966: parasail/fp8 returned 429 at concurrency 1, so Flash 1214 moves to its backup
    # crusoe/fp8 (six rosters, one canary unit each). The parasail and Kimi rosters are unchanged.
    install(p, 966)
    install(p, 966)
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s", ("SN71 %",), owner=True) == 139
    assert p.sql("SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) FROM arena_ops.approved_scopes "
                 "WHERE enabled AND purpose LIKE %s",
                 ("SN71 P-panel DeepSeek-V4.1-Flash-1214 crusoe/fp8 %",), owner=True) == [6, 6, 900_000]
    assert collection_p_panel_spec.SOLO_STAGES[16:22] == (
        "flash1214_crusoe_p10_off", "flash1214_crusoe_p9_off", "flash1214_crusoe_p8_off",
        "flash1214_crusoe_p10", "flash1214_crusoe_p9", "flash1214_crusoe_p8")
    run_solo_canaries(collection_p_panel_spec.SOLO_STAGES[16:22])

    # 32. Migration 970: crusoe/fp8 returned 429 too, so Poet PR 724 picks the route by four parallel
    # contact-P10 reasoning-off canaries (one unit each), one roster per candidate route. Nothing else changes.
    install(p, 970)
    install(p, 970)
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s", ("SN71 %",), owner=True) == 143
    assert p.sql("SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) FROM arena_ops.approved_scopes "
                 "WHERE enabled AND purpose LIKE %s AND purpose LIKE %s",
                 ("SN71 P-panel DeepSeek-V4.1-Flash-1214 %", "% reasoning-off (effort none) contact-P10 canary %"),
                 owner=True) == [7, 7, 1_050_000]
    pick = tuple(stages[0] for stages in collection_p_panel_spec.PICK_STAGES.values())
    assert pick[:4] == ("flash1214_pick_parasail_p10_off", "flash1214_pick_cohere_p10_off",
                        "flash1214_pick_makora_p10_off", "flash1214_pick_inferencenetus_p10_off")
    run_solo_canaries(pick[:4])

    # 33. Migration 971: Poet PR 725 adds every other strict zero-retention route with structured output,
    # fp4 included (five more one-unit canaries).
    install(p, 971)
    install(p, 971)
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s", ("SN71 %",), owner=True) == 148
    assert pick[4:] == ("flash1214_pick_featherless_p10_off", "flash1214_pick_inferencenet_p10_off",
                        "flash1214_pick_pareto_p10_off", "flash1214_pick_relaceprime_p10_off",
                        "flash1214_pick_relacefp4_p10_off")
    run_solo_canaries(pick[4:])
    # The candidate routes' other stages are not registered until the arm picks its route.
    others = [collection_p_panel_spec.batch_id(stage)
              for stages in collection_p_panel_spec.PICK_STAGES.values() for stage in stages[1:]]
    assert p.sql("SELECT count(*) FROM public.collection_evaluation_rosters WHERE batch_id = ANY(%s)",
                 (others,), owner=True) == 0

    # 34. Migration 972: Sol's azure route stalled, so its P-panel arm moves to Sol's openai route under the same
    # named allowance (Gavin, December 15). Three Sol rosters on "openai", the same units as the azure ones, one
    # canary per panel (slots 0 and 1, which the canary gate fixes); every azure Sol approval is disabled, none
    # deleted, so no azure Sol receipt can be selected again.
    install(p, 972)
    install(p, 972)
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s", ("SN71 %",), owner=True) == 148
    assert p.sql("SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) FROM arena_ops.approved_scopes "
                 "WHERE enabled AND purpose LIKE %s AND purpose LIKE %s",
                 ("SN71 P-panel GPT-6.2-Sol openai route %", "%safety retention in effect%"), owner=True) == [3, 6, 1_800_000]
    assert p.sql("SELECT jsonb_build_array(count(*) FILTER (WHERE enabled),count(*)) FROM arena_ops.approved_scopes "
                 "WHERE purpose LIKE %s AND purpose NOT LIKE %s",
                 ("SN71 P-panel GPT-6.2-Sol %", "SN71 P-panel GPT-6.2-Sol openai route %"), owner=True) == [0, 3]
    for stage in ("sol_openai_p10", "sol_openai_p9", "sol_openai_p8"):
        azure = "sol_" + stage.removeprefix("sol_openai_")
        with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
            prioritize(azure, "canary", True)
        _, nb_batch, nb_slots = collection_p_panel_spec.plan(stage)
        nb_routes = collection_p_panel_spec.stage_routes(stage)
        assert nb_routes == {ranked_campaign.SOL: "openai"} and nb_routes in ranked_campaign.EVALUATION_ROUTE_SETS
        named_rosters[stage] = (nb_batch, [slot[2] for slot in nb_slots], [slot[3] for slot in nb_slots],
                                collection_p_panel_spec.stage_caps(stage), nb_routes)
        assert named_rosters[stage][1] == named_rosters[azure][1]
        assert claim_named(stage, ranked_campaign.SOL) is None
        with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
            prioritize(stage, "slots:2-52", True)
        canary = prioritize(stage, "canary", True)
        assert (canary["applied"], canary["slot_count"]) == (True, 2)
        nb_cases = named_rosters[stage][1]
        for slot in (0, 1):
            job = claim_named(stage, ranked_campaign.SOL)
            assert (job["batch_id"], job["slot"], job["scenario_id"], job["budget_microusd"]) == (
                nb_batch, slot, nb_cases[slot], 300_000)
            settle_eval(job, "openai", f"p-panel-{stage}-{slot}", extra_turn_allowed=True,
                        roster=nb_batch, other_roster=rr_batch, plain_refused=True)
        assert p.sql(canary_sql, (nb_batch,), owner=True) is True
        assert claim_named(stage, ranked_campaign.SOL) is None

    # 35. Migration 973: parasail/fp8 is first in Poet PR 725's order and its canary passed, so the arm runs all
    # six rosters there: the other five rosters with one canary unit each, and one receipt per roster for slots
    # 1-199. The other routes' stages stay unregistered.
    install(p, 973)
    install(p, 973)
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s", ("SN71 %",), owner=True) == 159
    assert p.sql("SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) FROM arena_ops.approved_scopes "
                 "WHERE enabled AND purpose LIKE %s AND purpose LIKE %s",
                 ("SN71 P-panel DeepSeek-V4.1-Flash-1214 parasail/fp8 %", "% batch (slots 1-199, 199 slots)"),
                 owner=True) == [6, 1194, 179_100_000]
    parasail = collection_p_panel_spec.PICK_STAGES["parasail"]
    assert parasail[0] == pick[0]
    run_solo_canaries(parasail[1:])
    # After its canary, each parasail/fp8 roster's batch receipt (slots 1-199) is selectable; the next claim is slot 1.
    batch = prioritize(parasail[0], "slots:1-200", True)
    assert (batch["applied"], batch["slot_count"]) == (True, 199)
    job = claim_named(parasail[0], ranked_campaign.DEEPSEEK_V41_FLASH_1214)
    assert (job["batch_id"], job["slot"], job["budget_microusd"]) == (named_rosters[parasail[0]][0], 1, 150_000)
    others = [collection_p_panel_spec.batch_id(stage)
              for name, stages in collection_p_panel_spec.PICK_STAGES.items() if name != "parasail" for stage in stages[1:]]
    assert p.sql("SELECT count(*) FROM public.collection_evaluation_rosters WHERE batch_id = ANY(%s)",
                 (others,), owner=True) == 0

    # The private scorecard arm must be idle until its exact receipt is selected.
    # Close the last P-panel lease to return its lane to the shared governor.
    settle_eval(job, named_rosters[parasail[0]][4][job["model"]], "parasail-batch-slot-1",
                extra_turn_allowed=True, roster=job["batch_id"], other_roster=rr_batch, plain_refused=True)
    from lab_arena import collection_scorecard as cards
    from scripts import collection_scorecard as plan

    install(p, 974)
    install(p, 974)
    install(p, 975)
    install(p, 975)
    spec = cards.load(cards.manifest())
    cases = [case["scenario_id"] for case, _, _ in spec.slots]

    def draw_card():
        return claim_eval(spec.batch_id, cards.SOURCE, cases, [cards.MODEL] * cards.COUNT,
                          {cards.MODEL: cards.CAP_MICROUSD}, cards.ROUTES, cards.MODEL)

    assert draw_card() is None
    approved = p.sql("SELECT jsonb_agg(scope_sha256) FROM arena_ops.approved_scopes "
                     "WHERE enabled AND purpose LIKE %s", ("SN71 scorecard Opus 5.5 %",), owner=True)
    assert set(approved) == {plan.plan(spec, a)["scope_sha256"] for a, b in plan.windows()}
    for start in (0, 2):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "receipt.json"
            plan.plan(spec, start, path)
            result = p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)",
                           (path.read_text(),), owner=True)
            assert result["applied"]
        for slot in ([0, 1] if start == 0 else [2]):
            job = draw_card()
            assert job is not None, (slot, state(p, spec.batch_id, cards.MODEL))
            assert (job["batch_id"], job["slot"], job["scenario_id"], job["budget_microusd"]) == (
                spec.batch_id, slot, cards.scenario_for(slot), cards.CAP_MICROUSD)
            settle_eval(job, cards.ROUTES[cards.MODEL], f"scorecard-{slot}", roster=spec.batch_id,
                        other_roster=rr_batch, plain_refused=True)
        if start == 0:
            assert draw_card() is None

    # Exercise the exact installed predicate at its boundary in this disposable database.
    # Three settled bills of 40 each, then 17 possible leases at the full reservation.
    ceiling = 3 * 52 + 17 * 195_000
    fn = p.sql("SELECT pg_get_functiondef('public.collection_evaluation_release_v1(text)'::regprocedure)",
               owner=True)
    assert fn.count("<= 30000000") == 1

    def fixture_limit(limit):
        with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
            cur.execute("SET ROLE rate_test_migrator")
            cur.execute(fn.replace("<= 30000000", f"<= {limit}"))

    try:
        fixture_limit(ceiling - 1)
        assert state(p, spec.batch_id, cards.MODEL)["reason"] == "scorecard_budget_or_bill"
        assert draw_card() is None
        fixture_limit(ceiling)
        job = draw_card()
        assert job["slot"] == 3
        fixture_limit(ceiling - 1)
        assert state(p, spec.batch_id, cards.MODEL)["eligible_slots"] == []
    finally:
        fixture_limit(30_000_000)
    # Never forwarded. Keep the original slot used, preserve the failure and continue.
    assert p.rpc("reserve_call", job["job_id"], token, "eval-0", "openrouter", digest("no-send"), 80)["status"] == "reserved"
    assert p.rpc("record_vault_call", job["job_id"], token, "eval-0", digest(""), None, None, 0, None)
    assert p.rpc("finish", job["job_id"], token, "failed", Json({}), "sha256:" + digest("unsent"), 205)["status"] == "failed"
    job = draw_card()
    assert job["slot"] == 4
    for slot in range(4, 22):
        if slot != 4:
            job = draw_card()
        assert job["slot"] == slot
        if slot not in (6, 21):
            settle_eval(job, cards.ROUTES[cards.MODEL], f"scorecard-{slot}", roster=spec.batch_id,
                        other_roster=rr_batch, plain_refused=True)
            continue
        wire = cards.slot_hashes()[slot]
        assert p.rpc("reserve_call", job["job_id"], token, "eval-0", "openrouter", wire, 80)["status"] == "reserved"
        assert p.rpc("record_vault_call", job["job_id"], token, "eval-0", digest(""), None, None, 0, None)
        assert p.rpc("finish", job["job_id"], token, "failed", Json({}), "sha256:" + digest(wire), 205)["status"] == "failed"
    assert draw_card() is None
    install(p, 976)
    install(p, 976)
    # Install the advisory optimization while both exceptional retries are
    # still outstanding, then check the native delivery and receipt gates below.
    hints = "SELECT jsonb_agg(to_jsonb(h) ORDER BY batch_id,model) FROM public.collection_hint_slots_v1() h"
    previous = p.sql(hints, owner=True)
    install(p, 978)
    install(p, 978)
    assert p.sql(hints, owner=True) == previous
    assert not p.sql("SELECT has_function_privilege('lab_arena_service',"
                     "'public.collection_hint_slots_v1()', 'EXECUTE')", owner=True)
    assert p.rpc("pool_pack_state", spec.batch_id, 22) == "open"
    for slot in (6, 21):
        assert state(p, spec.batch_id, cards.MODEL)["eligible_slots"] == [slot]
        assert p.sql("SELECT EXISTS (SELECT FROM public.collection_hint_slots_v1() WHERE batch_id=%s)",
                     (spec.batch_id,), owner=True)
        job = draw_card()
        assert (job["slot"], job["attempt"]) == (slot, 2)
        assert draw_card() is None
        if slot == 6:
            settle_eval(job, cards.ROUTES[cards.MODEL], "scorecard-recovered-6", roster=spec.batch_id,
                        other_roster=rr_batch, plain_refused=True)
    # A second interruption cannot reopen the same slot.
    assert p.rpc("finish", job["job_id"], token, "failed", Json({}), None, 205)["status"] == "failed"
    assert p.rpc("pool_pack_state", spec.batch_id, 22) == "complete"
    assert p.sql("SELECT count(*) FROM public.collection_jobs WHERE batch_id=%s", (spec.batch_id,), owner=True) == 24
    assert p.sql("SELECT count(*) FROM public.collection_jobs WHERE batch_id=%s AND attempt=2",
                 (spec.batch_id,), owner=True) == 2
    assert state(p, spec.batch_id, cards.MODEL)["eligible_slots"] == []
    assert not p.sql("SELECT EXISTS (SELECT FROM public.collection_hint_slots_v1() WHERE batch_id=%s)",
                     (spec.batch_id,), owner=True)
    assert draw_card() is None
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "receipt.json"
        plan.plan(spec, 22, path)
        p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)", (path.read_text(),), owner=True)
    assert state(p, spec.batch_id, cards.MODEL)["reason"] == "receipt_review"
    assert draw_card() is None

    # 977. The SEC qualification roster is an independent 800-slot one-call arm.
    # It uses the same canary and 20-slot receipt waves, but the older 800-slot
    # gap rerun remains multi-turn and is not widened by this batch exception.
    from lab_arena import collection_qualification as sec

    install(p, 977)
    install(p, 977)
    sec_spec = sec.load(sec.manifest())
    sec_cases = [case["scenario_id"] for case, _, _ in sec_spec.slots]

    def draw_sec():
        return claim_eval(sec_spec.batch_id, sec.SOURCE, sec_cases, [sec.MODEL] * sec.COUNT,
                          {sec.MODEL: sec.CAP_MICROUSD}, sec.ROUTES, sec.MODEL)

    assert draw_sec() is None
    approved = p.sql("SELECT jsonb_agg(scope_sha256) FROM arena_ops.approved_scopes "
                     "WHERE enabled AND purpose LIKE %s", ("SN71 SEC qualification Opus 5.5 %",), owner=True)
    assert set(approved) == {plan.plan(sec_spec, a)["scope_sha256"] for a, b in plan.windows(sec.COUNT)}
    for start in (0, 2):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "receipt.json"
            plan.plan(sec_spec, start, path)
            result = p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)",
                           (path.read_text(),), owner=True)
            assert result["applied"]
        slot_count = 2 if start == 0 else 1
        for slot in range(start, start + slot_count):
            job = draw_sec()
            assert job is not None, (slot, state(p, sec_spec.batch_id, sec.MODEL))
            assert (job["batch_id"], job["slot"], job["scenario_id"], job["budget_microusd"]) == (
                sec_spec.batch_id, slot, sec.scenario_for(slot), sec.CAP_MICROUSD)
            settle_eval(job, sec.ROUTES[sec.MODEL], f"sec-{slot}", roster=sec_spec.batch_id,
                        other_roster=rr_batch, plain_refused=True)
        if start == 0:
            assert draw_sec() is None

    consume = p.sql("SELECT pg_get_functiondef('public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure)",
                    owner=True)
    assert sec_spec.batch_id in consume
    assert "total IN (96,160,200,600,1240)" in consume
    release = p.sql("SELECT pg_get_functiondef('public.collection_evaluation_release_v1(text)'::regprocedure)",
                    owner=True)
    assert f"p_batch IN ('{spec.batch_id}','{sec_spec.batch_id}')" in release
    assert "scorecard_budget_or_bill" in release and "<= 30000000" in release
    jobs_check = p.sql("SELECT pg_get_constraintdef(oid) FROM pg_constraint "
                       "WHERE conrelid='public.collection_jobs'::regclass AND conname='collection_jobs_check5'",
                       owner=True)
    assert sec_spec.batch_id not in jobs_check

    # The one-call guard rejects eval-1, and a failed SEC job has no retry arm.
    failed = draw_sec()
    assert failed["slot"] == 3
    settle_eval(failed, sec.ROUTES[sec.MODEL], "sec-failed", extra_turn_blocked=True,
                roster=sec_spec.batch_id, other_roster=rr_batch, plain_refused=True)
    assert p.rpc("finish", failed["job_id"], token, "failed", Json({}), None, 205)["status"] == "failed"
    failed_state = state(p, sec_spec.batch_id, sec.MODEL)
    assert failed_state["eligible_slots"] == [] and draw_sec() is None
    assert p.sql("SELECT count(*) FROM collection_jobs WHERE batch_id=%s AND attempt>1",
                 (sec_spec.batch_id,), owner=True) == 0

    # 979 resumes the approved Sol batches without issuing an Azure case twice.
    stages = ("sol_openai_p10", "sol_openai_p9", "sol_openai_p8")
    with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
        prioritize(stages[0], "slots:31-52", True)
    install(p, 979)
    install(p, 979)
    # Read-only capacity accounting on the same ledger as the release gates.
    install(p, 980)
    install(p, 980)
    capacity_report = p.sql("SELECT public.collection_capacity_v1()")
    assert capacity_report["lanes"] > 0
    assert sum(row["accepted"] for row in capacity_report["hour"]) == p.sql(
        "SELECT count(*) FROM collection_jobs WHERE mode='live' AND network='finney' "
        "AND netuid=71 AND batch_id LIKE 'pool-%%' AND status='accepted' "
        "AND finished_at>=now()-interval '1 hour'", owner=True)
    assert any(row["receipted"] for row in capacity_report["hour"])
    assert all(row["candidates"] <= row["unissued"] and row["possible_overlap"] <= row["unissued"]
               for row in capacity_report["inventory"])
    for role in ("anon", "authenticated", "service_role"):
        assert not p.sql("SELECT has_function_privilege(%s,'public.collection_capacity_v1()','execute')",
                         (role,), owner=True)
    for stage in stages:
        azure = stage.replace("openai_", "")
        with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
            prioritize(azure, "slots:2-52", True)
        first = 31 if stage == stages[0] else 2
        for start, end in ((first, 52), (52, 102), (102, 152), (152, 200)):
            result = prioritize(stage, f"slots:{start}-{end}", False)
            assert result["action_counts"] == {"add": end - start}
    for forbidden in ("slots:2-52", "slots:30-52", "slots:31-102"):
        with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
            prioritize(stages[0], forbidden, True)
    assert prioritize(stages[0], "slots:31-52", True)["changed_count"] == 21
    resumed = claim_named(stages[0], ranked_campaign.SOL)
    assert resumed["slot"] == 31 and resumed["budget_microusd"] == 300_000
    # Release the fourth worker lane before claiming the first recovery case.
    settle_eval(resumed, "openai", "resumed-sol-31", roster=resumed["batch_id"], other_roster=rr_batch, plain_refused=True)

    # 983 registers separate receipts but selects no work on its own.
    # Keep the historical failed rosters and their selected rows untouched.
    from lab_arena.collection_ranked_spec import batch_id as ranked_id
    from lab_arena.collection_ranked_spec import SONNET_KIMI_RECOVERY_V1_COHORT
    recovery_pair = ranked_id(sonnet_kimi_recovery=True, cohort=SONNET_KIMI_RECOVERY_V1_COHORT)
    recovery_small = ranked_id(small_nemotron_recovery=True)
    historical = tuple(ranked_id(**flags) for flags in (
        {"sol_sonnet": True}, {"kimi_flash": True}, {"small_nemotron": True}))
    before = p.sql(
        "SELECT count(*) FROM collection_selected_slots WHERE batch_id = ANY(%s)",
        (list(historical),), owner=True)
    install(p, 983)
    install(p, 983)
    assert p.sql(
        "SELECT count(*) FROM collection_selected_slots WHERE batch_id = ANY(%s)",
        (list(historical),), owner=True) == before
    assert p.sql(
        "SELECT count(*) FROM collection_selected_slots WHERE batch_id = ANY(%s)",
        ([recovery_pair, recovery_small],), owner=True) == 0

    rosters = p.sql(
        "SELECT jsonb_object_agg(batch_id,to_jsonb(r)) FROM collection_evaluation_rosters r "
        "WHERE batch_id = ANY(%s)", ([recovery_pair, recovery_small],), owner=True)
    assert set(rosters) == {recovery_pair, recovery_small}
    assert all(row["canary_slots"] == [0, 1] and row["max_unique_requests"] == 64
               for row in rosters.values())
    assert rosters[recovery_pair]["route_map"] == {
        ranked_campaign.KIMI_K31_PRO: "deepinfra/bf16",
        ranked_campaign.SONNET: "google-vertex/global",
    }
    assert rosters[recovery_small]["route_map"] == ranked_campaign.RANKED_SMALL_NEMOTRON_ROUTES

    batches = p.sql(
        "SELECT jsonb_object_agg(batch_id,to_jsonb(b)) FROM collection_batches b "
        "WHERE batch_id = ANY(%s)", ([recovery_pair, recovery_small],), owner=True)
    assert batches[recovery_pair]["models"][0] == ranked_campaign.KIMI_K31_PRO
    assert batches[recovery_pair]["models"][1] == ranked_campaign.SONNET
    assert batches[recovery_small]["models"][0] == ranked_campaign.INKLING_SMALL
    assert batches[recovery_small]["models"][1] == ranked_campaign.NEMOTRON_SUPER

    scopes = p.sql(
        "SELECT jsonb_agg(jsonb_build_array(scope_sha256,slot_count,max_spend_microusd) "
        "ORDER BY scope_sha256) FROM arena_ops.approved_scopes "
        "WHERE enabled AND purpose LIKE %s", ("SN71 ranked %recovery%",), owner=True)
    assert {tuple(row) for row in scopes} == {
        ("ff0621c7cb60ab24c6972536087f441df2d89e01df12801e73dc259bf99b3a6a", 2, 6390000),
        ("bed7384bdbe80fde0cf1e21142d3f488af4b52cd246deb2c99ce210ef9afb327", 35, 100010000),
        ("a61aaa9d46df99dfbb7049edb47ac6392f3f4dfdf36ed5b0fc71f386e3788168", 2, 1000000),
        ("1091bf76069e83db3bc6f28a935147eddb6534e27c5e7b8e97c8130de7b5fb26", 15, 7500000),
    }

    from scripts.collection_ranked_prospecting import preview as ranked_preview

    for batch, flag in ((recovery_pair, "sonnet_kimi_recovery"), (recovery_small, "small_nemotron_recovery")):
        data = batches[batch]
        routes = rosters[batch]["route_map"]
        for scope in ("canary", "remainder"):
            receipt, meta = ranked_preview(scope, cohort=(SONNET_KIMI_RECOVERY_V1_COHORT if flag == "sonnet_kimi_recovery" else None), **{flag: True})
            raw = json.dumps(receipt, sort_keys=True, indent=2) + "\n"
            result = p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)", (raw,), owner=True)
            assert result["changed_count"] == meta["selected_slots"]
        for slot, model in enumerate(data["models"][:2]):
            job = claim_eval(batch, data["harness_commit"], data["scenario_ids"], data["models"],
                             data["budgets"], routes, model)
            assert job["slot"] == slot
            assert not state(p, batch, model)["eligible_slots"]
            settle_eval(job, routes[model], f"recovery-{flag}-{slot}")
        assert p.sql("SELECT public.collection_evaluation_canary_complete_v1(%s)", (batch,), owner=True)
    assert state(p, recovery_small, ranked_campaign.INKLING_SMALL)["eligible_slots"][0] == 42
    kimi = ranked_campaign.KIMI_K31_PRO
    data = batches[recovery_pair]
    assert state(p, recovery_pair, kimi)["eligible_slots"] == [20]
    job = claim_eval(recovery_pair, data["harness_commit"], data["scenario_ids"], data["models"],
                     data["budgets"], rosters[recovery_pair]["route_map"], kimi)
    assert job["slot"] == 20
    assert state(p, recovery_pair, kimi)["eligible_slots"] == []
    assert state(p, recovery_pair, ranked_campaign.SONNET)["eligible_slots"][0] == 55
    settle_eval(job, "deepinfra/bf16", "recovery-kimi-20")
    assert state(p, recovery_pair, kimi)["eligible_slots"] == [22]

    # 984 registers a new Kimi/Sonnet roster on Fireworks. The v1 roster and
    # its route remain available for replay, while v2 has a separate batch and
    # signed scopes.
    install(p, 984)
    install(p, 984)
    recovery_pair_v2 = ranked_id(sonnet_kimi_recovery=True)
    for scope in ("canary", "remainder"):
        receipt, meta = ranked_preview(scope, sonnet_kimi_recovery=True)
        assert meta["batch"] == recovery_pair_v2
        assert p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)",
                     (json.dumps(receipt, sort_keys=True, indent=2) + "\n",), owner=True)["changed_count"] == meta["selected_slots"]
    v2 = p.sql("SELECT to_jsonb(r) FROM collection_evaluation_rosters r WHERE batch_id=%s",
               (recovery_pair_v2,), owner=True)
    assert v2["route_map"] == {kimi: "fireworks", ranked_campaign.SONNET: "google-vertex/global"}
    assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id=%s", (recovery_pair_v2,), owner=True) == 37
    for slot, model in enumerate(data["models"][:2]):
        job = claim_eval(recovery_pair_v2, data["harness_commit"], data["scenario_ids"], data["models"],
                         data["budgets"], v2["route_map"], model)
        assert job["slot"] == slot
        refused = [(kimi, "deepinfra/bf16", job["scenario_id"])] if model == kimi else []
        settle_eval(job, v2["route_map"][model], f"fireworks-{slot}", refused=refused)
    assert state(p, recovery_pair_v2, kimi)["eligible_slots"] == [20]
    assert state(p, recovery_pair_v2, ranked_campaign.SONNET)["eligible_slots"][0] == 55

    release = p.sql("SELECT pg_get_functiondef('public.collection_evaluation_release_v1(text)'::regprocedure)",
                    owner=True)
    consume = p.sql("SELECT pg_get_functiondef('public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure)",
                    owner=True)
    assert recovery_pair in release and recovery_small in release
    assert recovery_pair in consume and recovery_small in consume and recovery_pair_v2 in consume
    assert p.sql("SELECT proowner::regrole::text FROM pg_proc "
                 "WHERE oid='public.collection_evaluation_release_v1(text)'::regprocedure",
                 owner=True) == "lab_arena_owner"
    assert p.sql("SELECT proowner::regrole::text FROM pg_proc "
                 "WHERE oid='public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure",
                 owner=True) == "lab_arena_owner"
    assert not p.sql("SELECT has_function_privilege('lab_arena_service',"
                     "'public.collection_evaluation_release_v1(text)','execute')", owner=True)
    assert p.sql("SELECT has_function_privilege('lab_arena_service',"
                 "'public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)','execute')",
                 owner=True)

    # Migration 985 registers alternate Kimi routes. Target selection requires
    # matching v2 429 evidence and rejects an active duplicate across routes.
    from scripts.collection_ranked_failover import receipt as failover_receipt
    from lab_arena.collection_ranked_spec import SONNET_KIMI_RECOVERY_V3_COHORT, SONNET_KIMI_RECOVERY_V4_COHORT
    install(p, 985)
    install(p, 985)
    v3 = ranked_id(sonnet_kimi_recovery=True, cohort=SONNET_KIMI_RECOVERY_V3_COHORT)
    v4 = ranked_id(sonnet_kimi_recovery=True, cohort=SONNET_KIMI_RECOVERY_V4_COHORT)
    assert p.sql("SELECT route_map->>%s FROM collection_evaluation_rosters WHERE batch_id=%s", (kimi, v3), owner=True) == "inference-net/mxfp4"
    assert p.sql("SELECT route_map->>%s FROM collection_evaluation_rosters WHERE batch_id=%s", (kimi, v4), owner=True) == "nebius/fp4"
    def select_failover(version, slot):
        doc, meta = failover_receipt(version, slot)
        result = p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)",
                       (json.dumps(doc, sort_keys=True, indent=2) + "\n",), owner=True)
        assert result["changed_count"] == meta["slot_count"]

    with pytest.raises(pg_errors.RaiseException, match="matching v2 HTTP 429"):
        select_failover(3, 34)
    for slot in range(20, 36, 2):
        source = claim_eval(recovery_pair_v2, data["harness_commit"], data["scenario_ids"], data["models"],
                            data["budgets"], v2["route_map"], kimi)
        assert source["slot"] == slot
        if slot == 34:
            refuse_eval(source, "fireworks", "fireworks-throttle", recovery_pair_v2, 429, None)
        else:
            settle_eval(source, "fireworks", f"fireworks-{slot}")
    for version, batch, tag in ((3, v3, "inference-net/mxfp4"), (4, v4, "nebius/fp4")):
        routes = {kimi: tag, ranked_campaign.SONNET: "google-vertex/global"}
        select_failover(version, 0)
        for slot, model in enumerate(data["models"][:2]):
            job = claim_eval(batch, data["harness_commit"], data["scenario_ids"], data["models"],
                             data["budgets"], routes, model)
            assert job["slot"] == slot
            settle_eval(job, routes[model], f"alternate-{version}-{slot}",
                        refused=[(kimi, "fireworks", job["scenario_id"])])
        select_failover(version, 34)
        if version == 3:
            with pytest.raises(pg_errors.RaiseException, match="already selected"):
                select_failover(4, 34)
        job = claim_eval(batch, data["harness_commit"], data["scenario_ids"], data["models"],
                         data["budgets"], routes, kimi)
        assert job["slot"] == 34
        if version == 3:
            refuse_eval(job, tag, "alternate-throttle", v3, 429, None)
        else:
            settle_eval(job, tag, "alternate-final")

    # 986 registers the two frozen base-skill Mini scorecards. Registration is
    # idempotent and creates no queue selection; the release function remains
    # the canary gate for the two verified opening slots.
    from lab_arena.collection_base_skills import LEGACY_ROSTERS as base_skill_rosters
    from lab_arena import ranked_campaign as base_skill_ranked
    from scripts.collection_scorecard import plan as scorecard_plan

    base_skill_ids = [roster.batch_id() for roster in base_skill_rosters]
    assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id=ANY(%s)",
                 (base_skill_ids,), owner=True) == 0
    v2_definition = ("SELECT pg_get_functiondef('public.collection_consume_evaluation_request_v2("
                     "uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)'::regprocedure)")
    original_v2 = p.sql(v2_definition, owner=True)
    install(p, 986)
    install(p, 986)
    assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id=ANY(%s)",
                 (base_skill_ids,), owner=True) == 0

    roster_rows = p.sql(
        "SELECT jsonb_object_agg(batch_id,to_jsonb(r)) "
        "FROM collection_evaluation_rosters r WHERE batch_id=ANY(%s)",
        (base_skill_ids,), owner=True)
    assert set(roster_rows) == set(base_skill_ids)
    assert all(row["route_map"] == {base_skill_ranked.MINI: "primeintellect/flex"}
               and row["slot_caps"] == {base_skill_ranked.MINI: 5000}
               and row["canary_slots"] == [0, 1]
               and row["max_unique_requests"] == 64
               for row in roster_rows.values())

    batch_rows = p.sql(
        "SELECT jsonb_object_agg(batch_id,to_jsonb(b)) "
        "FROM collection_batches b WHERE batch_id=ANY(%s)",
        (base_skill_ids,), owner=True)
    for roster in base_skill_rosters:
        row = batch_rows[roster.batch_id()]
        manifest = roster.manifest()
        assert row["mode"] == "live"
        assert row["harness_commit"] == roster.SOURCE
        assert row["scenario_ids"] == [case["scenario_id"] for case in manifest["cases"]]
        assert row["models"] == [base_skill_ranked.MINI] * roster.COUNT
        assert row["prices"] == {base_skill_ranked.MINI: 0}
        assert row["budgets"] == {base_skill_ranked.MINI: 5000}
        assert row["experiment_terms_hash"] == manifest["terms_sha256"]
        spec = roster.load(manifest)
        assert scorecard_plan(spec, 0) == {
            "selected_slots": 2, "selected_cap_microusd": 10000,
            "scope_sha256": {
                "base-skills-qualification-v2":
                    "4b668c374f990e5571392ef98be08d6436d641cffe6ff92c40961e36c861ecb6",
                "base-skills-workflow-v4":
                    "08d5b410c60a1841f8f33d22b4c951cab080d82b6b315353b0098b62a4993ad0",
            }[roster.ID],
        }
        assert scorecard_plan(spec, 2) == {
            "selected_slots": 8, "selected_cap_microusd": 40000,
            "scope_sha256": {
                "base-skills-qualification-v2":
                    "898073f870b83e96f5a98263ad6e20273b1c8b3a48fde6efcd35f5b559f4e32b",
                "base-skills-workflow-v4":
                    "9622778637ad0b6e96f122f23a0c222cc7686147ba27b6e005c9a6b7199e4497",
            }[roster.ID],
        }

    scopes = p.sql(
        "SELECT jsonb_agg(jsonb_build_array(scope_sha256,slot_count,max_spend_microusd) "
        "ORDER BY scope_sha256) FROM arena_ops.approved_scopes "
        "WHERE enabled AND scope_sha256=ANY(%s)",
        ([
            "4b668c374f990e5571392ef98be08d6436d641cffe6ff92c40961e36c861ecb6",
            "898073f870b83e96f5a98263ad6e20273b1c8b3a48fde6efcd35f5b559f4e32b",
            "08d5b410c60a1841f8f33d22b4c951cab080d82b6b315353b0098b62a4993ad0",
            "9622778637ad0b6e96f122f23a0c222cc7686147ba27b6e005c9a6b7199e4497",
        ],), owner=True)
    assert {tuple(row) for row in scopes} == {
        ("4b668c374f990e5571392ef98be08d6436d641cffe6ff92c40961e36c861ecb6", 2, 10000),
        ("898073f870b83e96f5a98263ad6e20273b1c8b3a48fde6efcd35f5b559f4e32b", 8, 40000),
        ("08d5b410c60a1841f8f33d22b4c951cab080d82b6b315353b0098b62a4993ad0", 2, 10000),
        ("9622778637ad0b6e96f122f23a0c222cc7686147ba27b6e005c9a6b7199e4497", 8, 40000),
    }
    release = p.sql(
        "SELECT pg_get_functiondef('public.collection_evaluation_release_v1(text)'::regprocedure)",
        owner=True)
    single_turn = p.sql(
        "SELECT pg_get_functiondef('public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure)",
        owner=True)
    job_row = p.sql(v2_definition, owner=True)
    assert job_row == original_v2
    evaluation_guard = p.sql(
        "SELECT pg_get_functiondef('public.collection_evaluation_job_guard_v1()'::regprocedure)",
        owner=True)
    assert all(batch in release and batch in single_turn and batch not in job_row
               for batch in base_skill_ids)
    assert "THEN total <> 10 ELSE total NOT IN (72,80,96,160,200,600,800,1240,1520) END" in single_turn
    assert "THEN total <> 10 ELSE total NOT IN (72,80,96,160,200,600,800,1240,1520) END" in evaluation_guard

    # Select both signed receipts as the queue operator would, then prove the
    # database still admits only the two opening canaries until both eval-0
    # grants settle. The migration itself made no selection.
    qualification, workflow = base_skill_rosters
    q_batch = qualification.batch_id()
    q_data = batch_rows[q_batch]
    q_routes = {base_skill_ranked.MINI: "primeintellect/flex"}
    q_cases = q_data["scenario_ids"]
    q_models = q_data["models"]
    q_caps = q_data["budgets"]
    with TemporaryDirectory() as receipt_dir:
        canary_path = Path(receipt_dir) / "qualification-canary.json"
        remainder_path = Path(receipt_dir) / "qualification-remainder.json"
        assert scorecard_plan(qualification.load(qualification.manifest()), 0, canary_path)["selected_slots"] == 2
        assert scorecard_plan(qualification.load(qualification.manifest()), 2, remainder_path)["selected_slots"] == 8
        for path in (canary_path, remainder_path):
            result = p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)",
                           (path.read_text(encoding="utf-8"),), owner=True)
            assert result["changed_count"] == (2 if path == canary_path else 8)

    assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id=%s", (q_batch,), owner=True) == 10
    first = claim_eval(q_batch, q_data["harness_commit"], q_cases, q_models, q_caps, q_routes, base_skill_ranked.MINI)
    assert first["slot"] == 0 and first["attempt"] == 1
    assert claim_eval(q_batch, q_data["harness_commit"], q_cases, q_models, q_caps, q_routes, base_skill_ranked.MINI) is None
    grant = settle_eval(first, "primeintellect/flex", "base-skill-qualification-0",
                        roster=q_batch, other_roster=workflow.batch_id(), plain_refused=True)
    assert grant["authorized"] is True and grant["request_hash"] == digest("req-base-skill-qualification-0")
    second = claim_eval(q_batch, q_data["harness_commit"], q_cases, q_models, q_caps, q_routes, base_skill_ranked.MINI)
    assert second["slot"] == 1
    grant = settle_eval(second, "primeintellect/flex", "base-skill-qualification-1",
                        roster=q_batch, other_roster=workflow.batch_id(), plain_refused=True)
    assert grant["authorized"] is True and grant["request_hash"] == digest("req-base-skill-qualification-1")
    third = claim_eval(q_batch, q_data["harness_commit"], q_cases, q_models, q_caps, q_routes, base_skill_ranked.MINI)
    assert third["slot"] == 2
    settle_eval(third, "primeintellect/flex", "base-skill-qualification-2",
                roster=q_batch, other_roster=workflow.batch_id(), plain_refused=True, extra_turn_blocked=True)

    # The blocked extra turn leaves a running synthetic lease. Release it before the next arm.
    assert p.rpc("finish", third["job_id"], token, "failed", Json({}), None, 205)["status"] == "failed"

    # 987 registers the 24 model/lane domain scorecards. Keep this separate
    # from 986: the two legacy rosters above must remain an immutable baseline.
    from lab_arena.collection_base_skills import DOMAIN_ROSTERS

    domain_ids = [roster.batch_id() for roster in DOMAIN_ROSTERS]
    legacy_roster_rows = p.sql(
        "SELECT jsonb_object_agg(batch_id,to_jsonb(r)) "
        "FROM collection_evaluation_rosters r WHERE batch_id=ANY(%s)",
        ([roster.batch_id() for roster in base_skill_rosters],), owner=True)
    legacy_batch_rows = p.sql(
        "SELECT jsonb_object_agg(batch_id,to_jsonb(b)) "
        "FROM collection_batches b WHERE batch_id=ANY(%s)",
        ([roster.batch_id() for roster in base_skill_rosters],), owner=True)
    legacy_scope_rows = p.sql(
        "SELECT jsonb_agg(jsonb_build_array(scope_sha256,purpose,slot_count,max_spend_microusd,enabled) "
        "ORDER BY scope_sha256) FROM arena_ops.approved_scopes "
        "WHERE enabled AND scope_sha256=ANY(%s)",
        ([row[0] for row in scopes],), owner=True)
    assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id=ANY(%s)",
                 (domain_ids,), owner=True) == 0

    install(p, 987)
    first_domain_rosters = p.sql(
        "SELECT jsonb_agg(jsonb_build_array(batch_id,to_jsonb(r)) ORDER BY batch_id) "
        "FROM collection_evaluation_rosters r WHERE batch_id=ANY(%s)",
        (domain_ids,), owner=True)
    first_domain_batches = p.sql(
        "SELECT jsonb_agg(jsonb_build_array(batch_id,to_jsonb(b)) ORDER BY batch_id) "
        "FROM collection_batches b WHERE batch_id=ANY(%s)",
        (domain_ids,), owner=True)
    domain_scope_rows = p.sql(
        "SELECT jsonb_agg(jsonb_build_array(scope_sha256,purpose,slot_count,max_spend_microusd,enabled) "
        "ORDER BY scope_sha256) FROM arena_ops.approved_scopes "
        "WHERE enabled AND scope_sha256=ANY(%s)",
        ([scorecard_plan(r.load(r.manifest()), start)["scope_sha256"]
          for r in DOMAIN_ROSTERS for start in (0, 2)],),
        owner=True)
    assert len(domain_ids) == 24
    assert len(first_domain_rosters) == 24
    assert len(first_domain_batches) == 24
    assert len(domain_scope_rows) == 48

    domain_rows = p.sql(
        "SELECT jsonb_object_agg(batch_id,to_jsonb(r)) "
        "FROM collection_evaluation_rosters r WHERE batch_id=ANY(%s)",
        (domain_ids,), owner=True)
    domain_batches = p.sql(
        "SELECT jsonb_object_agg(batch_id,to_jsonb(b)) "
        "FROM collection_batches b WHERE batch_id=ANY(%s)",
        (domain_ids,), owner=True)
    expected_scopes = {}
    for roster in DOMAIN_ROSTERS:
        batch = roster.batch_id()
        manifest = roster.manifest()
        row = domain_rows[batch]
        assert row["namespace"] == "evaluation"
        assert row["purpose"] == "evaluation_chat_v1"
        assert row["route_map"] == roster.ROUTES
        assert row["slot_caps"] == {roster.MODEL: roster.CAP_MICROUSD}
        assert row["canary_slots"] == [0, 1]
        assert row["max_unique_requests"] == 64

        batch_row = domain_batches[batch]
        assert batch_row["mode"] == "live"
        assert batch_row["harness_commit"] == roster.SOURCE
        assert batch_row["scenario_ids"] == [roster.scenario_for(i) for i in range(roster.COUNT)]
        assert batch_row["models"] == [roster.MODEL] * roster.COUNT
        assert batch_row["prices"] == {roster.MODEL: 0}
        assert batch_row["budgets"] == {roster.MODEL: roster.CAP_MICROUSD}
        assert batch_row["experiment_terms_hash"] == manifest["terms_sha256"]

        spec = roster.load(manifest)
        for start, count in ((0, 2), (2, 8)):
            planned = scorecard_plan(spec, start)
            expected_scopes[planned["scope_sha256"]] = (
                planned["selected_slots"], planned["selected_cap_microusd"], batch,
                "canary" if start == 0 else "remainder",
            )
    assert len(expected_scopes) == 48
    observed_scopes = {row[0]: tuple(row[1:]) for row in domain_scope_rows}
    assert set(observed_scopes) == set(expected_scopes)
    for scope_hash, (slots, spend, batch, window) in expected_scopes.items():
        purpose, observed_slots, observed_spend, enabled = observed_scopes[scope_hash]
        assert purpose.startswith("SN71") and batch.split("pool-", 1)[-1][:8] in purpose
        assert window in purpose and observed_slots == slots and observed_spend == spend and enabled

    # Re-applying 987 must be a byte-for-byte no-op for its rows and scopes.
    install(p, 987)
    assert p.sql(
        "SELECT jsonb_agg(jsonb_build_array(batch_id,to_jsonb(r)) ORDER BY batch_id) "
        "FROM collection_evaluation_rosters r WHERE batch_id=ANY(%s)",
        (domain_ids,), owner=True) == first_domain_rosters
    assert p.sql(
        "SELECT jsonb_agg(jsonb_build_array(batch_id,to_jsonb(b)) ORDER BY batch_id) "
        "FROM collection_batches b WHERE batch_id=ANY(%s)",
        (domain_ids,), owner=True) == first_domain_batches
    assert p.sql(
        "SELECT jsonb_agg(jsonb_build_array(scope_sha256,purpose,slot_count,max_spend_microusd,enabled) "
        "ORDER BY scope_sha256) FROM arena_ops.approved_scopes "
        "WHERE enabled AND scope_sha256=ANY(%s)",
        (list(expected_scopes),), owner=True) == domain_scope_rows

    # 987 may extend the named single-turn/release predicates and the dispatch
    # allow-list, but must not change the legacy rows or open the v2 job path.
    assert p.sql(
        "SELECT jsonb_object_agg(batch_id,to_jsonb(r)) "
        "FROM collection_evaluation_rosters r WHERE batch_id=ANY(%s)",
        ([roster.batch_id() for roster in base_skill_rosters],), owner=True) == legacy_roster_rows
    assert p.sql(
        "SELECT jsonb_object_agg(batch_id,to_jsonb(b)) "
        "FROM collection_batches b WHERE batch_id=ANY(%s)",
        ([roster.batch_id() for roster in base_skill_rosters],), owner=True) == legacy_batch_rows
    assert p.sql(
        "SELECT jsonb_agg(jsonb_build_array(scope_sha256,purpose,slot_count,max_spend_microusd,enabled) "
        "ORDER BY scope_sha256) FROM arena_ops.approved_scopes "
        "WHERE enabled AND scope_sha256=ANY(%s)",
        ([row[0] for row in scopes],), owner=True) == legacy_scope_rows
    release = p.sql(
        "SELECT pg_get_functiondef('public.collection_evaluation_release_v1(text)'::regprocedure)",
        owner=True)
    single_turn = p.sql(
        "SELECT pg_get_functiondef('public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure)",
        owner=True)
    dispatch = p.sql(
        "SELECT pg_get_functiondef('public.collection_dispatch_vault_reservation_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure)",
        owner=True)
    job_row = p.sql(v2_definition, owner=True)
    mini_domain_ids = [roster.batch_id() for roster in DOMAIN_ROSTERS
                       if roster.MODEL == base_skill_ranked.MINI]
    non_mini_domain_ids = [roster.batch_id() for roster in DOMAIN_ROSTERS
                           if roster.MODEL != base_skill_ranked.MINI]
    assert all(batch in release and batch in single_turn and batch in dispatch and batch not in job_row
               for batch in mini_domain_ids)
    assert all(batch in release and batch in single_turn and batch not in dispatch and batch not in job_row
               for batch in non_mini_domain_ids)
    assert all(batch in release and batch in single_turn and batch in dispatch and batch not in job_row
               for batch in (roster.batch_id() for roster in base_skill_rosters))

    # Submit the signed 2+8 scopes exactly as the queue operator does, then
    # cover every model arm once. The metadata/scope loop above covers all 24
    # lane rosters; this keeps the synthetic gateway proof bounded to 8 arms.
    end_to_end_rosters = [r for r in DOMAIN_ROSTERS if r.lane == "research"]
    assert len({r.arm for r in end_to_end_rosters}) == len(end_to_end_rosters) == 8
    for roster in end_to_end_rosters:
        batch = roster.batch_id()
        data = domain_batches[batch]
        routes = roster.ROUTES
        with TemporaryDirectory() as receipt_dir:
            canary_path = Path(receipt_dir) / (roster.ID + "-canary.json")
            remainder_path = Path(receipt_dir) / (roster.ID + "-remainder.json")
            assert scorecard_plan(roster.load(roster.manifest()), 0, canary_path)["selected_slots"] == 2
            assert scorecard_plan(roster.load(roster.manifest()), 2, remainder_path)["selected_slots"] == 8
            for path, count in ((canary_path, 2), (remainder_path, 8)):
                result = p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)",
                               (path.read_text(encoding="utf-8"),), owner=True)
                assert result["changed_count"] == count
        assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id=%s", (batch,), owner=True) == 10
        model = roster.MODEL
        caps = data["budgets"]
        cases = data["scenario_ids"]
        models = data["models"]
        first = claim_eval(batch, data["harness_commit"], cases, models, caps, routes, model)
        assert first and first["slot"] == 0, roster.prefix
        assert claim_eval(batch, data["harness_commit"], cases, models, caps, routes, model) is None
        settle_eval(first, routes[model], "domain-" + roster.ID + "-0",
                    roster=batch, other_roster=q_batch, plain_refused=True)
        second = claim_eval(batch, data["harness_commit"], cases, models, caps, routes, model)
        assert second and second["slot"] == 1, roster.prefix
        settle_eval(second, routes[model], "domain-" + roster.ID + "-1",
                    roster=batch, other_roster=q_batch, plain_refused=True)
        third = claim_eval(batch, data["harness_commit"], cases, models, caps, routes, model)
        assert third and third["slot"] == 2, roster.prefix
        settle_eval(third, routes[model], "domain-" + roster.ID + "-2",
                    roster=batch, other_roster=q_batch, plain_refused=True, extra_turn_blocked=True)
        assert p.rpc("finish", third["job_id"], token, "failed", Json({}), None, 205)["status"] == "failed"

    # 990 registers the nine frozen decision diagnostics after 987. Keep the
    # registration separate from 987: it must add only named rows/scopes and
    # the same v1-only single-turn admission, without opening the job-row path.
    from lab_arena.collection_base_skills import DECISION_ROSTERS

    decision_ids = [roster.batch_id() for roster in DECISION_ROSTERS]
    assert len(decision_ids) == len(set(decision_ids)) == 9
    assert not set(decision_ids).intersection(domain_ids)
    assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id=ANY(%s)",
                 (decision_ids,), owner=True) == 0

    old_domain_rosters = p.sql(
        "SELECT jsonb_agg(jsonb_build_array(batch_id,to_jsonb(r)) ORDER BY batch_id) "
        "FROM collection_evaluation_rosters r WHERE batch_id=ANY(%s)",
        (domain_ids,), owner=True)
    old_domain_batches = p.sql(
        "SELECT jsonb_agg(jsonb_build_array(batch_id,to_jsonb(b)) ORDER BY batch_id) "
        "FROM collection_batches b WHERE batch_id=ANY(%s)",
        (domain_ids,), owner=True)
    old_domain_scopes = p.sql(
        "SELECT jsonb_agg(jsonb_build_array(scope_sha256,purpose,slot_count,max_spend_microusd,enabled) "
        "ORDER BY scope_sha256) FROM arena_ops.approved_scopes "
        "WHERE enabled AND scope_sha256=ANY(%s)",
        (list(expected_scopes),), owner=True)

    install(p, 990)
    decision_rows = p.sql(
        "SELECT jsonb_object_agg(batch_id,to_jsonb(r)) "
        "FROM collection_evaluation_rosters r WHERE batch_id=ANY(%s)",
        (decision_ids,), owner=True)
    decision_batches = p.sql(
        "SELECT jsonb_object_agg(batch_id,to_jsonb(b)) "
        "FROM collection_batches b WHERE batch_id=ANY(%s)",
        (decision_ids,), owner=True)
    decision_scope_hashes = [
        scorecard_plan(roster.load(roster.manifest()), start)["scope_sha256"]
        for roster in DECISION_ROSTERS for start in (0, 2)
    ]
    assert len(decision_scope_hashes) == len(set(decision_scope_hashes)) == 18
    decision_scope_rows = p.sql(
        "SELECT jsonb_agg(jsonb_build_array(scope_sha256,purpose,slot_count,max_spend_microusd,enabled) "
        "ORDER BY scope_sha256) FROM arena_ops.approved_scopes "
        "WHERE enabled AND scope_sha256=ANY(%s)",
        (decision_scope_hashes,), owner=True)

    assert len(decision_rows) == len(decision_batches) == 9
    assert sum(roster.COUNT * roster.CAP_MICROUSD for roster in DECISION_ROSTERS) == 195000
    expected_decision_scopes = {}
    for roster in DECISION_ROSTERS:
        batch = roster.batch_id()
        manifest = roster.manifest()
        row = decision_rows[batch]
        assert row["namespace"] == "evaluation"
        assert row["purpose"] == "evaluation_chat_v1"
        assert row["route_map"] == roster.ROUTES
        assert row["slot_caps"] == {roster.MODEL: roster.CAP_MICROUSD}
        assert row["canary_slots"] == [0, 1]
        assert row["max_unique_requests"] == 64

        batch_row = decision_batches[batch]
        assert batch_row["mode"] == "live"
        assert batch_row["harness_commit"] == roster.SOURCE
        assert batch_row["scenario_ids"] == [roster.scenario_for(i) for i in range(roster.COUNT)]
        assert batch_row["models"] == [roster.MODEL] * roster.COUNT
        assert batch_row["prices"] == {roster.MODEL: 0}
        assert batch_row["budgets"] == {roster.MODEL: roster.CAP_MICROUSD}
        assert batch_row["experiment_terms_hash"] == manifest["terms_sha256"]

        spec = roster.load(manifest)
        for start, count in ((0, 2), (2, 8)):
            planned = scorecard_plan(spec, start)
            expected_decision_scopes[planned["scope_sha256"]] = (
                planned["selected_slots"], planned["selected_cap_microusd"], batch,
                "canary" if start == 0 else "remainder",
            )
    assert len(expected_decision_scopes) == 18
    observed_decision_scopes = {row[0]: tuple(row[1:]) for row in decision_scope_rows}
    assert len(observed_decision_scopes) == 18
    assert set(observed_decision_scopes) == set(expected_decision_scopes)
    assert sum(row[1] for row in observed_decision_scopes.values()) == 90
    assert sum(row[2] for row in observed_decision_scopes.values()) == 195000
    for scope_hash, (slots, spend, batch, window) in expected_decision_scopes.items():
        purpose, observed_slots, observed_spend, enabled = observed_decision_scopes[scope_hash]
        assert purpose.startswith("SN71") and batch.split("pool-", 1)[-1][:8] in purpose
        assert window in purpose and observed_slots == slots and observed_spend == spend and enabled

    release = p.sql(
        "SELECT pg_get_functiondef('public.collection_evaluation_release_v1(text)'::regprocedure)",
        owner=True)
    single_turn = p.sql(
        "SELECT pg_get_functiondef('public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure)",
        owner=True)
    dispatch = p.sql(
        "SELECT pg_get_functiondef('public.collection_dispatch_vault_reservation_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure)",
        owner=True)
    job_row = p.sql(v2_definition, owner=True)
    mini_decision_ids = [roster.batch_id() for roster in DECISION_ROSTERS
                         if roster.MODEL in (base_skill_ranked.MINI,)]
    non_mini_decision_ids = [roster.batch_id() for roster in DECISION_ROSTERS
                             if roster.MODEL not in (base_skill_ranked.MINI,)]
    assert all(batch in release and batch in single_turn and batch in dispatch and batch not in job_row
               for batch in mini_decision_ids)
    assert all(batch in release and batch in single_turn and batch not in dispatch and batch not in job_row
               for batch in non_mini_decision_ids)

    # Re-applying 990 must not rewrite any new row, 987 row/scope, function
    # definition or synthetic-key constraint.
    first_decision_rosters = p.sql(
        "SELECT jsonb_agg(jsonb_build_array(batch_id,to_jsonb(r)) ORDER BY batch_id) "
        "FROM collection_evaluation_rosters r WHERE batch_id=ANY(%s)",
        (decision_ids,), owner=True)
    first_decision_batches = p.sql(
        "SELECT jsonb_agg(jsonb_build_array(batch_id,to_jsonb(b)) ORDER BY batch_id) "
        "FROM collection_batches b WHERE batch_id=ANY(%s)",
        (decision_ids,), owner=True)
    function_defs = (release, single_turn, dispatch, job_row)
    constraint = p.sql(
        "SELECT pg_get_expr(conbin,conrelid) FROM pg_constraint "
        "WHERE conrelid='public.collection_jobs'::regclass "
        "AND conname='collection_synthetic_key_scope' AND contype='c'",
        owner=True)
    install(p, 990)
    assert p.sql(
        "SELECT jsonb_agg(jsonb_build_array(batch_id,to_jsonb(r)) ORDER BY batch_id) "
        "FROM collection_evaluation_rosters r WHERE batch_id=ANY(%s)",
        (decision_ids,), owner=True) == first_decision_rosters
    assert p.sql(
        "SELECT jsonb_agg(jsonb_build_array(batch_id,to_jsonb(b)) ORDER BY batch_id) "
        "FROM collection_batches b WHERE batch_id=ANY(%s)",
        (decision_ids,), owner=True) == first_decision_batches
    assert p.sql(
        "SELECT jsonb_agg(jsonb_build_array(scope_sha256,purpose,slot_count,max_spend_microusd,enabled) "
        "ORDER BY scope_sha256) FROM arena_ops.approved_scopes "
        "WHERE enabled AND scope_sha256=ANY(%s)",
        (decision_scope_hashes,), owner=True) == decision_scope_rows
    assert tuple(p.sql(query, owner=True) for query in (
        "SELECT pg_get_functiondef('public.collection_evaluation_release_v1(text)'::regprocedure)",
        "SELECT pg_get_functiondef('public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure)",
        "SELECT pg_get_functiondef('public.collection_dispatch_vault_reservation_v1(uuid,text,text,text,text,text,text,text,bigint,uuid)'::regprocedure)",
        v2_definition,
    )) == function_defs
    assert p.sql(
        "SELECT pg_get_expr(conbin,conrelid) FROM pg_constraint "
        "WHERE conrelid='public.collection_jobs'::regclass "
        "AND conname='collection_synthetic_key_scope' AND contype='c'",
        owner=True) == constraint
    assert p.sql(
        "SELECT jsonb_agg(jsonb_build_array(batch_id,to_jsonb(r)) ORDER BY batch_id) "
        "FROM collection_evaluation_rosters r WHERE batch_id=ANY(%s)",
        (domain_ids,), owner=True) == old_domain_rosters
    assert p.sql(
        "SELECT jsonb_agg(jsonb_build_array(batch_id,to_jsonb(b)) ORDER BY batch_id) "
        "FROM collection_batches b WHERE batch_id=ANY(%s)",
        (domain_ids,), owner=True) == old_domain_batches
    assert p.sql(
        "SELECT jsonb_agg(jsonb_build_array(scope_sha256,purpose,slot_count,max_spend_microusd,enabled) "
        "ORDER BY scope_sha256) FROM arena_ops.approved_scopes "
        "WHERE enabled AND scope_sha256=ANY(%s)",
        (list(expected_scopes),), owner=True) == old_domain_scopes

    # Exercise the existing signed 2+8 selection/claim path for one new Mini
    # roster without opening any additional execution route.
    proof = next(roster for roster in DECISION_ROSTERS
                 if roster.arm == "A134" and roster.lane == "research")
    batch = proof.batch_id()
    data = decision_batches[batch]
    with TemporaryDirectory() as receipt_dir:
        canary_path = Path(receipt_dir) / (proof.ID + "-canary.json")
        remainder_path = Path(receipt_dir) / (proof.ID + "-remainder.json")
        assert scorecard_plan(proof.load(proof.manifest()), 0, canary_path)["selected_slots"] == 2
        assert scorecard_plan(proof.load(proof.manifest()), 2, remainder_path)["selected_slots"] == 8
        for path, count in ((canary_path, 2), (remainder_path, 8)):
            result = p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)",
                           (path.read_text(encoding="utf-8"),), owner=True)
            assert result["changed_count"] == count
    assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id=%s", (batch,), owner=True) == 10
    model = proof.MODEL
    routes = proof.ROUTES
    caps = data["budgets"]
    cases = data["scenario_ids"]
    models = data["models"]
    first = claim_eval(batch, data["harness_commit"], cases, models, caps, routes, model)
    assert first and first["slot"] == 0
    assert claim_eval(batch, data["harness_commit"], cases, models, caps, routes, model) is None
    settle_eval(first, routes[model], "decision-" + proof.ID + "-0",
                roster=batch, other_roster=q_batch, plain_refused=True)
    second = claim_eval(batch, data["harness_commit"], cases, models, caps, routes, model)
    assert second and second["slot"] == 1
    settle_eval(second, routes[model], "decision-" + proof.ID + "-1",
                roster=batch, other_roster=q_batch, plain_refused=True)
    third = claim_eval(batch, data["harness_commit"], cases, models, caps, routes, model)
    assert third and third["slot"] == 2
    settle_eval(third, routes[model], "decision-" + proof.ID + "-2",
                roster=batch, other_roster=q_batch, plain_refused=True, extra_turn_blocked=True)
    assert p.rpc("finish", third["job_id"], token, "failed", Json({}), None, 205)["status"] == "failed"

    # Mini calibration and workflow evaluation share the capped one-turn path. Installing
    # the roster twice must neither select a draw nor change earlier batches.
    from lab_arena.collection_base_skills import (
        BOUNDARY_ROSTERS, CHALLENGE_ROSTERS, CONTRAST_ROSTERS, FRAGMENT_ROSTERS, MOPD_ROSTERS,
        BUDGET_ROSTERS, FIELD_ROSTERS, JOURNEY_ROSTERS, MINI_OUTPUT_ROSTERS, MINI_REASONING_ROSTERS,
        MINI_REPAIR_ROSTERS,
        REPAIR_ROSTERS, RESERVATION_ROSTERS, WORKFLOW_ROSTERS,
    )

    def check_skill_registration(migration, cohort, count, *, enabled_prefixes=None):
        cohort_ids = [r.batch_id() for r in cohort]
        assert len(set(cohort_ids)) == count
        for _ in range(2):
            install(p, migration)
            assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id=ANY(%s)",
                         (cohort_ids,), owner=True) == 0
            assert p.sql("SELECT jsonb_object_agg(batch_id,to_jsonb(b)) FROM collection_batches b "
                         "WHERE batch_id=ANY(%s)", (decision_ids,), owner=True) == decision_batches
            for r in cohort:
                assert p.sql("SELECT to_jsonb(r) FROM collection_evaluation_rosters r WHERE batch_id=%s",
                             (r.batch_id(),), owner=True)["slot_caps"] == {r.MODEL: r.CAP_MICROUSD}
                for start in (0, *range(2, r.COUNT, 20)):
                    receipt = scorecard_plan(r.load(r.manifest()), start)
                    enabled = enabled_prefixes is None or r.prefix in enabled_prefixes
                    assert p.sql("SELECT max_spend_microusd FROM arena_ops.approved_scopes "
                                 "WHERE enabled=%s AND scope_sha256=%s AND slot_count=%s",
                                 (enabled, receipt["scope_sha256"], receipt["selected_slots"]), owner=True
                                 ) == receipt["selected_cap_microusd"]

    check_skill_registration(991, MOPD_ROSTERS, 8)
    check_skill_registration(992, BOUNDARY_ROSTERS, 8)
    install(p, 993)
    check_skill_registration(994, CHALLENGE_ROSTERS, 24)

    def check_skill_lease(sample):
        with TemporaryDirectory() as receipt_dir:
            receipt = Path(receipt_dir) / f"{sample.prefix}-canary.json"
            scorecard_plan(sample.load(sample.manifest()), 0, receipt)
            result = p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)",
                           (receipt.read_text(encoding="utf-8"),), owner=True)
            assert result["changed_count"] == 2
        job = claim_eval(sample.batch_id(), sample.SOURCE, [sample.scenario_for(i) for i in range(sample.COUNT)],
                         [sample.MODEL] * sample.COUNT, {sample.MODEL: sample.CAP_MICROUSD}, sample.ROUTES, sample.MODEL)
        assert job and job["slot"] == 0
        settle_eval(job, sample.ROUTES[sample.MODEL], f"{sample.prefix}-0", roster=sample.batch_id(),
                    other_roster=decision_ids[0], plain_refused=True, extra_turn_blocked=True)
        assert p.rpc("finish", job["job_id"], token, "failed", Json({}), None, 205)["status"] == "failed"

    # Exercise every route on a real local lease. Refuse both a different roster and a second turn.
    samples = [r for r in CHALLENGE_ROSTERS if not r.lane]
    assert len({r.MODEL for r in samples}) == len(samples) == 6
    for sample in [MOPD_ROSTERS[0], *samples]:
        check_skill_lease(sample)

    # Migration 993: the open-serving contact-P9 screen (Poet card open-serving-p9-screen-2026-12-16). Four
    # single-model rosters at provider-default reasoning, each on its one strict zero-retention route. Only the
    # ten-unit audit pilot is approved: the canary (slots 0-1) first, then slots 2-5 and 6-9; nothing after.
    install(p, 992)  # the base-skill boundary rosters, which production applied first
    install(p, 993)
    install(p, 993)
    serving = collection_p_panel_spec.SERVING_STAGES
    assert p.sql("SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) FROM arena_ops.approved_scopes "
                 "WHERE enabled AND purpose LIKE %s", ("SN71 P-panel open-serving screen %",), owner=True) == [
                     12, 40, 6_000_000]
    run_solo_canaries(serving)
    for stage in serving:
        (model, _), = collection_p_panel_spec.stage_routes(stage).items()
        nb_batch, nb_cases = named_rosters[stage][:2]
        with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
            prioritize(stage, "slots:2-10", True)
        for first, end in ((2, 6), (6, 10)):
            selected = prioritize(stage, f"slots:{first}-{end}", True)
            assert (selected["applied"], selected["slot_count"]) == (True, end - first)
            for slot in range(first, end):
                job = claim_named(stage, model)
                assert (job["batch_id"], job["slot"], job["scenario_id"], job["budget_microusd"]) == (
                    nb_batch, slot, nb_cases[slot], 150_000)
                settle_eval(job, named_rosters[stage][4][model], f"p-panel-{stage}-{slot}", extra_turn_allowed=True,
                            roster=nb_batch, other_roster=rr_batch, plain_refused=True)
        assert claim_named(stage, model) is None
        with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
            prioritize(stage, "slots:10-26", True)

    # 995 extends the P9 predicates and approvals tested above. It must follow
    # the original 993 replay and its checks for unapproved slots.
    install(p, 995)
    check_skill_registration(996, FRAGMENT_ROSTERS, 8)
    install(p, 997)
    # 998 is deliberately inert until the owner presents the independent
    # resume/journal/API digests in one activation transaction.  Applying it
    # twice must not select or create any Mini work.
    install(p, 998)
    install(p, 998)
    # Run the refusal change with the production recovery join in place.
    assert p.sql(canary_sql, (kimi_batch,), owner=True) is True
    install(p, 1095)
    install(p, 1095)
    assert p.sql(canary_sql, (kimi_batch,), owner=True) is False
    assert not complete_if(refused_receipt % 0)
    assert p.sql("SELECT reason FROM public.collection_evaluation_release_v1(%s)", (kimi_batch,), owner=True) == "unsettled_charge"
    assert sonnet_state() == ("unsettled_charge", [])
    assert p.sql(unpriced_receipts, (pr_batch,), owner=True) == [4, 4]
    assert not p.sql("SELECT arena_ops.mini_fragment_recovery_active_v1()", owner=True)
    assert p.sql("SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(%s)",
                 ([r.batch_id() for r in FRAGMENT_ROSTERS],), owner=True) == 0
    assert p.sql("SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(%s)",
                 ([r.batch_id() for r in FRAGMENT_ROSTERS],), owner=True) == 0
    assert p.sql("SELECT jsonb_agg(convalidated ORDER BY conname) FROM pg_constraint "
                 "WHERE conrelid='public.collection_jobs'::regclass "
                 "AND conname IN ('collection_jobs_check5','collection_synthetic_key_scope')",
                 owner=True) == [True, True]
    with pytest.raises(p.driver.Error, match="SQL evidence is incomplete"):
        p.sql("SELECT arena_ops.activate_mini_fragment_recovery_v1(%s,%s,%s)",
              ("116a4fb2ff1128c2dcdf0df7b9b727bf727ee9a2e737f2bd6ea915ebbefff7a0",
               "fe4e3cb739b5ce94bd56453f94b0e704d6a490de283599858b71bcec0ed5c5df",
               "ec11ba02f52dce10e3a8c247820403594864c93aafc5a6f8f605e533b97b3ad3"), owner=True)

    # Build the SQL proof in this disposable database with native leases.  The
    # job hashes are fixture-local; every other target field stays pinned to
    # the 998 manifest so this exercises the same exact-row proof.
    targets = p.sql(
        "SELECT jsonb_agg(to_jsonb(t) ORDER BY batch_id,slot) "
        "FROM arena_ops.mini_fragment_recovery_targets_v1() t", owner=True)
    target_by_slot = {(row["batch_id"], row["slot"]): row for row in targets}
    local_jobs = {}
    for roster in FRAGMENT_ROSTERS:
        with TemporaryDirectory() as receipt_dir:
            receipt = Path(receipt_dir) / f"{roster.prefix}-canary.json"
            scorecard_plan(roster.load(roster.manifest()), 0, receipt)
            result = p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)",
                           (receipt.read_text(encoding="utf-8"),), owner=True)
            assert result["changed_count"] == 2
        cases = [roster.scenario_for(i) for i in range(roster.COUNT)]
        models = [roster.MODEL] * roster.COUNT
        caps = {roster.MODEL: roster.CAP_MICROUSD}
        for slot in (0, 1):
            job = claim_eval(roster.batch_id(), roster.SOURCE, cases, models, caps,
                             roster.ROUTES, roster.MODEL)
            assert (job["batch_id"], job["slot"], job["attempt"]) == (roster.batch_id(), slot, 1)
            target = target_by_slot[(roster.batch_id(), slot)]
            assert p.rpc("reserve_call", job["job_id"], token, target["request_id"],
                         "openrouter", target["request_hash"], target["reserved_microusd"])["status"] == "reserved"
            assert p.rpc("record_vault_call", job["job_id"], token, target["request_id"],
                         digest(""), None, None, 0, None)
            assert p.rpc("finish", job["job_id"], token, "failed", Json({}),
                         target["artifact_sha256"], 205)["status"] == "failed"
            local_jobs[(roster.batch_id(), slot)] = job["job_id"]

    body = p.sql(
        "SELECT pg_get_functiondef("
        "'arena_ops.mini_fragment_recovery_targets_v1()'::regprocedure)", owner=True)
    for key, job_id in local_jobs.items():
        old_hash = target_by_slot[key]["job_sha256"]
        body = body.replace("'" + old_hash + "'", "'" + digest(job_id) + "'")
    p.sql(body, owner=True)
    assert p.sql("SELECT count(*) FROM arena_ops.mini_fragment_recovery_targets_v1()", owner=True) == 16

    activated = p.sql(
        "SELECT arena_ops.activate_mini_fragment_recovery_v1(%s,%s,%s)",
        ("116a4fb2ff1128c2dcdf0df7b9b727bf727ee9a2e737f2bd6ea915ebbefff7a0",
         "fe4e3cb739b5ce94bd56453f94b0e704d6a490de283599858b71bcec0ed5c5df",
         "ec11ba02f52dce10e3a8c247820403594864c93aafc5a6f8f605e533b97b3ad3"), owner=True)
    assert activated["status"] == "activated" and activated["target_count"] == 16
    assert p.sql("SELECT arena_ops.activate_mini_fragment_recovery_v1(%s,%s,%s)",
                 ("116a4fb2ff1128c2dcdf0df7b9b727bf727ee9a2e737f2bd6ea915ebbefff7a0",
                  "fe4e3cb739b5ce94bd56453f94b0e704d6a490de283599858b71bcec0ed5c5df",
                  "ec11ba02f52dce10e3a8c247820403594864c93aafc5a6f8f605e533b97b3ad3"), owner=True)["status"] == "existing"

    # Activation exposes the canary batch as one deduplicated hint row; no
    # remainder is admitted until its ordinary signed remainder receipt.
    probe = FRAGMENT_ROSTERS[0]
    assert p.sql("SELECT count(*) FROM public.collection_hint_slots_v1() WHERE batch_id=%s",
                 (probe.batch_id(),), owner=True) == 1

    # One retry is paid and accepted; the second retry is deliberately failed.
    # The canary must stay closed, and no remainder may be claimed or selected.
    cases = [probe.scenario_for(i) for i in range(probe.COUNT)]
    models = [probe.MODEL] * probe.COUNT
    caps = {probe.MODEL: probe.CAP_MICROUSD}
    retry0 = claim_eval(probe.batch_id(), probe.SOURCE, cases, models, caps, probe.ROUTES, probe.MODEL)
    assert (retry0["slot"], retry0["attempt"]) == (0, 2)
    settle_eval(retry0, probe.ROUTES[probe.MODEL], "fragment-retry-paid", roster=probe.batch_id(),
                other_roster=FRAGMENT_ROSTERS[1].batch_id(), plain_refused=True)
    retry1 = claim_eval(probe.batch_id(), probe.SOURCE, cases, models, caps, probe.ROUTES, probe.MODEL)
    assert (retry1["slot"], retry1["attempt"]) == (1, 2)
    assert p.rpc("finish", retry1["job_id"], token, "failed", Json({}), None, 205)["status"] == "failed"
    assert p.sql("SELECT public.collection_evaluation_canary_complete_v1(%s)", (probe.batch_id(),), owner=True) is False
    assert claim_eval(probe.batch_id(), probe.SOURCE, cases, models, caps, probe.ROUTES, probe.MODEL) is None
    assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id=ANY(%s) AND slot>=2",
                 ([r.batch_id() for r in FRAGMENT_ROSTERS],), owner=True) == 0
    assert p.sql("SELECT count(*) FROM collection_jobs WHERE batch_id=ANY(%s) AND slot>=2",
                 ([r.batch_id() for r in FRAGMENT_ROSTERS],), owner=True) == 0

    # A separate batch proves the positive branch. Both recovered canaries are
    # accepted, but slots 2 through 9 still need their separate signed receipt.
    success = FRAGMENT_ROSTERS[1]
    cases = [success.scenario_for(i) for i in range(success.COUNT)]
    models = [success.MODEL] * success.COUNT
    caps = {success.MODEL: success.CAP_MICROUSD}
    retry0 = claim_eval(success.batch_id(), success.SOURCE, cases, models, caps,
                        success.ROUTES, success.MODEL)
    assert (retry0["slot"], retry0["attempt"]) == (0, 2)
    settle_eval(retry0, success.ROUTES[success.MODEL], "fragment-success-0",
                roster=success.batch_id(), other_roster=probe.batch_id(), plain_refused=True)
    retry1 = claim_eval(success.batch_id(), success.SOURCE, cases, models, caps,
                        success.ROUTES, success.MODEL)
    assert (retry1["slot"], retry1["attempt"]) == (1, 2)
    settle_eval(retry1, success.ROUTES[success.MODEL], "fragment-success-1",
                roster=success.batch_id(), other_roster=probe.batch_id(), plain_refused=True)
    assert p.sql("SELECT public.collection_evaluation_canary_complete_v1(%s)",
                 (success.batch_id(),), owner=True) is True
    assert claim_eval(success.batch_id(), success.SOURCE, cases, models, caps,
                      success.ROUTES, success.MODEL) is None
    with TemporaryDirectory() as receipt_dir:
        remainder_path = Path(receipt_dir) / f"{success.prefix}-remainder.json"
        assert scorecard_plan(success.load(success.manifest()), 2, remainder_path)["selected_slots"] == 8
        result = p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)",
                       (remainder_path.read_text(encoding="utf-8"),), owner=True)
        assert result["changed_count"] == 8
    remainder = claim_eval(success.batch_id(), success.SOURCE, cases, models, caps,
                           success.ROUTES, success.MODEL)
    assert (remainder["slot"], remainder["attempt"]) == (2, 1)
    assert p.rpc("finish", remainder["job_id"], token, "failed", Json({}), None, 205)["status"] == "failed"

    check_skill_registration(999, CONTRAST_ROSTERS, 160)
    routes = {r.MODEL: r for r in CONTRAST_ROSTERS}
    assert len(routes) == 10
    for sample in routes.values():
        check_skill_lease(sample)

    # Preserve the two P10 queues while extending only the single-turn allowlist.
    install(p, 1002)
    prior_ids = [r.batch_id() for r in CONTRAST_ROSTERS]
    prior_sql = "SELECT jsonb_object_agg(batch_id,to_jsonb(r)) FROM collection_evaluation_rosters r WHERE batch_id=ANY(%s)"
    prior = p.sql(prior_sql, (prior_ids,), owner=True)
    check_skill_registration(1003, WORKFLOW_ROSTERS, 90)
    assert p.sql(prior_sql, (prior_ids,), owner=True) == prior
    routes = {r.MODEL: r for r in WORKFLOW_ROSTERS}
    assert len(routes) == 10
    for sample in routes.values():
        check_skill_lease(sample)

    prior_ids.extend(r.batch_id() for r in WORKFLOW_ROSTERS)
    prior = p.sql(prior_sql, (prior_ids,), owner=True)
    check_skill_registration(1004, REPAIR_ROSTERS, 20)
    assert p.sql(prior_sql, (prior_ids,), owner=True) == prior
    routes = {r.MODEL: r for r in REPAIR_ROSTERS}
    assert len(routes) == 10
    for sample in routes.values():
        check_skill_lease(sample)

    prior_ids.extend(r.batch_id() for r in REPAIR_ROSTERS)
    prior = p.sql(prior_sql, (prior_ids,), owner=True)
    check_skill_registration(1005, BUDGET_ROSTERS, 4)
    assert p.sql(prior_sql, (prior_ids,), owner=True) == prior
    for sample in BUDGET_ROSTERS:
        check_skill_lease(sample)

    # Migration 1006: GLM 5.3 Flash's contact headroom read (card glm-contact-headroom). Two single-model rosters on
    # near-ai/fp8, Stage 1's contact-P9 and contact-P10 units, 11,500 micro-USD per job (2.30 USD of provider charges
    # per panel), multi-turn by name, reached only through the named-batch check. Approval selects nothing.
    install(p, 1006)
    install(p, 1006)
    assert p.sql("SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) FROM arena_ops.approved_scopes "
                 "WHERE enabled AND purpose LIKE %s", ("SN71 P-panel GLM-5.3-Flash %",), owner=True) == [20, 400, 4_600_000]
    for stage in collection_p_panel_spec.GLM53_FLASH_STAGES:
        _, nb_batch, nb_slots = collection_p_panel_spec.plan(stage)
        nb_routes = collection_p_panel_spec.stage_routes(stage)
        (model, route), = nb_routes.items()
        assert (model, route) == (ranked_campaign.GLM_53_FLASH, "near-ai/fp8")
        named_rosters[stage] = (nb_batch, [slot[2] for slot in nb_slots], [slot[3] for slot in nb_slots],
                                collection_p_panel_spec.stage_caps(stage), nb_routes)
        assert claim_named(stage, model) is None
        with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
            prioritize(stage, "slots:2-52", True)
        if stage == "serving_glm53flash_p10":
            # As in production, the near-ai P10 canary is approved but never released: 1013 disables it unused.
            dry = prioritize(stage, "canary", False)
            assert (dry["applied"], dry["slot_count"]) == (False, 2)
            continue
        canary = prioritize(stage, "canary", True)
        assert (canary["applied"], canary["slot_count"]) == (True, 2)
        nb_cases = named_rosters[stage][1]
        for slot in (0, 1):
            job = claim_named(stage, model)
            assert (job["batch_id"], job["slot"], job["scenario_id"], job["budget_microusd"]) == (
                nb_batch, slot, nb_cases[slot], 11_500)
            settle_eval(job, route, f"p-panel-{stage}-{slot}", extra_turn_allowed=True,
                        roster=nb_batch, other_roster=rr_batch, plain_refused=True)
        assert p.sql(canary_sql, (nb_batch,), owner=True) is True
        assert claim_named(stage, model) is None

    # Migration 1009: the near-ai/fp8 contact-P9 canary returned 429, so one same-route retry roster and the card's
    # inceptron/fp8 fallback rosters, 11,200 micro-USD per job. 1006's near-ai P9 approvals are disabled (never deleted),
    # and every enabled GLM 5.3 Flash approval stays within the card's 6.00 USD of subnet emissions.
    # Migration 1007 (step 1's second contact-P10 rosters) comes first; 1009 extends the lists it leaves.
    install(p, 1007)
    install(p, 1009)
    install(p, 1009)
    glm_sql = ("SELECT jsonb_build_array(count(*),coalesce(sum(slot_count),0),coalesce(sum(max_spend_microusd),0)) "
               "FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s")
    assert p.sql(glm_sql, ("SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P9 %",), owner=True) == [0, 0, 0]
    assert p.sql(glm_sql, ("SN71 P-panel GLM-5.3-Flash %",), owner=True) == [22, 404, 4_584_800]
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE NOT enabled AND purpose LIKE %s",
                 ("SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P9 %",), owner=True) == 10
    # With 1006's spent canary (23,000): 4,607,800 micro-USD of provider charges, 5.99 USD of subnet emissions.
    assert (4_584_800 + 23_000) * 13_000 // 10_000 <= 6_000_000
    with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
        prioritize("serving_glm53flash_p9", "slots:2-10", True)
    for stage in collection_p_panel_spec.GLM53_FLASH_RECOVERY_STAGES:
        _, nb_batch, nb_slots = collection_p_panel_spec.plan(stage)
        nb_routes = collection_p_panel_spec.stage_routes(stage)
        assert nb_routes in ranked_campaign.EVALUATION_ROUTE_SETS
        (model, route), = nb_routes.items()
        assert (model, route) == (ranked_campaign.GLM_53_FLASH,
                                  "near-ai/fp8" if stage == "serving_glm53flash_p9_r2" else "inceptron/fp8")
        named_rosters[stage] = (nb_batch, [slot[2] for slot in nb_slots], [slot[3] for slot in nb_slots],
                                collection_p_panel_spec.stage_caps(stage), nb_routes)
        assert claim_named(stage, model) is None
        if stage != "serving_glm53flash_p9_r2":
            # 1013 moves the read here with one-slot canaries; 1009's two-slot canaries no longer match a receipt.
            assert collection_p_panel_spec.canary_size(stage) == 1
            with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
                prioritize(stage, "slots:2-10", True)
            continue
        canary = prioritize(stage, "canary", True)
        assert (canary["applied"], canary["slot_count"]) == (True, 2)
        nb_cases = named_rosters[stage][1]
        for slot in (0, 1):
            job = claim_named(stage, model)
            assert (job["batch_id"], job["slot"], job["scenario_id"], job["budget_microusd"]) == (
                nb_batch, slot, nb_cases[slot], 11_200)
            settle_eval(job, route, f"p-panel-{stage}-{slot}", extra_turn_allowed=True,
                        roster=nb_batch, other_roster=rr_batch, plain_refused=True)
        assert p.sql(canary_sql, (nb_batch,), owner=True) is True
        assert claim_named(stage, model) is None
    pilot = prioritize("serving_glm53flash_p9_r2", "slots:2-10", True)
    assert (pilot["applied"], pilot["slot_count"]) == (True, 8)

    # Migration 1013: LAB COORDINATOR moved the read to inceptron/fp8 after near-ai's pilot failed delivery. It disables
    # (never deletes) 1006's near-ai P10 approvals, the retry's unreleased blocks and 1009's two-slot inceptron canaries,
    # and approves the inceptron read one slot per release through the pilot, within the card's 6.00 USD.
    install(p, 1013)
    install(p, 1013)
    assert p.sql(glm_sql, ("SN71 P-panel GLM-5.3-Flash %",), owner=True) == [29, 410, 4_592_000]
    assert p.sql(glm_sql, ("SN71 P-panel GLM-5.3-Flash near-ai/fp8 provider-default contact-P10 %",), owner=True) == [0, 0, 0]
    assert p.sql(glm_sql, ("SN71 P-panel GLM-5.3-Flash inceptron/fp8 %",), owner=True) == [27, 400, 4_480_000]
    assert (4_592_000 + 23_000) * 13_000 // 10_000 <= 6_000_000
    with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
        prioritize("serving_glm53flash_p9_r2", "slots:10-35", True)
    with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
        prioritize("serving_glm53flash_p10", "canary", True)
    for stage in collection_p_panel_spec.GLM53_FLASH_SERIAL_STAGES:
        nb_batch, nb_cases = named_rosters[stage][0], named_rosters[stage][1]
        (model, route), = named_rosters[stage][4].items()
        with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
            prioritize(stage, "slots:2-10", True)
        for scope, slot in (("canary", 0), ("slots:1-2", 1)) if stage.endswith("_p9") else (("canary", 0),):
            released = prioritize(stage, scope, True)
            assert (released["applied"], released["slot_count"]) == (True, 1)
            job = claim_named(stage, model)
            assert (job["batch_id"], job["slot"], job["scenario_id"], job["budget_microusd"]) == (
                nb_batch, slot, nb_cases[slot], 11_200)
            settle_eval(job, route, f"p-panel-{stage}-{slot}", extra_turn_allowed=True,
                        roster=nb_batch, other_roster=rr_batch, plain_refused=True)
            assert claim_named(stage, model) is None

    # Migration 1016: nebius/fp8 returned 429 to 16 of V4 Pro's r2 jobs and to the release gate's probe, so r2 retires
    # with its ten approvals disabled (never deleted) and the same units run again on the same route as r3: the canary,
    # the 16 interrupted units and the 79 r2 never ran, at most ten slots per scope, 150,000 micro-USD per job.
    install(p, 1016)
    install(p, 1016)
    pro_sql = ("SELECT jsonb_build_array(count(*),coalesce(sum(slot_count),0),coalesce(sum(max_spend_microusd),0)) "
               "FROM arena_ops.approved_scopes WHERE enabled = %s AND purpose LIKE %s")
    r2_purpose = "SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r2 %"
    r3_purpose = "SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 r3 %"
    assert p.sql(pro_sql, (True, r2_purpose), owner=True) == [0, 0, 0]
    assert p.sql(pro_sql, (False, r2_purpose), owner=True) == [10, 200, 30_000_000]
    assert p.sql(pro_sql, (True, r3_purpose), owner=True) == [14, 97, 14_550_000]
    with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
        prioritize("serving_pro_nebius_p10_r2", "slots:110-135", True)
    stage = "serving_pro_nebius_p10_r3"
    _, nb_batch, nb_slots = collection_p_panel_spec.plan(stage)
    nb_routes = collection_p_panel_spec.stage_routes(stage)
    assert nb_routes == collection_p_panel_spec.stage_routes("serving_pro_nebius_p10_r2")
    (model, route), = nb_routes.items()
    assert (model, route) == (ranked_campaign.DEEPSEEK_V4_PRO, "nebius/fp8")
    named_rosters[stage] = (nb_batch, [slot[2] for slot in nb_slots], [slot[3] for slot in nb_slots],
                            collection_p_panel_spec.stage_caps(stage), nb_routes)
    assert claim_named(stage, model) is None
    with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
        prioritize(stage, "slots:2-10", True)
    canary = prioritize(stage, "canary", True)
    assert (canary["applied"], canary["slot_count"]) == (True, 2)
    nb_cases = named_rosters[stage][1]
    for slot in (0, 1):
        job = claim_named(stage, model)
        assert (job["batch_id"], job["slot"], job["scenario_id"], job["budget_microusd"]) == (
            nb_batch, slot, nb_cases[slot], 150_000)
        settle_eval(job, route, f"p-panel-{stage}-{slot}", extra_turn_allowed=True,
                    roster=nb_batch, other_roster=rr_batch, plain_refused=True)
    assert p.sql(canary_sql, (nb_batch,), owner=True) is True
    assert claim_named(stage, model) is None
    retry = prioritize(stage, "slots:84-85", True)
    assert (retry["applied"], retry["slot_count"]) == (True, 1)
    job = claim_named(stage, model)
    assert (job["batch_id"], job["slot"], job["scenario_id"]) == (nb_batch, 84, nb_cases[84])
    settle_eval(job, route, f"p-panel-{stage}-84", extra_turn_allowed=True,
                roster=nb_batch, other_roster=rr_batch, plain_refused=True)
    assert claim_named(stage, model) is None

    # Migration 1018: deepinfra/bf16 returned 429 to 7 of Kimi's r2 jobs and to its probe in turn, so Kimi r2 retires
    # the same way, and the twenty approvals of 1002's first rosters are disabled with it (never deleted).
    install(p, 1018)
    install(p, 1018)
    kimi_r2 = "SN71 P-panel open-serving step 1 Kimi-K3.1-Pro deepinfra/bf16 r2 %"
    kimi_r3 = "SN71 P-panel open-serving step 1 Kimi-K3.1-Pro deepinfra/bf16 r3 %"
    first = ("SN71 P-panel open-serving step 1 Kimi-K3.1-Pro deepinfra/bf16 provider-default %",
             "SN71 P-panel open-serving step 1 DeepSeek-V4-Pro nebius/fp8 provider-default %")
    assert p.sql(pro_sql, (True, kimi_r2), owner=True) == [0, 0, 0]
    assert p.sql(pro_sql, (False, kimi_r2), owner=True) == [10, 200, 30_000_000]
    for purpose in first:
        assert p.sql(pro_sql, (True, purpose), owner=True) == [0, 0, 0]
        assert p.sql(pro_sql, (False, purpose), owner=True) == [10, 200, 30_000_000]
    assert p.sql(pro_sql, (True, kimi_r3), owner=True) == [9, 68, 10_200_000]
    assert p.sql(pro_sql, (True, r3_purpose), owner=True) == [14, 97, 14_550_000]
    with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
        prioritize("serving_kimi_p10_r2", "slots:135-160", True)
    stage = "serving_kimi_p10_r3"
    _, nb_batch, nb_slots = collection_p_panel_spec.plan(stage)
    nb_routes = collection_p_panel_spec.stage_routes(stage)
    assert nb_routes == collection_p_panel_spec.stage_routes("serving_kimi_p10_r2")
    (model, route), = nb_routes.items()
    assert (model, route) == (ranked_campaign.KIMI_K31_PRO, "deepinfra/bf16")
    named_rosters[stage] = (nb_batch, [slot[2] for slot in nb_slots], [slot[3] for slot in nb_slots],
                            collection_p_panel_spec.stage_caps(stage), nb_routes)
    assert claim_named(stage, model) is None
    canary = prioritize(stage, "canary", True)
    assert (canary["applied"], canary["slot_count"]) == (True, 2)
    nb_cases = named_rosters[stage][1]
    for slot in (0, 1):
        job = claim_named(stage, model)
        assert (job["batch_id"], job["slot"], job["scenario_id"], job["budget_microusd"]) == (
            nb_batch, slot, nb_cases[slot], 150_000)
        settle_eval(job, route, f"p-panel-{stage}-{slot}", extra_turn_allowed=True,
                    roster=nb_batch, other_roster=rr_batch, plain_refused=True)
    assert p.sql(canary_sql, (nb_batch,), owner=True) is True
    retry = prioritize(stage, "slots:127-128", True)
    assert (retry["applied"], retry["slot_count"]) == (True, 1)
    job = claim_named(stage, model)
    assert (job["batch_id"], job["slot"], job["scenario_id"]) == (nb_batch, 127, nb_cases[127])
    settle_eval(job, route, f"p-panel-{stage}-127", extra_turn_allowed=True,
                roster=nb_batch, other_roster=rr_batch, plain_refused=True)
    assert claim_named(stage, model) is None

    # Existing scopes remain fixed. Only new exact reservation windows may receive claims.
    prior_ids.extend(r.batch_id() for r in BUDGET_ROSTERS)
    prior = p.sql(prior_sql, (prior_ids,), owner=True)
    check_skill_registration(1011, RESERVATION_ROSTERS, 40)
    assert p.sql(prior_sql, (prior_ids,), owner=True) == prior
    routes = {r.MODEL: r for r in RESERVATION_ROSTERS}
    assert len(routes) == 10
    for sample in routes.values():
        check_skill_lease(sample)

    prior_ids.extend(r.batch_id() for r in RESERVATION_ROSTERS)
    prior = p.sql(prior_sql, (prior_ids,), owner=True)
    checks = MINI_OUTPUT_ROSTERS + MINI_REASONING_ROSTERS
    check_skill_registration(1012, checks, 24)
    assert p.sql(prior_sql, (prior_ids,), owner=True) == prior
    for sample in checks:
        if sample.prefix[1] == "R":
            check_skill_lease(sample)

    prior_ids.extend(r.batch_id() for r in checks)
    prior = p.sql(prior_sql, (prior_ids,), owner=True)
    check_skill_registration(1021, MINI_REPAIR_ROSTERS, 16)
    assert p.sql(prior_sql, (prior_ids,), owner=True) == prior
    for sample in MINI_REPAIR_ROSTERS:
        if sample.prefix[1:3] == "A1":
            check_skill_lease(sample)

    prior_ids.extend(r.batch_id() for r in MINI_REPAIR_ROSTERS)
    prior = p.sql(prior_sql, (prior_ids,), owner=True)
    all_prior_sql = "SELECT jsonb_object_agg(batch_id,to_jsonb(b)) FROM collection_batches b WHERE batch_id=ANY(%s)"
    prior_batches = p.sql(all_prior_sql, (prior_ids,), owner=True)
    studies = FIELD_ROSTERS + JOURNEY_ROSTERS
    check_skill_registration(1022, studies, 180)
    assert p.sql(prior_sql, (prior_ids,), owner=True) == prior
    assert p.sql(all_prior_sql, (prior_ids,), owner=True) == prior_batches
    batches = p.sql(all_prior_sql, ([r.batch_id() for r in studies],), owner=True)
    assert len(batches) == 180
    for r in studies:
        actual = batches[r.batch_id()]
        assert actual["scenario_ids"] == [r.scenario_for(i) for i in range(r.COUNT)]
        assert actual["models"] == [r.MODEL] * r.COUNT and actual["budgets"] == {r.MODEL: r.CAP_MICROUSD}
        assert actual["harness_commit"] == r.SOURCE
    assert p.sql("SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd))"
                 " FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s",
                 ("SN71 base-skill workflow studies %",), owner=True) == [870, 13500, 891838200]
    for r in studies:
        if r.prefix[1:3] in ("R6", "P7") and r.arm in ("A134", "A140", "A256"):
            check_skill_lease(r)

    # Migration 1023: step 2 of the open serving screen registers V4 Pro on heldout-P8 (v2) on step 1's nebius/fp8
    # route, after 1022, and approves its two-unit canary, pilot units 3-10 one slot per scope, then ten-slot scopes.
    install(p, 1023)
    install(p, 1023)
    p8_purpose = "SN71 P-panel open-serving step 2 DeepSeek-V4-Pro nebius/fp8 provider-default heldout-P8 %"
    assert p.sql(pro_sql, (True, p8_purpose), owner=True) == [28, 200, 30_000_000]
    assert p.sql(pro_sql, (True, r3_purpose), owner=True) == [14, 97, 14_550_000]
    stage = "serving_pro_nebius_p8"
    _, nb_batch, nb_slots = collection_p_panel_spec.plan(stage)
    nb_routes = collection_p_panel_spec.stage_routes(stage)
    (model, route), = nb_routes.items()
    assert (model, route) == (ranked_campaign.DEEPSEEK_V4_PRO, "nebius/fp8")
    named_rosters[stage] = (nb_batch, [slot[2] for slot in nb_slots], [slot[3] for slot in nb_slots],
                            collection_p_panel_spec.stage_caps(stage), nb_routes)
    assert claim_named(stage, model) is None
    with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
        prioritize(stage, "slots:2-10", True)
    canary = prioritize(stage, "canary", True)
    assert (canary["applied"], canary["slot_count"]) == (True, 2)
    nb_cases = named_rosters[stage][1]
    for slot in (0, 1):
        job = claim_named(stage, model)
        assert (job["batch_id"], job["slot"], job["scenario_id"], job["budget_microusd"]) == (
            nb_batch, slot, nb_cases[slot], 150_000)
        settle_eval(job, route, f"p-panel-{stage}-{slot}", extra_turn_allowed=True,
                    roster=nb_batch, other_roster=rr_batch, plain_refused=True)
    assert p.sql(canary_sql, (nb_batch,), owner=True) is True
    assert claim_named(stage, model) is None
    pilot = prioritize(stage, "slots:2-3", True)
    assert (pilot["applied"], pilot["slot_count"]) == (True, 1)
    job = claim_named(stage, model)
    assert (job["batch_id"], job["slot"], job["scenario_id"]) == (nb_batch, 2, nb_cases[2])
    settle_eval(job, route, f"p-panel-{stage}-2", extra_turn_allowed=True,
                roster=nb_batch, other_roster=rr_batch, plain_refused=True)
    assert claim_named(stage, model) is None

    # Migration 1024: 13 of the inceptron/fp8 contact-P10 roster's slots failed, so their units get one retry on
    # the same route as a new roster; the finished original retires. Only its two-unit canary and the 13 slots are
    # approved, 11,200 micro-USD each.
    # 1025 patches the queue reader, which this fixture never installs (as with 1017 and 1019).
    install(p, 1024)
    install(p, 1024)
    retry_purpose = "SN71 P-panel GLM-5.3-Flash inceptron/fp8 provider-default contact-P10 retry %"
    assert p.sql(glm_sql, (retry_purpose,), owner=True) == [5, 15, 168_000]
    assert p.sql(glm_sql, ("SN71 P-panel GLM-5.3-Flash %",), owner=True) == [34, 425, 4_760_000]
    stage = "serving_glm53flash_inceptron_p10_r2"
    _, nb_batch, nb_slots = collection_p_panel_spec.plan(stage)
    nb_routes = collection_p_panel_spec.stage_routes(stage)
    assert nb_routes == collection_p_panel_spec.stage_routes("serving_glm53flash_inceptron_p10")
    (model, route), = nb_routes.items()
    assert (model, route) == (ranked_campaign.GLM_53_FLASH, "inceptron/fp8")
    named_rosters[stage] = (nb_batch, [slot[2] for slot in nb_slots], [slot[3] for slot in nb_slots],
                            collection_p_panel_spec.stage_caps(stage), nb_routes)
    assert claim_named(stage, model) is None
    for scope in ("slots:2-25", "slots:72-73"):
        with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
            prioritize(stage, scope, True)
    nb_cases = named_rosters[stage][1]
    canary = prioritize(stage, "canary", True)
    assert (canary["applied"], canary["slot_count"]) == (True, 2)
    for slot in (0, 1):
        job = claim_named(stage, model)
        assert (job["batch_id"], job["slot"], job["scenario_id"], job["budget_microusd"]) == (
            nb_batch, slot, nb_cases[slot], 11_200)
        settle_eval(job, route, f"p-panel-{stage}-{slot}", extra_turn_allowed=True,
                    roster=nb_batch, other_roster=rr_batch, plain_refused=True)
    assert p.sql(canary_sql, (nb_batch,), owner=True) is True
    retry = prioritize(stage, "slots:71-72", True)
    assert (retry["applied"], retry["slot_count"]) == (True, 1)
    job = claim_named(stage, model)
    assert (job["batch_id"], job["slot"], job["scenario_id"], job["budget_microusd"]) == (
        nb_batch, 71, nb_cases[71], 11_200)
    settle_eval(job, route, f"p-panel-{stage}-71", extra_turn_allowed=True,
                roster=nb_batch, other_roster=rr_batch, plain_refused=True)
    assert claim_named(stage, model) is None

    # Migration 1026: the P20 approvals pilot (Poet card base-skill-workflow-approvals-2026-12-18). Ten single-
    # decision rosters, one per served configuration, on the base-skill path after the P-panel stages. Only the
    # starter window (slots 0-1) and the remainder (2-9) are approved; nothing else changes.
    from lab_arena.collection_base_skills import APPROVAL_ROSTERS
    prior_ids.extend(r.batch_id() for r in studies)
    prior = p.sql(prior_sql, (prior_ids,), owner=True)
    prior_batches = p.sql(all_prior_sql, (prior_ids,), owner=True)
    check_skill_registration(1026, APPROVAL_ROSTERS, 10)
    assert p.sql(prior_sql, (prior_ids,), owner=True) == prior
    assert p.sql(all_prior_sql, (prior_ids,), owner=True) == prior_batches
    batches = p.sql(all_prior_sql, ([r.batch_id() for r in APPROVAL_ROSTERS],), owner=True)
    for r in APPROVAL_ROSTERS:
        actual = batches[r.batch_id()]
        assert actual["scenario_ids"] == [r.scenario_for(i) for i in range(10)]
        assert actual["models"] == [r.MODEL] * 10 and actual["budgets"] == {r.MODEL: r.CAP_MICROUSD}
        assert actual["harness_commit"] == "029f27aee3832da9c3d83e4efb11e882106cafdf"
    assert p.sql("SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd))"
                 " FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s",
                 ("SN71 base-skill approvals pilot %",), owner=True) == [20, 100, 5788000]
    assert p.sql("SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd))"
                 " FROM arena_ops.approved_scopes WHERE enabled AND purpose LIKE %s",
                 ("SN71 base-skill workflow studies %",), owner=True) == [870, 13500, 891838200]
    for r in APPROVAL_ROSTERS:
        if r.arm in ("A134", "A140", "A256"):
            check_skill_lease(r)

    # Migration 1027 registers the matched INTELLECT-4 comparison without selecting any slot.
    from lab_arena.collection_base_skills import INTELLECT_ROSTERS

    prior_ids.extend(r.batch_id() for r in APPROVAL_ROSTERS)
    prior = p.sql(prior_sql, (prior_ids,), owner=True)
    prior_batches = p.sql(all_prior_sql, (prior_ids,), owner=True)
    scopes_sql = "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s"
    previous = p.sql(scopes_sql, owner=True)
    check_skill_registration(1027, INTELLECT_ROSTERS, 15, enabled_prefixes={"I00326"})
    assert p.sql(prior_sql, (prior_ids,), owner=True) == prior
    assert p.sql(all_prior_sql, (prior_ids,), owner=True) == prior_batches
    current_scopes = p.sql(scopes_sql, owner=True)
    assert all(current_scopes.get(k) == v for k, v in previous.items())
    added = [current_scopes[k] for k in current_scopes.keys() - previous.keys()]
    assert len(added) == 30 and sum(s["slot_count"] for s in added) == 150
    assert sum(s["max_spend_microusd"] for s in added) == 3_000_000

    audit = [s for s in added if s["enabled"]]
    assert len(audit) == 2 and sum(s["slot_count"] for s in audit) == 10
    assert sum(s["max_spend_microusd"] for s in audit) == 200_000
    with TemporaryDirectory() as directory:
        path = Path(directory) / "scored.json"
        scored = INTELLECT_ROSTERS[1]
        scorecard_plan(scored.load(scored.manifest()), 0, path)
        with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
            p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)", (path.read_text(),), owner=True)

    ids = [r.batch_id() for r in INTELLECT_ROSTERS]
    rosters = p.sql(prior_sql, (ids,), owner=True)
    batches = p.sql(all_prior_sql, (ids,), owner=True)
    for r in INTELLECT_ROSTERS:
        row = rosters[r.batch_id()]
        assert row["namespace"] == "evaluation" and row["purpose"] == "evaluation_chat_v1"
        assert row["route_map"] == {ranked_campaign.INTELLECT_4: "primeintellect/mxfp8"}
        assert row["canary_slots"] == [0, 1] and row["max_unique_requests"] == 64
        actual = batches[r.batch_id()]
        assert actual["mode"] == "live" and actual["harness_commit"] == r.SOURCE
        assert actual["scenario_ids"] == [r.scenario_for(i) for i in range(10)]
        assert actual["models"] == [r.MODEL] * 10 and actual["budgets"] == {r.MODEL: 20_000}
        assert actual["prices"] == {r.MODEL: 0} and actual["experiment_terms_hash"] == r.manifest()["terms_sha256"]
        assert claim_eval(r.batch_id(), r.SOURCE, actual["scenario_ids"], actual["models"],
                          actual["budgets"], r.ROUTES, r.MODEL) is None
    check_skill_lease(INTELLECT_ROSTERS[0])

    # Migration 1032 enables only the first scored windows. Quotes and the later windows stay refused.
    before = p.sql(scopes_sql, owner=True)
    first_windows = {f"I{i:02d}326" for i in (1, 2, 5, 6, 7, 8, 11, 12)}
    expected = {scorecard_plan(r.load(r.manifest()), start)["scope_sha256"]
                for r in INTELLECT_ROSTERS if r.prefix in first_windows for start in (0, 2)}
    assert len(expected) == 16
    for _ in range(2):
        install(p, 1032)
        after = p.sql(scopes_sql, owner=True)
        assert after == {k: dict(v, enabled=True) if k in expected else v for k, v in before.items()}
    assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id=ANY(%s)", (ids[1:],), owner=True) == 0
    for r in INTELLECT_ROSTERS[1:]:
        if r.prefix in first_windows:
            continue
        with TemporaryDirectory() as directory:
            path = Path(directory) / "held.json"
            scorecard_plan(r.load(r.manifest()), 0, path)
            with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
                p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)", (path.read_text(),), owner=True)
    check_skill_lease(INTELLECT_ROSTERS[1])

    # Migration 1033 adds only the second prospecting and allocation windows. Quotes stay refused.
    before = p.sql(scopes_sql, owner=True)
    second_windows = {f"I{i:02d}326" for i in (9, 10, 13, 14)}
    expected = {scorecard_plan(r.load(r.manifest()), start)["scope_sha256"]
                for r in INTELLECT_ROSTERS if r.prefix in second_windows for start in (0, 2)}
    assert len(expected) == 8 and not any(before[k]["enabled"] for k in expected)
    selected_sql = "SELECT count(*) FROM collection_selected_slots WHERE batch_id=ANY(%s)"
    selected = p.sql(selected_sql, (ids,), owner=True)
    for _ in range(2):
        install(p, 1033)
        after = p.sql(scopes_sql, owner=True)
        assert after == {k: dict(v, enabled=True) if k in expected else v for k, v in before.items()}
    assert p.sql(selected_sql, (ids,), owner=True) == selected
    for r in INTELLECT_ROSTERS[3:5]:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "stopped.json"
            scorecard_plan(r.load(r.manifest()), 0, path)
            with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
                p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)", (path.read_text(),), owner=True)
    check_skill_lease(INTELLECT_ROSTERS[9])

    # Migration 1031 registers the single Muse Glimmer block without selecting any slot.
    from lab_arena.collection_base_skills import GLIMMER_ROSTERS

    prior_ids.extend(ids)
    prior = p.sql(prior_sql, (prior_ids,), owner=True)
    prior_batches = p.sql(all_prior_sql, (prior_ids,), owner=True)
    previous = p.sql(scopes_sql, owner=True)
    check_skill_registration(1031, GLIMMER_ROSTERS, 1)
    assert p.sql(prior_sql, (prior_ids,), owner=True) == prior
    assert p.sql(all_prior_sql, (prior_ids,), owner=True) == prior_batches
    current_scopes = p.sql(scopes_sql, owner=True)
    assert all(current_scopes.get(k) == v for k, v in previous.items())
    added = [current_scopes[k] for k in current_scopes.keys() - previous.keys()]
    assert sorted((s["slot_count"], s["max_spend_microusd"], s["enabled"]) for s in added) == [
        (2, 90_000, True), (8, 360_000, True)]
    glimmer = GLIMMER_ROSTERS[0]
    row = p.sql(prior_sql, ([glimmer.batch_id()],), owner=True)[glimmer.batch_id()]
    assert row["route_map"] == {ranked_campaign.MUSE_GLIMMER: "deepinfra/fp4"} and row["canary_slots"] == [0, 1]
    check_skill_lease(glimmer)

    # Migration 1034 registers the other 298 requests as one block per task, 22 or 20 slots, all disabled.
    from lab_arena.collection_base_skills import GLIMMER_TASK_ROSTERS

    prior_ids.append(glimmer.batch_id())
    prior = p.sql(prior_sql, (prior_ids,), owner=True)
    prior_batches = p.sql(all_prior_sql, (prior_ids,), owner=True)
    previous = p.sql(scopes_sql, owner=True)
    check_skill_registration(1034, GLIMMER_TASK_ROSTERS, 14, enabled_prefixes=set())
    assert p.sql(prior_sql, (prior_ids,), owner=True) == prior
    assert p.sql(all_prior_sql, (prior_ids,), owner=True) == prior_batches
    current_scopes = p.sql(scopes_sql, owner=True)
    assert all(current_scopes.get(k) == v for k, v in previous.items())
    added = [current_scopes[k] for k in current_scopes.keys() - previous.keys()]
    assert not any(s["enabled"] for s in added)
    assert sorted((s["slot_count"], s["max_spend_microusd"]) for s in added) == (
        [(2, 90_000)] * 14 + [(18, 810_000)] * 5 + [(20, 900_000)] * 9)
    # Migration 1035 stops base jobs only: with no room left for base, the evaluations below still get their leases.
    install(p, 1035)
    p.sql("INSERT INTO collection_base_spend VALUES((clock_timestamp() AT TIME ZONE 'UTC')::date,0,650000000)"
          " ON CONFLICT(collection_day,epoch) DO UPDATE SET settled_microusd=650000000", owner=True)
    assert p.sql("SELECT (collection_base_spend_v1()->>'stopped')::boolean")

    # Migration 1036 enables the 14 opening pairs only. Every remainder stays refused.
    def refused(start):
        for r in GLIMMER_TASK_ROSTERS:
            with TemporaryDirectory() as directory:
                path = Path(directory) / "held.json"
                scorecard_plan(r.load(r.manifest()), start, path)
                with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
                    p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)", (path.read_text(),), owner=True)

    refused(0)
    expected = {scorecard_plan(r.load(r.manifest()), 0)["scope_sha256"] for r in GLIMMER_TASK_ROSTERS}
    assert len(expected) == 14 and not any(current_scopes[k]["enabled"] for k in expected)
    glimmer_ids = [r.batch_id() for r in GLIMMER_TASK_ROSTERS]
    for _ in range(2):
        install(p, 1036)
        after = p.sql(scopes_sql, owner=True)
        assert after == {k: dict(v, enabled=True) if k in expected else v for k, v in current_scopes.items()}
    assert p.sql(selected_sql, (glimmer_ids,), owner=True) == 0
    refused(2)
    for count in (22, 20):  # one real lease for each new block size
        check_skill_lease(next(r for r in GLIMMER_TASK_ROSTERS if r.COUNT == count))

    # All four Flash blocks start disabled. Even the opening pair needs a later release.
    from lab_arena.collection_base_skills import FLASH5_ROSTERS

    prior_ids.extend(glimmer_ids)
    prior = p.sql(prior_sql, (prior_ids,), owner=True)
    prior_batches = p.sql(all_prior_sql, (prior_ids,), owner=True)
    previous = p.sql(scopes_sql, owner=True)
    check_skill_registration(1040, FLASH5_ROSTERS, 4, enabled_prefixes=set())
    assert p.sql(prior_sql, (prior_ids,), owner=True) == prior
    assert p.sql(all_prior_sql, (prior_ids,), owner=True) == prior_batches
    scopes = p.sql(scopes_sql, owner=True)
    assert all(scopes.get(k) == v for k, v in previous.items())
    added = [scopes[k] for k in scopes.keys() - previous.keys()]
    assert len(added) == 8 and not any(s["enabled"] for s in added)
    assert sum(s["slot_count"] for s in added) == 68
    assert sum(s["max_spend_microusd"] for s in added) == 816_000
    with TemporaryDirectory() as directory:
        for r in FLASH5_ROSTERS:
            for start in (0, 2):
                path = Path(directory) / f"{r.prefix}-{start}.json"
                scorecard_plan(r.load(r.manifest()), start, path)
                with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
                    p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)", (path.read_text(),), owner=True)
    assert p.sql(selected_sql, ([r.batch_id() for r in FLASH5_ROSTERS],), owner=True) == 0
    sample = FLASH5_ROSTERS[0]
    p.sql("INSERT INTO collection_selected_slots(batch_id,slot,work_rank,draw_cap) VALUES(%s,0,0,%s)",
          (sample.batch_id(), sample.CAP_MICROUSD), owner=True)
    with pytest.raises(p.driver.Error, match="Mistral 5 Flash has prior activity"):
        install(p, 1040)
    assert p.sql(selected_sql, ([sample.batch_id()],), owner=True) == 1
    p.sql("DELETE FROM collection_selected_slots WHERE batch_id=%s", (sample.batch_id(),), owner=True)

    # 1041 fails closed on an added scope and on a changed registered receipt.
    extra_scope = "c" * 64
    p.sql("INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled) "
          "VALUES(%s,%s,2,24000,false)",
          (extra_scope, "SN71 base-skill Mistral 5 Flash F04328 unexpected canary, slots 0-1"), owner=True)
    with pytest.raises(p.driver.Error, match="exact migration 1040 receipt set"):
        install(p, 1041)
    p.sql("DELETE FROM arena_ops.approved_scopes WHERE scope_sha256=%s", (extra_scope,), owner=True)

    first = FLASH5_ROSTERS[0]
    first_receipt = scorecard_plan(first.load(first.manifest()), 0)["scope_sha256"]
    drifted_receipt = scorecard_plan(first.load(first.manifest()), 2)["scope_sha256"]
    p.sql("UPDATE arena_ops.approved_scopes SET max_spend_microusd=max_spend_microusd+1 "
          "WHERE scope_sha256=%s", (drifted_receipt,), owner=True)
    with pytest.raises(p.driver.Error, match="receipt drift"):
        install(p, 1041)
    p.sql("UPDATE arena_ops.approved_scopes SET max_spend_microusd=max_spend_microusd-1 "
          "WHERE scope_sha256=%s", (drifted_receipt,), owner=True)

    # The first pair still cannot be activated after any slot was selected.
    p.sql("INSERT INTO collection_selected_slots(batch_id,slot,work_rank,draw_cap) VALUES(%s,0,0,%s)",
          (first.batch_id(), first.CAP_MICROUSD), owner=True)
    with pytest.raises(p.driver.Error, match="has prior activity"):
        install(p, 1041)
    p.sql("DELETE FROM collection_selected_slots WHERE batch_id=%s", (first.batch_id(),), owner=True)

    before_flash = p.sql(scopes_sql, owner=True)
    for _ in range(2):
        install(p, 1041)
        after_flash = p.sql(scopes_sql, owner=True)
        assert after_flash == {k: dict(v, enabled=True) if k == first_receipt else v
                               for k, v in before_flash.items()}
    assert p.sql(selected_sql, ([r.batch_id() for r in FLASH5_ROSTERS],), owner=True) == 0

    # The F00328 remainder stays closed until the exact canary is selected and settled.
    first = FLASH5_ROSTERS[0]
    first_id = first.batch_id()
    remainder_receipt = scorecard_plan(first.load(first.manifest()), 2)["scope_sha256"]
    before_remainder = p.sql(scopes_sql, owner=True)
    with pytest.raises(p.driver.Error, match="exact F00328 canary selection"):
        install(p, 1042)
    assert p.sql(scopes_sql, owner=True) == before_remainder

    p.sql("UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256=%s",
          (scorecard_plan(FLASH5_ROSTERS[1].load(FLASH5_ROSTERS[1].manifest()), 0)["scope_sha256"],),
          owner=True)
    with pytest.raises(p.driver.Error, match="another enabled Mistral 5 Flash scope"):
        install(p, 1042)
    p.sql("UPDATE arena_ops.approved_scopes SET enabled=false WHERE purpose LIKE %s AND scope_sha256<>%s",
          ("SN71 base-skill Mistral 5 Flash F01328 %", first_receipt), owner=True)
    p.sql("UPDATE arena_ops.approved_scopes SET max_spend_microusd=max_spend_microusd+1 "
          "WHERE scope_sha256=%s", (remainder_receipt,), owner=True)
    with pytest.raises(p.driver.Error, match="untouched remainder receipt differs"):
        install(p, 1042)
    p.sql("UPDATE arena_ops.approved_scopes SET max_spend_microusd=max_spend_microusd-1 "
          "WHERE scope_sha256=%s", (remainder_receipt,), owner=True)

    with TemporaryDirectory() as receipt_dir:
        canary_path = Path(receipt_dir) / "F00328-canary.json"
        assert scorecard_plan(first.load(first.manifest()), 0, canary_path)["scope_sha256"] == first_receipt
        result = p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)",
                       (canary_path.read_text(encoding="utf-8"),), owner=True)
    assert result == {"scope_sha256": first_receipt, "applied": True, "slot_count": 2,
                      "changed_count": 2, "action_counts": {"add": 2}}
    assert p.sql(selected_sql, ([r.batch_id() for r in FLASH5_ROSTERS],), owner=True) == 2
    with pytest.raises(p.driver.Error, match="canary has not completed"):
        install(p, 1042)
    assert p.sql(scopes_sql, owner=True) == before_remainder

    cases = [first.scenario_for(i) for i in range(first.COUNT)]
    models = [first.MODEL] * first.COUNT
    caps = {first.MODEL: first.CAP_MICROUSD}
    job0 = claim_eval(first_id, first.SOURCE, cases, models, caps, first.ROUTES, first.MODEL)
    assert job0 and (job0["slot"], job0["attempt"]) == (0, 1)
    settle_eval(job0, first.ROUTES[first.MODEL], "flash5-f00328-0", roster=first_id,
                other_roster=FLASH5_ROSTERS[1].batch_id(), plain_refused=True)
    job1 = claim_eval(first_id, first.SOURCE, cases, models, caps, first.ROUTES, first.MODEL)
    assert job1 and (job1["slot"], job1["attempt"]) == (1, 1)
    settle_eval(job1, first.ROUTES[first.MODEL], "flash5-f00328-1", roster=first_id,
                other_roster=FLASH5_ROSTERS[1].batch_id(), plain_refused=True)
    assert p.sql("SELECT public.collection_evaluation_canary_complete_v1(%s)", (first_id,), owner=True)

    # A second Flash block cannot piggyback on F00328's completed canary.
    other = FLASH5_ROSTERS[1]
    p.sql("INSERT INTO collection_selected_slots(batch_id,slot,work_rank,draw_cap) VALUES(%s,0,0,%s)",
          (other.batch_id(), other.CAP_MICROUSD), owner=True)
    with pytest.raises(p.driver.Error, match="exact F00328 canary selection"):
        install(p, 1042)
    p.sql("DELETE FROM collection_selected_slots WHERE batch_id=%s", (other.batch_id(),), owner=True)

    # A dispatch with plausible fields and a dummy signature is not a verified receipt.
    with pytest.raises(p.driver.Error, match="both signed F00328 canary receipts"):
        install(p, 1042)
    assert p.sql(scopes_sql, owner=True) == before_remainder

    # Exercise the success path with the exact hashes of the local fixture only.
    body = (Path(__file__).resolve().parents[2] / "scripts" /
            "1042-approve-base-skill-flash5-f00328-remainder.sql").read_text()
    for slot, pin in enumerate((
        "6416c6553336eef1c5f65bf618e2b76de484f5288fdcada85b07ce1006f502a5",
        "fe4aa282e3ef851e094caf50a9f4c38b1c1b68bf7dc84fbb07e902a2809221de",
    )):
        local_pin = p.sql(
            "SELECT encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex') "
            "FROM collection_vault_dispatches d JOIN collection_jobs j USING(job_id) "
            "WHERE j.batch_id=%s AND j.slot=%s", (first_id, slot), owner=True)
        assert body.count(pin) == 1 and local_pin != pin
        body = body.replace(pin, local_pin)
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
        cur.execute("set role rate_test_migrator")
        cur.execute(body)
    after_remainder = p.sql(scopes_sql, owner=True)
    assert after_remainder == {k: dict(v, enabled=True) if k == remainder_receipt else v
                               for k, v in before_remainder.items()}
    assert p.sql(selected_sql, ([r.batch_id() for r in FLASH5_ROSTERS],), owner=True) == 2

    # 1043 must wait for all ten F00328 jobs and the signed receipt audit.
    before_1043 = p.sql(scopes_sql, owner=True)
    with pytest.raises(p.driver.Error, match="ten F00328 selections"):
        install(p, 1043)
    assert p.sql(scopes_sql, owner=True) == before_1043
    with TemporaryDirectory() as receipt_dir:
        remainder_path = Path(receipt_dir) / "F00328-remainder.json"
        assert scorecard_plan(first.load(first.manifest()), 2, remainder_path)["scope_sha256"] == remainder_receipt
        result = p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)",
                       (remainder_path.read_text(encoding="utf-8"),), owner=True)
    assert result == {"scope_sha256": remainder_receipt, "applied": True, "slot_count": 8,
                      "changed_count": 8, "action_counts": {"add": 8}}
    for slot in range(2, first.COUNT):
        job = claim_eval(first_id, first.SOURCE, cases, models, caps, first.ROUTES, first.MODEL)
        assert job and (job["slot"], job["attempt"]) == (slot, 1)
        settle_eval(job, first.ROUTES[first.MODEL], f"flash5-f00328-{slot}", roster=first_id,
                    other_roster=FLASH5_ROSTERS[1].batch_id(), plain_refused=True)
    assert p.sql("SELECT count(*) FROM collection_jobs WHERE batch_id=%s AND status='accepted'",
                 (first_id,), owner=True) == 10

    # Fixture receipts are deliberately synthetic. The unchanged migration rejects them;
    # only the in-memory expected digest is replaced for the positive database test.
    fixture_receipt = p.sql(
        "SELECT jsonb_build_array(count(DISTINCT j.job_id), "
        "encode(sha256(convert_to(string_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex'),',' "
        "ORDER BY j.slot),'UTF8')),'hex')) "
        "FROM collection_jobs j JOIN collection_vault_dispatches d "
        "ON d.job_id=j.job_id AND d.request_id='eval-0' "
        "WHERE j.batch_id=%s AND j.slot BETWEEN 0 AND 9",
        (first_id,), owner=True)
    assert fixture_receipt[0] == 10 and fixture_receipt[1] != (
        "c43425ab9afed9352792470ce8fc05dc54d22d1e33dde3e5704a4bd3b4c85789")
    with pytest.raises(p.driver.Error, match="verified audit digest"):
        install(p, 1043)
    assert p.sql(scopes_sql, owner=True) == before_1043

    migration = (Path(__file__).resolve().parents[2] / "scripts" /
                 "1043-approve-base-skill-flash5-other-canaries.sql").read_text()
    verified_digest = "c43425ab9afed9352792470ce8fc05dc54d22d1e33dde3e5704a4bd3b4c85789"
    assert migration.count(verified_digest) == 1
    fixture_migration = migration.replace(verified_digest, fixture_receipt[1], 1)
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
        cur.execute("SET ROLE rate_test_migrator")
        cur.execute(fixture_migration)
    opened = {scorecard_plan(r.load(r.manifest()), 0)["scope_sha256"]
              for r in FLASH5_ROSTERS[1:]}
    after_1043 = p.sql(scopes_sql, owner=True)
    assert after_1043 == {k: dict(v, enabled=True) if k in opened else v
                          for k, v in before_1043.items()}
    assert p.sql(selected_sql, ([r.batch_id() for r in FLASH5_ROSTERS],), owner=True) == 10

    # 1044 holds the starter remainder and both scored remainders until all pairs settle.
    flash_ids = [r.batch_id() for r in FLASH5_ROSTERS]
    for r in FLASH5_ROSTERS[1:]:
        with TemporaryDirectory() as receipt_dir:
            canary_path = Path(receipt_dir) / f"{r.prefix}-canary.json"
            canary_receipt = scorecard_plan(r.load(r.manifest()), 0, canary_path)["scope_sha256"]
            result = p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)",
                           (canary_path.read_text(encoding="utf-8"),), owner=True)
        assert result == {"scope_sha256": canary_receipt, "applied": True, "slot_count": 2,
                          "changed_count": 2, "action_counts": {"add": 2}}
    before_1044 = p.sql(scopes_sql, owner=True)
    assert p.sql(selected_sql, (flash_ids,), owner=True) == 16
    with pytest.raises(p.driver.Error, match="16 exact accepted and billed jobs"):
        install(p, 1044)
    assert p.sql(scopes_sql, owner=True) == before_1044

    for r in FLASH5_ROSTERS[1:]:
        cases = [r.scenario_for(i) for i in range(r.COUNT)]
        models = [r.MODEL] * r.COUNT
        caps = {r.MODEL: r.CAP_MICROUSD}
        for slot in range(2):
            job = claim_eval(r.batch_id(), r.SOURCE, cases, models, caps, r.ROUTES, r.MODEL)
            assert job and (job["slot"], job["attempt"]) == (slot, 1)
            settle_eval(job, r.ROUTES[r.MODEL], f"flash5-{r.prefix}-{slot}", roster=r.batch_id(),
                        other_roster=FLASH5_ROSTERS[0].batch_id(), plain_refused=True)

    # Fixture receipts are synthetic: 1044 rejects their real digest pin. Only the
    # in-memory expected digest is substituted to exercise the complete positive gate.
    fixture_receipt = p.sql(
        "SELECT jsonb_build_array(count(DISTINCT j.job_id), "
        "encode(sha256(convert_to(string_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex'),',' "
        "ORDER BY j.batch_id,j.slot),'UTF8')),'hex')) "
        "FROM collection_jobs j JOIN collection_vault_dispatches d "
        "ON d.job_id=j.job_id AND d.request_id='eval-0' "
        "WHERE j.batch_id=ANY(%s)", (flash_ids,), owner=True)
    assert fixture_receipt[0] == 16
    production_digest = "fe1aa8e8a866ca624ff9b1de28577b87cb8edf19f2b41c4801fe5a1968c859d2"
    assert fixture_receipt[1] != production_digest
    with pytest.raises(p.driver.Error, match="verified audit digest"):
        install(p, 1044)
    assert p.sql(scopes_sql, owner=True) == before_1044

    migration = (Path(__file__).resolve().parents[2] / "scripts" /
                 "1044-approve-base-skill-flash5-remainders.sql").read_text()
    assert migration.count(production_digest) == 1
    fixture_migration = migration.replace(production_digest, fixture_receipt[1], 1)
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
        cur.execute("SET ROLE rate_test_migrator")
        cur.execute(fixture_migration)
    remainders = {scorecard_plan(r.load(r.manifest()), 2)["scope_sha256"]
                  for r in FLASH5_ROSTERS[1:]}
    after_1044 = p.sql(scopes_sql, owner=True)
    assert after_1044 == {k: dict(v, enabled=True) if k in remainders else v
                          for k, v in before_1044.items()}
    assert p.sql(selected_sql, (flash_ids,), owner=True) == 16

    # 1045 opens only MQ6327 and MV6327 after their accepted, settled canaries.
    glimmer_targets = [r for r in GLIMMER_TASK_ROSTERS if r.prefix in {"MQ6327", "MV6327"}]
    assert [r.prefix for r in glimmer_targets] == ["MQ6327", "MV6327"]
    glimmer_ids = [r.batch_id() for r in glimmer_targets]
    before_1045 = p.sql(scopes_sql, owner=True)
    assert p.sql(selected_sql, (glimmer_ids,), owner=True) == 0
    with pytest.raises(p.driver.Error, match="exact two Glimmer opening selections"):
        install(p, 1045)
    assert p.sql(scopes_sql, owner=True) == before_1045

    glimmer_canaries = {}
    for r in glimmer_targets:
        with TemporaryDirectory() as receipt_dir:
            canary_path = Path(receipt_dir) / f"{r.prefix}-canary.json"
            scope = scorecard_plan(r.load(r.manifest()), 0, canary_path)["scope_sha256"]
            glimmer_canaries[r.prefix] = scope
            result = p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)",
                           (canary_path.read_text(encoding="utf-8"),), owner=True)
        assert result == {"scope_sha256": scope, "applied": True, "slot_count": 2,
                          "changed_count": 2, "action_counts": {"add": 2}}
    assert p.sql(selected_sql, (glimmer_ids,), owner=True) == 4
    with pytest.raises(p.driver.Error, match="four accepted and settled Glimmer canary jobs"):
        install(p, 1045)
    assert p.sql(scopes_sql, owner=True) == before_1045

    for r in glimmer_targets:
        cases = [r.scenario_for(i) for i in range(r.COUNT)]
        models = [r.MODEL] * r.COUNT
        caps = {r.MODEL: r.CAP_MICROUSD}
        other = next(candidate for candidate in glimmer_targets if candidate is not r)
        for slot in range(2):
            job = claim_eval(r.batch_id(), r.SOURCE, cases, models, caps, r.ROUTES, r.MODEL)
            assert job and (job["slot"], job["attempt"]) == (slot, 1)
            settle_eval(job, r.ROUTES[r.MODEL], f"glimmer-{r.prefix}-{slot}", roster=r.batch_id(),
                        other_roster=other.batch_id(), plain_refused=True)

    fixture_receipts = {}
    for r in glimmer_targets:
        fixture_receipt = p.sql(
            "SELECT jsonb_build_array(count(DISTINCT j.job_id), "
            "encode(sha256(convert_to(string_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex'),',' "
            "ORDER BY j.slot),'UTF8')),'hex')) "
            "FROM collection_jobs j JOIN collection_vault_dispatches d "
            "ON d.job_id=j.job_id AND d.request_id='eval-0' "
            "WHERE j.batch_id=%s AND j.slot IN (0,1)", (r.batch_id(),), owner=True)
        assert fixture_receipt[0] == 2
        fixture_receipts[r.prefix] = fixture_receipt[1]
    production_receipts = {
        "MQ6327": "cf97690ea43e819acac3f8ba559ed249be7ecb01941bc48355f0e0f2aac2c5be",
        "MV6327": "8598761a38c7efc0343aecacd54ae19aba545d2cdef1567a8396c31044a04ec2",
    }
    assert all(fixture_receipts[prefix] != expected
               for prefix, expected in production_receipts.items())
    with pytest.raises(p.driver.Error, match="verified audit digest"):
        install(p, 1045)
    assert p.sql(scopes_sql, owner=True) == before_1045

    migration = (Path(__file__).resolve().parents[2] / "scripts" /
                 "1045-approve-glimmer-mq-mv-remainders.sql").read_text()
    fixture_migration = migration
    for prefix, expected in production_receipts.items():
        assert fixture_migration.count(expected) == 1
        fixture_migration = fixture_migration.replace(expected, fixture_receipts[prefix], 1)
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
        cur.execute("SET ROLE rate_test_migrator")
        cur.execute(fixture_migration)
    target_remainders = {scorecard_plan(r.load(r.manifest()), 2)["scope_sha256"]
                         for r in glimmer_targets}
    after_1045 = p.sql(scopes_sql, owner=True)
    assert after_1045 == {k: dict(v, enabled=True) if k in target_remainders else v
                          for k, v in before_1045.items()}
    assert p.sql(selected_sql, (glimmer_ids,), owner=True) == 4

    # 1047 adds I15326 after the existing registrations: the opening pair is
    # enabled and the other sixteen slots stay held. Reinstalling is idempotent.
    from lab_arena.collection_base_skills import INTELLECT_I15_ROSTERS

    i15, = INTELLECT_I15_ROSTERS
    i15_ids = [i15.batch_id()]
    prior_ids.extend(r.batch_id() for r in FLASH5_ROSTERS)
    prior = p.sql(prior_sql, (prior_ids,), owner=True)
    prior_batches = p.sql(all_prior_sql, (prior_ids,), owner=True)
    before_1047 = p.sql(scopes_sql, owner=True)
    install(p, 1047)
    install(p, 1047)
    assert p.sql(prior_sql, (prior_ids,), owner=True) == prior
    assert p.sql(all_prior_sql, (prior_ids,), owner=True) == prior_batches
    prior_ids.extend(i15_ids)
    scopes_1047 = p.sql(scopes_sql, owner=True)
    assert all(scopes_1047.get(k) == v for k, v in before_1047.items())
    added_1047 = [scopes_1047[k] for k in scopes_1047.keys() - before_1047.keys()]
    assert sorted((s["slot_count"], s["max_spend_microusd"], s["enabled"]) for s in added_1047) == [
        (2, 40_000, True), (16, 320_000, False)]
    row = p.sql(prior_sql, (i15_ids,), owner=True)[i15.batch_id()]
    batch = p.sql(all_prior_sql, (i15_ids,), owner=True)[i15.batch_id()]
    assert row["route_map"] == {i15.MODEL: "primeintellect/mxfp8"}
    assert row["canary_slots"] == [0, 1]
    assert batch["scenario_ids"] == [i15.scenario_for(slot) for slot in range(18)]
    assert batch["models"] == [i15.MODEL] * 18 and batch["budgets"] == {i15.MODEL: 20_000}
    with TemporaryDirectory() as receipt_dir:
        held_path = Path(receipt_dir) / "I15326-held.json"
        scorecard_plan(i15.load(i15.manifest()), 2, held_path)
        with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
            p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)",
                  (held_path.read_text(encoding="utf-8"),), owner=True)
    check_skill_lease(i15)
    assert p.sql(selected_sql, (i15_ids,), owner=True) == 2

    # Migration 1051 registers the matched 68-slot Nano cohort. Every canary and remainder
    # scope starts disabled, and the prior Flash/I15 rows and approvals remain unchanged.
    from lab_arena.collection_base_skills import NANO5_ROSTERS

    prior = p.sql(prior_sql, (prior_ids,), owner=True)
    prior_batches = p.sql(all_prior_sql, (prior_ids,), owner=True)
    before_1051 = p.sql(scopes_sql, owner=True)
    check_skill_registration(1051, NANO5_ROSTERS, 4, enabled_prefixes=set())
    assert p.sql(prior_sql, (prior_ids,), owner=True) == prior
    assert p.sql(all_prior_sql, (prior_ids,), owner=True) == prior_batches
    after_1051 = p.sql(scopes_sql, owner=True)
    assert all(after_1051.get(k) == v for k, v in before_1051.items())
    added_1051 = [after_1051[k] for k in after_1051.keys() - before_1051.keys()]
    assert len(added_1051) == 8 and not any(s["enabled"] for s in added_1051)
    assert sorted((s["slot_count"], s["max_spend_microusd"]) for s in added_1051) == [
        (2, 12_000), (2, 12_000), (2, 12_000), (2, 12_000),
        (8, 48_000), (16, 96_000), (18, 108_000), (18, 108_000)]
    nano_ids = [r.batch_id() for r in NANO5_ROSTERS]
    assert sum(r.COUNT * r.CAP_MICROUSD for r in NANO5_ROSTERS) == 408_000
    for r in NANO5_ROSTERS:
        row = p.sql(prior_sql, ([r.batch_id()],), owner=True)[r.batch_id()]
        batch = p.sql(all_prior_sql, ([r.batch_id()],), owner=True)[r.batch_id()]
        assert row["route_map"] == {r.MODEL: "mistral/zdr"} and row["canary_slots"] == [0, 1]
        assert batch["harness_commit"] == r.SOURCE
        assert batch["scenario_ids"] == [r.scenario_for(slot) for slot in range(r.COUNT)]
        assert batch["models"] == [r.MODEL] * r.COUNT and batch["budgets"] == {r.MODEL: 6000}
        with TemporaryDirectory() as receipt_dir:
            for start in (0, 2):
                held_path = Path(receipt_dir) / f"{r.prefix}-{start}.json"
                scorecard_plan(r.load(r.manifest()), start, held_path)
                with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
                    p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)",
                          (held_path.read_text(encoding="utf-8"),), owner=True)
    assert p.sql(selected_sql, (nano_ids,), owner=True) == 0
    assert p.sql("SELECT count(*) FROM collection_jobs WHERE batch_id=ANY(%s)", (nano_ids,), owner=True) == 0


    # 1052 enables only the exact N00329 opening pair after rechecking all eight receipts.
    first, = NANO5_ROSTERS[:1]
    assert first.prefix == "N00329"
    first_receipt = scorecard_plan(first.load(first.manifest()), 0)["scope_sha256"]
    remainder_receipt = scorecard_plan(first.load(first.manifest()), 2)["scope_sha256"]

    extra_scope = "d" * 64
    p.sql("INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled) "
          "VALUES(%s,%s,2,12000,false)",
          (extra_scope, "SN71 base-skill Mistral 5 Nano N04329 unexpected canary, slots 0-1"), owner=True)
    with pytest.raises(p.driver.Error, match="exact migration 1051 receipt set"):
        install(p, 1052)
    p.sql("DELETE FROM arena_ops.approved_scopes WHERE scope_sha256=%s", (extra_scope,), owner=True)

    p.sql("UPDATE arena_ops.approved_scopes SET max_spend_microusd=max_spend_microusd+1 "
          "WHERE scope_sha256=%s", (remainder_receipt,), owner=True)
    with pytest.raises(p.driver.Error, match="receipt drift"):
        install(p, 1052)
    p.sql("UPDATE arena_ops.approved_scopes SET max_spend_microusd=max_spend_microusd-1 "
          "WHERE scope_sha256=%s", (remainder_receipt,), owner=True)

    p.sql("INSERT INTO collection_selected_slots(batch_id,slot,work_rank,draw_cap) VALUES(%s,0,0,%s)",
          (first.batch_id(), first.CAP_MICROUSD), owner=True)
    with pytest.raises(p.driver.Error, match="has prior activity"):
        install(p, 1052)
    p.sql("DELETE FROM collection_selected_slots WHERE batch_id=%s", (first.batch_id(),), owner=True)

    before_1052 = p.sql(scopes_sql, owner=True)
    for _ in range(2):
        install(p, 1052)
        after_1052 = p.sql(scopes_sql, owner=True)
        assert after_1052 == {k: dict(v, enabled=True) if k == first_receipt else v
                              for k, v in before_1052.items()}
    assert p.sql(selected_sql, (nano_ids,), owner=True) == 0
    assert p.sql("SELECT count(*) FROM collection_jobs WHERE batch_id=ANY(%s)", (nano_ids,), owner=True) == 0

    # Only N00329 slots 0-1 gain selection authority; every other Nano window stays held.
    with TemporaryDirectory() as receipt_dir:
        for roster in NANO5_ROSTERS:
            for start in (0, 2):
                if roster.prefix == "N00329" and start == 0:
                    continue
                held_path = Path(receipt_dir) / f"{roster.prefix}-{start}.json"
                scorecard_plan(roster.load(roster.manifest()), start, held_path)
                with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
                    p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)",
                          (held_path.read_text(encoding="utf-8"),), owner=True)
    assert p.sql(selected_sql, (nano_ids,), owner=True) == 0

    # 1053 opens only slots 2-9, following an independently verified opening pair.
    first_id = first.batch_id()
    with pytest.raises(p.driver.Error, match="exact N00329 canary selection"):
        install(p, 1053)
    with TemporaryDirectory() as receipt_dir:
        path = Path(receipt_dir) / "N00329-canary.json"
        assert scorecard_plan(first.load(first.manifest()), 0, path)["scope_sha256"] == first_receipt
        result = p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)",
                       (path.read_text(encoding="utf-8"),), owner=True)
    assert result["changed_count"] == 2
    cases = [first.scenario_for(i) for i in range(first.COUNT)]
    for slot in (0, 1):
        with pytest.raises(p.driver.Error, match="canary has not completed"):
            install(p, 1053)
        job = claim_eval(first_id, first.SOURCE, cases, [first.MODEL] * first.COUNT,
                         {first.MODEL: first.CAP_MICROUSD}, first.ROUTES, first.MODEL)
        assert job and (job["slot"], job["attempt"]) == (slot, 1)
        settle_eval(job, first.ROUTES[first.MODEL], f"nano5-n00329-{slot}", roster=first_id,
                    other_roster=nano_ids[1], plain_refused=True)
    with pytest.raises(p.driver.Error, match="both signed N00329 canary receipts"):
        install(p, 1053)
    assert p.sql(scopes_sql, owner=True) == after_1052

    # Exercise the success path with the exact hashes of the local fixture only.
    body = (Path(__file__).resolve().parents[2] / "scripts" /
            "1053-approve-base-skill-nano5-n00329-remainder.sql").read_text()
    for slot, pin in enumerate((
        "457b75933967fce59acee904fe00f5c5e2001de3706e8ad17d02ef272c7fbe4b",
        "2a52dcec13e1d362db1008b250776846552a5bfccc52cb76aab0489fe88d5572",
    )):
        local_pin = p.sql(
            "SELECT encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex') "
            "FROM collection_vault_dispatches d JOIN collection_jobs j USING(job_id) "
            "WHERE j.batch_id=%s AND j.slot=%s", (first_id, slot), owner=True)
        assert body.count(pin) == 1 and local_pin != pin
        body = body.replace(pin, local_pin)
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
        cur.execute("set role rate_test_migrator")
        cur.execute(body)
    after_remainder = p.sql(scopes_sql, owner=True)
    assert after_remainder == {k: dict(v, enabled=True) if k == remainder_receipt else v
                               for k, v in after_1052.items()}
    assert p.sql(selected_sql, (nano_ids,), owner=True) == 2

    models = [first.MODEL] * first.COUNT
    caps = {first.MODEL: first.CAP_MICROUSD}
    # 1054 must wait for all ten N00329 jobs and the signed receipt audit.
    before_1054 = p.sql(scopes_sql, owner=True)
    with pytest.raises(p.driver.Error, match="ten N00329 selections"):
        install(p, 1054)
    assert p.sql(scopes_sql, owner=True) == before_1054
    with TemporaryDirectory() as receipt_dir:
        remainder_path = Path(receipt_dir) / "N00329-remainder.json"
        assert scorecard_plan(first.load(first.manifest()), 2, remainder_path)["scope_sha256"] == remainder_receipt
        result = p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)",
                       (remainder_path.read_text(encoding="utf-8"),), owner=True)
    assert result == {"scope_sha256": remainder_receipt, "applied": True, "slot_count": 8,
                      "changed_count": 8, "action_counts": {"add": 8}}
    for slot in range(2, first.COUNT):
        job = claim_eval(first_id, first.SOURCE, cases, models, caps, first.ROUTES, first.MODEL)
        assert job and (job["slot"], job["attempt"]) == (slot, 1)
        settle_eval(job, first.ROUTES[first.MODEL], f"nano5-n00329-{slot}", roster=first_id,
                    other_roster=NANO5_ROSTERS[1].batch_id(), plain_refused=True)
    assert p.sql("SELECT count(*) FROM collection_jobs WHERE batch_id=%s AND status='accepted'",
                 (first_id,), owner=True) == 10

    # Fixture receipts are deliberately synthetic. The unchanged migration rejects them;
    # only the in-memory expected digest is replaced for the positive database test.
    fixture_receipt = p.sql(
        "SELECT jsonb_build_array(count(DISTINCT j.job_id), "
        "encode(sha256(convert_to(string_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex'),',' "
        "ORDER BY j.slot),'UTF8')),'hex')) "
        "FROM collection_jobs j JOIN collection_vault_dispatches d "
        "ON d.job_id=j.job_id AND d.request_id='eval-0' "
        "WHERE j.batch_id=%s AND j.slot BETWEEN 0 AND 9",
        (first_id,), owner=True)
    assert fixture_receipt[0] == 10 and fixture_receipt[1] != (
        "06a1e2818d606724b11b7071e5e577693627c827bc1f9c48d0a6534a4303b5dd")
    with pytest.raises(p.driver.Error, match="verified audit digest"):
        install(p, 1054)
    assert p.sql(scopes_sql, owner=True) == before_1054

    migration = (Path(__file__).resolve().parents[2] / "scripts" /
                 "1054-approve-base-skill-nano5-other-canaries.sql").read_text()
    verified_digest = "06a1e2818d606724b11b7071e5e577693627c827bc1f9c48d0a6534a4303b5dd"
    assert migration.count(verified_digest) == 1
    fixture_migration = migration.replace(verified_digest, fixture_receipt[1], 1)
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
        cur.execute("SET ROLE rate_test_migrator")
        cur.execute(fixture_migration)
    opened = {scorecard_plan(r.load(r.manifest()), 0)["scope_sha256"]
              for r in NANO5_ROSTERS[1:]}
    after_1054 = p.sql(scopes_sql, owner=True)
    assert after_1054 == {k: dict(v, enabled=True) if k in opened else v
                          for k, v in before_1054.items()}
    assert p.sql(selected_sql, ([r.batch_id() for r in NANO5_ROSTERS],), owner=True) == 10

    # 1055 holds the starter remainder and both scored remainders until all pairs settle.
    nano_ids = [r.batch_id() for r in NANO5_ROSTERS]
    for r in NANO5_ROSTERS[1:]:
        with TemporaryDirectory() as receipt_dir:
            canary_path = Path(receipt_dir) / f"{r.prefix}-canary.json"
            canary_receipt = scorecard_plan(r.load(r.manifest()), 0, canary_path)["scope_sha256"]
            result = p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)",
                           (canary_path.read_text(encoding="utf-8"),), owner=True)
        assert result == {"scope_sha256": canary_receipt, "applied": True, "slot_count": 2,
                          "changed_count": 2, "action_counts": {"add": 2}}
    before_1055 = p.sql(scopes_sql, owner=True)
    assert p.sql(selected_sql, (nano_ids,), owner=True) == 16
    with pytest.raises(p.driver.Error, match="16 exact accepted and billed jobs"):
        install(p, 1055)
    assert p.sql(scopes_sql, owner=True) == before_1055

    for r in NANO5_ROSTERS[1:]:
        cases = [r.scenario_for(i) for i in range(r.COUNT)]
        models = [r.MODEL] * r.COUNT
        caps = {r.MODEL: r.CAP_MICROUSD}
        for slot in range(2):
            job = claim_eval(r.batch_id(), r.SOURCE, cases, models, caps, r.ROUTES, r.MODEL)
            assert job and (job["slot"], job["attempt"]) == (slot, 1)
            settle_eval(job, r.ROUTES[r.MODEL], f"nano5-{r.prefix}-{slot}", roster=r.batch_id(),
                        other_roster=NANO5_ROSTERS[0].batch_id(), plain_refused=True)

    # Fixture receipts are synthetic: 1055 rejects their real digest pin. Only the
    # in-memory expected digest is substituted to exercise the complete positive gate.
    fixture_receipt = p.sql(
        "SELECT jsonb_build_array(count(DISTINCT j.job_id), "
        "encode(sha256(convert_to(string_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex'),',' "
        "ORDER BY j.batch_id,j.slot),'UTF8')),'hex')) "
        "FROM collection_jobs j JOIN collection_vault_dispatches d "
        "ON d.job_id=j.job_id AND d.request_id='eval-0' "
        "WHERE j.batch_id=ANY(%s)", (nano_ids,), owner=True)
    assert fixture_receipt[0] == 16
    production_digest = "1d34f85da77a7b6cb0430b61c7a314bc61c308dc50ac990a7efc4c1e8e8bbb87"
    assert fixture_receipt[1] != production_digest
    with pytest.raises(p.driver.Error, match="verified audit digest"):
        install(p, 1055)
    assert p.sql(scopes_sql, owner=True) == before_1055

    migration = (Path(__file__).resolve().parents[2] / "scripts" /
                 "1055-approve-base-skill-nano5-remainders.sql").read_text()
    assert migration.count(production_digest) == 1
    fixture_migration = migration.replace(production_digest, fixture_receipt[1], 1)
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
        cur.execute("SET ROLE rate_test_migrator")
        cur.execute(fixture_migration)
    remainders = {scorecard_plan(r.load(r.manifest()), 2)["scope_sha256"]
                  for r in NANO5_ROSTERS[1:]}
    after_1055 = p.sql(scopes_sql, owner=True)
    assert after_1055 == {k: dict(v, enabled=True) if k in remainders else v
                          for k, v in before_1055.items()}
    assert p.sql(selected_sql, (nano_ids,), owner=True) == 16

    # 1056 registers the exact Astra low cohort from Poet card 205. All eight
    # receipts stay disabled until the separate opening-pair migration.
    from lab_arena.collection_base_skills import ASTRA_ROSTERS

    astra_ids = [r.batch_id() for r in ASTRA_ROSTERS]
    assert len(ASTRA_ROSTERS) == 4 and len(set(astra_ids)) == 4
    expected_astra_receipts = {
        "G00330": ("55b09e4675ffc9cd0556521b7619a06f8a75101d7b7909d71b08b5f162b9367e",
                   "8c2da5130e7cd8c17c3dca4e54a7f949d7900a7aa0bad0cbacc2bd0a6178f619"),
        "G01330": ("3c91b387a506ad17c69310aca9efe44298bb23300c51fab7b8f1e75afda2eb10",
                   "0d8f877cd6cebd177274224e3827ae15311e92d663f648374be11faf02d36fb3"),
        "G02330": ("a510e8b7f0230b1e9bcee74cc0d5de1e24ecb888e8944ce120dce705a15d1927",
                   "903976dfe81e8fee77bae07ec996019c521628587734b1eb5f26c44559aab8a6"),
        "G03330": ("f6a17b85b36d0a189b87ebf0f19ff94286c4ee459f6a1f7d95e680d92509c6d3",
                   "24f7046230e8aa28eacfbcd9ba5e22d0af996db0fcd67875463f501de96884ee"),
    }
    for r in ASTRA_ROSTERS:
        assert tuple(scorecard_plan(r.load(r.manifest()), start)["scope_sha256"] for start in (0, 2)) == \
            expected_astra_receipts[r.prefix]
    before_1056 = p.sql(scopes_sql, owner=True)
    check_skill_registration(1056, ASTRA_ROSTERS, 4, enabled_prefixes=set())
    after_1056 = p.sql(scopes_sql, owner=True)
    assert all(after_1056.get(k) == v for k, v in before_1056.items())
    added_1056 = [after_1056[k] for k in after_1056.keys() - before_1056.keys()]
    assert len(added_1056) == 8 and not any(s["enabled"] for s in added_1056)
    assert sorted((s["slot_count"], s["max_spend_microusd"]) for s in added_1056) == [
        (2, 2_880_000), (2, 2_880_000), (2, 2_880_000), (2, 2_880_000),
        (8, 11_520_000), (16, 23_040_000), (18, 25_920_000), (18, 25_920_000)]
    for r in ASTRA_ROSTERS:
        row = p.sql(prior_sql, ([r.batch_id()],), owner=True)[r.batch_id()]
        batch = p.sql(all_prior_sql, ([r.batch_id()],), owner=True)[r.batch_id()]
        assert row["route_map"] == {r.MODEL: "openai"} and row["canary_slots"] == [0, 1]
        assert batch["harness_commit"] == r.SOURCE
        assert batch["scenario_ids"] == [r.scenario_for(slot) for slot in range(r.COUNT)]
        assert batch["models"] == [r.MODEL] * r.COUNT and batch["budgets"] == {r.MODEL: 1_440_000}
        with TemporaryDirectory() as receipt_dir:
            for start in (0, 2):
                held_path = Path(receipt_dir) / f"{r.prefix}-{start}.json"
                scorecard_plan(r.load(r.manifest()), start, held_path)
                with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
                    p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)",
                          (held_path.read_text(encoding="utf-8"),), owner=True)
    assert p.sql(selected_sql, (astra_ids,), owner=True) == 0
    assert p.sql("SELECT count(*) FROM collection_jobs WHERE batch_id=ANY(%s)", (astra_ids,), owner=True) == 0

    # 1057 enables only G00330 slots 0-1, after validating all eight receipts.
    first_astra, = ASTRA_ROSTERS[:1]
    assert first_astra.prefix == "G00330"
    first_astra_receipt = expected_astra_receipts[first_astra.prefix][0]
    remainder_astra_receipt = expected_astra_receipts[first_astra.prefix][1]
    extra_scope = "e" * 64
    p.sql("INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled) "
          "VALUES(%s,%s,2,2880000,false)",
          (extra_scope, "SN71 base-skill GPT-6.3 Astra low G04330 unexpected canary, slots 0-1"), owner=True)
    with pytest.raises(p.driver.Error, match="exact migration 1056 receipt set"):
        install(p, 1057)
    p.sql("DELETE FROM arena_ops.approved_scopes WHERE scope_sha256=%s", (extra_scope,), owner=True)

    p.sql("UPDATE arena_ops.approved_scopes SET max_spend_microusd=max_spend_microusd+1 "
          "WHERE scope_sha256=%s", (remainder_astra_receipt,), owner=True)
    with pytest.raises(p.driver.Error, match="receipt drift"):
        install(p, 1057)
    p.sql("UPDATE arena_ops.approved_scopes SET max_spend_microusd=max_spend_microusd-1 "
          "WHERE scope_sha256=%s", (remainder_astra_receipt,), owner=True)

    p.sql("INSERT INTO collection_selected_slots(batch_id,slot,work_rank,draw_cap) VALUES(%s,0,0,%s)",
          (first_astra.batch_id(), first_astra.CAP_MICROUSD), owner=True)
    with pytest.raises(p.driver.Error, match="has prior activity"):
        install(p, 1057)
    p.sql("DELETE FROM collection_selected_slots WHERE batch_id=%s", (first_astra.batch_id(),), owner=True)

    before_1057 = p.sql(scopes_sql, owner=True)
    for _ in range(2):
        install(p, 1057)
        after_1057 = p.sql(scopes_sql, owner=True)
        assert after_1057 == {k: dict(v, enabled=True) if k == first_astra_receipt else v
                              for k, v in before_1057.items()}
    assert p.sql(selected_sql, (astra_ids,), owner=True) == 0
    assert p.sql("SELECT count(*) FROM collection_jobs WHERE batch_id=ANY(%s)", (astra_ids,), owner=True) == 0

    # The enabled opening-pair receipt is the only Astra scope that can reach priority.
    with TemporaryDirectory() as receipt_dir:
        for r in ASTRA_ROSTERS:
            if r.prefix == "G00330":
                continue
            for start in (0, 2):
                held_path = Path(receipt_dir) / f"{r.prefix}-{start}.json"
                scorecard_plan(r.load(r.manifest()), start, held_path)
                with pytest.raises(p.driver.Error, match="queue priority receipt is not approved"):
                    p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)",
                          (held_path.read_text(encoding="utf-8"),), owner=True)
        assert scorecard_plan(first_astra.load(first_astra.manifest()), 0)["scope_sha256"] == first_astra_receipt
    assert p.sql(selected_sql, (astra_ids,), owner=True) == 0

    # Sales 1000 registers exact disabled scopes, independent from the earlier one-turn rosters.
    before_sales = p.sql(scopes_sql, owner=True)
    for _ in range(2):
        install(p, 1058)
    after_sales = p.sql(scopes_sql, owner=True)
    assert all(after_sales[k] == v for k, v in before_sales.items())
    assert len(after_sales) == len(before_sales) + 426
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'Sales 1000 dev1%%' "
                 "AND NOT enabled", owner=True) == 426
    disabled_inventory = p.sql(
        "SELECT jsonb_agg(jsonb_build_array(scope_sha256,purpose,slot_count,max_spend_microusd,enabled) "
        "ORDER BY scope_sha256) FROM arena_ops.approved_scopes "
        "WHERE purpose LIKE 'Sales 1000 dev1%%' AND NOT enabled", owner=True)
    disabled_inventory_digest = sha256(json.dumps(disabled_inventory, separators=(",", ":"),
                                                    ensure_ascii=False).encode()).hexdigest()
    assert disabled_inventory_digest == "efa92478fe783f8e30a31e0b57bb87aa9df19fc5a3e47391686c028d05c921b4"
    assert p.sql(
        "SELECT encode(extensions.digest(jsonb_agg(jsonb_build_array(scope_sha256,purpose,slot_count,"
        "max_spend_microusd,false) ORDER BY scope_sha256)::text,'sha256'),'hex') "
        "FROM arena_ops.approved_scopes WHERE purpose LIKE 'Sales 1000 dev1%%'", owner=True
    ) == "ef44defda2582e5deb6baf4a2a4993a7b80663cbff0c6b3679c37090bcf127fe"
    rows = p.sql("SELECT jsonb_agg(to_jsonb(b) ORDER BY b.batch_id) FROM collection_batches b "
                 "WHERE scenario_ids->>0 LIKE 'Sales1000w%%'", owner=True)
    assert len(rows) == 90 and sum(len(r["models"]) for r in rows) == 6000
    assert p.sql(selected_sql, ([r["batch_id"] for r in rows],), owner=True) == 0

    # 1059 opens every wave-1 canary pair (six arms across all five depths).
    # The full Sales cohort must remain idle before the canary is enabled.
    sales_opening = {
        "1186533872aa20f0352e888b5a1b2cf233bc277f77f4a1663bd154bb2833583f": "pool-8c892773aa4cc966bffb29eb177ca6d0bde3efc1b6c57fb03304113f2c0bf30d",
        "381d1a6e3fe2c2ea0124cb94cbde2da99b73f1d56ee40a8263ab2c5d279acf83": "pool-c96a951302bd7ad75646c10c2f55997b18e65169b7c759032341d1f3635febc3",
        "3bb4a098db12f580af01357e3d96dd46e42ae7c7f95ce37b35b40a8d472fc329": "pool-3b60263b236ee1768a047bff2c33f9fe23f40fd537cab004ddc1d97c54fc1d12",
        "b14672b0093eda8230584494d25e31c0d17b71ae409accec75e387ca915aad2d": "pool-85fe22c87171a6232d4906bcae3d1d1f2c7e8d8e3cbecc2657c7af88d2091c2f",
        "a655d9fbe975b4d0d9e8d2d89c4c4e46030bf0fc3ba5243f729e9d1a6d4dca5e": "pool-41f88e6ab6c7be7943430ec1a1117bd42fa41db666d4a9cc8f22d4c33a1708ec",
        "8d22030b1858bbed33915a7cfb314207fa86714ac8c70afaa7d6fe1f5ad10b7e": "pool-a4f9656e81754067913d42621527eb007563b61985c6af159db24ef914975c48",
        "b6f7a9e4a2a882d34fcf9a50628de5541dfb2bd535fb4900623b535a6b09c75c": "pool-6da354aa9a0a563d64446879ca2178d69a4b4ffbbc5e7a79b380774245929d5b",
        "5bb27e8aed2487a52cea186ac72874817b138e6e168f74e70531ce83cc623897": "pool-fde361e62d7849d3dcff137d174c96fdedea09332ac0353db6870eb90f61c71c",
        "c9fd7fbe38e2010e7290023842b19739462c3fa04961c60915705a2fdc2699de": "pool-fcb62aa6020e0e65d301c5bb403b914c12bd6ed43cce820c42f327bb1f1a46c7",
        "99fde2042a15960d57068c6854171c3d8a6b8ca9eef5b85150cc332ddf5a04b2": "pool-ccf627a225de566a9bebdc9aafaf5ba0e851aa40b012731ef18a1323ce87054c",
        "8f9e5c4c63681c52f463b14f573cd026a2dc9e15c4414cccc79ae0a306d75aff": "pool-a8001c5bc04c3e3b685eafe688a7868d3ba1fe5096ccf5a122291644065dada5",
        "44bd91b6827fa4a1cf63dd759602c13abce65deb4880220d9cb4e0fe82494452": "pool-a137debded0a8c964095742566f99a1fc1252a2a07a50f44281592f3cea43c92",
        "884efd4b4b9ec1f5c24bc4e348d000773a2ce9ca446e4615f297932923e628ad": "pool-49a2d7257ad1072962b4324007715e76619eda491b7a7fd5c214bb40760893fa",
        "6b40b5f4e2d2aa7c651db309df9bbc50d367ec999463493c6334f41ebc1d1e72": "pool-8c5fdb76ea82bd5d7567f85206f8d696aa716f76dfbbc891732752157108fd17",
        "5669dd4c97dee77161b9cfc47ad37d49417149428053e72c26a1184cbc0a96e5": "pool-3d3b6427b6218c7751eb40cdc571389e7cb438e416c4118ec8e9326adb6d6285",
        "53e695e41f45cdf4a02fc7b51170a603947c1879d329bbca9b54da8781cad2d9": "pool-8dcb8fe2bcb472e370dbdce2c4e3625ecfcb9a1d28b9763ad02887b1e4a73748",
        "d6a630044fcc555cda0041b9e61a89ede6bd50a2d8ed88d81827751b5f2b1b8d": "pool-166df93f6af34d19273d0f9a60979a3a430783adbeca6c1921fd36743654576d",
        "2259707ed9db145b26e5a0c6f90b7ad30b4c810283bba772784956be6331da39": "pool-8d34972bb025fc1364ad49858640c1a58b9c9e17ee5634572e64e6decd88df50",
        "f8e3e90874ec5b2d5c5467748b6974b6fb470a9ed35054711adfda3f6d47c706": "pool-d64e470bad9491a804348186551589c03d2dbe06fc69836d324cef965be8d3d2",
        "342d08775df013e6f6514c6ce53a500ac2f025c5d585e9965675978a506253a2": "pool-4c6691dcc8118711ac1efdae364e6d35d2d71979ccfa838b48f34ad1f26de7dc",
        "139906c788d32d31ea4b398f5918d7d1704c680ac794b86131237799e1ab1dca": "pool-220540557db6c917e4871cdd9daf37bd05acf23ba55a8ef822814fd7348ac565",
        "9308583f99cdde2feba5353bc56868a2d266d7103358298c534e032b965e3497": "pool-bba657f75cc10c18d711138001358547d1e775055a32a9fc89ab51df97ec62fc",
        "82718056017c5a8e300c93487acd62c8ed3e91680677f0f546fdd5c39e40b76f": "pool-897b36a889aaa4820d8ad52d97d9e467b4971eb73c96cab6451174308992d9ff",
        "eeddae2d29f3bd8c450ed255a1c919d9444421c961a6dfb67227f20ff6faed81": "pool-36d7580c81cba1633fcc5206b65b74eaaa0167e698ab77e3865d9bc8633a0f11",
        "ade0b16b005cbd9193bb0a436a6f7d9cd13b9d7f41607db910e540c7ba80fa38": "pool-74abdc5f31c9f6beeeac91e73fc025b239fd8c82fd5388cc75ad1c0e67dbdeff",
        "4f27e262cf396985a00375609b36b6025f4b0bc024a85584eda071323b15010b": "pool-f3ebeaf064ba960f7a9c2981ccdf77b42233a957284e91701e110e2ce1fddc4e",
        "d7b5d8db3effbf25c88978be4d2ee3515ab514b98f3ff39ed4a13e0d4f8ec29b": "pool-06af2a1072ca2c9b9b7325a24f5aefef058feb953cb7e1d2b5d7cb8031423fd8",
        "9e27320c6de535527e690da18e7b2f92183b5777d55d54d2483c72f2cc101025": "pool-7f3e913f831fe76e65ed03e3c63465d9dc6af5bac751e8846359f59ff7e9fe8e",
        "05e60922332b2e0723ad8d08cff4f3457f0d4e99a7052c01b01bb792221524d3": "pool-87f5036ddd0ecb39d3ac3a58f5291c7e3203b844866359c865117bac9d2d57ab",
        "03b5c31a2f4f102d3e5eaa416e7e8e5d2a92eb9a0b793f78b04c96f86eb2641e": "pool-b8da9e7b9aab6312ec6ff769e5d59cb809cd4008a047eab2d0c1519103fe7f25",
    }
    assert len(sales_opening) == 30
    opening_batches = list(sales_opening.values())
    assert len(set(opening_batches)) == 30
    opening_rows = [r for r in rows if r["batch_id"] in opening_batches]
    opening_models = {r["models"][0] for r in opening_rows}
    opening_depth_model = {
        (int(r["scenario_ids"][0].split("d", 1)[1].split("-", 1)[0]), r["models"][0])
        for r in opening_rows
    }
    assert len(opening_rows) == 30 and len(opening_models) == 6
    assert opening_depth_model == {(depth, model) for depth in range(1, 6) for model in opening_models}
    all_sales_batches = [r["batch_id"] for r in rows]
    unrelated_row = next(r for r in rows
                         if r["scenario_ids"][0].startswith("Sales1000w2d1-")
                         and r["models"][0] == ranked_campaign.MINI)
    assert unrelated_row["batch_id"] not in opening_batches
    p.sql("INSERT INTO collection_selected_slots(batch_id,slot,work_rank,draw_cap) "
          "VALUES(%s,0,0,%s)", (unrelated_row["batch_id"], unrelated_row["budgets"][unrelated_row["models"][0]]),
          owner=True)
    with pytest.raises(p.driver.Error, match="Sales 1000 cohort has prior activity"):
        install(p, 1059)
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'Sales 1000 dev1%%' "
                 "AND enabled", owner=True) == 0
    p.sql("DELETE FROM collection_selected_slots WHERE batch_id=%s", (unrelated_row["batch_id"],), owner=True)

    unrelated_routes = p.sql("SELECT route_map FROM collection_evaluation_rosters WHERE batch_id=%s",
                             (unrelated_row["batch_id"],), owner=True)
    p.sql("INSERT INTO collection_selected_slots(batch_id,slot,work_rank,draw_cap) "
          "VALUES(%s,0,0,%s)", (unrelated_row["batch_id"], unrelated_row["budgets"][unrelated_row["models"][0]]),
          owner=True)
    unrelated_job = claim_eval(unrelated_row["batch_id"], unrelated_row["harness_commit"],
                               unrelated_row["scenario_ids"], unrelated_row["models"],
                               unrelated_row["budgets"], unrelated_routes, unrelated_row["models"][0])
    assert unrelated_job and unrelated_job["slot"] == 0
    p.sql("DELETE FROM collection_selected_slots WHERE batch_id=%s", (unrelated_row["batch_id"],), owner=True)
    with pytest.raises(p.driver.Error, match="Sales 1000 cohort has prior activity"):
        install(p, 1059)
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'Sales 1000 dev1%%' "
                 "AND enabled", owner=True) == 0
    p.sql("DELETE FROM collection_governed_jobs WHERE job_id=%s", (unrelated_job["job_id"],), owner=True)
    p.sql("DELETE FROM collection_jobs WHERE job_id=%s", (unrelated_job["job_id"],), owner=True)

    before_1059 = p.sql(scopes_sql, owner=True)
    expected_1059 = set(sales_opening)
    for _ in range(2):
        install(p, 1059)
    after_1059 = p.sql(scopes_sql, owner=True)
    assert after_1059 == {k: dict(v, enabled=True) if k in expected_1059 else v
                          for k, v in before_1059.items()}
    assert p.sql("SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) "
                 "FROM arena_ops.approved_scopes WHERE purpose LIKE 'Sales 1000 dev1%%' AND enabled",
                 owner=True) == [30, 60, 5476308]
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'Sales 1000 dev1%%' "
                 "AND NOT enabled", owner=True) == 396
    assert p.sql(selected_sql, (all_sales_batches,), owner=True) == 0
    assert p.sql("SELECT count(*) FROM collection_jobs WHERE batch_id=ANY(%s)",
                 (all_sales_batches,), owner=True) == 0
    for depth in (2, 1):
        b = next(r for r in rows if r["scenario_ids"][0] == f"Sales1000w1d{depth}-s1"
                 and r["models"][0] == ranked_campaign.MINI)
        batch = b["batch_id"]
        routes = p.sql("SELECT route_map FROM collection_evaluation_rosters WHERE batch_id=%s",
                       (batch,), owner=True)
        def sales_claim():
            return claim_eval(batch, b["harness_commit"], b["scenario_ids"], b["models"],
                              b["budgets"], routes, ranked_campaign.MINI)
        assert not sales_claim()
        # Exercise only the disposable fixture. No production approval is installed.
        for slot in (0, 1):
            p.sql("INSERT INTO collection_selected_slots(batch_id,slot,work_rank,draw_cap) VALUES(%s,%s,0,%s)",
                  (batch, slot, b["budgets"][ranked_campaign.MINI]), owner=True)
            job = sales_claim()
            assert job and job["slot"] == slot and job["attempt"] == 1
            assert job["reward_rate_bps"] == 13000 and job["price_microusd"] == 0
            settle_eval(job, routes[ranked_campaign.MINI], f"sales-{depth}-{slot}", roster=batch,
                        other_roster=first_astra.batch_id(), plain_refused=True,
                        extra_turn_allowed=depth == 2 and slot == 0,
                        probe_then_accept=depth == 1 and slot == 1)
            if depth == 1 and slot == 1:
                assert p.rpc("finish", job["job_id"], token, "accepted",
                             Json({"training_status": "evaluation_only",
                                   "payment_rule": "verified_actual_cost_v1"}),
                             "sha256:" + digest("artifact-sales-1-1"), 205)["status"] == "accepted"
        assert not sales_claim()

    # 1060 remains held until each of the 30 wave-1 canary batches has both accepted
    # slots and a verified native generator bill. These are disposable local receipts.
    canary_sql = "SELECT public.collection_evaluation_canary_complete_v1(%s)"
    complete_canaries = sum(bool(p.sql(canary_sql, (batch,), owner=True)) for batch in opening_batches)
    assert complete_canaries == 2
    with pytest.raises(p.driver.Error, match="requires complete billed canary proof"):
        install(p, 1060)
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'Sales 1000 dev1%%' "
                 "AND enabled", owner=True) == 30

    batch_by_id = {r["batch_id"]: r for r in rows}
    for canary_batch in opening_batches:
        if p.sql(canary_sql, (canary_batch,), owner=True):
            continue
        b = batch_by_id[canary_batch]
        model = b["models"][0]
        routes = p.sql("SELECT route_map FROM collection_evaluation_rosters WHERE batch_id=%s",
                       (canary_batch,), owner=True)
        assert p.sql("SELECT count(*) FROM collection_jobs WHERE batch_id=%s",
                     (canary_batch,), owner=True) == 0
        for slot in (0, 1):
            p.sql("INSERT INTO collection_selected_slots(batch_id,slot,work_rank,draw_cap) "
                  "VALUES(%s,%s,0,%s) ON CONFLICT (batch_id,slot) DO NOTHING",
                  (canary_batch, slot, b["budgets"][model]), owner=True)
            job = claim_eval(canary_batch, b["harness_commit"], b["scenario_ids"], b["models"],
                             b["budgets"], routes, model)
            assert job and job["slot"] == slot and job["attempt"] == 1
            settle_eval(job, routes[model], f"sales-wave1-{canary_batch[-8:]}-{slot}", roster=canary_batch,
                        other_roster=first_astra.batch_id(), plain_refused=True)
        assert p.sql(canary_sql, (canary_batch,), owner=True) is True

    assert all(p.sql(canary_sql, (batch,), owner=True) is True for batch in opening_batches)
    assert p.sql("SELECT count(*) FROM collection_jobs WHERE batch_id=ANY(%s) "
                 "AND public.collection_verified_generator_bill_v1(job_id) IS NOT NULL",
                 (opening_batches,), owner=True) == 60
    remainder_hashes = p.sql(
        "SELECT array_agg(scope_sha256 ORDER BY scope_sha256) FROM arena_ops.approved_scopes "
        "WHERE purpose LIKE 'Sales 1000 dev1 wave 1 depth %%' "
        "AND purpose NOT LIKE '%% part 1'", owner=True)
    assert len(remainder_hashes) == 42
    assert p.sql("SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) "
                 "FROM arena_ops.approved_scopes WHERE purpose LIKE 'Sales 1000 dev1 wave 1 depth %%' "
                 "AND purpose NOT LIKE '%% part 1'", owner=True) == [42, 540, 25024619]
    assert p.sql(
        "SELECT jsonb_build_array("
        "count(DISTINCT substring(purpose from 'depth ([0-9]+)')), "
        "count(DISTINCT substring(purpose from 'depth [0-9]+ ([^ ]+)')), "
        "count(DISTINCT substring(purpose from 'depth ([0-9]+)')||'|'||"
        "substring(purpose from 'depth [0-9]+ ([^ ]+)')), "
        "min(substring(purpose from 'depth ([0-9]+)')::integer), "
        "max(substring(purpose from 'depth ([0-9]+)')::integer)) "
        "FROM arena_ops.approved_scopes WHERE purpose LIKE 'Sales 1000 dev1 wave 1 depth %%' "
        "AND purpose NOT LIKE '%% part 1'", owner=True) == [4, 6, 24, 1, 4]

    # A queued slot outside the 30 already completed canaries stops the release.
    target_batch = opening_batches[0]
    target_row = batch_by_id[target_batch]
    target_model = target_row["models"][0]
    p.sql("INSERT INTO collection_selected_slots(batch_id,slot,work_rank,draw_cap) VALUES(%s,2,0,%s)",
          (target_batch, target_row["budgets"][target_model]), owner=True)
    with pytest.raises(p.driver.Error, match="remainder has prior activity"):
        install(p, 1060)
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(%s) AND enabled",
                 (remainder_hashes,), owner=True) == 0
    p.sql("DELETE FROM collection_selected_slots WHERE batch_id=%s AND slot=2", (target_batch,), owner=True)

    before_1060 = p.sql(scopes_sql, owner=True)
    expected_1060 = set(sales_opening) | set(remainder_hashes)
    for _ in range(2):
        install(p, 1060)
    after_1060 = p.sql(scopes_sql, owner=True)
    assert after_1060 == {k: dict(v, enabled=True) if k in expected_1060 else v
                          for k, v in before_1060.items()}
    assert p.sql("SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) "
                 "FROM arena_ops.approved_scopes WHERE purpose LIKE 'Sales 1000 dev1%%' AND enabled",
                 owner=True) == [72, 600, 30500927]
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'Sales 1000 dev1%%' "
                 "AND NOT enabled", owner=True) == 354
    assert p.sql(selected_sql, (all_sales_batches,), owner=True) == 60
    assert p.sql("SELECT count(*) FROM collection_jobs WHERE batch_id=ANY(%s)",
                 (all_sales_batches,), owner=True) == 60

    after_1057 = p.sql(scopes_sql, owner=True)
    # 1061 opens only slots 2-9, following an independently verified opening pair.
    first_id = first_astra.batch_id()
    with pytest.raises(p.driver.Error, match="exact G00330 canary selection"):
        install(p, 1061)
    with TemporaryDirectory() as receipt_dir:
        path = Path(receipt_dir) / "G00330-canary.json"
        assert scorecard_plan(first_astra.load(first_astra.manifest()), 0, path)["scope_sha256"] == first_astra_receipt
        result = p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)",
                       (path.read_text(encoding="utf-8"),), owner=True)
    assert result["changed_count"] == 2
    cases = [first_astra.scenario_for(i) for i in range(first_astra.COUNT)]
    for slot in (0, 1):
        with pytest.raises(p.driver.Error, match="canary has not completed"):
            install(p, 1061)
        job = claim_eval(first_id, first_astra.SOURCE, cases, [first_astra.MODEL] * first_astra.COUNT,
                         {first_astra.MODEL: first_astra.CAP_MICROUSD}, first_astra.ROUTES, first_astra.MODEL)
        assert job and (job["slot"], job["attempt"]) == (slot, 1)
        settle_eval(job, first_astra.ROUTES[first_astra.MODEL], f"astra-g00330-{slot}", roster=first_id,
                    other_roster=astra_ids[1], plain_refused=True)
    with pytest.raises(p.driver.Error, match="both signed G00330 canary receipts"):
        install(p, 1061)
    assert p.sql(scopes_sql, owner=True) == after_1057

    # Exercise the success path with the exact hashes of the local fixture only.
    body = (Path(__file__).resolve().parents[2] / "scripts" /
            "1061-approve-base-skill-astra-g00330-remainder.sql").read_text()
    for slot, pin in enumerate((
        "0f0b008e95de58e1093888626dc350481daa081b6ca416ef3a08fce7d4ee4ea8",
        "7b71cfbd0b9c51b14feadde5a34126e4c7ef63eefb1ba4dd4cfb0958f1ab37d5",
    )):
        local_pin = p.sql(
            "SELECT encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex') "
            "FROM collection_vault_dispatches d JOIN collection_jobs j USING(job_id) "
            "WHERE j.batch_id=%s AND j.slot=%s", (first_id, slot), owner=True)
        assert body.count(pin) == 1 and local_pin != pin
        body = body.replace(pin, local_pin)
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
        cur.execute("set role rate_test_migrator")
        cur.execute(body)
    after_remainder = p.sql(scopes_sql, owner=True)
    assert after_remainder == {k: dict(v, enabled=True) if k == remainder_astra_receipt else v
                               for k, v in after_1057.items()}
    assert p.sql(selected_sql, (astra_ids,), owner=True) == 2

    # 1062 holds the next three first pairs until all ten G00330 decisions
    # have their original accepted, billed, signed and pinned evidence.
    after_1061 = p.sql(scopes_sql, owner=True)
    with pytest.raises(p.driver.Error, match="exact ten G00330 selections"):
        install(p, 1062)
    assert p.sql(scopes_sql, owner=True) == after_1061
    with TemporaryDirectory() as receipt_dir:
        path = Path(receipt_dir) / "G00330-remainder.json"
        assert scorecard_plan(first_astra.load(first_astra.manifest()), 2, path)["scope_sha256"] == \
            remainder_astra_receipt
        result = p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)",
                       (path.read_text(encoding="utf-8"),), owner=True)
    assert result["changed_count"] == 8
    for slot in range(2, first_astra.COUNT):
        job = claim_eval(first_id, first_astra.SOURCE, cases, [first_astra.MODEL] * first_astra.COUNT,
                         {first_astra.MODEL: first_astra.CAP_MICROUSD}, first_astra.ROUTES, first_astra.MODEL)
        assert job and (job["slot"], job["attempt"]) == (slot, 1)
        settle_eval(job, first_astra.ROUTES[first_astra.MODEL], f"astra-g00330-{slot}", roster=first_id,
                    other_roster=astra_ids[1], plain_refused=True)
    assert p.sql(selected_sql, (astra_ids,), owner=True) == 10
    assert p.sql("SELECT count(*) FROM collection_jobs WHERE batch_id=ANY(%s)", (astra_ids,), owner=True) == 10

    # The pinned hashes are from the offline verified archive. Disposable PG
    # fixtures intentionally use different local receipts, so the raw script
    # must refuse them before the test substitutes each local hash below.
    g00330_pins = (
        "0f0b008e95de58e1093888626dc350481daa081b6ca416ef3a08fce7d4ee4ea8",
        "7b71cfbd0b9c51b14feadde5a34126e4c7ef63eefb1ba4dd4cfb0958f1ab37d5",
        "2b6f5efaa8f42408e3c03f00219822cb4c039bc9c9d5539cdd3250eee03fcd1e",
        "f07f36e5869f93ae1dfb71679e934cd1618240032a44c63f2de1331e95f9dd2d",
        "677d83bec739b4b0c231f544e76eec4a88b2256775958f9069f35de5b9c76ad5",
        "54baf6bc3b427bebdc9d8f3b4896cbb692d936b8e9d60d5676ea88db4d22b42a",
        "240c6918ee930b2f6ccd4edbc2feaf7060bb3a634068fb68f8a1ca3081657c50",
        "414dc48edac438756161c0e116202b18c5710502daa15c2d16149c5b5fdfff1b",
        "60baec95f3c565842d58e49e7a2bf4414506bf10f579cabbcea0610eb7604689",
        "72efead1ef3a4b583488860886fe06028e7310d401406e3adb6df660f70a1d82",
    )
    raw_body = (Path(__file__).resolve().parents[2] / "scripts" /
                "1062-approve-base-skill-astra-next-three-canaries.sql").read_text()
    assert all(raw_body.count(pin) == 1 for pin in g00330_pins)
    with pytest.raises(p.driver.Error, match="signed receipt set differs"):
        install(p, 1062)
    assert p.sql(scopes_sql, owner=True) == after_1061

    body = raw_body
    for slot, pin in enumerate(g00330_pins):
        local_pin = p.sql(
            "SELECT encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex') "
            "FROM collection_vault_dispatches d JOIN collection_jobs j USING(job_id) "
            "WHERE j.batch_id=%s AND j.slot=%s", (first_id, slot), owner=True)
        assert local_pin and local_pin != pin and body.count(pin) == 1
        body = body.replace(pin, local_pin)
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
        cur.execute("set role rate_test_migrator")
        cur.execute(body)

    expected_1062 = {scope for scope, row in after_1061.items() if row["enabled"]}
    expected_1062.update(expected_astra_receipts[prefix][0] for prefix in ("G01330", "G02330", "G03330"))
    after_1062 = p.sql(scopes_sql, owner=True)
    assert after_1062 == {k: dict(v, enabled=True) if k in expected_1062 else v
                          for k, v in after_1061.items()}
    assert p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE "
                 "'SN71 base-skill GPT-6.3 Astra low %%' AND enabled", owner=True) == 5
    assert p.sql(selected_sql, (astra_ids,), owner=True) == 10
    assert p.sql("SELECT count(*) FROM collection_jobs WHERE batch_id=ANY(%s)", (astra_ids,), owner=True) == 10
    assert p.sql("SELECT count(*) FROM arena_ops.priority_audit a JOIN arena_ops.approved_scopes s "
                 "USING(scope_sha256) WHERE s.purpose LIKE 'SN71 base-skill GPT-6.3 Astra low %%'",
                 owner=True) == 2
    with pytest.raises(p.driver.Error, match="only the two completed G00330 scopes enabled"):
        install(p, 1062)
    assert p.sql(scopes_sql, owner=True) == after_1062

    # 1063 keeps the 52 Astra remainders held until all three newly opened
    # canary pairs are selected, accepted, billed and signed exactly once.
    with pytest.raises(p.driver.Error, match="exact 16 native selections"):
        install(p, 1063)
    assert p.sql(scopes_sql, owner=True) == after_1062
    for roster in ASTRA_ROSTERS[1:]:
        with TemporaryDirectory() as receipt_dir:
            path = Path(receipt_dir) / f"{roster.prefix}-canary.json"
            assert scorecard_plan(roster.load(roster.manifest()), 0, path)["scope_sha256"] == \
                expected_astra_receipts[roster.prefix][0]
            result = p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)",
                           (path.read_text(encoding="utf-8"),), owner=True)
        assert result["changed_count"] == 2
        roster_cases = [roster.scenario_for(i) for i in range(roster.COUNT)]
        for slot in (0, 1):
            job = claim_eval(roster.batch_id(), roster.SOURCE, roster_cases,
                             [roster.MODEL] * roster.COUNT, {roster.MODEL: roster.CAP_MICROUSD},
                             roster.ROUTES, roster.MODEL)
            assert job and (job["slot"], job["attempt"]) == (slot, 1)
            settle_eval(job, roster.ROUTES[roster.MODEL], f"astra-{roster.prefix}-{slot}",
                        roster=roster.batch_id(), other_roster=first_id, plain_refused=True)
    assert p.sql(selected_sql, (astra_ids,), owner=True) == 16
    assert p.sql("SELECT count(*) FROM collection_jobs WHERE batch_id=ANY(%s)",
                 (astra_ids,), owner=True) == 16
    assert all(p.sql(canary_sql, (roster.batch_id(),), owner=True) is True for roster in ASTRA_ROSTERS[1:])

    # The production digest pins the archived, independently verified JSONB
    # receipts. The fixture creates local receipts, so raw SQL must refuse it.
    receipt_set = "fac3b558938b650810895cdac4aab3003d1f492c72daa4b3d01af5c626607572"
    raw_1063 = (Path(__file__).resolve().parents[2] / "scripts" /
                "1063-approve-base-skill-astra-remainders.sql").read_text()
    assert raw_1063.count(receipt_set) == 1
    with pytest.raises(p.driver.Error, match="signed Astra receipt set differs"):
        install(p, 1063)
    assert p.sql(scopes_sql, owner=True) == after_1062

    local_receipt_set = p.sql(
        "SELECT jsonb_build_array(count(DISTINCT j.job_id), "
        "encode(sha256(convert_to(string_agg(encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex'),',' "
        "ORDER BY j.batch_id,j.slot),'UTF8')),'hex')) "
        "FROM collection_jobs j JOIN collection_vault_dispatches d "
        "ON d.job_id=j.job_id AND d.request_id='eval-0' WHERE j.batch_id=ANY(%s)",
        (astra_ids,), owner=True)
    assert local_receipt_set[0] == 16 and local_receipt_set[1] != receipt_set
    body = raw_1063.replace(receipt_set, local_receipt_set[1])
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
        cur.execute("set role rate_test_migrator")
        cur.execute(body)

    expected_1063 = {scope for scope, row in after_1062.items() if row["enabled"]}
    expected_1063.update(expected_astra_receipts[prefix][1] for prefix in ("G01330", "G02330", "G03330"))
    after_1063 = p.sql(scopes_sql, owner=True)
    assert after_1063 == {k: dict(v, enabled=True) if k in expected_1063 else v
                          for k, v in after_1062.items()}
    assert p.sql("SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) "
                 "FROM arena_ops.approved_scopes WHERE purpose LIKE "
                 "'SN71 base-skill GPT-6.3 Astra low %%' AND enabled", owner=True) == [8, 68, 97920000]
    assert p.sql(selected_sql, (astra_ids,), owner=True) == 16
    assert p.sql("SELECT count(*) FROM collection_jobs WHERE batch_id=ANY(%s)",
                 (astra_ids,), owner=True) == 16
    assert p.sql("SELECT count(*) FROM arena_ops.priority_audit a JOIN arena_ops.approved_scopes s "
                 "USING(scope_sha256) WHERE s.purpose LIKE 'SN71 base-skill GPT-6.3 Astra low %%'",
                 owner=True) == 5
    with pytest.raises(p.driver.Error, match="only the five released Astra scopes enabled"):
        install(p, 1063)
    assert p.sql(scopes_sql, owner=True) == after_1063

    # 1064 registers the separate A140 blind judge cohort after the current
    # 1063 schema. Every window remains disabled and earlier holds stay intact.
    from lab_arena.collection_base_skills import SALES_WRITING_ROSTERS
    from scripts.collection_scorecard import windows as scorecard_windows

    a140 = SALES_WRITING_ROSTERS
    a140_ids = [roster.batch_id() for roster in a140]
    assert [roster.prefix for roster in a140] == ["J01227", "J02227", "J03227", "J11227", "J12227"]
    assert len(a140_ids) == len(set(a140_ids)) == 5
    prior_batch_ids = p.sql("SELECT array_agg(batch_id ORDER BY batch_id) FROM collection_batches", owner=True)
    prior_batches = p.sql(
        "SELECT jsonb_object_agg(batch_id,to_jsonb(b)) FROM collection_batches b WHERE batch_id=ANY(%s)",
        (prior_batch_ids,), owner=True,
    )
    prior_rosters = p.sql(
        "SELECT jsonb_object_agg(batch_id,to_jsonb(r)) FROM collection_evaluation_rosters r WHERE batch_id=ANY(%s)",
        (prior_batch_ids,), owner=True,
    )
    # Neither A140 installation may alter an existing Sales size or turn limit.
    guard_bodies = (
        "SELECT jsonb_object_agg(proname, prosrc) FROM pg_proc "
        "WHERE pronamespace='public'::regnamespace AND proname IN "
        "('collection_evaluation_job_guard_v1','collection_consume_evaluation_request_v1')"
    )
    prior_guards = p.sql(guard_bodies, owner=True)
    before_a140_scopes = p.sql(scopes_sql, owner=True)
    check_skill_registration(1064, a140, 5, enabled_prefixes=set())
    guards = p.sql(guard_bodies, owner=True)
    assert len(guards) == 2
    sizes = "".join(f" WHEN b.batch_id='{r.batch_id()}' THEN total<>{r.COUNT}" for r in a140)
    depths = "".join(f" WHEN b.batch_id='{r.batch_id()}' THEN 1" for r in a140)
    for name, body in guards.items():
        assert body.count(sizes) == 1
        assert body.count(depths) == int(name == "collection_consume_evaluation_request_v1")
        assert body.replace(sizes, "").replace(depths, "") == prior_guards[name]
    after_a140_scopes = p.sql(scopes_sql, owner=True)
    assert all(after_a140_scopes[scope] == row for scope, row in before_a140_scopes.items())
    assert len(after_a140_scopes) == len(before_a140_scopes) + 34
    assert p.sql(
        "SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'A140 #227 judge review %%' AND NOT enabled",
        owner=True,
    ) == 34
    assert p.sql(
        "SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) "
        "FROM arena_ops.approved_scopes WHERE purpose LIKE 'A140 #227 judge review %%' AND NOT enabled",
        owner=True,
    ) == [34, 560, 14066800]
    assert p.sql(
        "SELECT jsonb_object_agg(batch_id,to_jsonb(b)) FROM collection_batches b WHERE batch_id=ANY(%s)",
        (prior_batch_ids,), owner=True,
    ) == prior_batches
    assert p.sql(
        "SELECT jsonb_object_agg(batch_id,to_jsonb(r)) FROM collection_evaluation_rosters r WHERE batch_id=ANY(%s)",
        (prior_batch_ids,), owner=True,
    ) == prior_rosters
    assert p.sql(selected_sql, (a140_ids,), owner=True) == 0
    assert p.sql("SELECT count(*) FROM collection_jobs WHERE batch_id=ANY(%s)", (a140_ids,), owner=True) == 0

    for roster in a140:
        native = p.sql(
            "SELECT jsonb_build_object('roster',to_jsonb(e),'batch',to_jsonb(b)) "
            "FROM collection_evaluation_rosters e JOIN collection_batches b USING(batch_id) "
            "WHERE b.batch_id=%s", (roster.batch_id(),), owner=True,
        )
        assert native["roster"]["route_map"] == roster.ROUTES
        assert native["roster"]["slot_caps"] == {roster.MODEL: roster.CAP_MICROUSD}
        assert native["batch"]["harness_commit"] == roster.SOURCE
        assert native["batch"]["scenario_ids"] == [roster.scenario_for(slot) for slot in range(roster.COUNT)]
        assert native["batch"]["models"] == [roster.MODEL] * roster.COUNT
        assert native["batch"]["budgets"] == {roster.MODEL: roster.CAP_MICROUSD}
        assert sum(stop - start for start, stop in scorecard_windows(roster.COUNT)) == len(roster.pins())

    migration_1064 = (Path(__file__).resolve().parents[2] / "scripts" /
                      "1064-a140-disabled-judge-rosters.sql").read_text()
    binding_text = migration_1064.split("$pins$", 2)[1]
    a140_bindings = [json.loads(line) for line in binding_text.splitlines() if line]
    assert len(a140_bindings) == 5
    for binding, roster in zip(a140_bindings, a140):
        assert (binding["batch"], binding["model"], binding["route"], binding["cap"],
                binding["count"], binding["source"]) == (
                    roster.batch_id(), roster.MODEL, roster.ROUTES[roster.MODEL],
                    roster.CAP_MICROUSD, roster.COUNT, roster.SOURCE)
        windows = list(scorecard_windows(roster.COUNT))
        assert [scorecard_plan(roster.load(roster.manifest()), start)["scope_sha256"]
                for start, _ in windows] == binding["scopes"]

    # 1065 opens only the first two synthetic control slots for each of the
    # three control judges. No main review packet is selected or dispatched.
    control_scope_ids = {binding["scopes"][0] for binding in a140_bindings[:3]}
    for _ in range(2):
        install(p, 1065)
    after_1065_scopes = p.sql(scopes_sql, owner=True)
    assert after_1065_scopes == {
        scope: dict(row, enabled=True) if scope in control_scope_ids else row
        for scope, row in after_a140_scopes.items()
    }
    assert p.sql(
        "SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) "
        "FROM arena_ops.approved_scopes WHERE purpose LIKE 'A140 #227 judge review %%' AND enabled",
        owner=True,
    ) == [3, 6, 152400]
    assert p.sql(
        "SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'A140 #227 judge review %%' "
        "AND NOT enabled", owner=True,
    ) == 31
    assert p.sql(selected_sql, (a140_ids,), owner=True) == 0
    assert p.sql("SELECT count(*) FROM collection_jobs WHERE batch_id=ANY(%s)", (a140_ids,), owner=True) == 0

    # A144 adds two 12-slot sales-screen controls. Its 1068 registration stays
    # disabled; 1069 opens only the first two-slot scope for each model.
    from lab_arena.collection_base_skills import SALES_SCREEN_ROSTERS

    a144 = SALES_SCREEN_ROSTERS
    a144_ids = [roster.batch_id() for roster in a144]
    assert [roster.prefix for roster in a144] == ["J04227", "J05227"]
    assert len(a144_ids) == len(set(a144_ids)) == 2
    protected_ids = prior_batch_ids + a140_ids
    protected_batches = p.sql(
        "SELECT jsonb_object_agg(batch_id,to_jsonb(b)) FROM collection_batches b WHERE batch_id=ANY(%s)",
        (protected_ids,), owner=True,
    )
    protected_rosters = p.sql(
        "SELECT jsonb_object_agg(batch_id,to_jsonb(r)) FROM collection_evaluation_rosters r WHERE batch_id=ANY(%s)",
        (protected_ids,), owner=True,
    )
    before_a144_scopes = p.sql(scopes_sql, owner=True)
    before_a144_guards = p.sql(guard_bodies, owner=True)
    assert before_a144_scopes == after_1065_scopes

    migration_1068 = (Path(__file__).resolve().parents[2] / "scripts" /
                      "1068-a144-disabled-sales-screen-rosters.sql").read_text()
    binding_text = migration_1068.split("$pins$", 2)[1]
    a144_bindings = [json.loads(line) for line in binding_text.splitlines() if line]
    assert len(a144_bindings) == 2
    assert [(binding["prefix"], binding["model"], binding["route"], binding["cap"],
             binding["count"], binding["source"]) for binding in a144_bindings] == [
        ("J04227", a144[0].MODEL, a144[0].ROUTES[a144[0].MODEL], 22000, 12, a144[0].SOURCE),
        ("J05227", a144[1].MODEL, a144[1].ROUTES[a144[1].MODEL], 57000, 12, a144[1].SOURCE),
    ]
    for binding, roster in zip(a144_bindings, a144):
        assert roster.MAX_TOKENS == 4096
        windows = list(scorecard_windows(roster.COUNT))
        assert [scorecard_plan(roster.load(roster.manifest()), start)["scope_sha256"]
                for start, _ in windows] == binding["scopes"]
        assert [stop - start for start, stop in windows] == [2, 10]

    for _ in range(2):
        install(p, 1068)
    sizes = "".join(f" WHEN b.batch_id='{r.batch_id()}' THEN total<>{r.COUNT}" for r in a144)
    depths = "".join(f" WHEN b.batch_id='{r.batch_id()}' THEN 1" for r in a144)
    guards = p.sql(guard_bodies, owner=True)
    assert len(guards) == 2
    for name, body in guards.items():
        assert body.count(sizes) == 1
        assert body.count(depths) == int(name == "collection_consume_evaluation_request_v1")
        assert body.replace(sizes, "").replace(depths, "") == before_a144_guards[name]

    after_1068_scopes = p.sql(scopes_sql, owner=True)
    a144_scope_ids = {scope for binding in a144_bindings for scope in binding["scopes"]}
    assert len(a144_scope_ids) == 4
    assert all(after_1068_scopes[scope]["enabled"] is False for scope in a144_scope_ids)
    assert len(after_1068_scopes) == len(before_a144_scopes) + 4
    assert p.sql(
        "SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) "
        "FROM arena_ops.approved_scopes WHERE purpose LIKE 'A144 #227 sales screen %%' AND NOT enabled",
        owner=True,
    ) == [4, 24, 948000]
    assert p.sql(selected_sql, (a144_ids,), owner=True) == 0
    assert p.sql("SELECT count(*) FROM collection_jobs WHERE batch_id=ANY(%s)", (a144_ids,), owner=True) == 0

    # 1069 enables exactly the two opening scopes, leaving both ten-slot
    # continuations held and all earlier scope states untouched.
    open_scope_ids = {binding["scopes"][0] for binding in a144_bindings}
    for _ in range(2):
        install(p, 1069)
    after_1069_scopes = p.sql(scopes_sql, owner=True)
    assert after_1069_scopes == {
        scope: dict(row, enabled=True) if scope in open_scope_ids else row
        for scope, row in before_a144_scopes.items()
    } | {
        scope: dict(after_1068_scopes[scope], enabled=True) if scope in open_scope_ids
        else after_1068_scopes[scope]
        for scope in a144_scope_ids
    }
    assert p.sql(
        "SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) "
        "FROM arena_ops.approved_scopes WHERE purpose LIKE 'A144 #227 sales screen %%' AND enabled",
        owner=True,
    ) == [2, 4, 158000]
    assert p.sql(
        "SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'A144 #227 sales screen %%' "
        "AND NOT enabled", owner=True,
    ) == 2
    assert p.sql(selected_sql, (a144_ids,), owner=True) == 0
    assert p.sql("SELECT count(*) FROM collection_jobs WHERE batch_id=ANY(%s)", (a144_ids,), owner=True) == 0

    # 1070 replaces only Kimi's A144 route. It refuses any prior Kimi activity,
    # closes both J05227 windows, and atomically opens only J06227's first pair.
    from lab_arena.collection_base_skills import SALES_BASETEN_ROSTERS

    replacement = SALES_BASETEN_ROSTERS
    assert len(replacement) == 1
    kimi = replacement[0]
    assert (kimi.prefix, kimi.MODEL, kimi.ROUTES[kimi.MODEL], kimi.CAP_MICROUSD,
            kimi.COUNT, kimi.MAX_TOKENS, kimi.SOURCE) == (
        "J06227", "moonshotai/kimi-k3.1-pro", "baseten/fp8", 57000, 12, 4096,
        "48af219485591314b73581dd3e6efaf808926990")
    assert kimi.batch_id() == "pool-741efa1e53d7caa9c99db757251e8c14e95f36bf8208684376f31e2fd5bcceda"
    replacement_ids = [kimi.batch_id()]
    kimi_a144_ids = [a144[1].batch_id(), kimi.batch_id()]
    old_kimi_scope_ids = set(a144_bindings[1]["scopes"])
    replacement_migration = (Path(__file__).resolve().parents[2] / "scripts" /
                             "1070-replace-a144-kimi-sales-screen.sql").read_text()
    replacement_binding_text = replacement_migration.split("$pins$", 2)[1]
    replacement_binding = json.loads(replacement_binding_text)
    assert replacement_binding == {
        "batch": kimi.batch_id(), "prefix": kimi.prefix, "model": kimi.MODEL,
        "route": kimi.ROUTES[kimi.MODEL], "cap": kimi.CAP_MICROUSD,
        "count": kimi.COUNT, "scopes": [
            "df3b412bbc66a942be782a91024633817497cbac7b7dc63a4bfa5701977f9661",
            "eb10fc95f448cc479d9bab783b66f079b5059a2ec63aee4d0824cbd2e133769b"],
        "source": kimi.SOURCE,
    }
    replacement_windows = list(scorecard_windows(kimi.COUNT))
    assert [scorecard_plan(kimi.load(kimi.manifest()), start)["scope_sha256"]
            for start, _ in replacement_windows] == replacement_binding["scopes"]
    assert [stop - start for start, stop in replacement_windows] == [2, 10]

    deepseek_id = a144[0].batch_id()
    deepseek_scope_ids = a144_bindings[0]["scopes"]
    deepseek_state_sql = """
        SELECT jsonb_build_object(
          'scopes',(SELECT jsonb_agg(to_jsonb(s) ORDER BY s.scope_sha256)
                    FROM arena_ops.approved_scopes s WHERE s.scope_sha256=ANY(%s)),
          'roster',(SELECT to_jsonb(e) FROM collection_evaluation_rosters e WHERE e.batch_id=%s),
          'batch',(SELECT to_jsonb(b) FROM collection_batches b WHERE b.batch_id=%s),
          'selected',coalesce((SELECT jsonb_agg(to_jsonb(s) ORDER BY s.slot)
                               FROM collection_selected_slots s WHERE s.batch_id=%s),'[]'::jsonb),
          'jobs',coalesce((SELECT jsonb_agg(to_jsonb(j) ORDER BY j.slot)
                           FROM collection_jobs j WHERE j.batch_id=%s),'[]'::jsonb),
          'calls',coalesce((SELECT jsonb_agg(to_jsonb(c) ORDER BY c.job_id,c.request_id)
                            FROM collection_calls c JOIN collection_jobs j USING(job_id)
                            WHERE j.batch_id=%s),'[]'::jsonb),
          'dispatches',coalesce((SELECT jsonb_agg(to_jsonb(d) ORDER BY d.job_id)
                                 FROM collection_vault_dispatches d JOIN collection_jobs j USING(job_id)
                                 WHERE j.batch_id=%s),'[]'::jsonb),
          'audits',coalesce((SELECT jsonb_agg(to_jsonb(a) ORDER BY a.audit_id)
                             FROM arena_ops.priority_audit a WHERE a.scope_sha256=ANY(%s)),'[]'::jsonb)
        )
    """
    deepseek_args = (deepseek_scope_ids, deepseek_id, deepseek_id, deepseek_id, deepseek_id,
                     deepseek_id, deepseek_id, deepseek_scope_ids)
    deepseek_before_1070 = p.sql(deepseek_state_sql, deepseek_args, owner=True)
    old_kimi_id = a144[1].batch_id()
    old_kimi_metadata_before = p.sql(
        "SELECT jsonb_build_array((SELECT to_jsonb(e) FROM collection_evaluation_rosters e WHERE e.batch_id=%s), "
        "(SELECT to_jsonb(b) FROM collection_batches b WHERE b.batch_id=%s))",
        (old_kimi_id, old_kimi_id), owner=True,
    )
    before_1070_scopes = p.sql(scopes_sql, owner=True)

    for _ in range(2):
        install(p, 1070)
    after_1070_scopes = p.sql(scopes_sql, owner=True)
    assert set(after_1070_scopes) == set(before_1070_scopes) | set(replacement_binding["scopes"])
    assert all(
        after_1070_scopes[scope] == (dict(before_1070_scopes[scope], enabled=False)
                                      if scope in old_kimi_scope_ids else before_1070_scopes[scope])
        for scope in before_1070_scopes
    )
    new_open, new_remainder = (after_1070_scopes[scope] for scope in replacement_binding["scopes"])
    assert (new_open["purpose"], new_open["slot_count"], new_open["max_spend_microusd"], new_open["enabled"]) == (
        "A144 #227 sales screen J06227 741efa1e53d7 window 1", 2, 114000, True)
    assert (new_remainder["purpose"], new_remainder["slot_count"],
            new_remainder["max_spend_microusd"], new_remainder["enabled"]) == (
        "A144 #227 sales screen J06227 741efa1e53d7 window 2", 10, 570000, False)
    assert p.sql(
        "SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) "
        "FROM arena_ops.approved_scopes WHERE purpose LIKE 'A144 #227 sales screen J06227 %%'",
        owner=True,
    ) == [2, 12, 684000]
    assert p.sql(
        "SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) "
        "FROM arena_ops.approved_scopes WHERE purpose LIKE 'A144 #227 sales screen J06227 %%' AND enabled",
        owner=True,
    ) == [1, 2, 114000]
    assert p.sql(
        "SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'A144 #227 sales screen J05227 %%' "
        "AND enabled", owner=True,
    ) == 0
    assert p.sql(selected_sql, (kimi_a144_ids,), owner=True) == 0
    assert p.sql("SELECT count(*) FROM collection_jobs WHERE batch_id=ANY(%s)",
                 (kimi_a144_ids,), owner=True) == 0
    assert p.sql(
        "SELECT count(*) FROM collection_calls c JOIN collection_jobs j USING(job_id) WHERE j.batch_id=ANY(%s)",
        (kimi_a144_ids,), owner=True,
    ) == 0
    assert p.sql(
        "SELECT count(*) FROM arena_ops.priority_audit WHERE scope_sha256=ANY(%s)",
        (list(old_kimi_scope_ids | set(replacement_binding["scopes"])),), owner=True,
    ) == 0
    assert p.sql(
        "SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) "
        "FROM arena_ops.approved_scopes WHERE purpose LIKE 'A144 #227 sales screen J05227 %%'",
        owner=True,
    ) == [2, 12, 684000]
    deepseek_after_1070 = p.sql(deepseek_state_sql, deepseek_args, owner=True)
    assert deepseek_after_1070 == deepseek_before_1070
    assert p.sql(
        "SELECT jsonb_build_array((SELECT to_jsonb(e) FROM collection_evaluation_rosters e WHERE e.batch_id=%s), "
        "(SELECT to_jsonb(b) FROM collection_batches b WHERE b.batch_id=%s))",
        (old_kimi_id, old_kimi_id), owner=True,
    ) == old_kimi_metadata_before

    native = p.sql(
        "SELECT jsonb_build_object('roster',to_jsonb(e),'batch',to_jsonb(b)) "
        "FROM collection_evaluation_rosters e JOIN collection_batches b USING(batch_id) WHERE b.batch_id=%s",
        (kimi.batch_id(),), owner=True,
    )
    assert native["roster"]["route_map"] == kimi.ROUTES
    assert native["roster"]["slot_caps"] == {kimi.MODEL: kimi.CAP_MICROUSD}
    assert native["batch"]["harness_commit"] == kimi.SOURCE
    assert native["batch"]["scenario_ids"] == [kimi.scenario_for(slot) for slot in range(kimi.COUNT)]
    assert native["batch"]["models"] == [kimi.MODEL] * kimi.COUNT
    assert native["batch"]["budgets"] == {kimi.MODEL: kimi.CAP_MICROUSD}

    # A non-applied audit blocks a later re-entry too. Keep the append-only
    # record in this disposable database; no trigger or audit is rewritten.
    blocked_before = p.sql(scopes_sql, owner=True)
    audit_scope = replacement_binding["scopes"][1]
    p.sql(
        "INSERT INTO arena_ops.priority_audit(scope_sha256,applied,slot_count,changed_count,action_counts) "
        "VALUES(%s,false,0,0,'{}'::jsonb)", (audit_scope,), owner=True)
    with pytest.raises(p.driver.Error, match="prior selections, jobs, calls, dispatches, or audits"):
        install(p, 1070)
    assert p.sql(scopes_sql, owner=True) == blocked_before
    assert p.sql(
        "SELECT count(*) FROM arena_ops.priority_audit WHERE scope_sha256=ANY(%s) AND applied",
        (list(a144_scope_ids),), owner=True,
    ) == 0
    assert p.sql(
        "SELECT jsonb_object_agg(batch_id,to_jsonb(b)) FROM collection_batches b WHERE batch_id=ANY(%s)",
        (protected_ids,), owner=True,
    ) == protected_batches
    assert p.sql(
        "SELECT jsonb_object_agg(batch_id,to_jsonb(r)) FROM collection_evaluation_rosters r WHERE batch_id=ANY(%s)",
        (protected_ids,), owner=True,
    ) == protected_rosters
    for roster in a144:
        native = p.sql(
            "SELECT jsonb_build_object('roster',to_jsonb(e),'batch',to_jsonb(b)) "
            "FROM collection_evaluation_rosters e JOIN collection_batches b USING(batch_id) "
            "WHERE b.batch_id=%s", (roster.batch_id(),), owner=True,
        )
        assert native["roster"]["route_map"] == roster.ROUTES
        assert native["roster"]["slot_caps"] == {roster.MODEL: roster.CAP_MICROUSD}
        assert native["batch"]["harness_commit"] == roster.SOURCE
        assert native["batch"]["scenario_ids"] == [roster.scenario_for(slot) for slot in range(roster.COUNT)]
        assert native["batch"]["models"] == [roster.MODEL] * roster.COUNT
        assert native["batch"]["budgets"] == {roster.MODEL: roster.CAP_MICROUSD}

    _check_corrected_sales_registration(p)
    _check_quote_disclosure_scored(p, claim_eval, settle_eval)
    _check_skill_additions_opening(p, claim_eval, settle_eval)
    _check_state_repair_opening(p, claim_eval, settle_eval)
    _check_escalation_opening(p, claim_eval, settle_eval, refuse_eval if stop_561 else None, stop_561)


def _read_rows(migration: str, marker: str) -> list[dict]:
    text = migration.split(marker, 2)[1]
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _pilot_snapshot(p, batch_ids: list[str], scope_ids: list[str]) -> dict:
    return {
        "batches": p.sql(
            "SELECT jsonb_agg(to_jsonb(b) ORDER BY batch_id) FROM collection_batches b WHERE batch_id=ANY(%s)",
            (batch_ids,), owner=True,
        ),
        "rosters": p.sql(
            "SELECT jsonb_agg(to_jsonb(r) ORDER BY batch_id) FROM collection_evaluation_rosters r WHERE batch_id=ANY(%s)",
            (batch_ids,), owner=True,
        ),
        "scopes": p.sql(
            "SELECT jsonb_agg(to_jsonb(s) ORDER BY scope_sha256) FROM arena_ops.approved_scopes s WHERE scope_sha256=ANY(%s)",
            (scope_ids,), owner=True,
        ),
        "selected": p.sql(
            "SELECT jsonb_agg(to_jsonb(s) ORDER BY batch_id,slot) FROM collection_selected_slots s WHERE batch_id=ANY(%s)",
            (batch_ids,), owner=True,
        ),
        "jobs": p.sql(
            "SELECT jsonb_agg(to_jsonb(j) ORDER BY batch_id,slot,attempt) FROM collection_jobs j WHERE batch_id=ANY(%s)",
            (batch_ids,), owner=True,
        ),
        "calls": p.sql(
            "SELECT jsonb_agg(to_jsonb(c) ORDER BY c.job_id,c.request_id) FROM collection_calls c JOIN collection_jobs j USING(job_id) WHERE j.batch_id=ANY(%s)",
            (batch_ids,), owner=True,
        ),
        "receipts": p.sql(
            "SELECT jsonb_agg(to_jsonb(r) ORDER BY r.job_id,r.request_id) FROM collection_call_receipts r JOIN collection_jobs j USING(job_id) WHERE j.batch_id=ANY(%s)",
            (batch_ids,), owner=True,
        ),
        "dispatches": p.sql(
            "SELECT jsonb_agg(to_jsonb(d) ORDER BY d.job_id,d.request_id) FROM collection_vault_dispatches d JOIN collection_jobs j USING(job_id) WHERE j.batch_id=ANY(%s)",
            (batch_ids,), owner=True,
        ),
        "audits": p.sql(
            "SELECT jsonb_agg(to_jsonb(a) ORDER BY audit_id) FROM arena_ops.priority_audit a WHERE scope_sha256=ANY(%s)",
            (scope_ids,), owner=True,
        ),
    }


def _ledger_fingerprints(p) -> dict:
    specs = {
        "selected": ("collection_selected_slots", "batch_id,slot"),
        "jobs": ("collection_jobs", "job_id"),
        "calls": ("collection_calls", "job_id,request_id"),
        "receipts": ("collection_call_receipts", "job_id,request_id"),
        "dispatches": ("collection_vault_dispatches", "job_id,request_id"),
        "audits": ("arena_ops.priority_audit", "audit_id"),
    }
    result = {}
    for name, (table, order) in specs.items():
        result[name] = p.sql(
            f"SELECT jsonb_build_array(count(*),encode(extensions.digest("
            f"coalesce(jsonb_agg(to_jsonb(t) ORDER BY {order})::text,'[]'),'sha256'),'hex')) "
            f"FROM {table} t",
            owner=True,
        )
    return result


def _registrations(p, batch_ids: list[str]) -> dict:
    return p.sql(
        "SELECT jsonb_object_agg(b.batch_id,jsonb_build_object('batch',to_jsonb(b),'roster',to_jsonb(e))) "
        "FROM collection_batches b JOIN collection_evaluation_rosters e USING(batch_id) "
        "WHERE b.batch_id=ANY(%s)",
        (batch_ids,), owner=True,
    )


def _check_corrected_sales_registration(p):
    root = Path(__file__).resolve().parents[2]
    migration_file = root / "scripts" / "1072-sales-1000-corrected-wave23-disabled.sql"
    migration = migration_file.read_text(encoding="utf-8")
    old_rows = _read_rows(migration, "$oldpins$")
    new_rows = _read_rows(migration, "$pins$")
    base_1058 = (root / "scripts" / "1058-sales-1000-disabled.sql").read_text()
    pilot_rows = _read_rows(base_1058, "$pins$")
    pilot_rows = [row for row in pilot_rows if row["wave"] == 1]
    pilot_ids = [row["bid"] for row in pilot_rows]
    pilot_scope_ids = [scope for row in pilot_rows for scope in row["scopes"]]

    assert len(old_rows) == len(new_rows) == 60
    assert len(pilot_ids) == 30 and len(pilot_scope_ids) == 72
    before_pilot = _pilot_snapshot(p, pilot_ids, pilot_scope_ids)
    before_ledgers = _ledger_fingerprints(p)
    from lab_arena.collection_sales_index import CORRECTED_LATER, ORIGINAL_LATER
    assert CORRECTED_LATER == {row["bid"]: row["slots"] for row in new_rows}
    assert ORIGINAL_LATER == {row["bid"]: row["slots"] for row in old_rows}
    old_ids = [row["bid"] for row in old_rows]
    before_old_registrations = _registrations(p, old_ids)
    before_scopes = p.sql(
        "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s",
        owner=True,
    )

    install(p, 1072)
    after_scopes = p.sql(
        "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s",
        owner=True,
    )
    assert before_pilot == _pilot_snapshot(p, pilot_ids, pilot_scope_ids)
    assert before_ledgers == _ledger_fingerprints(p)
    assert before_old_registrations == _registrations(p, old_ids)
    assert all(after_scopes[k] == v for k, v in before_scopes.items())

    new_ids = [row["bid"] for row in new_rows]
    old_scope_ids = [scope for row in old_rows for scope in row["scopes"]]
    new_scope_ids = [scope for row in new_rows for scope in row["scopes"]]
    assert len(set(old_ids)) == len(set(new_ids)) == 60
    assert len(set(old_scope_ids)) == len(set(new_scope_ids)) == 354
    assert not (set(old_ids) & set(new_ids))
    assert not (set(old_scope_ids) & set(new_scope_ids))
    assert len(after_scopes) == len(before_scopes) + 354
    assert all(after_scopes[scope]["enabled"] is False for scope in old_scope_ids + new_scope_ids)
    assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id=ANY(%s)", (old_ids + new_ids,), owner=True) == 0
    assert p.sql("SELECT count(*) FROM collection_jobs WHERE batch_id=ANY(%s)", (old_ids + new_ids,), owner=True) == 0
    assert p.sql(
        "SELECT count(*) FROM arena_ops.priority_audit WHERE scope_sha256=ANY(%s)",
        (old_scope_ids + new_scope_ids,), owner=True,
    ) == 0

    for old, new in zip(old_rows, new_rows):
        assert (old["wave"], old["depth"], old["model"]) == (new["wave"], new["depth"], new["model"])
        old_native = p.sql(
            "SELECT jsonb_build_object('batch',to_jsonb(b),'roster',to_jsonb(e)) FROM collection_batches b "
            "JOIN collection_evaluation_rosters e USING(batch_id) WHERE b.batch_id=%s",
            (old["bid"],), owner=True,
        )
        new_native = p.sql(
            "SELECT jsonb_build_object('batch',to_jsonb(b),'roster',to_jsonb(e)) FROM collection_batches b "
            "JOIN collection_evaluation_rosters e USING(batch_id) WHERE b.batch_id=%s",
            (new["bid"],), owner=True,
        )
        assert old_native is not None and new_native is not None
        assert new_native["batch"]["harness_commit"] == "710f23f26484a49f71d22547100812c91faeea7a"
        assert new_native["batch"]["scenario_ids"] == old_native["batch"]["scenario_ids"]
        assert new_native["batch"]["models"] == old_native["batch"]["models"]
        assert new_native["batch"]["budgets"] == old_native["batch"]["budgets"]
        assert new_native["roster"]["route_map"] == old_native["roster"]["route_map"]
        assert new_native["roster"]["slot_caps"] == old_native["roster"]["slot_caps"]

    # A second install is intentionally safe and still leaves all wave 2/3 work held.
    install(p, 1072)
    repeated_scopes = p.sql(
        "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s",
        owner=True,
    )
    assert repeated_scopes == after_scopes
    assert before_pilot == _pilot_snapshot(p, pilot_ids, pilot_scope_ids)
    assert before_ledgers == _ledger_fingerprints(p)
    assert before_old_registrations == _registrations(p, old_ids)

    _check_sales_panel_1073_registration(p)


def _check_sales_panel_1073_registration(p):
    """Register only the disabled J07227/J08227 controls on the disposable ledger."""
    root = Path(__file__).resolve().parents[2]
    migration = (root / "scripts" / "1073-sales-panel-disabled-rosters.sql").read_text(encoding="utf-8")
    bindings = _read_rows(migration, "$pins$")
    from lab_arena.collection_base_skills import SALES_PANEL_ROSTERS

    rosters = tuple(SALES_PANEL_ROSTERS)
    expected = (
        ("J07227", "openai/gpt-6.1-terra", "azure", 27_000, 3_584),
        ("J08227", "z-ai/glm-5.2", "baseten/fp8", 27_000, 4_096),
    )
    assert len(rosters) == len(bindings) == 2
    assert [(r.prefix, r.MODEL, r.ROUTES[r.MODEL], r.CAP_MICROUSD, r.MAX_TOKENS)
            for r in rosters] == list(expected)
    assert [(b["prefix"], b["model"], b["route"], b["cap"], b["count"])
            for b in bindings] == [(prefix, model, route, cap, 12)
                                  for prefix, model, route, cap, _ in expected]
    assert [r.batch_id() for r in rosters] == [b["batch"] for b in bindings]

    from scripts.collection_scorecard import plan as scorecard_plan, windows as scorecard_windows
    for roster, binding in zip(rosters, bindings):
        assert roster.COUNT == 12
        assert [scorecard_plan(roster.load(roster.manifest()), start)["scope_sha256"]
                for start, _ in scorecard_windows(roster.COUNT)] == binding["scopes"]
        assert [stop - start for start, stop in scorecard_windows(roster.COUNT)] == [2, 10]

    batch_ids = [r.batch_id() for r in rosters]
    scope_ids = [scope for row in bindings for scope in row["scopes"]]
    assert len(set(batch_ids)) == 2 and len(set(scope_ids)) == 4
    before_ledgers = _ledger_fingerprints(p)
    before_scopes = p.sql(
        "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s",
        owner=True,
    )
    before_registrations = p.sql(
        "SELECT jsonb_object_agg(b.batch_id,jsonb_build_object('batch',to_jsonb(b),'roster',to_jsonb(e))) "
        "FROM collection_batches b JOIN collection_evaluation_rosters e USING(batch_id)",
        owner=True,
    )

    install(p, 1073)
    after_scopes = p.sql(
        "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s",
        owner=True,
    )
    assert all(after_scopes[scope]["enabled"] is False for scope in scope_ids)
    assert len(after_scopes) == len(before_scopes) + 4
    assert all(after_scopes[scope] == data for scope, data in before_scopes.items())
    assert p.sql(
        "SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) "
        "FROM arena_ops.approved_scopes WHERE purpose LIKE 'Sales panel #227 writing %%' AND NOT enabled",
        owner=True,
    ) == [4, 24, 648_000]
    assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id=ANY(%s)",
                 (batch_ids,), owner=True) == 0
    assert p.sql("SELECT count(*) FROM collection_jobs WHERE batch_id=ANY(%s)",
                 (batch_ids,), owner=True) == 0
    assert p.sql("SELECT count(*) FROM arena_ops.priority_audit WHERE scope_sha256=ANY(%s)",
                 (scope_ids,), owner=True) == 0
    assert _ledger_fingerprints(p) == before_ledgers
    assert p.sql(
        "SELECT jsonb_object_agg(b.batch_id,jsonb_build_object('batch',to_jsonb(b),'roster',to_jsonb(e))) "
        "FROM collection_batches b JOIN collection_evaluation_rosters e USING(batch_id)",
        owner=True,
    ) == (before_registrations or {}) | {
        row["batch"]: p.sql(
            "SELECT jsonb_build_object('batch',to_jsonb(b),'roster',to_jsonb(e)) "
            "FROM collection_batches b JOIN collection_evaluation_rosters e USING(batch_id) "
            "WHERE b.batch_id=%s", (row["batch"],), owner=True,
        ) for row in bindings
    }

    for roster in rosters:
        native = p.sql(
            "SELECT jsonb_build_object('batch',to_jsonb(b),'roster',to_jsonb(e)) "
            "FROM collection_batches b JOIN collection_evaluation_rosters e USING(batch_id) "
            "WHERE b.batch_id=%s", (roster.batch_id(),), owner=True,
        )
        assert native["roster"]["route_map"] == roster.ROUTES
        assert native["roster"]["slot_caps"] == {roster.MODEL: 27_000}
        assert native["roster"]["canary_slots"] == [0, 1]
        assert native["batch"]["harness_commit"] == roster.SOURCE
        assert native["batch"]["scenario_ids"] == [roster.scenario_for(slot) for slot in range(12)]
        assert native["batch"]["models"] == [roster.MODEL] * 12
        assert native["batch"]["budgets"] == {roster.MODEL: 27_000}

    # The registry must change only the exact model, route and budget branches.
    job_guard = p.sql(
        "SELECT pg_get_functiondef('public.collection_evaluation_job_guard_v1()'::regprocedure)",
        owner=True,
    )
    request_guard = p.sql(
        "SELECT pg_get_functiondef('public.collection_consume_evaluation_request_v1(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text,text)'::regprocedure)",
        owner=True,
    )
    for row in bindings:
        assert job_guard.count(row["batch"]) == 1
        assert request_guard.count(row["batch"]) == 2

    install(p, 1073)
    assert p.sql(
        "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s",
        owner=True,
    ) == after_scopes
    assert _ledger_fingerprints(p) == before_ledgers

    # Separate operator step only after private staging and release review.
    pairs = {row["scopes"][0] for row in bindings}
    for _ in range(2):
        install(p, 1074)
        assert p.sql(
            "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s",
            owner=True,
        ) == {key: dict(row, enabled=True) if key in pairs else row for key, row in after_scopes.items()}
        assert _ledger_fingerprints(p) == before_ledgers

    _check_sales_revised(p)


def _check_sales_revised(p):
    migration = Path(__file__).resolve().parents[2] / "scripts" / "1075-sales-panel-revised-disabled-rosters.sql"
    bindings = _read_rows(migration.read_text(), "$pins$")
    from lab_arena.collection_base_skills import SALES_REVISED_ROSTERS

    rosters = tuple(SALES_REVISED_ROSTERS)
    assert len(bindings) == len(rosters) == 3
    assert [(r.prefix, r.MODEL, r.ROUTES[r.MODEL], r.CAP_MICROUSD, r.COUNT)
            for r in rosters] == [
        (b["prefix"], b["model"], b["route"], b["cap"], 12) for b in bindings
    ]
    assert [r.batch_id() for r in rosters] == [b["batch"] for b in bindings]

    from scripts.collection_scorecard import plan as scorecard_plan, windows as scorecard_windows
    for roster, binding in zip(rosters, bindings):
        assert [scorecard_plan(roster.load(roster.manifest()), start)["scope_sha256"]
                for start, _ in scorecard_windows(roster.COUNT)] == binding["scopes"]
        assert [stop - start for start, stop in scorecard_windows(roster.COUNT)] == [2, 10]

    batch_ids = [b["batch"] for b in bindings]
    scope_ids = [scope for b in bindings for scope in b["scopes"]]
    opening_ids = [b["scopes"][0] for b in bindings]
    assert len(set(batch_ids)) == 3 and len(set(scope_ids)) == 6
    before_ledgers = _ledger_fingerprints(p)
    before_scopes = p.sql(
        "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s",
        owner=True,
    ) or {}

    # Registration is repeat-safe and only inserts six disabled scopes.
    for _ in range(2):
        install(p, 1075)
        current = p.sql(
            "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s",
            owner=True,
        ) or {}
        assert len(current) == len(before_scopes) + 6
        assert all(current[scope] == row for scope, row in before_scopes.items())
        assert all(current[scope]["enabled"] is False for scope in scope_ids)
        assert p.sql(
            "SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) "
            "FROM arena_ops.approved_scopes WHERE purpose LIKE 'Revised panel #227 writing %%' AND NOT enabled",
            owner=True,
        ) == [6, 36, 1_200_000]
        assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id=ANY(%s)",
                     (batch_ids,), owner=True) == 0
        assert p.sql("SELECT count(*) FROM collection_jobs WHERE batch_id=ANY(%s)",
                     (batch_ids,), owner=True) == 0
        assert p.sql("SELECT count(*) FROM arena_ops.priority_audit WHERE scope_sha256=ANY(%s)",
                     (scope_ids,), owner=True) == 0
        assert _ledger_fingerprints(p) == before_ledgers

    registered = p.sql(
        "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s",
        owner=True,
    ) or {}
    expected_after_open = {
        scope: dict(row, enabled=True) if scope in opening_ids else row
        for scope, row in registered.items()
    }

    # The separate opening step enables exactly three two-slot scopes, twice safely.
    for _ in range(2):
        install(p, 1076)
        current = p.sql(
            "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s",
            owner=True,
        ) or {}
        assert current == expected_after_open
        assert p.sql(
            "SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) "
            "FROM arena_ops.approved_scopes WHERE purpose LIKE 'Revised panel #227 writing %%' AND enabled",
            owner=True,
        ) == [3, 6, 200_000]
        assert p.sql(
            "SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) "
            "FROM arena_ops.approved_scopes WHERE purpose LIKE 'Revised panel #227 writing %%' AND NOT enabled",
            owner=True,
        ) == [3, 30, 1_000_000]
        assert _ledger_fingerprints(p) == before_ledgers
    _check_primary_readers(p)


def _check_primary_readers(p):
    before = _ledger_fingerprints(p)
    for number in (1078, 1079, 1081, 1082):
        install(p, number)
    for number, enabled in ((1086, 0), (1087, 2)):
        for _ in range(2):
            install(p, number)
            assert p.sql(
                "SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd),"
                "count(*) FILTER (WHERE enabled),sum(slot_count) FILTER (WHERE enabled)) "
                "FROM arena_ops.approved_scopes WHERE purpose LIKE 'Primary panel #227 writing %%'",
                owner=True,
            ) == [28, 524, 19_126_000, enabled, 4 if enabled else None]
            assert _ledger_fingerprints(p) == before
    _check_quote_disclosure(p)


def _check_quote_disclosure(p):
    before = _ledger_fingerprints(p)
    sql = next((Path(__file__).resolve().parents[2] / "scripts").glob("1090-*.sql")).read_text()
    rows = _read_rows(sql, "$pins$")
    ids = [r["batch"] for r in rows]
    opening = [r[k] for r in rows[:2] for k in ("pair", "more")]
    assert len(set(ids)) == 48
    selected = p.sql("SELECT count(*) FROM collection_selected_slots", owner=True)
    assert selected > 0
    for _ in range(2):
        install(p, 1090)
        assert p.sql(
            "SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd),"
            "count(*) FILTER (WHERE enabled),sum(slot_count) FILTER (WHERE enabled),"
            "sum(max_spend_microusd) FILTER (WHERE enabled),"
            "bool_and(enabled=(scope_sha256=ANY(%s)))) "
            "FROM arena_ops.approved_scopes WHERE purpose LIKE 'Quote disclosure #424 %%'",
            (opening,), owner=True,
        ) == [96, 480, 2400000, 4, 20, 100000, True]
        assert p.sql("SELECT count(*) FROM collection_selected_slots", owner=True) == selected
        assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id=ANY(%s)",
                     (ids,), owner=True) == 0
        assert _ledger_fingerprints(p) == before


def _check_quote_disclosure_scored(p, claim_eval, settle_eval):
    """Only all 20 original receipts may open the 92 scored windows. No new draws."""
    from hashlib import sha256
    import re

    from scripts.collection_queue_receipts import prepare

    scripts = Path(__file__).resolve().parents[2] / "scripts"
    # This fixture has the 798 billing body. Install the 881 predecessor expected by 1091.
    install(p, 881)
    install(p, 1091)
    sql = (scripts / "1092-approve-quote-disclosure-scored.sql").read_text()
    rows = _read_rows(next(scripts.glob("1090-*.sql")).read_text(), "$pins$")
    assert _read_rows(sql, "$pins$") == rows
    assert [row["prefix"] for row in rows] == [f"QD{i:02d}" for i in range(48)]
    batches = [row["batch"] for row in rows]
    registered = _registrations(p, batches)
    model = "thinkingmachines/inkling-2-mini"
    assert len(registered) == 48
    scopes_sql = "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s"
    before = p.sql(scopes_sql, owner=True)
    windows = {}
    for i, row in enumerate(rows):
        batch, prefix = row["batch"], row["prefix"]
        native = registered[batch]
        assert native["batch"]["scenario_ids"] == [f"{prefix}-s{slot + 1}" for slot in range(10)]
        assert native["batch"]["models"] == [model] * 10
        assert native["batch"]["budgets"] == {model: 5000}
        assert native["roster"]["route_map"] == {model: "primeintellect/flex"}
        assert native["roster"]["canary_slots"] == [0, 1]
        for part, (key, start, stop) in enumerate((("pair", 0, 2), ("more", 2, 10)), 1):
            document, summary = prepare(
                f"base-skills-contrast-{prefix.lower()}-d424-{start}-{stop}",
                [[batch, s, f"{prefix}-s{s + 1}", model, 1, 5000] for s in range(start, stop)],
            )
            pin = row[key]
            assert pin == summary["scope_sha256"] and pin not in windows
            approval = before[pin]
            assert approval["purpose"] == f"Quote disclosure #424 {prefix} {batch[5:17]} window {part}"
            assert approval["slot_count"] == stop - start
            assert approval["max_spend_microusd"] == (stop - start) * 5000
            assert approval["enabled"] is (i < 2)
            windows[pin] = json.dumps(document, indent=2, sort_keys=True) + "\n"
    assert len(windows) == 96
    held = {row[key] for row in rows[2:] for key in ("pair", "more")}
    assert len(held) == 92 and sum(before[k]["slot_count"] for k in held) == 460
    assert sum(before[k]["max_spend_microusd"] for k in held) == 2_300_000

    def migrate(body):
        with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
            cur.execute("set role rate_test_migrator")
            cur.execute(body)

    def rejects(body, message):
        with pytest.raises(p.driver.Error, match=message):
            migrate(body)

    # Reject a request for the scored windows even before the opening is selected.
    rejects(sql, "unexpected native selection")
    prioritize = "SELECT arena_ops.prioritize_registered_draws(%s,true)"
    with pytest.raises(p.driver.Error, match="receipt is not approved"):
        p.sql(prioritize, (windows[rows[2]["pair"]],), owner=True)
    for row in rows[:2]:
        for key, count in (("pair", 2), ("more", 8)):
            pin = row[key]
            result = p.sql(prioritize, (windows[pin],), owner=True)
            assert result["scope_sha256"] == pin and result["changed_count"] == count
            assert result["action_counts"] == {"add": count}
    rejects(sql, "unexpected native selection")

    for i, batch in enumerate(batches[:2]):
        b, routes = registered[batch]["batch"], registered[batch]["roster"]["route_map"]
        for slot in range(10):
            if i == 1 and slot == 9:
                rejects(sql, "expects exactly 20 attempts")
            job = claim_eval(batch, b["harness_commit"], b["scenario_ids"], b["models"], b["budgets"],
                             routes, model)
            assert job and (job["slot"], job["attempt"], job["reward_rate_bps"]) == (slot, 1, 13000)
            settle_eval(job, routes[model], f"qd-{i}-{slot}", roster=batch,
                        other_roster=batches[1 - i], plain_refused=True)

    # The genuine archive commitment must reject these disposable receipts.
    after_opening = _ledger_fingerprints(p)
    rejects(sql, "signed evidence, bill or target differs")
    evidence = p.sql(
        "SELECT jsonb_agg(jsonb_build_array(d.receipt::text,r.cost_microusd,j.price_microusd) "
        'ORDER BY j.batch_id COLLATE "C",j.slot) FROM collection_jobs j '
        "JOIN collection_vault_dispatches d USING(job_id) JOIN collection_call_receipts r USING(job_id,request_id) "
        "WHERE j.batch_id=ANY(%s)", (batches,), owner=True,
    )
    assert len(evidence) == 20 and all((cost, price) == (40, 52) for _, cost, price in evidence)
    hashes = [sha256(receipt.encode()).hexdigest() for receipt, _, _ in evidence]
    assert len(set(hashes)) == 20
    local_digest = sha256(",".join(hashes).encode()).hexdigest()

    # Substitute only the evidence constants. Exercise the reviewed SQL gates unchanged.
    def with_pin(body, key, value):
        updated, count = re.subn(rf"(?m)^  {key} constant text := '[^']+';$",
                                 f"  {key} constant text := '{value}';", body)
        assert count == 1
        return updated

    local = with_pin(sql, "signed_set_sha256", local_digest)
    local = with_pin(local, "provider_total", "800")
    local = with_pin(local, "target_total", "1040")
    for field, value in (("review_decision", "HOLD"), ("review_sha256", ""), ("capture_sha256", "")):
        rejects(with_pin(local, field, value), "requires a complete approved opening review")
    for field, value in (("signed_set_sha256", sha256(b"wrong").hexdigest()),
                         ("provider_total", "801"), ("target_total", "1041")):
        rejects(with_pin(local, field, value), "signed evidence, bill or target differs")

    # Apply each adverse fixture in the migration transaction so rejection rolls it back.
    def drift(stmt, message):
        assert local.count("DO $release$") == 1
        rejects(local.replace("DO $release$", stmt + ";\nDO $release$"), message)

    drift(f"INSERT INTO public.collection_selected_slots(batch_id,slot,work_rank,draw_cap) "
          f"VALUES('{batches[2]}',0,0,5000)", "unexpected native selection")
    drift(f"UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256='{rows[2]['pair']}'",
          "requires the four opening grants")
    drift(f"UPDATE arena_ops.approved_scopes SET max_spend_microusd=40001 "
          f"WHERE scope_sha256='{rows[-1]['more']}'", "requires the four opening grants")
    drift("INSERT INTO arena_ops.priority_audit(scope_sha256,applied,slot_count,changed_count,action_counts) "
          f"VALUES('{rows[2]['pair']}',true,2,2,jsonb_build_object('add',2))", "unexpected native selection")
    drift("UPDATE public.collection_vault_dispatches SET receipt=receipt-'signature' "
          f"WHERE job_id=(SELECT job_id FROM public.collection_jobs WHERE batch_id='{batches[0]}' AND slot=3)",
          "signed evidence, bill or target differs")
    assert p.sql(scopes_sql, owner=True) == before
    assert _ledger_fingerprints(p) == after_opening

    migrate(local)
    expected = {key: dict(value, enabled=True) if key in held else value for key, value in before.items()}
    assert p.sql(scopes_sql, owner=True) == expected
    rejects(local, "requires the four opening grants")
    assert p.sql(scopes_sql, owner=True) == expected
    assert _registrations(p, batches) == registered
    assert _ledger_fingerprints(p) == after_opening


def _check_skill_additions_opening(p, claim_eval, settle_eval):
    """Register every #115 block. Only AW00 and AR00 can receive synthetic calls."""
    from scripts.collection_queue_receipts import prepare

    sql = (Path(__file__).resolve().parents[2] / "scripts" /
           "1093-register-skill-additions-opening.sql").read_text()
    rows = _read_rows(sql, "$pins$")
    assert [r["prefix"] for r in rows] == [f"A{k}{i:02d}" for k in "WR" for i in range(6)]
    ids = [r["batch"] for r in rows]
    caps = [5248, 5244, 5244, 5245, 5243, 5249, 5134, 5138, 5138, 5145, 5138, 5146]
    assert len(set(ids)) == 12
    model = "thinkingmachines/inkling-2-mini"
    scopes_sql = "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s"
    before = p.sql(scopes_sql, owner=True)
    ledgers = _ledger_fingerprints(p)
    install(p, 1093)
    added = p.sql(scopes_sql, owner=True)
    assert len(added) == len(before) + 24 and all(added[k] == v for k, v in before.items())
    native = _registrations(p, ids)
    assert len(native) == 12
    windows = {}
    for row, cap in zip(rows, caps, strict=True):
        batch, prefix = row["batch"], row["prefix"]
        b, e = native[batch]["batch"], native[batch]["roster"]
        assert b["harness_commit"] == "eb914a2f27f5547c4c6d6f91eec634d0dbd14cf0"
        assert b["scenario_ids"] == [f"{prefix}-s{s + 1}" for s in range(10)]
        assert b["models"] == [model] * 10 and b["prices"] == {model: 0}
        assert b["budgets"] == e["slot_caps"] == {model: cap}
        assert e["route_map"] == {model: "primeintellect/flex"} and e["canary_slots"] == [0, 1]
        for part, (key, start, end) in enumerate((("pair", 0, 2), ("more", 2, 10)), 1):
            doc, summary = prepare(
                f"base-skills-additions-{prefix.lower()}-a134-{start}-{end}",
                [[batch, s, f"{prefix}-s{s + 1}", model, 1, cap] for s in range(start, end)],
            )
            pin = row[key]
            assert pin == summary["scope_sha256"] and pin not in before and pin not in windows
            scope = added[pin]
            assert scope["purpose"] == f"Skill additions #115 {prefix} {batch[5:17]} window {part}"
            assert scope["slot_count"] == end - start
            assert scope["max_spend_microusd"] == (end - start) * cap
            assert scope["enabled"] is (prefix in {"AW00", "AR00"})
            windows[pin] = json.dumps(doc, indent=2, sort_keys=True) + "\n"

    opening = [i for i in range(12) if added[rows[i]["pair"]]["enabled"]]
    assert opening == [0, 6]
    assert sum(added[k]["max_spend_microusd"] for k in windows if added[k]["enabled"]) == 103820
    assert sum(10 * ((13 * caps[i] + 9) // 10) for i in opening) == 134980
    assert sum(added[k]["max_spend_microusd"] for k in windows if not added[k]["enabled"]) == 519300

    # An identical replay before selection changes nothing. A partial opening, a
    # premature grant, or a changed cap must stop before the registration commits.
    install(p, 1093)

    def drift(key, change):
        assert sql.count("DO $register$") == 1
        fixture = f"UPDATE arena_ops.approved_scopes SET {change} WHERE scope_sha256='{key}';\n"
        with pytest.raises(p.driver.Error, match="Skill additions 1093 scope conflict"):
            with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
                cur.execute("SET ROLE rate_test_migrator")
                cur.execute(sql.replace("DO $register$", fixture + "DO $register$"))

    drift(rows[0]["more"], "enabled=false")
    drift(rows[1]["pair"], "enabled=true")
    drift(rows[-1]["more"], "max_spend_microusd=max_spend_microusd+1")
    assert _ledger_fingerprints(p) == ledgers
    assert _registrations(p, ids) == native
    assert p.sql(scopes_sql, owner=True) == added

    prioritize = "SELECT arena_ops.prioritize_registered_draws(%s,true)"
    for pin, raw in windows.items():
        if not added[pin]["enabled"]:
            with pytest.raises(p.driver.Error, match="receipt is not approved"):
                p.sql(prioritize, (raw,), owner=True)
            continue
        result = p.sql(prioritize, (raw,), owner=True)
        assert result["scope_sha256"] == pin and result["changed_count"] == added[pin]["slot_count"]
        assert result["action_counts"] == {"add": added[pin]["slot_count"]}
    assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id=ANY(%s)",
                 (ids,), owner=True) == 20
    selected = _ledger_fingerprints(p)
    with pytest.raises(p.driver.Error, match="inventory or prior activity differs"):
        install(p, 1093)
    assert _ledger_fingerprints(p) == selected

    for i in opening:
        batch = ids[i]
        b, routes = native[batch]["batch"], native[batch]["roster"]["route_map"]
        assert state(p, batch, model)["eligible_slots"] == [0, 1]
        for slot in range(10):
            job = claim_eval(batch, b["harness_commit"], b["scenario_ids"], b["models"], b["budgets"],
                             routes, model)
            assert job and (job["slot"], job["attempt"], job["budget_microusd"]) == (slot, 1, caps[i])
            assert job["reward_rate_bps"] == 13000
            settle_eval(job, routes[model], f"additions-{i}-{slot}", roster=batch,
                        other_roster=ids[6 - i], plain_refused=True)
        assert state(p, batch, model)["measured"] == 10

    assert p.sql(
        "SELECT jsonb_build_array(count(*),count(DISTINCT (batch_id,slot)),sum(price_microusd),"
        "bool_and(batch_id=ANY(%s) AND status='accepted' AND "
        "public.collection_verified_generator_bill_v1(job_id)=jsonb_build_object('calls',1,'cost_microusd',40))) "
        "FROM public.collection_jobs WHERE batch_id=ANY(%s)", ([ids[i] for i in opening], ids), owner=True,
    ) == [20, 20, 1040, True]
    assert p.sql(scopes_sql, owner=True) == added
    assert p.sql("SELECT count(*) FROM arena_ops.priority_audit WHERE scope_sha256=ANY(%s)",
                 (list(windows),), owner=True) == 4


def _check_state_repair_opening(p, claim_eval, settle_eval):
    """The five audit rosters keep independent, strictly billed canaries. No wave 01+ opens."""
    root = Path(__file__).resolve().parents[2] / "scripts"
    # This fixture already installed 1095 after the reviewed recovery join.
    # Complete the other two billing guards and the private queue reader.
    install(p, 877)
    install(p, 1094)
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
        cur.execute("CREATE ROLE leadpoet_capture_reader NOLOGIN NOINHERIT")
        for number in (847, 982, 1096):
            cur.execute(next(root.glob(f"{number}-*.sql")).read_text())
    _check_repair_study(p, claim_eval, settle_eval, 1097, "SR",
                        "Commercial state repair (commercial-state-repair-2026-12-23)",
                        "baa1dbc855e09094a0cfa7d84f896c3c72183b00")
    _check_repair_study(p, claim_eval, settle_eval, 1098, "LR",
                        "Linked recipient (linked-recipient-2026-12-23)",
                        "2e32ac05d341f332599e5a56b9cfbc2c88993bd1")


def _check_repair_study(p, claim_eval, settle_eval, number, series, study, source):
    from scripts.collection_queue_receipts import prepare

    root = Path(__file__).resolve().parents[2] / "scripts"
    protections = (
        "SELECT jsonb_object_agg(p.proname,md5(pg_get_functiondef(p.oid))) FROM pg_proc p "
        "WHERE p.proname IN ('collection_billing_subject_v1','collection_settle_unbilled_refusal_v1',"
        "'collection_queue_pending_v1','collection_evaluation_canary_complete_v1',"
        "'collection_consume_evaluation_request_v2')"
    )
    untouched = p.sql(protections, owner=True)
    assert len(untouched) == 5
    scopes = "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s"
    previous = p.sql(scopes, owner=True)
    prior = _ledger_fingerprints(p)
    sql = next(root.glob(f"{number}-*.sql")).read_text()
    rows = _read_rows(sql, "$pins$")
    arms = {
        "G": ("meta/muse-glimmer-1.5", "deepinfra/fp4", 23000),
        "F": ("mistralai/mistral-5-flash", "mistral/zdr", 6000),
        "N": ("mistralai/mistral-5-nano", "mistral/zdr", 3000),
        "D": ("deepseek/deepseek-v4.1-flash-1214", "parasail/fp8", 23000),
        "M": ("thinkingmachines/inkling-2-mini", "primeintellect/flex", 3000),
    }
    assert [r["prefix"] for r in rows] == [f"{series}{arm}{w:02d}" for w in range(13) for arm in arms]
    ids = [r["batch"] for r in rows]
    assert len(set(ids)) == 65
    if series == "LR":
        old_rows = _read_rows(next(root.glob("1097-*.sql")).read_text(), "$pins$")
        old_ids = [r["batch"] for r in old_rows]
        old_pins = [r[k] for r in old_rows for k in ("pair", "more")]
        assert set(old_ids).isdisjoint(ids)
        assert set(old_pins).isdisjoint(r[k] for r in rows for k in ("pair", "more"))
        old_snapshot = _pilot_snapshot(p, old_ids, old_pins)
        # Keep the negative fixture in the failed 1098 transaction.
        change = f"UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256='{old_rows[5]['pair']}';"
        with pytest.raises(p.driver.Error, match="requires the commercial state repair stop"):
            with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
                cur.execute("SET ROLE rate_test_migrator")
                cur.execute(sql.replace("DO $register$", change + "\nDO $register$"))
    install(p, number)
    opened = p.sql(scopes, owner=True)
    native = _registrations(p, ids)
    assert len(native) == 65
    assert len(opened) == len(previous) + 130 and all(opened[k] == v for k, v in previous.items())
    windows = {}
    for i, row in enumerate(rows):
        prefix, batch = row["prefix"], row["batch"]
        model, route, cap = arms[prefix[2]]
        b, e = native[batch]["batch"], native[batch]["roster"]
        assert b["harness_commit"] == source
        assert b["scenario_ids"] == [f"{prefix}-s{s + 1}" for s in range(20)]
        assert b["models"] == [model] * 20 and b["prices"] == {model: 0}
        assert b["budgets"] == e["slot_caps"] == {model: cap}
        assert e["route_map"] == {model: route} and e["canary_slots"] == [0, 1]
        for part, (label, start, stop) in enumerate((("pair", 0, 2), ("more", 2, 20)), 1):
            doc, summary = prepare(
                f"base-skills-repair-{prefix.lower()}-state-{start}-{stop}",
                [[batch, s, f"{prefix}-s{s + 1}", model, 1, cap] for s in range(start, stop)],
            )
            key = row[label]
            assert key == summary["scope_sha256"] and key not in previous and key not in windows
            windows[key] = json.dumps(doc, sort_keys=True, indent=2) + "\n"
            approval = opened[key]
            assert approval["purpose"] == f"{study} {prefix} {batch[5:17]} window {part}"
            assert approval["slot_count"] == stop - start
            assert approval["max_spend_microusd"] == (stop - start) * cap
            assert approval["enabled"] is (i < 5)
    assert sum(opened[k]["max_spend_microusd"] for k in windows if opened[k]["enabled"]) == 1_160_000
    assert sum(opened[k]["max_spend_microusd"] for k in windows) == 15_080_000
    assert sum(20 * ((13 * cap + 9) // 10) for _, _, cap in arms.values()) * 13 == 19_604_000

    install(p, number)
    assert p.sql(protections, owner=True) == untouched
    assert "1095: unpriced refusal remains unknown" in p.sql(
        "SELECT pg_get_functiondef('collection_evaluation_release_v1(text)'::regprocedure)", owner=True)
    assert p.sql(scopes, owner=True) == opened and _registrations(p, ids) == native
    assert _ledger_fingerprints(p) == prior

    # Keep drift inside the failed transaction, before registration commits.
    def drift(key, edit):
        stmt = f"UPDATE arena_ops.approved_scopes SET {edit} WHERE scope_sha256='{key}';\n"
        with pytest.raises(p.driver.Error, match=f"{number} scope conflict"):
            with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
                cur.execute("SET ROLE rate_test_migrator")
                cur.execute(sql.replace("DO $register$", stmt + "DO $register$"))

    drift(rows[0]["more"], "enabled=false")
    drift(rows[5]["pair"], "enabled=true")
    drift(rows[-1]["more"], "max_spend_microusd=max_spend_microusd+1")
    assert p.sql(scopes, owner=True) == opened
    prioritize = "SELECT arena_ops.prioritize_registered_draws(%s,true)"
    def select_window(key):
        result = p.sql(prioritize, (windows[key],), owner=True)
        assert result["scope_sha256"] == key and result["changed_count"] == opened[key]["slot_count"]
        assert result["action_counts"] == {"add": opened[key]["slot_count"]}

    for key, raw in windows.items():
        if not opened[key]["enabled"]:
            with pytest.raises(p.driver.Error, match="receipt is not approved"):
                p.sql(prioritize, (raw,), owner=True)
    for row in rows[:5]:
        select_window(row["pair"])
    assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id=ANY(%s)",
                 (ids,), owner=True) == 10
    selected = _ledger_fingerprints(p)
    with pytest.raises(p.driver.Error, match="inventory or prior activity differs"):
        install(p, number)
    assert _ledger_fingerprints(p) == selected

    for i, row in enumerate(rows[:5]):
        prefix, batch = row["prefix"], row["batch"]
        b = native[batch]["batch"]
        model, route, cap = arms[prefix[2]]
        assert state(p, batch, model)["eligible_slots"] == [0, 1]
        for slot in range(20):
            if slot == 1:
                assert state(p, batch, model)["eligible_slots"] == [1]
            if slot == 2:
                assert p.sql("SELECT collection_evaluation_canary_complete_v1(%s)", (batch,), owner=True)
                assert state(p, batch, model)["eligible_slots"] == []
                select_window(row["more"])
                assert state(p, batch, model)["eligible_slots"] == list(range(2, 20))
            job = claim_eval(batch, b["harness_commit"], b["scenario_ids"], b["models"],
                             b["budgets"], {model: route}, model)
            assert job and (job["slot"], job["attempt"], job["budget_microusd"]) == (slot, 1, cap)
            assert job["reward_rate_bps"] == 13000
            settle_eval(job, route, f"repair-{prefix}-{slot}", roster=batch,
                        other_roster=ids[(i+1) % 5], plain_refused=True)
        assert state(p, batch, model)["measured"] == 20
    assert p.sql(
        "SELECT jsonb_build_array(count(*),count(DISTINCT (batch_id,slot)),sum(price_microusd),"
        "bool_and(batch_id=ANY(%s) AND status='accepted' AND "
        "public.collection_verified_generator_bill_v1(job_id)=jsonb_build_object('calls',1,'cost_microusd',40))) "
        "FROM public.collection_jobs WHERE batch_id=ANY(%s)", (ids[:5], ids), owner=True,
    ) == [100, 100, 5200, True]
    assert p.sql(scopes, owner=True) == opened
    assert p.sql("SELECT count(*) FROM arena_ops.priority_audit WHERE scope_sha256=ANY(%s)",
                 (list(windows),), owner=True) == 10
    if series == "LR":
        assert _pilot_snapshot(p, old_ids, old_pins) == old_snapshot
        assert all(not opened[r[k]]["enabled"] for r in old_rows[5:] for k in ("pair", "more"))
        _check_linked_continuation(p, rows, old_rows, scopes, opened)


def _check_linked_continuation(p, rows, old_rows, scopes, opened):
    """Only the 120 exact unissued LR windows can change, never the SR study or any ledger."""
    from hashlib import sha256

    sql = (Path(__file__).resolve().parents[2] / "scripts" /
           "1099-approve-linked-recipient-survivors.sql").read_text()
    raw_native = sql.split("$native$")[1]
    raw_review = sql.split("$review$")[1]

    def digest(value):
        return sha256(value.encode()).hexdigest()

    assert digest(raw_native) == "e7b91a6d0a370de66c33d1f9367f6e0fd43f41ab7df2c1d62bb0e34ad439f0a3"
    assert digest(raw_review) == "95fb13c1e87c72d941704a46c36ff570ef49c78267094b3863ab3001ca39f94a"
    native, review = json.loads(raw_native), json.loads(raw_review)
    assert review["survivors"] == "GFNDM" and review["error_companies"] == 4
    assert review["paired_correct_companies"] == 5
    assert (review["provider_total"], review["target_total"]) == (138380, 179943)
    batches = [r["batch"] for r in rows]
    old = [r["batch"] for r in old_rows]
    before = _ledger_fingerprints(p)
    preserved = _registrations(p, old + batches)
    held = {r[k] for r in rows[5:] for k in ("pair", "more")}
    assert len(held) == 120 and not any(opened[k]["enabled"] for k in held)
    assert sum(opened[k]["slot_count"] for k in held) == 1200
    assert sum(opened[k]["max_spend_microusd"] for k in held) == 13_920_000
    assert sum(opened[k]["max_spend_microusd"] * 13 // 10 for k in held) == 18_096_000

    def apply_sql(body):
        with p.driver.connect(**p.dsn) as connection, connection.cursor() as cursor:
            cursor.execute("SET ROLE rate_test_migrator")
            cursor.execute(body)

    def refuse(body, msg):
        with pytest.raises(p.driver.Error, match=msg):
            apply_sql(body)

    mismatch = "original bills, signed delivery, holds or registration differ"
    # The reviewed commitments cannot match this disposable database.
    refuse(sql, mismatch)
    evidence = p.sql(
        "SELECT jsonb_agg(jsonb_build_array(j.batch_id,j.slot,d.receipt::text,r.response_hash,"
        'r.cost_microusd,j.price_microusd) ORDER BY j.batch_id COLLATE "C",j.slot) '
        "FROM collection_jobs j JOIN collection_vault_dispatches d USING(job_id) "
        "JOIN collection_call_receipts r USING(job_id,request_id) WHERE j.batch_id=ANY(%s)",
        (batches,), owner=True,
    )
    assert len(evidence) == len({row[2] for row in evidence}) == 100
    assert all((r[4], r[5]) == (40, 52) for r in evidence)
    fixture = dict(native, slots_sha256=digest(",".join(f"{r[0]}|{r[1]}|1|accepted" for r in evidence)),
                   signed_set_sha256=digest(",".join(digest(r[2]) for r in evidence)),
                   output_sha256=digest(",".join(r[3] for r in evidence)))
    for record in fixture["routes"].values():
        record.update(provider_total=800, target_total=1040)
    local_review = dict(review, provider_total=4000, target_total=5200,
                        **{k: fixture[k] for k in ("slots_sha256", "signed_set_sha256", "output_sha256")})

    # Only replace evidence constants for local jobs. Keep all authorization predicates intact.
    def local(**changes):
        body = sql
        for old_text, obj in ((raw_native, fixture), (raw_review, dict(local_review, **changes))):
            data = json.dumps(obj, sort_keys=True, separators=(",", ":"))
            assert body.count(old_text) == body.count(digest(old_text)) == 1
            body = body.replace(old_text, data).replace(digest(old_text), digest(data))
        return body

    audit = "requires independent information"
    for name, value in (("disputed", 1), ("unresolved", 1), ("custody_verified", False), ("duplicate", True),
                        ("common_defect", True), ("signatures_verified", False), ("actionable_error", False),
                        ("error_companies", 1), ("paired_correct_companies", 0), ("survivors", "GFND"),
                        ("review_sha256", ""), ("budget_verified", False), ("independent_information_verified", False)):
        refuse(local(**{name: value}), audit)
    for key, value in (("valid", 19), ("stop", "cut"), ("verified_signatures", 19)):
        bad = dict(review["routes"], D=dict(review["routes"]["D"], **{key: value}))
        refuse(local(routes=bad), "requires complete routes")
    for key in ("signed_set_sha256", "slots_sha256", "output_sha256"):
        refuse(local(**{key: digest("changed")}), mismatch)
    for key in ("provider_total", "target_total", "prospective_provider", "prospective_target"):
        refuse(local(**{key: local_review[key]+1}), "approved exposure differs")

    original = local()

    def drift(stmt):
        assert original.count("DO $release$") == 1
        refuse(original.replace("DO $release$", stmt + ";\nDO $release$"), mismatch)

    drift(f"UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256='{old_rows[5]['pair']}'")
    drift(f"UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256='{rows[5]['pair']}'")
    drift("UPDATE arena_ops.approved_scopes SET max_spend_microusd=max_spend_microusd+1 "
          f"WHERE scope_sha256='{rows[-1]['more']}'")
    drift("INSERT INTO public.collection_selected_slots(batch_id,slot,work_rank,draw_cap) "
          f"VALUES('{batches[5]}',0,0,23000)")
    drift("UPDATE public.collection_vault_dispatches SET receipt=receipt-'signature' "
          f"WHERE job_id=(SELECT job_id FROM public.collection_jobs WHERE batch_id='{batches[0]}' AND slot=2)")
    assert p.sql(scopes, owner=True) == opened and _ledger_fingerprints(p) == before
    apply_sql(original)
    expected = {k: dict(v, enabled=True) if k in held else v for k, v in opened.items()}
    assert p.sql(scopes, owner=True) == expected
    refuse(original, mismatch)
    assert p.sql(scopes, owner=True) == expected
    assert _ledger_fingerprints(p) == before and _registrations(p, old + batches) == preserved


def _check_escalation_opening(p, claim_eval, settle_eval, stopped, history_part):
    """Each model has two 20-slot batches. Only explicit, reviewed windows advance."""
    from scripts.collection_queue_receipts import prepare

    root = Path(__file__).resolve().parents[2] / "scripts"
    sql = (root / "1114-register-commercial-escalation-opening.sql").read_text()
    rows = _read_rows(sql, "$pins$")
    terms = {
        "G": ("meta/muse-glimmer-1.5", "deepinfra/fp4", 23000),
        "F": ("mistralai/mistral-5-flash", "mistral/zdr", 6000),
        "N": ("mistralai/mistral-5-nano", "mistral/zdr", 3000),
        "D": ("deepseek/deepseek-v4.1-flash-1214", "parasail/fp8", 23000),
        "M": ("thinkingmachines/inkling-2-mini", "primeintellect/flex", 3000),
    }
    names = [f"{m}{code}{w:02d}" for w in range(13) for code in terms for m in ("EQ", "ED")]
    assert [row["prefix"] for row in rows] == names
    ids = [row["batch"] for row in rows]
    keys = [row[k] for row in rows for k in ("pair", "more")]
    old = [r for n in (1097, 1098) for r in _read_rows(next(root.glob(f"{n}-*.sql")).read_text(), "$pins$")]
    old_ids = [row["batch"] for row in old]
    old_keys = [row[k] for row in old for k in ("pair", "more")]
    assert len(set(ids)) == 130 and set(ids).isdisjoint(old_ids)
    assert len(set(keys)) == 260 and set(keys).isdisjoint(old_keys)
    historical = _pilot_snapshot(p, old_ids, old_keys)
    ledger = _ledger_fingerprints(p)
    check = "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s"
    prior = p.sql(check, owner=True)
    assert set(keys).isdisjoint(prior)
    release = "SELECT pg_get_functiondef('public.collection_evaluation_release_v1(text)'::regprocedure)"
    original = p.sql(release, owner=True)
    install(p, 1114)
    opened = p.sql(check, owner=True)
    assert len(opened) == len(prior) + 260 and all(opened[k] == v for k, v in prior.items())
    assert p.sql(release, owner=True).replace("".join(f",'{b}'" for b in ids), "") == original
    native = _registrations(p, ids)
    assert len(native) == 130
    windows = {}
    for i, row in enumerate(rows):
        batch, prefix = row["batch"], row["prefix"]
        model, route, cap = terms[prefix[2]]
        b, e = native[batch]["batch"], native[batch]["roster"]
        assert b["harness_commit"] == "90db17378970051aa74c0349e1028d08f6c65e14"
        assert b["scenario_ids"] == [f"{prefix}-s{s + 1}" for s in range(20)]
        assert b["models"] == [model] * 20 and b["prices"] == {model: 0}
        assert b["budgets"] == e["slot_caps"] == {model: cap}
        assert e["route_map"] == {model: route} and e["canary_slots"] == [0, 1]
        for part, (key, start, stop) in enumerate((("pair", 0, 2), ("more", 2, 20)), 1):
            doc, summary = prepare(
                f"base-skills-escalation-{prefix.lower()}-{start}-{stop}",
                [[batch, s, f"{prefix}-s{s + 1}", model, 1, cap] for s in range(start, stop)],
            )
            pin = row[key]
            assert pin == summary["scope_sha256"]
            windows[pin] = json.dumps(doc, indent=2, sort_keys=True) + "\n"
            scope = opened[pin]
            assert scope["purpose"] == (
                f"Commercial escalation (commercial-escalation-2026-12-23) {prefix} {batch[5:17]} window {part}")
            assert scope["slot_count"] == stop - start
            assert scope["max_spend_microusd"] == (stop - start) * cap
            assert scope["enabled"] is (i < 10)
    assert sum(opened[k]["max_spend_microusd"] for k in keys if opened[k]["enabled"]) == 2_320_000
    assert sum(opened[k]["max_spend_microusd"] for k in keys) == 30_160_000
    assert sum(40 * ((13 * c + 9) // 10) for _, _, c in terms.values()) * 13 == 39_208_000
    assert p.sql("SELECT count(*) FROM arena_ops.collection_auto_refill_reserves WHERE scope_sha256=ANY(%s)",
                 (keys,), owner=True) == 0
    install(p, 1114)
    assert p.sql(check, owner=True) == opened and _ledger_fingerprints(p) == ledger
    assert _registrations(p, ids) == native

    def drift(pin, edit, expected):
        stmt = f"UPDATE arena_ops.approved_scopes SET {edit} WHERE scope_sha256='{pin}';\n"
        with pytest.raises(p.driver.Error, match=expected):
            with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
                cur.execute("SET ROLE rate_test_migrator")
                cur.execute(sql.replace("DO $register$", stmt + "DO $register$"))

    drift(old[5]["more"], "enabled=true", "requires the commercial state repair stop")
    drift(rows[0]["more"], "enabled=false", "scope conflict")
    drift(rows[10]["pair"], "enabled=true", "scope conflict")
    drift(rows[-1]["more"], "max_spend_microusd=max_spend_microusd+1", "scope conflict")
    assert p.sql(check, owner=True) == opened
    priority = "SELECT arena_ops.prioritize_registered_draws(%s,true)"
    for pin in keys[20:]:
        with pytest.raises(p.driver.Error, match="receipt is not approved"):
            p.sql(priority, (windows[pin],), owner=True)

    if stopped:
        _check_stopped_escalation(p, rows, ids, windows, claim_eval, settle_eval, stopped)
        _check_commercial_conflict(p, rows, claim_eval, settle_eval, stopped, history_part)
        assert _pilot_snapshot(p, old_ids, old_keys) == historical
        return

    def select_modes(siblings, key, count):
        # Two distinct receipts for one model in a single transaction.
        with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
            cur.execute("SET LOCAL ROLE lab_arena_owner")
            for row in siblings:
                cur.execute(priority, (windows[row[key]],))
                result = cur.fetchone()[0]
                assert result["scope_sha256"] == row[key] and result["changed_count"] == count
                assert result["action_counts"] == {"add": count}

    def finish(row, other, start, stop):
        b = native[row["batch"]]["batch"]
        model, route, cap = terms[row["prefix"][2]]
        assert state(p, row["batch"], model)["eligible_slots"] == list(range(start, stop))
        for slot in range(start, stop):
            job = claim_eval(row["batch"], b["harness_commit"], b["scenario_ids"], b["models"],
                             b["budgets"], {model: route}, model)
            assert job and (job["slot"], job["attempt"], job["budget_microusd"]) == (slot, 1, cap)
            assert job["reward_rate_bps"] == 13000
            settle_eval(job, route, f"escalation-{row['prefix']}-{slot}", roster=row["batch"],
                        other_roster=other["batch"], plain_refused=True)
        assert state(p, row["batch"], model)["eligible_slots"] == []

    for i in range(0, 10, 2):
        quick, default = siblings = rows[i:i+2]
        select_modes(siblings, "pair", 2)
        finish(quick, default, 0, 2)
        finish(default, quick, 0, 2)
        assert all(p.sql("SELECT collection_evaluation_canary_complete_v1(%s)", (r["batch"],), owner=True)
                   for r in siblings)
        assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id=ANY(%s)",
                     (ids,), owner=True) == i*20 + 4
        if i == 0:
            with pytest.raises(p.driver.Error, match="inventory or prior activity differs"):
                install(p, 1114)
        select_modes(siblings, "more", 18)
        finish(quick, default, 2, 20)
        finish(default, quick, 2, 20)
    assert p.sql(
        "SELECT jsonb_build_array(count(*),count(DISTINCT (batch_id,slot)),sum(price_microusd),"
        "bool_and(batch_id=ANY(%s) AND status='accepted' AND "
        "public.collection_verified_generator_bill_v1(job_id)=jsonb_build_object('calls',1,'cost_microusd',40))) "
        "FROM public.collection_jobs WHERE batch_id=ANY(%s)", (ids[:10], ids), owner=True,
    ) == [200, 200, 10400, True]
    assert p.sql("SELECT count(*) FROM arena_ops.priority_audit WHERE scope_sha256=ANY(%s)",
                 (keys,), owner=True) == 20
    assert p.sql(check, owner=True) == opened
    assert _pilot_snapshot(p, old_ids, old_keys) == historical


def _check_stopped_escalation(p, rows, ids, windows, claim_eval, settle_eval, refuse_eval):
    """Keep all original 400 evidence and all 17 issued positions, including the failed jobs."""
    root = Path(__file__).resolve().parents[2] / "scripts"
    script = (root / "1115-withdraw-stopped-escalation-slots.sql").read_text()
    stopped = {"EQG00", "EQF00", "EQN00"}
    audit = rows[:10]
    expected_removed = {(r["batch"], 1) for r in audit if r["prefix"] in stopped}
    to_close = {r["more"] for r in audit} | {r["pair"] for r in audit if r["prefix"] in stopped}
    pins = [r[k] for r in rows for k in ("pair", "more")]
    native = _registrations(p, ids)
    for r in audit:
        applied = p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)",
                        (windows[r["pair"]],), owner=True)
        assert applied["action_counts"] == {"add": 2} and applied["changed_count"] == 2
    with pytest.raises(p.driver.Error, match="issued jobs or selection drift"):
        install(p, 1115)
    for r in sorted(audit, key=lambda row: row["prefix"] in stopped):
        batch = r["batch"]
        b, e = native[batch]["batch"], native[batch]["roster"]
        model = b["models"][0]
        route = e["route_map"][model]
        for slot in (0, 1):
            job = claim_eval(batch, b["harness_commit"], b["scenario_ids"], b["models"], b["budgets"],
                             e["route_map"], model)
            assert job and (job["slot"], job["attempt"]) == (slot, 1)
            label = f"stopped-{r['prefix']}-{slot}"
            if r["prefix"] in stopped:
                refuse_eval(job, route, label, batch, 400, None)
                assert state(p, batch, model)["eligible_slots"] == []
                break
            settle_eval(job, route, label, roster=batch, other_roster=ids[-1], plain_refused=True)
    before = _pilot_snapshot(p, ids, pins)
    assert [len(before[k]) for k in ("selected", "jobs", "calls", "receipts", "dispatches", "audits")] == [
        20, 17, 17, 17, 17, 10]
    assert len([r for r in before["receipts"] if r["http_status"] == 400 and r["cost_microusd"] is None]) == 3
    scope_sql = "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s"
    all_scopes = p.sql(scope_sql, owner=True)
    ledgers = _ledger_fingerprints(p)
    selected_sql = "SELECT jsonb_agg(to_jsonb(s) ORDER BY batch_id,slot) FROM collection_selected_slots s"
    selected = p.sql(selected_sql, owner=True)
    kept = [s for s in selected if (s["batch_id"], s["slot"]) not in expected_removed]
    assert len(kept) == len(selected) - 3 and len(to_close) == 13

    def drift(stmt, reason):
        with pytest.raises(p.driver.Error, match=reason):
            with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
                cur.execute("SET ROLE rate_test_migrator")
                cur.execute(script.replace("DO $withdraw$", stmt + ";\nDO $withdraw$"))

    drift(f"UPDATE arena_ops.approved_scopes SET enabled=false WHERE scope_sha256='{audit[0]['more']}'",
          "prior grant drift")
    drift(f"DELETE FROM public.collection_selected_slots WHERE batch_id='{ids[0]}' AND slot=1",
          "issued jobs or selection drift")
    drift(f"UPDATE public.collection_selected_slots SET draw_cap=22999 WHERE batch_id='{ids[0]}' AND slot=1",
          "must withdraw only")
    drift("UPDATE public.collection_vault_dispatches SET receipt=receipt-'signature' "
          f"WHERE job_id=(SELECT job_id FROM public.collection_jobs WHERE batch_id='{ids[0]}' AND slot=0)",
          "signed canaries")
    assert p.sql(scope_sql, owner=True) == all_scopes
    assert _ledger_fingerprints(p) == ledgers

    for _ in range(2):
        install(p, 1115)
        assert p.sql(selected_sql, owner=True) == kept
        assert p.sql(scope_sql, owner=True) == {
            key: dict(row, enabled=False) if key in to_close else row for key, row in all_scopes.items()}
        after = _ledger_fingerprints(p)
        assert all(after[k] == value for k, value in ledgers.items() if k != "selected")
        assert _registrations(p, ids) == native
    for key in to_close:
        with pytest.raises(p.driver.Error, match="receipt is not approved"):
            p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)", (windows[key],), owner=True)


def _check_commercial_conflict(p, stopped_rows, claim_eval, settle_eval, refuse_eval, history_part):
    """New grants must leave the completed, failed and never-issued #561 draws intact."""
    from scripts.collection_queue_receipts import prepare

    script = (Path(__file__).resolve().parents[2] / "scripts" /
              "1116-register-commercial-conflict-opening.sql").read_text()
    rows = _read_rows(script, "$pins$")
    tags = ("CDG", "CDF", "CDN", "CDD", "CDM", "CQD", "CQM")
    assert [r["prefix"] for r in rows] == [f"{tag}{n:02d}" for n in range(13) for tag in tags]
    terms = {
        "G": ("meta/muse-glimmer-1.5", "deepinfra/fp4", 23000),
        "F": ("mistralai/mistral-5-flash", "mistral/zdr", 6000),
        "N": ("mistralai/mistral-5-nano", "mistral/zdr", 3000),
        "D": ("deepseek/deepseek-v4.1-flash-1214", "parasail/fp8", 23000),
        "M": ("thinkingmachines/inkling-2-mini", "primeintellect/flex", 3000),
    }
    previous_ids = [r["batch"] for r in stopped_rows]
    previous_pins = [r[key] for r in stopped_rows for key in ("pair", "more")]
    batches = [r["batch"] for r in rows]
    pins = [r[key] for r in rows for key in ("pair", "more")]
    assert len(set(batches)) == 91 and set(batches).isdisjoint(previous_ids)
    assert len(set(pins)) == 182 and set(pins).isdisjoint(previous_pins)
    prior = _pilot_snapshot(p, previous_ids, previous_pins)
    assert len(prior["selected"]) == len(prior["jobs"]) == 17
    assert sum(b["cost_microusd"] is None for b in prior["receipts"]) == 3
    grants = "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s"
    before = p.sql(grants, owner=True)
    ledger = _ledger_fingerprints(p)

    def install_candidate(body):
        with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
            cur.execute("SET ROLE rate_test_migrator")
            cur.execute(body)

    def drift(stmt, expected):
        with pytest.raises(p.driver.Error, match=expected):
            install_candidate(script.replace("DO $register$", stmt + ";\nDO $register$"))

    stopped = "requires the stopped escalation grants"
    drift(f"UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256='{stopped_rows[0]['pair']}'",
          stopped)
    drift("INSERT INTO public.collection_selected_slots(batch_id,slot,work_rank,draw_cap) "
          f"VALUES('{previous_ids[0]}',1,0,23000)", stopped)
    assert p.sql(grants, owner=True) == before and _ledger_fingerprints(p) == ledger
    release = "SELECT pg_get_functiondef('public.collection_evaluation_release_v1(text)'::regprocedure)"
    old_release = p.sql(release, owner=True)
    install_candidate(script)
    opened = p.sql(grants, owner=True)
    assert len(opened) == len(before) + 182 and all(opened[k] == v for k, v in before.items())
    assert p.sql(release, owner=True).replace("".join(f",'{bid}'" for bid in batches), "") == old_release
    native = _registrations(p, batches)
    assert len(native) == 91
    windows = {}
    for i, row in enumerate(rows):
        prefix, batch = row["prefix"], row["batch"]
        model, route, cap = terms[prefix[2]]
        b, e = native[batch]["batch"], native[batch]["roster"]
        assert b["harness_commit"] == "e25721111fd045e45e49e15e7c8978803ff5d4cf"
        assert b["scenario_ids"] == [f"{prefix}-s{n+1}" for n in range(20)]
        assert b["models"] == [model] * 20 and b["prices"] == {model: 0}
        assert b["budgets"] == e["slot_caps"] == {model: cap}
        assert e["route_map"] == {model: route} and e["canary_slots"] == [0, 1]
        for part, (key, start, stop) in enumerate((("pair", 0, 2), ("more", 2, 20)), 1):
            doc, summary = prepare(
                f"base-skills-conflict-{prefix.lower()}-{start}-{stop}",
                [[batch, s, f"{prefix}-s{s+1}", model, 1, cap] for s in range(start, stop)],
            )
            pin = row[key]
            assert pin == summary["scope_sha256"] and pin not in before and pin not in windows
            windows[pin] = json.dumps(doc, sort_keys=True, indent=2) + "\n"
            approval = opened[pin]
            assert approval["purpose"] == (
                f"Commercial conflict (commercial-conflict-2026-12-23) {prefix} {batch[5:17]} window {part}")
            assert approval["slot_count"] == stop - start
            assert approval["max_spend_microusd"] == (stop - start) * cap
            assert approval["enabled"] is (i < 7)
    assert sum(opened[k]["max_spend_microusd"] for k in pins if opened[k]["enabled"]) == 1_680_000
    assert sum(opened[k]["max_spend_microusd"] for k in pins) == 21_840_000
    assert sum(20 * ((13 * terms[tag[2]][2] + 9) // 10) for tag in tags) * 13 == 28_392_000

    install_candidate(script)
    drift(f"UPDATE arena_ops.approved_scopes SET enabled=false WHERE scope_sha256='{rows[0]['more']}'",
          "scope conflict")
    drift(f"UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256='{rows[7]['pair']}'",
          "scope conflict")
    drift("UPDATE arena_ops.approved_scopes SET max_spend_microusd=max_spend_microusd+1 "
          f"WHERE scope_sha256='{rows[-1]['more']}'", "scope conflict")
    assert p.sql(grants, owner=True) == opened and _registrations(p, batches) == native
    assert _ledger_fingerprints(p) == ledger
    prioritize = "SELECT arena_ops.prioritize_registered_draws(%s,true)"
    for pin in pins[14:]:
        with pytest.raises(p.driver.Error, match="receipt is not approved"):
            p.sql(prioritize, (windows[pin],), owner=True)

    # Seven separate two-slot canaries, then seven separate eighteen-slot grants.
    for part, start, stop in (("pair", 0, 2), ("more", 2, 20)):
        for i, row in enumerate(rows[:7]):
            bid, prefix = row["batch"], row["prefix"]
            model, route, cap = terms[prefix[2]]
            if start:
                assert p.sql("SELECT collection_evaluation_canary_complete_v1(%s)", (bid,), owner=True)
            assert state(p, bid, model)["eligible_slots"] == []
            added = p.sql(prioritize, (windows[row[part]],), owner=True)
            assert added["action_counts"] == {"add": stop-start}
            assert state(p, bid, model)["eligible_slots"] == list(range(start, stop))
            b = native[bid]["batch"]
            for slot in range(start, stop):
                job = claim_eval(bid, b["harness_commit"], b["scenario_ids"], b["models"],
                                 b["budgets"], {model: route}, model)
                assert (job["slot"], job["attempt"], job["budget_microusd"]) == (slot, 1, cap)
                assert job["reward_rate_bps"] == 13000
                settle_eval(job, route, f"conflict-{prefix}-{slot}", roster=bid,
                            other_roster=batches[(i+1) % 7], plain_refused=True)
        assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id=ANY(%s)",
                     (batches,), owner=True) == 7 * stop
    assert p.sql(
        "SELECT jsonb_build_array(count(*),count(DISTINCT (batch_id,slot)),sum(price_microusd),"
        "bool_and(batch_id=ANY(%s) AND status='accepted' AND "
        "public.collection_verified_generator_bill_v1(job_id)=jsonb_build_object('calls',1,'cost_microusd',40))) "
        "FROM public.collection_jobs WHERE batch_id=ANY(%s)", (batches[:7], batches), owner=True,
    ) == [140, 140, 7280, True]
    with pytest.raises(p.driver.Error, match="inventory or prior activity differs"):
        install_candidate(script)
    assert p.sql(grants, owner=True) == opened
    assert _pilot_snapshot(p, previous_ids, previous_pins) == prior
    _check_conflict_continuation(p, rows, stopped_rows, grants, opened)
    _check_conflict_flash_stop(p, rows, windows, claim_eval, settle_eval, refuse_eval)
    prior = _check_authority_pair(p, rows, claim_eval, settle_eval)
    _check_factory_wording_registration(p, claim_eval, settle_eval)
    install(p, 1124)
    _check_authority_pair(p, prior, claim_eval, settle_eval, promise=True)
    _check_factory_wording_registration(p, claim_eval, settle_eval, advocacy=True)
    _check_sales_policy_registration(p, claim_eval, settle_eval)
    _check_sales_policy_registration(p, claim_eval, settle_eval, source_check=True)
    _check_email_revision_registration(p, claim_eval, settle_eval)
    _check_sales_policy_registration(p, claim_eval, settle_eval, withheld=True)
    _check_partner_binding_registration(p, claim_eval, settle_eval, history_part)


def _check_conflict_continuation(p, rows, stopped_rows, grants, opened):
    from hashlib import sha256
    from pathlib import Path

    root = Path(__file__).resolve().parents[2] / "scripts"
    full = (root / "1118-approve-commercial-conflict-waves.sql").read_text()
    reg = (root / "1116-register-commercial-conflict-opening.sql").read_bytes()

    def digest(text):
        return sha256(text.encode() if isinstance(text, str) else text).hexdigest()

    expected_native = full.split("$native$")[1]
    expected_review = full.split("$review$")[1]
    assert digest(expected_native) == "eddf22db67ec818c31aa3cac8b3db23d43d481f989b932e97416375b9f227053" and digest(expected_review) == "b3b791fccd0c249f3f7ff1950e736be0a1c40c1cdfe1cb61705bf2063bcfaa18"
    assert digest(reg) == json.loads(expected_review)["opening_sha256"]
    counts = p.sql(
        "SELECT jsonb_agg(jsonb_build_array(j.batch_id,j.slot,j.status,d.receipt::text,"
        'r.response_hash,r.cost_microusd,c.reserved_microusd) ORDER BY j.batch_id COLLATE "C",j.slot) '
        "FROM collection_jobs j JOIN collection_calls c USING(job_id) "
        "JOIN collection_vault_dispatches d USING(job_id,request_id) JOIN collection_call_receipts r USING(job_id,request_id) "
        "WHERE j.batch_id=ANY(%s)", ([r["batch"] for r in rows],), owner=True,
    )
    assert len(counts) == len({tuple(row[:2]) for row in counts}) == 140
    assert all(r[2] == "accepted" and r[5:] == [40, 80] for r in counts)

    def joined(items):
        return digest(",".join(items))

    prior_keys = [r[k] for n in (1097, 1098, 1114)
                  for r in _read_rows(next(root.glob(f"{n}-*.sql")).read_text(), "$pins$") for k in ("pair", "more")]
    stamps = dict(
        slots_sha256=joined(f"{r[0]}|{r[1]}|1|{r[2]}" for r in counts),
        signed_set_sha256=joined(digest(r[3]) for r in counts),
        output_sha256=joined(r[4] for r in counts),
        billing_sha256=joined(f"{r[0]}|{r[1]}|{r[6]}|{r[5]}|{(r[5]*13+9)//10}" for r in counts),
        prior_grants_sha256=joined(f"{k}|{int(opened[k]['enabled'])}" for k in sorted(prior_keys)),
    )
    proof = dict(json.loads(expected_native), **stamps)
    for route in proof["routes"].values():
        route.update(settled_provider=800, provider_total=800, target_total=1040)
    review = dict(json.loads(expected_review), provider_total=5600, target_total=7280, **stamps)

    def canonical(item):
        return json.dumps(item, sort_keys=True, separators=(",", ":"))

    n, a = canonical(proof), canonical(review)
    # Replace only commitments for disposable jobs. The original must reject the fixture.
    body = full.replace(expected_native, n).replace(digest(expected_native), digest(n))
    body = body.replace(expected_review, a).replace(digest(expected_review), digest(a))
    def altered(**changes):
        s=canonical(dict(review,**changes))
        return body.replace(a,s).replace(digest(a),digest(s))
    def apply(sql):
        with p.driver.connect(**p.dsn) as conn,conn.cursor() as c:
            c.execute("SET ROLE rate_test_migrator")
            c.execute(sql)
    def reject(sql,message):
        with pytest.raises(p.driver.Error,match=message):
            apply(sql)
    previous=[r['batch'] for r in stopped_rows]
    prevpins=[r[k] for r in stopped_rows for k in ('pair','more')]
    frozen=_pilot_snapshot(p,previous,prevpins)
    assert len(frozen['jobs'])==len(frozen['selected'])==17
    assert sum(r['cost_microusd'] is None for r in frozen['receipts'])==3
    all_ids=[r['batch'] for r in rows]
    registered=_registrations(p,all_ids)
    old=_ledger_fingerprints(p)
    reject(full, "ledger, signed evidence or prior holds differ")
    bad='missing authority, full review or evidence'
    scope='ledger, signed evidence or prior holds differ'
    for k,val in [('unresolved',1),('disputed',1),('controls_passed',False),('canaries_reviewed',False),
                  ('authority_verified',False),('custody_verified',False),('budget_verified',False),
                  ('strict_retention_verified',False),('common_defect',True),('safety_fault',True),('duplicate',True),
                  ('previous_holds_verified',False),('mode_sha256',''),('blind_grades_sha256',''),
                  ('approved_codes',list(review['approved_codes'])[:6]),('exposure',True),
                  ('prospective_provider',20160001),('prospective_target',26208001)]:
        reject(altered(**{k:val}),bad)
    for field,(lo,hi) in {"disagreement_firms":(3,10),"agreement_firms":(3,10),"nano_change_firms":(2,10),
                           "net_positive_briefs":(1,20),"agreement_error_actions":(1,80)}.items():
        reject(altered(**{field:lo-1}),'information check failed')
        reject(altered(**{field:hi+1}),'information check failed')
    reject(altered(provider_total=1680001),'opening or prospective budget differs')
    reject(altered(target_total=2184001),'opening or prospective budget differs')
    for k in ('slots_sha256', 'signed_set_sha256', 'output_sha256', 'billing_sha256', 'prior_grants_sha256'):reject(altered(**{k:digest('wrong')}),scope)
    for code in review['routes']:
        for k,val in [('stopped',True),('valid',19),('mode_compliant',19),('verified_signatures',19),('priced',19),('reviewed',19)]:
            changed=dict(review['routes'])
            changed[code]=dict(changed[code],**{k:val})
            reject(altered(routes=changed),'needs seven complete mode-verified opening blocks')
    def drift(stmt):
        assert body.count('DO $release$')==1
        reject(body.replace('DO $release$',stmt+';\nDO $release$'),scope)
    drift(f"UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256='{stopped_rows[0]['pair']}'")
    drift(f"UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256='{rows[7]['more']}'")
    drift(f"UPDATE arena_ops.approved_scopes SET max_spend_microusd=1 WHERE scope_sha256='{rows[-1]['pair']}'")
    drift("UPDATE public.collection_vault_dispatches SET receipt=receipt-'signature' "
          f"WHERE job_id=(SELECT job_id FROM public.collection_jobs WHERE batch_id='{all_ids[0]}' AND slot=3)")
    drift(f"DELETE FROM public.collection_selected_slots WHERE batch_id='{all_ids[1]}' AND slot=4")
    drift(f"INSERT INTO public.collection_selected_slots(batch_id,slot,work_rank,draw_cap) VALUES('{all_ids[7]}',0,0,23000)")
    assert p.sql(grants,owner=True)==opened and old==_ledger_fingerprints(p)
    apply(body)
    held={r[k] for r in rows[7:] for k in ('pair','more')}
    expected={k:dict(value,enabled=True) if k in held else value for k,value in opened.items()}
    assert len(held)==168 and all(not opened[k]['enabled'] for k in held)
    assert sum(opened[k]['slot_count'] for k in held)==1680
    assert sum(opened[k]['max_spend_microusd'] for k in held)==20160000
    assert p.sql(grants,owner=True)==expected
    reject(body,scope)
    assert p.sql(grants,owner=True)==expected and old==_ledger_fingerprints(p)
    assert registered==_registrations(p,all_ids)
    assert frozen==_pilot_snapshot(p,previous,prevpins)


def _check_conflict_flash_stop(p, rows, windows, claim_eval, settle_eval, refuse_eval):
    """Only the optional Flash arm stops. Aging a refusal must not restore slot 8."""
    from lab_arena.collection_pool import POOL_TERMS_BY_RATE

    script = (Path(__file__).resolve().parents[2] / "scripts" /
              "1119-withdraw-stopped-conflict-flash.sql").read_text()
    flash = [row for row in rows[7:] if row["prefix"].startswith("CDF")]
    assert [r["prefix"] for r in flash] == [f"CDF{i:02d}" for i in range(1, 13)]
    first = flash[0]
    closed = {r["more"] for r in flash} | {r["pair"] for r in flash[1:]}
    assert len(closed) == 23 and first["pair"] not in closed
    batch = first["batch"]
    ids = [r["batch"] for r in rows]
    native = _registrations(p, ids)
    b = native[batch]["batch"]
    model, route = "mistralai/mistral-5-flash", "mistral/zdr"
    prioritize = "SELECT arena_ops.prioritize_registered_draws(%s,true)"

    def choose(key, n):
        selection = p.sql(prioritize, (windows[key],), owner=True)
        assert selection["action_counts"] == {"add": n} and selection["changed_count"] == n

    def issue(bid, slot):
        row = native[bid]["batch"]
        routes = native[bid]["roster"]["route_map"]
        job = claim_eval(bid, row["harness_commit"], row["scenario_ids"], row["models"],
                         row["budgets"], routes, row["models"][0])
        assert job and (job["slot"], job["attempt"]) == (slot, 1), slot
        return job

    choose(first["pair"], 2)
    for slot in range(6):
        if slot == 2:
            choose(first["more"], 18)
        settle_eval(issue(batch, slot), route, f"flash-ok-{slot}", roster=batch,
                    other_roster=ids[0], plain_refused=True)
    def shift(cur, hours):
        # The disposable pool has one free lease. Simulate elapsed time to
        # obtain the second refusal, restoring the original timestamps before
        # the withdrawal. Never change the governor or reservation ledger.
        cur.execute("SET LOCAL session_replication_role=replica")
        cur.execute("UPDATE public.collection_jobs SET created_at=created_at-make_interval(hours=>%s), "
                    "finished_at=finished_at-make_interval(hours=>%s) WHERE batch_id=%s AND slot<=6",
                    (hours, hours, batch))
        assert cur.rowcount == 7
        cur.execute("SET LOCAL session_replication_role=origin")

    refuse_eval(issue(batch, 6), route, "flash-refused-6", batch, 429, None)
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
        shift(cur, 25)
    job = issue(batch, 7)
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
        shift(cur, -25)
    refuse_eval(job, route, "flash-refused-7", batch, 429, None)
    assert state(p, batch, model)["eligible_slots"] == []
    # Concurrent progress on another route must not block this withdrawal.
    nano = next(r for r in rows if r["prefix"] == "CDN01")
    choose(nano["pair"], 2)
    settle_eval(issue(nano["batch"], 0), route, "nano-before", roster=nano["batch"],
                other_roster=batch, plain_refused=True)

    grants = "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s"
    draws = "SELECT jsonb_agg(to_jsonb(s) ORDER BY batch_id,slot) FROM collection_selected_slots s"
    backoff = "SELECT jsonb_agg(to_jsonb(t) ORDER BY to_jsonb(t)::text) FROM collection_route_backoff t"
    all_grants = p.sql(grants, owner=True)
    selected = p.sql(draws, owner=True)
    original_backoff = p.sql(backoff, owner=True)
    before = _ledger_fingerprints(p)
    assert all(all_grants[key]["enabled"] for key in closed)
    kept = [s for s in selected if s["batch_id"] != batch or s["slot"] not in range(8, 20)]
    assert len(kept) == len(selected) - 12

    def aged_claim(cur):
        # Shift only disposable jobs in this rolled-back probe, then run
        # the unchanged native governor with normal triggers and role.
        cur.execute("SET LOCAL session_replication_role=replica")
        cur.execute("UPDATE public.collection_jobs SET created_at=created_at-interval '25 hours', "
                    "finished_at=finished_at-interval '25 hours' WHERE batch_id=%s", (batch,))
        assert cur.rowcount == 8
        cur.execute("SET LOCAL session_replication_role=origin")
        cur.execute("SET LOCAL ROLE lab_arena_service")
        cur.execute("SELECT public.collection_governed_claim_v1(" + ",".join(["%s"] * 13) + ")",
                    (str(uuid4()), "sha256:" + "9" * 64, batch, "live", b["harness_commit"],
                     Json(b["scenario_ids"]), Json(b["models"]), Json(b["prices"]), Json(b["budgets"]),
                     POOL_TERMS_BY_RATE[12500][1], model, 205, Json({model: route})))
        return cur.fetchone()[0]

    with pytest.raises(p.driver.Error, match="issued jobs or selection drift"):
        with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
            assert aged_claim(cur)["slot"] == 8
            cur.execute("SET LOCAL ROLE rate_test_migrator")
            cur.execute(script)

    def drift(statement, reason):
        with pytest.raises(p.driver.Error, match=reason):
            with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
                cur.execute("SET LOCAL ROLE rate_test_migrator")
                cur.execute(script.replace("DO $withdraw$", statement + ";\nDO $withdraw$"))

    drift(f"UPDATE arena_ops.approved_scopes SET enabled=false WHERE scope_sha256='{flash[-1]['pair']}'",
          "grant or selection audit drift")
    drift("UPDATE arena_ops.approved_scopes SET max_spend_microusd=max_spend_microusd+1 "
          f"WHERE scope_sha256='{first['more']}'", "grant or selection audit drift")
    drift(f"DELETE FROM public.collection_selected_slots WHERE batch_id='{batch}' AND slot=19",
          "issued jobs or selection drift")
    drift(f"UPDATE public.collection_selected_slots SET draw_cap=5999 WHERE batch_id='{batch}' AND slot=8",
          "issued jobs or selection drift")
    error = f"WHERE job_id=(SELECT job_id FROM public.collection_jobs WHERE batch_id='{batch}' AND slot=7)"
    drift("UPDATE public.collection_vault_dispatches SET receipt=receipt-'signature' " + error, "signed deliveries")
    drift("UPDATE public.collection_vault_dispatches SET receipt=jsonb_set(receipt,'{document,response_status}',"
          "'400'::jsonb) " + error, "signed deliveries")
    assert p.sql(grants, owner=True) == all_grants and _ledger_fingerprints(p) == before

    for _ in range(2):
        install(p, 1119)
        assert p.sql(draws, owner=True) == kept
        assert p.sql(grants, owner=True) == {
            k: dict(v, enabled=False) if k in closed else v for k, v in all_grants.items()}
        after = _ledger_fingerprints(p)
        assert all(after[k] == value for k, value in before.items() if k != "selected")
        assert p.sql(backoff, owner=True) == original_backoff
        assert _registrations(p, ids) == native
    for key in closed:
        with pytest.raises(p.driver.Error, match="receipt is not approved"):
            p.sql(prioritize, (windows[key],), owner=True)
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
        assert aged_claim(cur) is None
        conn.rollback()
    settle_eval(issue(nano["batch"], 1), route, "nano-after", roster=nano["batch"],
                other_roster=batch, plain_refused=True)
    _check_conflict_primary_stop(p, rows, windows, choose, issue, settle_eval, refuse_eval)


def _check_conflict_primary_stop(p, rows, windows, choose, issue, settle_eval, refuse_eval):
    """A proved late price cannot revive the stopped primary Mini arm or any later wave."""
    from lab_arena.collection_pool import POOL_TERMS_BY_RATE

    script = (Path(__file__).resolve().parents[2] / "scripts" /
              "1120-withdraw-stopped-commercial-conflict.sql").read_text()
    ids = [r["batch"] for r in rows]
    native = _registrations(p, ids)
    primary = next(r for r in rows if r["prefix"] == "CQM03")
    batch = primary["batch"]
    b = native[batch]["batch"]
    model = b["models"][0]
    closed = {r[k] for r in rows[28:] if not r["prefix"].startswith("CDF") for k in ("pair", "more")}
    assert len(closed) == 108
    closed.add(primary["more"])
    rejected = {7, 8, 9, 12}

    def shift(cur, lo, hi, hours):
        # One free fixture lease. Simulate elapsed time only on disposable
        # Mini jobs and restore timestamps before testing the migration.
        cur.execute("SET LOCAL session_replication_role=replica")
        cur.execute("UPDATE public.collection_jobs SET created_at=created_at-make_interval(hours=>%s), "
                    "finished_at=finished_at-make_interval(hours=>%s) WHERE batch_id=%s AND slot BETWEEN %s AND %s",
                    (hours, hours, batch, lo, hi))
        assert cur.rowcount == hi-lo+1
        cur.execute("SET LOCAL session_replication_role=origin")

    # Flash is stopped. Nano's first two jobs already ran across the 1119 boundary.
    for row in rows[7:28]:
        prefix, bid = row["prefix"], row["batch"]
        if prefix.startswith("CDF"):
            continue
        route = next(iter(native[bid]["roster"]["route_map"].values()))
        for slot in range(2 if prefix == "CDN01" else 0, 13 if bid == batch else 20):
            if slot == 0:
                choose(row["pair"], 2)
            if slot == 2:
                choose(row["more"], 18)
            job = issue(bid, slot)
            label = f"primary-stop-{prefix}-{slot}"
            if bid == batch and slot in rejected:
                refuse_eval(job, route, label, bid, 429, None)
                with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
                    if slot == 12:
                        shift(cur, 0, 9, -25)
                    else:
                        shift(cur, 0 if slot == 7 else slot, slot, 25)
            else:
                settle_eval(job, route, label, roster=bid, other_roster=ids[0], plain_refused=True)

    assert state(p, batch, model)["reason"] == "unsettled_charge"
    grants = "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s"
    draws = "SELECT jsonb_agg(to_jsonb(s) ORDER BY batch_id,slot) FROM collection_selected_slots s"
    pins = [r[k] for r in rows for k in ("pair", "more")]
    all_grants = p.sql(grants, owner=True)
    selected = p.sql(draws, owner=True)
    kept = [s for s in selected if s["batch_id"] != batch or s["slot"] not in range(13, 20)]
    assert len(kept) == len(selected)-7 and sum(s["batch_id"] in ids for s in kept) == 501
    assert len(closed) == 109 and all(all_grants[key]["enabled"] for key in closed)
    assert sum(all_grants[key]["enabled"] for key in pins) == 159

    def accounting():
        return [p.sql(f"SELECT jsonb_agg(to_jsonb(t) ORDER BY to_jsonb(t)::text) FROM {table} t", owner=True)
                for table in ("collection_generation_settlements", "collection_key_cost_totals",
                              "collection_route_backoff")]

    before, bills = _ledger_fingerprints(p), accounting()
    original = p.sql(
        "SELECT jsonb_build_array(j.job_id,r.provider_id,r.response_hash) FROM collection_jobs j "
        "JOIN collection_call_receipts r USING(job_id) WHERE batch_id=%s AND slot=7 AND r.http_status=429 "
        "AND r.cost_microusd IS NULL", (batch,), owner=True)
    assert original

    def late_claim(cur):
        # Four aged unknowns still hold the route. One exact original price
        # leaves three. Test only inside the rollback transaction.
        shift(cur, 0, 12, 25)
        cur.execute("SET LOCAL ROLE lab_arena_owner")
        cur.execute("SELECT reason FROM public.collection_evaluation_release_v1(%s) WHERE model=%s", (batch, model))
        assert cur.fetchone()[0] == "unsettled_charge"
        cur.execute("SET LOCAL ROLE lab_arena_service")
        cur.execute("SELECT public.collection_settle_generation_v1(%s,'eval-0',%s,%s,%s,8)",
                    (*original, sha256(b"synthetic-original-lookup").hexdigest()))
        assert cur.fetchone()[0] == {"status": "settled", "cost_microusd": 8}
        cur.execute("SELECT public.collection_governed_claim_v1(" + ",".join(["%s"] * 13) + ")",
                    (str(uuid4()), "sha256:" + "9" * 64, batch, "live", b["harness_commit"],
                     Json(b["scenario_ids"]), Json(b["models"]), Json(b["prices"]), Json(b["budgets"]),
                     POOL_TERMS_BY_RATE[12500][1], model, 205, Json(native[batch]["roster"]["route_map"])))
        return cur.fetchone()[0]

    with pytest.raises(p.driver.Error, match="issued jobs or selected positions differ"):
        with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
            assert late_claim(cur)["slot"] == 13
            cur.execute("SET LOCAL ROLE rate_test_migrator")
            cur.execute(script)

    def drift(statement, reason):
        with pytest.raises(p.driver.Error, match=reason):
            with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
                cur.execute("SET LOCAL ROLE rate_test_migrator")
                # Match 1120's 91 roster rows before joining both approval
                # windows. The late claim and both installs use default plans.
                cur.execute("SET LOCAL join_collapse_limit = 1")
                cur.execute(script.replace("DO $withdraw$", statement + ";\nDO $withdraw$"))

    flash = next(r for r in rows if r["prefix"] == "CDF01")
    drift(f"UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256='{flash['more']}'",
          "prior Flash stop")
    drift(f"UPDATE arena_ops.approved_scopes SET enabled=false WHERE scope_sha256='{rows[-1]['pair']}'",
          "prior Flash stop")
    drift("UPDATE arena_ops.approved_scopes SET max_spend_microusd=max_spend_microusd+1 "
          f"WHERE scope_sha256='{primary['more']}'", "original conflict inventory differs")
    drift(f"DELETE FROM public.collection_selected_slots WHERE batch_id='{batch}' AND slot=19",
          "issued jobs or selected positions differ")
    drift(f"UPDATE public.collection_selected_slots SET draw_cap=2999 WHERE batch_id='{batch}' AND slot=13",
          "issued jobs or selected positions differ")
    drift(f"INSERT INTO public.collection_selected_slots(batch_id,slot,work_rank,draw_cap) "
          f"VALUES('{rows[-1]['batch']}',0,0,3000)", "issued jobs or selected positions differ")
    error = f"WHERE job_id=(SELECT job_id FROM public.collection_jobs WHERE batch_id='{batch}' AND slot=12)"
    drift("UPDATE public.collection_vault_dispatches SET receipt=receipt-'signature' " + error, "signed deliveries")
    drift("UPDATE public.collection_vault_dispatches SET receipt=jsonb_set(receipt,'{document,response_status}',"
          "'400'::jsonb) " + error, "signed deliveries")
    assert p.sql(grants, owner=True) == all_grants and _ledger_fingerprints(p) == before and accounting() == bills

    expected = {k: dict(v, enabled=False) if k in closed else v for k, v in all_grants.items()}
    assert sum(expected[key]["enabled"] for key in pins) == 50
    for _ in range(2):
        install(p, 1120)
        assert p.sql(draws, owner=True) == kept and p.sql(grants, owner=True) == expected
        after = _ledger_fingerprints(p)
        assert all(after[k] == value for k, value in before.items() if k != "selected")
        assert _registrations(p, ids) == native and accounting() == bills
    for key in closed:
        with pytest.raises(p.driver.Error, match="receipt is not approved"):
            p.sql("SELECT arena_ops.prioritize_registered_draws(%s,true)", (windows[key],), owner=True)
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
        assert late_claim(cur) is None
        conn.rollback()
    assert accounting() == bills and _ledger_fingerprints(p) == after


def _check_authority_pair(p, stopped_rows, claim_eval, settle_eval, *, promise=False):
    """New grants must leave the completed, failed and never-issued #570 draws intact."""
    from scripts.collection_queue_receipts import prepare

    source = "40e8681e53076046729e815cd0b0e1e9cb15c68c" if promise else "139c75b78ed622fdca4579c308819c18c6c3e694"
    name = "promise" if promise else "authority"
    title = "Promise proof (promise-proof-2026-12-24)" if promise else "Authority pair (authority-pair-2026-12-23)"
    file = "1125-register-promise-proof-opening.sql" if promise else "1121-register-authority-pair-opening.sql"
    script = (Path(__file__).resolve().parents[2] / "scripts" / file).read_text()
    rows = _read_rows(script, "$pins$")
    tags = ("YDG", "YDN", "YDD") if promise else ("ZDG", "ZDN", "ZDD")
    assert [r["prefix"] for r in rows] == [f"{tag}{n:02d}" for n in range(13) for tag in tags]
    terms = {
        "G": ("meta/muse-glimmer-1.5", "deepinfra/fp4", 23000),
        "N": ("mistralai/mistral-5-nano", "mistral/zdr", 3000),
        "D": ("deepseek/deepseek-v4.1-flash-1214", "parasail/fp8", 23000),
    }
    previous_ids = [r["batch"] for r in stopped_rows]
    previous_pins = [r[key] for r in stopped_rows for key in ("pair", "more")]
    batches = [r["batch"] for r in rows]
    pins = [r[key] for r in rows for key in ("pair", "more")]
    assert len(set(batches)) == 39 and set(batches).isdisjoint(previous_ids)
    assert len(set(pins)) == 78 and set(pins).isdisjoint(previous_pins)
    prior = _pilot_snapshot(p, previous_ids, previous_pins)
    assert len(prior["selected"]) == len(prior["jobs"]) == (60 if promise else 501)
    assert sum(b["cost_microusd"] is None for b in prior["receipts"]) == (0 if promise else 6)
    grants = "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s"
    before = p.sql(grants, owner=True)
    ledger = _ledger_fingerprints(p)

    def install_candidate(body):
        with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
            cur.execute("SET ROLE rate_test_migrator")
            cur.execute(body)

    def drift(stmt, expected):
        with pytest.raises(p.driver.Error, match=expected):
            install_candidate(script.replace("DO $register$", stmt + ";\nDO $register$"))

    if promise:
        drift(f"UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256='{previous_pins[-1]}'",
              "prior registration")
    else:
        stopped = "requires the prior conflict stops"
        for prefix in ("CDF01", "CQM03", "CQM12"):
            row = next(r for r in stopped_rows if r["prefix"] == prefix)
            drift(f"UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256='{row['more']}'", stopped)
        drift("INSERT INTO public.collection_selected_slots(batch_id,slot,work_rank,draw_cap) "
              f"VALUES('{previous_ids[27]}',13,0,3000)", stopped)
        drift(f"DELETE FROM public.collection_selected_slots WHERE batch_id='{previous_ids[27]}' AND slot=12", stopped)
        drift("UPDATE arena_ops.approved_scopes SET max_spend_microusd=max_spend_microusd+1 "
              f"WHERE scope_sha256='{stopped_rows[0]['pair']}'", stopped)
    with pytest.raises(p.driver.Error, match="binding payload differs"):
        install_candidate(script.replace(pins[0], "0"*64, 1))
    assert p.sql(grants, owner=True) == before and _ledger_fingerprints(p) == ledger
    release = "SELECT pg_get_functiondef('public.collection_evaluation_release_v1(text)'::regprocedure)"
    old_release = p.sql(release, owner=True)
    dispatch = ("SELECT jsonb_agg(to_jsonb(s) ORDER BY s.oid) FROM pg_proc s "
                "WHERE s.proname IN ('collection_dispatch_vault_reservation_v1',"
                "'collection_evaluation_canary_complete_v1','collection_queue_pending_v1',"
                "'collection_billing_subject_v1','collection_settle_unbilled_refusal_v1',"
                "'collection_consume_evaluation_request_v2')")
    immutable = p.sql(dispatch, owner=True)
    assert len(immutable) >= 6
    # Interruption between registration and release must leave all 78 held.
    with pytest.raises(p.driver.Error, match="opening drift"):
        install_candidate(script.replace("DO $release$", "UPDATE arena_ops.approved_scopes SET enabled=true "
                          f"WHERE scope_sha256='{pins[-1]}';\nDO $release$"))
    frozen = p.sql(grants, owner=True)
    assert all(frozen[k] == v for k, v in before.items()) and all(not frozen[k]["enabled"] for k in pins)
    assert _ledger_fingerprints(p) == ledger
    install_candidate(script)
    opened = p.sql(grants, owner=True)
    assert len(opened) == len(before) + 78 and all(opened[k] == v for k, v in before.items())
    assert p.sql(release, owner=True).replace("".join(f",'{bid}'" for bid in batches), "") == old_release
    assert p.sql(dispatch, owner=True) == immutable
    native = _registrations(p, batches)
    assert len(native) == 39
    windows = {}
    for i, row in enumerate(rows):
        prefix, batch = row["prefix"], row["batch"]
        model, route, cap = terms[prefix[2]]
        b, e = native[batch]["batch"], native[batch]["roster"]
        assert b["harness_commit"] == source
        assert b["scenario_ids"] == [f"{prefix}-s{n+1}" for n in range(20)]
        assert b["models"] == [model] * 20 and b["prices"] == {model: 0}
        assert b["budgets"] == e["slot_caps"] == {model: cap}
        assert e["route_map"] == {model: route} and e["canary_slots"] == [0, 1]
        for part, (key, start, stop) in enumerate((("pair", 0, 2), ("more", 2, 20)), 1):
            doc, summary = prepare(
                f"base-skills-{name}-{prefix.lower()}-{start}-{stop}",
                [[batch, s, f"{prefix}-s{s+1}", model, 1, cap] for s in range(start, stop)],
            )
            pin = row[key]
            assert pin == summary["scope_sha256"] and pin not in before and pin not in windows
            windows[pin] = json.dumps(doc, sort_keys=True, indent=2) + "\n"
            approval = opened[pin]
            assert approval["purpose"] == (
                f"{title} {prefix} {batch[5:17]} window {part}")
            assert approval["slot_count"] == stop - start
            assert approval["max_spend_microusd"] == (stop - start) * cap
            assert approval["enabled"] is (i < 3)
    assert sum(opened[k]["max_spend_microusd"] for k in pins if opened[k]["enabled"]) == 980_000
    assert sum(opened[k]["max_spend_microusd"] for k in pins) == 12_740_000
    assert sum(20 * ((13 * terms[tag[2]][2] + 9) // 10) for tag in tags) * 13 == 16_562_000

    install_candidate(script)
    drift(f"UPDATE arena_ops.approved_scopes SET enabled=false WHERE scope_sha256='{rows[0]['more']}'",
          "scope conflict")
    drift(f"UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256='{rows[3]['pair']}'",
          "scope conflict")
    drift("UPDATE arena_ops.approved_scopes SET max_spend_microusd=max_spend_microusd+1 "
          f"WHERE scope_sha256='{rows[-1]['more']}'", "scope conflict")
    assert p.sql(grants, owner=True) == opened and _registrations(p, batches) == native
    assert _ledger_fingerprints(p) == ledger
    prioritize = "SELECT arena_ops.prioritize_registered_draws(%s,true)"
    for pin in pins[6:]:
        with pytest.raises(p.driver.Error, match="receipt is not approved"):
            p.sql(prioritize, (windows[pin],), owner=True)

    # Three separate two-slot canaries, then three separate eighteen-slot grants.
    for part, start, stop in (("pair", 0, 2), ("more", 2, 20)):
        for i, row in enumerate(rows[:3]):
            bid, prefix = row["batch"], row["prefix"]
            model, route, cap = terms[prefix[2]]
            if start:
                assert p.sql("SELECT collection_evaluation_canary_complete_v1(%s)", (bid,), owner=True)
            assert state(p, bid, model)["eligible_slots"] == []
            added = p.sql(prioritize, (windows[row[part]],), owner=True)
            assert added["action_counts"] == {"add": stop-start}
            assert state(p, bid, model)["eligible_slots"] == list(range(start, stop))
            b = native[bid]["batch"]
            denied = claim_eval(bid, b["harness_commit"], b["scenario_ids"], b["models"], b["budgets"],
                                {model: route}, terms[tags[(i+1) % 3][2]][0])
            assert denied == {"error": "invalid_ranked_measurement"}
            assert state(p, bid, model)["eligible_slots"] == list(range(start, stop))
            for slot in range(start, stop):
                job = claim_eval(bid, b["harness_commit"], b["scenario_ids"], b["models"],
                                 b["budgets"], {model: route}, model)
                assert (job["slot"], job["attempt"], job["budget_microusd"]) == (slot, 1, cap)
                assert job["reward_rate_bps"] == 13000
                settle_eval(job, route, f"{name}-{prefix}-{slot}", roster=bid,
                            other_roster=batches[(i+1) % 3], plain_refused=True)
        assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id=ANY(%s)",
                     (batches,), owner=True) == 3 * stop
    assert p.sql(
        "SELECT jsonb_build_array(count(*),count(DISTINCT (batch_id,slot)),sum(price_microusd),"
        "bool_and(batch_id=ANY(%s) AND status='accepted' AND "
        "public.collection_verified_generator_bill_v1(job_id)=jsonb_build_object('calls',1,'cost_microusd',40))) "
        "FROM public.collection_jobs WHERE batch_id=ANY(%s)", (batches[:3], batches), owner=True,
    ) == [60, 60, 3120, True]
    with pytest.raises(p.driver.Error, match="inventory or prior activity differs"):
        install_candidate(script)
    assert p.sql(grants, owner=True) == opened
    assert _pilot_snapshot(p, previous_ids, previous_pins) == prior
    assert p.sql(dispatch, owner=True) == immutable
    return rows


def _check_factory_wording_registration(p, claim_eval, settle_eval, *, advocacy=False):
    """Register only the four reviewed Mini wording rosters and their eight windows."""
    from scripts import arena_rds_migration
    from scripts.collection_queue_receipts import prepare

    if not advocacy:
        for version in (883, 884, 887, 981, 1122):
            install(p, version)

    root = Path(__file__).resolve().parents[2]
    card = "mini-advocacy-source-2026-12-24" if advocacy else "mini-factory-wording-2026-12-23"
    migration = (root / "scripts" / (arena_rds_migration.ADVOCACY if advocacy else arena_rds_migration.WORDING)).read_text()
    review_hash = arena_rds_migration.ADVOCACY_REVIEW if advocacy else arena_rds_migration.WORDING_REVIEW
    study = "670" if advocacy else "633"
    assert migration.count(review_hash) == 1

    model = "thinkingmachines/inkling-2-mini"
    route = "primeintellect/flex"
    rows = []
    receipts = {}
    batches = []
    for number in (range(13, 17) if advocacy else range(9, 13)):
        prefix = f"MF{number}"
        batch = "pool-" + sha256(f"factory-wording-{number}".encode()).hexdigest()
        batches.append(batch)
        row = dict(prefix=prefix, batch=batch, model=model, route=route, repeat=1)
        for name, start, stop in (("canary", 0, 2), ("held", 2, 10)):
            receipt, summary = prepare(
                f"base-skills-mini-fragment-{number}-a135-{start}-{stop}",
                [[batch, slot, f"{prefix}-s{slot + 1}", model, 1, 1000]
                 for slot in range(start, stop)],
            )
            pin = summary["scope_sha256"]
            assert pin not in receipts
            receipts[pin] = json.dumps(receipt, sort_keys=True, indent=2) + "\n"
            row[name] = dict(scope_sha256=pin, slot_count=stop-start,
                             max_spend_microusd=(stop-start)*1000,
                             start=start, stop=stop)
        rows.append(row)

    review = dict(card=card, status="review_only", batches=rows)
    review_bytes = json.dumps(review, sort_keys=True, separators=(",", ":")).encode("utf-8")
    test_sql = migration.replace(review_hash, sha256(review_bytes).hexdigest(), 1)

    def apply_review(raw, sql=test_sql):
        with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
            cur.execute("SET ROLE rate_test_migrator")
            arena_rds_migration._stage_receipts(cur, (raw,), wording=True)
            cur.execute(sql)

    grants_sql = "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s"
    grants_before = p.sql(grants_sql, owner=True)
    ledger_before = _ledger_fingerprints(p)
    assert not _registrations(p, batches)

    # A changed reviewed pin must fail the fixed review digest before any DDL commits.
    bad_review = json.loads(review_bytes)
    bad_review["batches"][0]["canary"]["scope_sha256"] = "0" * 64
    bad_bytes = json.dumps(bad_review, sort_keys=True, separators=(",", ":")).encode("utf-8")
    with pytest.raises(p.driver.Error, match=study + " review digest mismatch"):
        apply_review(bad_bytes)
    assert p.sql(grants_sql, owner=True) == grants_before
    assert not _registrations(p, batches) and _ledger_fingerprints(p) == ledger_before

    apply_review(review_bytes)
    opened = p.sql(grants_sql, owner=True)
    native = _registrations(p, batches)
    assert len(opened) == len(grants_before) + 8
    assert all(opened[key] == value for key, value in grants_before.items())
    assert len(native) == 4
    assert sum(opened[pin]["max_spend_microusd"] for pin in receipts) == 40_000
    for row in rows:
        batch, prefix = row["batch"], row["prefix"]
        b, roster = native[batch]["batch"], native[batch]["roster"]
        assert b["harness_commit"] == "220a85a11c8417f822994b8a8262d6d72b2f4742"
        assert b["experiment_terms_hash"] == "sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1"
        assert b["scenario_ids"] == [f"{prefix}-s{slot}" for slot in range(1, 11)]
        assert b["models"] == [model] * 10 and b["prices"] == {model: 0}
        assert b["budgets"] == roster["slot_caps"] == {model: 1000}
        assert roster["route_map"] == {model: route} and roster["canary_slots"] == [0, 1]
        for name in ("canary", "held"):
            pin = row[name]["scope_sha256"]
            grant = opened[pin]
            assert grant["purpose"].startswith(f"factory: {card} ")
            assert grant["slot_count"] == row[name]["slot_count"]
            assert grant["max_spend_microusd"] == row[name]["max_spend_microusd"]
            assert grant["enabled"] is (name == "canary")

    # Reapplying before any draw is a no-op for both native registrations and grants.
    apply_review(review_bytes)
    assert p.sql(grants_sql, owner=True) == opened
    assert _registrations(p, batches) == native
    assert _ledger_fingerprints(p) == ledger_before

    def operator(raw, apply=True):
        with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
            cur.execute("SET LOCAL ROLE arena_queue_priority")
            cur.execute("SELECT arena_ops.prioritize_registered_draws(%s,%s)", (raw, apply))
            return cur.fetchone()[0]

    for row in rows:
        for name in ("canary", "held"):
            pin = row[name]["scope_sha256"]
            raw = receipts[pin]
            if name == "held":
                with pytest.raises(p.driver.Error, match="receipt is not approved"):
                    operator(raw)
                continue
            result = operator(raw)
            assert result["scope_sha256"] == pin
            assert result["changed_count"] == 2 and result["action_counts"] == {"add": 2}
            assert p.sql("SELECT jsonb_agg(jsonb_build_array(slot,work_rank,draw_cap) ORDER BY slot) "
                         "FROM public.collection_selected_slots WHERE batch_id=%s", (row["batch"],), owner=True) \
                == [[0, 3, 1000], [1, 3, 1000]]
            assert state(p, row["batch"], model)["eligible_slots"] == [0, 1]
            replay = operator(raw)
            assert replay["changed_count"] == 0 and replay["action_counts"] == {"already_selected": 2}
            assert p.sql("SELECT jsonb_agg(jsonb_build_array(slot,work_rank,draw_cap) ORDER BY slot) "
                         "FROM public.collection_selected_slots WHERE batch_id=%s", (row["batch"],), owner=True) \
                == [[0, 3, 1000], [1, 3, 1000]]

    assert p.sql("SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(%s)",
                 (batches,), owner=True) == 8
    assert all(state(p, row["batch"], model)["eligible_slots"] == [0, 1] for row in rows)
    with pytest.raises(p.driver.Error, match=study + " inventory or prior activity differs"):
        apply_review(review_bytes)
    assert p.sql(grants_sql, owner=True) == opened
    assert _registrations(p, batches) == native
    assert p.sql("SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(%s)",
                 (batches,), owner=True) == 8

    # The first check leaves only larger foreground reservations.
    if not advocacy:
        # The fixture still has 1,000 micro-USD foreground draws. An equal-cost
        # rank-three slot must wait even when the ordinary grant is funded.
        b = native[batches[0]]["batch"]
        assert claim_eval(batches[0], b["harness_commit"], b["scenario_ids"], b["models"],
                          b["budgets"], {model: route}, model) is None
        # In the disposable fixture leave only the outstanding higher-cost jobs
        # ahead of these slots and enroll one smaller spare grant.
        from tests.lab_arena.collection_rate_independent_pg_test import VARIABLE
        from tests.lab_arena.collection_provider_credit_pg_test import proof

        grant = list(p.enrollment(21, 1, 10_000, alter={"terms_sha256": VARIABLE}))
        grant[6] = Json(dict(grant[6].adapted, ciphertext_b64="lov1.ranked-evaluation-fixture",
                             provider_credit=proof("mini-wording", 10_000)))
        assert p.rpc("register", *grant)["status"] == "enrolled"
        p.sql("DELETE FROM public.collection_selected_slots s WHERE s.work_rank<3 "
              "AND coalesce(s.draw_cap,1)<=10000 AND NOT EXISTS ("
              "SELECT FROM public.collection_jobs j WHERE (j.batch_id,j.slot)=(s.batch_id,s.slot))", owner=True)
    # Exercise the same governed claim, Mini dispatch and billing path as the
    # preceding releases. Even after successful settlement no tail may run.
    for i, batch in enumerate(batches):
        b = native[batch]["batch"]
        for slot in range(2):
            job = claim_eval(batch, b["harness_commit"], b["scenario_ids"], b["models"],
                             b["budgets"], {model: route}, model)
            assert (job["slot"], job["attempt"], job["budget_microusd"]) == (slot, 1, 1000)
            assert job["reward_rate_bps"] == 13000
            settle_eval(job, route, f"wording-{study}-{i}-{slot}", roster=batch,
                        other_roster=batches[(i + 1) % 4], plain_refused=True)
        assert p.sql("SELECT collection_evaluation_canary_complete_v1(%s)", (batch,), owner=True)
        assert state(p, batch, model)["eligible_slots"] == []
        with pytest.raises(p.driver.Error, match="receipt is not approved"):
            operator(receipts[rows[i]["held"]["scope_sha256"]])
    assert p.sql(grants_sql, owner=True) == opened

def _check_email_revision_registration(p, claim_eval, settle_eval):
    """750 starts with two slots per model. Even clean canaries do not authorize tails."""
    from scripts import arena_rds_migration as runner
    from scripts.collection_queue_receipts import prepare

    root = Path(__file__).resolve().parents[2]
    migration = (root / "scripts" / runner.EMAIL_REVISION).read_text()
    assert migration.count(runner.EMAIL_REVISION_REVIEW) == 1
    arms = (("G", "meta/muse-glimmer-1.5", "deepinfra/fp4", 13250),
            ("M", "thinkingmachines/inkling-2-mini", "primeintellect/flex", 1750))
    batches, receipts = [], {}
    for wave in range(10):
        for label, model, route, cap in arms:
            prefix = f"E{label}{wave:02d}"
            batch = "pool-" + sha256(("fixture-" + prefix).encode()).hexdigest()
            row = dict(batch=batch, prefix=prefix, model=model, route=route, repeat=1)
            for part,start,stop in (("canary",0,2),("held",2,20)):
                obj, meta = prepare(f"base-skills-mail-{prefix.lower()}-{start}-{stop}",
                    [[batch,i,f"{prefix}-s{i+1}",model,1,cap] for i in range(start,stop)])
                receipts[prefix,part] = json.dumps(obj,sort_keys=True,indent=2)+"\n"
                row[part] = dict(meta,start=start,stop=stop)
            batches.append(row)
    raw = json.dumps(dict(card="email-regeneration-2026-12-24",status="review_only",batches=batches),
                     sort_keys=True,separators=(",",":")).encode()
    candidate = migration.replace(runner.EMAIL_REVISION_REVIEW,sha256(raw).hexdigest())

    def apply(data):
        with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
            cur.execute("SET ROLE rate_test_migrator")
            runner._stage_receipts(cur,(data,),wording=True)
            cur.execute(candidate)

    def operator(key):
        with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
            cur.execute("SET LOCAL ROLE arena_queue_priority")
            cur.execute("SELECT arena_ops.prioritize_registered_draws(%s,true)",(receipts[key],))
            return cur.fetchone()[0]

    sql = "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s"
    prior = p.sql(sql,owner=True)
    ledger = _ledger_fingerprints(p)
    ids = [r["batch"] for r in batches]
    with pytest.raises(p.driver.Error, match="750 review digest mismatch"):
        apply(raw+b" ")
    assert not _registrations(p,ids) and p.sql(sql,owner=True)==prior
    apply(raw)
    granted = p.sql(sql,owner=True)
    assert len(granted)==len(prior)+40 and all(granted[k]==v for k,v in prior.items())
    actual = _registrations(p,ids)
    for i,r in enumerate(batches):
        registered = actual[r["batch"]]
        assert registered["roster"]["route_map"]=={r["model"]:r["route"]}
        assert registered["roster"]["canary_slots"]==[0,1]
        assert registered["batch"]["budgets"]=={r["model"]:arms[i%2][-1]}
        for part in ("canary","held"):
            assert granted[r[part]["scope_sha256"]]["enabled"] is (part=="canary" and i<2)
    apply(raw)
    assert p.sql(sql,owner=True)==granted and _ledger_fingerprints(p)==ledger
    for key in (("EG00","held"), ("EM00","held"),("EG01","canary"), ("EM09","canary")):
        with pytest.raises(p.driver.Error,match="receipt is not approved"):
            operator(key)
    for i,r in enumerate(batches[:2]):
        bid,route,model=r["batch"],r["route"],r["model"]
        assert operator((r["prefix"],"canary"))["changed_count"]==2
        assert state(p,bid,model)["eligible_slots"]==[0,1]
        b=actual[bid]["batch"]
        for slot in range(2):
            job=claim_eval(bid,b["harness_commit"],b["scenario_ids"],b["models"],
                           b["budgets"],{model:route},model)
            assert (job["slot"],job["attempt"],job["budget_microusd"])==(slot,1,arms[i][-1])
            assert job["reward_rate_bps"]==13000
            settle_eval(job,route,f"mail-{i}-{slot}",roster=bid,other_roster=ids[1-i],plain_refused=True)
        assert state(p,bid,model)["eligible_slots"]==[]
        with pytest.raises(p.driver.Error,match="receipt is not approved"):
            operator((r["prefix"],"held"))
    with pytest.raises(p.driver.Error,match="750 inventory or prior activity differs"):
        apply(raw)
    assert p.sql(sql,owner=True)==granted

    _check_email_opening(p, batches, sql, operator)


def _check_email_opening(p, batches, grants, operator):
    import re

    release = (Path(__file__).resolve().parents[2] / "scripts/1132-approve-email-opening-remainders.sql").read_text()
    before = p.sql(grants, owner=True)
    ledger = _ledger_fingerprints(p)

    def migrate(body):
        with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
            cur.execute("SET ROLE rate_test_migrator")
            cur.execute(body)

    with pytest.raises(p.driver.Error, match="roster or scope differs"):
        migrate(release)
    # Only substitute the two offline fixture batches and the signed bills
    # created above. The production commitments must not accept the fixtures.
    keys = re.findall(r"'(pool-[0-9a-f]{64}|[0-9a-f]{64})'", release)
    assert len(keys) == len(set(keys)) == 8
    held = set()
    for i, batch in enumerate(batches[:2]):
        bid, first, more, signed = keys[4*i:4*i+4]
        assert batch["prefix"] in ("EG00", "EM00")
        a, b = batch["canary"]["scope_sha256"], batch["held"]["scope_sha256"]
        held.add(b)
        receipts = p.sql(
            "SELECT jsonb_agg(jsonb_build_array(d.receipt::text,r.cost_microusd,j.price_microusd) ORDER BY j.slot) "
            "FROM collection_jobs j JOIN collection_vault_dispatches d USING(job_id) "
            "JOIN collection_call_receipts r USING(job_id,request_id) WHERE j.batch_id=%s",
            (batch["batch"],), owner=True)
        assert len(receipts) == 2 and all((v[1], v[2]) == (40, 52) for v in receipts)
        receipt_set = sha256(",".join(sha256(v[0].encode()).hexdigest() for v in receipts).encode()).hexdigest()
        release = release.replace(bid, batch["batch"]).replace(first, a).replace(more, b)
        release, count = re.subn(f"'{signed}', [0-9]+, [0-9]+", f"'{receipt_set}', 80, 104", release)
        assert count == 1

    # The second model fails after the first has been checked. Neither can open alone.
    with pytest.raises(p.driver.Error, match="signed evidence, bill or target differs"):
        migrate(release.replace(receipt_set, "0" * 64))
    assert p.sql(grants, owner=True) == before
    migrate(release)
    migrate(release)
    assert p.sql(grants, owner=True) == {k: dict(v, enabled=True) if k in held else v for k, v in before.items()}
    assert _ledger_fingerprints(p) == ledger
    for batch in batches[:2]:
        assert state(p, batch["batch"], batch["model"])["eligible_slots"] == []
        assert operator((batch["prefix"], "held"))["changed_count"] == 18
        assert state(p, batch["batch"], batch["model"])["eligible_slots"] == list(range(2, 20))
    with pytest.raises(p.driver.Error, match="receipt is not approved"):
        operator(("EG01", "canary"))
    with pytest.raises(p.driver.Error, match="750 requires only the original opening"):
        migrate(release)


def _check_sales_policy_registration(p, claim_eval, settle_eval, *, source_check=False, withheld=False):
    from dataclasses import asdict
    import re
    from lab_arena import collection_base_skills as skills
    from scripts import arena_rds_migration as migrations
    from scripts.collection_queue_receipts import prepare

    root = Path(__file__).resolve().parents[2]
    filename = migrations.SALES_SOURCE if source_check else migrations.SALES_POLICY
    assert not (source_check and withheld)
    if withheld:
        filename = migrations.WITHHELD
    cap = 5200 if withheld else 5000
    migration = (root / "scripts" / filename).read_text()
    digest = migrations.SALES_SOURCE_REVIEW if source_check else migrations.SALES_POLICY_REVIEW
    if withheld:
        digest = migrations.WITHHELD_REVIEW
    assert migration.count(digest) == 1
    source = re.search(r"source_commit constant text := '([0-9a-f]{40})'", migration)[1]
    model, route = "thinkingmachines/inkling-2-mini", "primeintellect/flex"
    if source_check or withheld:
        roster, = skills.WITHHELD_ROSTERS if withheld else skills.SALES_SOURCE_ROSTERS
        assert roster.SOURCE == source
        prefix, batch, label = roster.prefix, roster.batch_id(), roster.ID
    else:
        prefix, label = "MSP1", "base-skills-mini-sales-policy-1-a135"
        batch = "pool-" + sha256(b"sales-policy-fixture").hexdigest()
    row = dict(batch=batch, prefix=prefix, model=model, route=route, repeat=1)
    receipts, scopes = {}, []
    for name, start, stop in (("canary", 0, 2), ("held", 2, 10)):
        receipt, summary = prepare(
            f"{label}-{start}-{stop}",
            [[batch, slot, f"{prefix}-s{slot+1}", model, 1, cap] for slot in range(start, stop)],
        )
        pin = summary["scope_sha256"]
        receipts[pin] = json.dumps(receipt, sort_keys=True, indent=2) + "\n"
        row[name] = dict(scope_sha256=pin, start=start, stop=stop, slot_count=stop-start,
                         max_spend_microusd=(stop-start)*cap)
        scopes.append(dict(scope_sha256=pin, start=start, stop=stop, selected_slots=stop-start,
                           selected_cap_microusd=(stop-start)*cap))
    if source_check:
        review = dict(card="mini-sales-source-check-2026-12-24", inputs="7fc4fff5da6eafbcb4a4d9bf137f8786df60e85e3026161a43605a2f35008ac9", worker=source,
                      status="review_only", pins=asdict(roster), scopes=scopes)
    elif withheld:
        review = dict(card="base-skill-withheld-facts-2026-12-19", status="review_only", batches=[row])
    else:
        review = dict(card="mini-sales-policy-split-2026-12-24", status="review_only", batches=[row])
    raw = json.dumps(review, sort_keys=True, separators=(",", ":")).encode()
    # The original 700 fixture uses a fictional unregistered batch. For
    # 746 and 135 exercise the actual commitment, with synthetic job results only.
    if source_check or withheld:
        assert sha256(raw).hexdigest() == digest
    sql = migration if source_check or withheld else migration.replace(digest, sha256(raw).hexdigest(), 1)

    def apply(data, *, script=sql):
        with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
            cur.execute("SET ROLE rate_test_migrator")
            migrations._stage_receipts(cur, (data,), wording=True)
            cur.execute(script)

    grants = "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s"
    before = p.sql(grants, owner=True)
    ledger = _ledger_fingerprints(p)
    if source_check:
        prior_hold = ("UPDATE arena_ops.approved_scopes SET enabled=true "
                      "WHERE purpose='factory: mini-sales-policy-split-2026-12-24 MSP1 held';")
        with pytest.raises(p.driver.Error, match="746 missing predecessor inventory"):
            apply(raw, script=sql.replace("DO $register$", prior_hold + "\nDO $register$"))
        with pytest.raises(p.driver.Error, match="746 opening drift"):
            apply(raw, script=sql.replace("DO $release$", prior_hold + "\nDO $release$"))
        disabled = p.sql(grants, owner=True)
        assert all(disabled[k] == v for k, v in before.items())
        assert len(disabled) == len(before) + 2 and all(not disabled[k]["enabled"] for k in receipts)
        assert _ledger_fingerprints(p) == ledger
    card_number = 135 if withheld else (746 if source_check else 700)
    with pytest.raises(p.driver.Error, match=f"{card_number} review digest mismatch"):
        apply(raw + b" ")
    assert p.sql(grants, owner=True) == (disabled if source_check else before)
    assert bool(_registrations(p, [batch])) is source_check
    assert _ledger_fingerprints(p) == ledger
    apply(raw)
    after = p.sql(grants, owner=True)
    assert len(after) == len(before) + 2
    assert all(after[k] == v for k, v in before.items())
    native = _registrations(p, [batch])[batch]
    b, roster = native["batch"], native["roster"]
    assert b["harness_commit"] == source
    assert b["scenario_ids"] == [f"{prefix}-s{i}" for i in range(1, 11)]
    assert b["budgets"] == roster["slot_caps"] == {model: cap}
    assert roster["route_map"] == {model: route} and roster["canary_slots"] == [0, 1]
    assert after[row["canary"]["scope_sha256"]]["enabled"]
    assert not after[row["held"]["scope_sha256"]]["enabled"]
    apply(raw)
    assert p.sql(grants, owner=True) == after and _ledger_fingerprints(p) == ledger
    def operator(data):
        with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
            cur.execute("SET LOCAL ROLE arena_queue_priority")
            cur.execute("SELECT arena_ops.prioritize_registered_draws(%s,true)", (data,))
            return cur.fetchone()[0]
    with pytest.raises(p.driver.Error, match="receipt is not approved"):
        operator(receipts[row["held"]["scope_sha256"]])
    assert operator(receipts[row["canary"]["scope_sha256"]])["changed_count"] == 2
    assert state(p, batch, model)["eligible_slots"] == [0, 1]
    # 1122 reserves rank 3 for Factory sources. The withheld-facts audit
    # is an ordinary evaluation with its own purpose and slot ceiling.
    rank = 0 if withheld else 3
    assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id=%s AND work_rank=%s "
                 "AND slot IN (0,1) AND draw_cap=%s", (batch, rank, cap), owner=True) == 2
    for slot in range(2):
        job = claim_eval(batch, b["harness_commit"], b["scenario_ids"], b["models"],
                         b["budgets"], {model: route}, model)
        assert (job["slot"], job["attempt"], job["budget_microusd"]) == (slot, 1, cap)
        settle_eval(job, route, f"sales-policy-{prefix}-{slot}", roster=batch,
                    other_roster="unrelated", plain_refused=True)
    assert state(p, batch, model)["eligible_slots"] == []
    with pytest.raises(p.driver.Error, match="inventory or prior activity differs"):
        apply(raw)
    with pytest.raises(p.driver.Error, match="receipt is not approved"):
        operator(receipts[row["held"]["scope_sha256"]])
    assert p.sql(grants, owner=True) == after

    if withheld:
        _check_withheld_remainder(p, batch, model, receipts[row["held"]["scope_sha256"]], operator)


def _check_withheld_remainder(p, batch, model, receipt, operator):
    import re

    sql = (Path(__file__).resolve().parents[2] / "scripts/1131-approve-withheld-pilot-remainder.sql").read_text()
    grants = "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s"
    original = p.sql(grants, owner=True)
    ledger = _ledger_fingerprints(p)
    pin = sha256(receipt.encode()).hexdigest()

    def migrate(body):
        with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
            cur.execute("SET ROLE rate_test_migrator")
            cur.execute(body)

    # Replace only the private opening evidence with the disposable PG receipts.
    with pytest.raises(p.driver.Error, match="signed evidence, bill or target differs"):
        migrate(sql)
    rows = p.sql(
        "SELECT jsonb_agg(jsonb_build_array(d.receipt::text,r.cost_microusd,j.price_microusd) ORDER BY j.slot) "
        "FROM collection_jobs j JOIN collection_vault_dispatches d USING(job_id) "
        "JOIN collection_call_receipts r USING(job_id,request_id) WHERE j.batch_id=%s", (batch,), owner=True)
    assert len(rows) == 2 and all((cost, price) == (40, 52) for _, cost, price in rows)
    signed = sha256(",".join(sha256(r[0].encode()).hexdigest() for r in rows).encode()).hexdigest()
    local, n = re.subn(r"signed_set_sha256 constant text := '[0-9a-f]{64}'",
                       f"signed_set_sha256 constant text := '{signed}'", sql)
    assert n == 1
    local = local.replace("integer := 827;", "integer := 80;").replace("integer := 1076;", "integer := 104;")
    for bad in (local.replace("integer := 104;", "integer := 103;"),
                local.replace("integer := 80;", "integer := 81;")):
        with pytest.raises(p.driver.Error, match="signed evidence, bill or target differs"):
            migrate(bad)
    assert p.sql(grants, owner=True) == original
    migrate(local)
    migrate(local)
    assert p.sql(grants, owner=True) == {**original, pin: dict(original[pin], enabled=True)}
    assert _ledger_fingerprints(p) == ledger
    assert state(p, batch, model)["eligible_slots"] == []
    assert operator(receipt)["changed_count"] == 8
    assert state(p, batch, model)["eligible_slots"] == list(range(2, 10))
    with pytest.raises(p.driver.Error, match="135 requires only the original opening"):
        migrate(local)


def _paired_fixture(card, waves, stem, name, models, review_pin):
    from lab_arena import collection_base_skills as skills
    from scripts.collection_queue_receipts import prepare

    batches, receipts = [], {}
    for wave in range(waves):
        for label, (model, route, cap) in models.items():
            prefix = f"{stem}{label}{wave:02d}"
            bid = "pool-" + sha256(("fixture-" + prefix).encode()).hexdigest()
            row = dict(batch=bid, prefix=prefix, model=model, route=route, repeat=1)
            for part, start, stop in (("canary", 0, 2), ("held", 2, 20)):
                doc, meta = prepare(f"base-skills-{name}-{prefix.lower()}-{start}-{stop}",
                                    [[bid, i, f"{prefix}-s{i+1}", model, 1, cap] for i in range(start, stop)])
                receipts[prefix, part] = json.dumps(doc, sort_keys=True, indent=2) + "\n"
                row[part] = dict(meta, start=start, stop=stop)
            batches.append(row)
    raw = skills.ranked.wire_bytes(dict(card=card, status="review_only", batches=batches))
    assert sha256(raw).hexdigest() != review_pin
    return raw, receipts


def _check_partner_binding_registration(p, claim_eval, settle_eval, history_part):
    """Apply 1133 over paid history and exercise the ten original slots through native roles."""
    withdraw_failed = history_part == "sales-1-withdrawal"
    if withdraw_failed:
        history_part = "sales-1"
    # Finish the 1131 and 1132 fixture selections before fingerprinting prior ledgers.
    previous = p.sql("SELECT jsonb_agg(batch_id) FROM collection_batches "
                     "WHERE scenario_ids->>0 IN ('WF135-s1','EG00-s1','EM00-s1')", owner=True)
    assert len(previous) == 3
    prior = _registrations(p, previous)
    for bid, record in prior.items():
        batch, routes = record["batch"], record["roster"]["route_map"]
        model, = routes
        for slot in range(2, len(batch["scenario_ids"])):
            job = claim_eval(bid, batch["harness_commit"], batch["scenario_ids"], batch["models"],
                             batch["budgets"], routes, model)
            assert job["slot"] == slot
            settle_eval(job, routes[model], "prior-" + job["scenario_id"], roster=bid,
                        other_roster="unrelated", plain_refused=True)
    assert p.sql("SELECT count(*) FROM collection_jobs WHERE batch_id=ANY(%s) AND status='accepted'",
                 (previous,), owner=True) == 50

    partner_ids = _check_paired_opening(p, claim_eval, settle_eval, study="partner")
    assert _registrations(p, previous) == prior
    native = _registrations(p, partner_ids)

    def stopped_history():
        return p.sql(
            "SELECT jsonb_agg(jsonb_build_array(j.scenario_id,j.status,j.price_microusd,r.cost_microusd,"
            "to_jsonb(c)) ORDER BY j.scenario_id) FROM collection_jobs j "
            "JOIN collection_call_receipts r USING(job_id) "
            "LEFT JOIN collection_settled_usage_credits c USING(job_id,request_id) WHERE j.batch_id=ANY(%s)",
            (partner_ids,), owner=True)

    history = stopped_history()
    assert len(history) == 10
    assert {s for s, status, *_ in history if status == "failed"} == {"ZA00-s2", "ZB00-s2", "ZD00-s2"}
    for scenario, status, price, cost, credit in history:
        assert cost == 40
        if status == "failed":
            assert price == 0 and credit["cost_microusd"] == 40 and credit["reward_microusd"] == 52
        else:
            assert status == "accepted" and price == 52 and credit is None

    # Keep the original small spare-key check upstream. This separate test
    # grant covers the paired panels and two facility slots even if every
    # preceding single-call fixture settles for 40. Include the largest
    # reservation once, since the harness settles each job before the next.
    from tests.lab_arena.collection_rate_independent_pg_test import VARIABLE
    from tests.lab_arena.collection_provider_credit_pg_test import proof

    fixture_limit = (360 + 480 + 2) * 40 + 22_500
    grant = list(p.enrollment(22, 1, fixture_limit, alter={"terms_sha256": VARIABLE}))
    grant[6] = Json(dict(grant[6].adapted, ciphertext_b64="lov1.ranked-evaluation-fixture",
                         provider_credit=proof("paired-facility-test", fixture_limit)))
    assert p.rpc("register", *grant)["status"] == "enrolled"

    assert history_part in STOPPED_561_PARTS
    if history_part in SALES_ARMS:
        for label, number, wave, model, route, cap in SALES_ARMS[history_part]:
            tag = label.lower()
            _check_sales_arm_opening(p, claim_eval, settle_eval, label, f"{number}-register-sales-{tag}-opening.sql",
                                     model, route, cap, (f"{wave}-open-sales-{tag}-wave1-remainder.sql",
                                                         f"{wave+1}-open-sales-{tag}-waves-2-3.sql"))
        if history_part == "sales-1":
            _check_opus_decision_opening(p, claim_eval, settle_eval, first_only=True, withdraw_failed=withdraw_failed)
        if history_part == "sales-2":
            _check_sales_study_opening(p, claim_eval, settle_eval)
            _check_opus_decision_opening(p, claim_eval, settle_eval)
            _check_cancel_fresh_sales(p)
    else:
        # Later registrations need the precedence windows. The paired part also opens them.
        precedence_ids = _check_paired_opening(p, claim_eval, settle_eval, study="precedence",
                                               register_only=history_part != "paired")
        prior_rosters = _registrations(p, precedence_ids)
        if history_part == "paired":
            _check_paired_opening(p, claim_eval, settle_eval, study="audience")
            _check_facility_opening(p, claim_eval, settle_eval)
            from tests.lab_arena.iv_opening_pg_test import check_iv_after_canary
            check_iv_after_canary(p, claim_eval, settle_eval)
        else:
            _check_disabled_muse_studies(p)
        assert _registrations(p, precedence_ids) == prior_rosters
    assert _registrations(p, partner_ids) == native and stopped_history() == history
    assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id=ANY(%s)",
                 (partner_ids,), owner=True) == 10
    if history_part == "studies":
        _check_investigation_continuation(p, claim_eval, settle_eval)
        from tests.test_tc_opening import check_tc_pilot
        check_tc_pilot(p, claim_eval, settle_eval, _ledger_fingerprints)
        from tests.test_muse_study_gate import check_two_gates
        check_two_gates(p, claim_eval, settle_eval, _ledger_fingerprints)


def _check_paired_opening(p, claim_eval, settle_eval, *, study, register_only=False):
    from lab_arena import collection_base_skills as skills
    from scripts import arena_rds_migration as runner

    mini = "thinkingmachines/inkling-2-mini", "primeintellect/flex"
    glimmer = "meta/muse-glimmer-1.5", "deepinfra/fp4"
    nano = "mistralai/mistral-5-nano", "mistral/zdr"
    if study == "audience":
        filename, review_pin, source = runner.AUDIENCE_SCOPE, runner.AUDIENCE_SCOPE_REVIEW, skills.AUDIENCE_SCOPE_SOURCE
        title, card = "Audience scope", "audience-scope-2026-12-25"
        waves, stem, name, opening_cap = 12, "AS", "scope", 12200
        models = {"M": (*mini, 3000), "N": (*nano, 3100)}
    elif study == "precedence":
        filename, review_pin, source = runner.PRECEDENCE_PAIR, runner.PRECEDENCE_PAIR_REVIEW, skills.PRECEDENCE_PAIR_SOURCE
        title, card = "Precedence pair", "precedence-pairs-2026-12-25"
        waves, stem, name, opening_cap = 6, "VP", "rule", 57200
        models = {"M": (*mini, 3000), "G": (*glimmer, 22500), "N": (*nano, 3100)}
    else:
        assert study == "partner"
        filename, review_pin, source = runner.PARTNER_BINDING, runner.PARTNER_BINDING_REVIEW, skills.PARTNER_BINDING_SOURCE
        title, card = "Partner binding", "partner-binding-2026-12-25"
        waves, stem, name, opening_cap = 5, "Z", "partner", 40500
        models = {**dict.fromkeys("ABCD", (*mini, 1750)), "G": (*glimmer, 13250)}
    script = (Path(__file__).resolve().parents[2] / "scripts" / filename).read_text()
    assert script.count(review_pin) == 1
    raw, receipts = _paired_fixture(card, waves, stem, name, models, review_pin)
    batches = json.loads(raw)["batches"]
    opening = len(models)
    assert len(raw) <= 16384 and len(batches) == opening * waves
    candidate = script.replace(review_pin, sha256(raw).hexdigest())

    def apply(data, migration=candidate):
        with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
            cur.execute("SET ROLE rate_test_migrator")
            runner._stage_receipts(cur, (data,), wording=True)
            cur.execute(migration)

    def operator(receipt):
        with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
            cur.execute("SET LOCAL ROLE arena_queue_priority")
            cur.execute("SELECT arena_ops.prioritize_registered_draws(%s,true)", (receipt,))
            return cur.fetchone()[0]

    grants = "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s"
    before, ledger = p.sql(grants, owner=True), _ledger_fingerprints(p)
    ids = [r["batch"] for r in batches]
    with pytest.raises(p.driver.Error, match=title.lower() + " review digest mismatch"):
        apply(raw + b" ")
    assert not _registrations(p, ids) and p.sql(grants, owner=True) == before
    drift = ("UPDATE arena_ops.approved_scopes SET enabled=true WHERE scope_sha256="
             f"'{batches[-1]['held']['scope_sha256']}';\nDO $release$")
    with pytest.raises(p.driver.Error, match=title.lower() + " opening drift"):
        apply(raw, candidate.replace("DO $release$", drift))
    disabled = p.sql(grants, owner=True)
    assert len(disabled) == len(before) + 2 * len(batches)
    assert not any(disabled[k]["enabled"] for k in disabled.keys() - before)
    apply(raw)
    granted = p.sql(grants, owner=True)
    apply(raw)
    assert p.sql(grants, owner=True) == granted and all(granted[k] == v for k, v in before.items())
    assert _ledger_fingerprints(p) == ledger
    actual = _registrations(p, ids)
    if register_only:
        return ids
    with pytest.raises(p.driver.Error, match="receipt is not approved"):
        operator(receipts[batches[0]["prefix"], "canary"] + " ")
    for i, row in enumerate(batches):
        bid, prefix, model = row["batch"], row["prefix"], row["model"]
        batch, roster = actual[bid]["batch"], actual[bid]["roster"]
        expected_model, route, cap = models[prefix[len(stem)]]
        assert (model, row["route"], batch["harness_commit"]) == (expected_model, route, source)
        assert batch["scenario_ids"] == [f"{prefix}-s{n+1}" for n in range(20)]
        assert batch["models"] == [model] * 20 and batch["prices"] == {model: 0}
        assert batch["budgets"] == roster["slot_caps"] == {model: cap}
        assert roster["route_map"] == {model: row["route"]} and roster["canary_slots"] == [0, 1]
        assert state(p, bid, model)["eligible_slots"] == []
        for part in ("canary", "held"):
            scope = granted[row[part]["scope_sha256"]]
            assert scope["purpose"] == f"{title} ({card}) {prefix} {part}"
            assert scope["enabled"] is (i < opening and part == "canary")
            if not scope["enabled"]:
                with pytest.raises(p.driver.Error, match="receipt is not approved"):
                    operator(receipts[prefix, part])
        if i < opening:
            assert operator(receipts[prefix, "canary"])["changed_count"] == 2
            assert state(p, bid, model)["eligible_slots"] == [0, 1]
            for slot in range(2):
                job = claim_eval(bid, batch["harness_commit"], batch["scenario_ids"], batch["models"],
                                 batch["budgets"], roster["route_map"], model)
                assert (job["slot"], job["attempt"], job["budget_microusd"], job["reward_rate_bps"]) == (
                    slot, 1, cap, 13000)
                settle_eval(job, row["route"], f"{name}-{prefix}-{slot}", roster=bid,
                            other_roster=ids[(i+1) % opening], plain_refused=True,
                            length_stop=prefix in {"ZA00", "ZB00", "ZD00"} and slot == 1)
            with pytest.raises(p.driver.Error, match="receipt is not approved"):
                operator(receipts[prefix, "held"])
        assert state(p, bid, model)["eligible_slots"] == []
    assert p.sql("SELECT jsonb_build_array(count(*),sum(draw_cap),bool_and(work_rank=0 AND slot IN (0,1))) "
                 "FROM collection_selected_slots WHERE batch_id=ANY(%s)", (ids,), owner=True) == [2 * opening, opening_cap, True]
    with pytest.raises(p.driver.Error, match="inventory or prior activity differs"):
        apply(raw)
    assert p.sql(grants, owner=True) == granted
    if study == "audience":
        _check_audience_opening(p, batches, grants, lambda key: operator(receipts[key]))
        _check_second_block(p, batches, grants, lambda key: operator(receipts[key]), claim_eval, settle_eval, study)
    if study == "precedence":
        _check_precedence_opening(p, batches, grants, lambda key: operator(receipts[key]))
        _check_second_block(p, batches, grants, lambda key: operator(receipts[key]), claim_eval, settle_eval, study)
    return ids


def _check_facility_opening(p, claim_eval, settle_eval):
    from tests.lab_arena.collection_facility_registration_pg_test import MIGRATION, _aggregate_ids
    from scripts.collection_queue_receipts import prepare

    root = Path(__file__).resolve().parents[2] / "scripts"
    # The private roster exists only on the worker. Use the two public
    # commitments from registration and recreate their exact operator scopes.
    batch, pins = _aggregate_ids(MIGRATION.read_text())
    model, route = "thinkingmachines/inkling-2-mini", "primeintellect/flex"
    receipts = []
    for start, stop in ((0, 2), (2, 10)):
        receipt, summary = prepare(
            f"base-skills-facility-source-f01304-{start}-{stop}",
            [[batch, i, f"F01304-s{i+1}", model, 1, 5000] for i in range(start, stop)],
        )
        receipts.append((summary["scope_sha256"], json.dumps(receipt, sort_keys=True, indent=2) + "\n"))

    def migrate(sql):
        with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
            cur.execute("SET ROLE rate_test_migrator")
            cur.execute(sql)

    def select_receipt(data):
        with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
            cur.execute("SET LOCAL ROLE arena_queue_priority")
            cur.execute("SELECT arena_ops.prioritize_registered_draws(%s,true)", (data,))
            return cur.fetchone()[0]

    migrate((root / "1088-facility-disabled-roster.sql").read_text())
    script = (root / "1139-admit-facility-opening.sql").read_text()
    grants = "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s"
    before = p.sql(grants, owner=True)
    ledger = _ledger_fingerprints(p)
    (first, initial), (second, held) = receipts
    assert [first, second] == pins
    assert not before[first]["enabled"] and not before[second]["enabled"]
    with pytest.raises(p.driver.Error, match="304 scope or prior activity differs"):
        migrate(script.replace(second, "0"*64))
    with pytest.raises(p.driver.Error, match="facility roster conflict"):
        migrate(script.replace("primeintellect/flex", "other"))
    assert p.sql(grants, owner=True) == before
    migrate(script)
    migrate(script)
    expected = {k: dict(v, enabled=True) if k == first else v for k, v in before.items()}
    assert p.sql(grants, owner=True) == expected and _ledger_fingerprints(p) == ledger
    b = _registrations(p, [batch])[batch]["batch"]
    with pytest.raises(p.driver.Error, match="receipt is not approved"):
        select_receipt(held)
    assert select_receipt(initial)["changed_count"] == 2
    assert state(p, batch, model)["eligible_slots"] == [0, 1]
    for slot in range(2):
        job = claim_eval(batch, b["harness_commit"], b["scenario_ids"], b["models"],
                         b["budgets"], {model: route}, model)
        assert (job["slot"], job["attempt"], job["budget_microusd"]) == (slot, 1, 5000)
        settle_eval(job, route, f"facility-{slot}", roster=batch, other_roster="unrelated", plain_refused=True)
    assert state(p, batch, model)["eligible_slots"] == []
    with pytest.raises(p.driver.Error, match="304 scope or prior activity differs"):
        migrate(script)
    with pytest.raises(p.driver.Error, match="receipt is not approved"):
        select_receipt(held)
    assert p.sql(grants, owner=True) == expected


def _check_sales_arm_opening(p, claim_eval, settle_eval, label, migration, model, route, cap, releases):
    import re

    from lab_arena.collection_sales_index import LATER_ARMS, STOPPED_GLM
    from scripts.collection_queue_receipts import prepare
    from scripts.collection_scorecard import windows
    from tests.lab_arena.collection_standing_pool_pg_test import digest

    script = (Path(__file__).resolve().parents[2] / "scripts" / migration).read_text()
    rows = _read_rows(script, "$pins$")
    tag = label.lower()
    assert {r["bid"]: r["slots"] for r in rows} == (STOPPED_GLM if label == "GLM" else LATER_ARMS[model])
    receipts, opening = {}, set()
    for r in rows:
        for part, (start, stop) in enumerate(windows(r["slots"])):
            # Rebuild each operator receipt from the public commitments alone.
            doc, summary = prepare(
                f"sales-1000-dev1-{r['bid'][5:21]}-{start}-{stop}",
                [[r["bid"], i, f"Sales1000w{r['wave']}d{r['depth']}-s{i+1}", model, 1, r["cap"]]
                 for i in range(start, stop)])
            assert summary["scope_sha256"] == r["scopes"][part]
            receipts[r["bid"], part] = json.dumps(doc, sort_keys=True, indent=2) + "\n"
            if r["wave"] == 1 and part == 0:
                opening.add(summary["scope_sha256"])
    assert len(receipts) == 71 and len(opening) == 5

    def migrate(sql):
        with closing(p.driver.connect(**p.dsn)) as conn:
            conn.autocommit = True
            with conn.cursor() as cur:
                cur.execute("SET ROLE rate_test_migrator")
                cur.execute(sql)

    def choose(data):
        with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
            cur.execute("SET LOCAL ROLE arena_queue_priority")
            cur.execute("SELECT arena_ops.prioritize_registered_draws(%s,true)", (data,))
            return cur.fetchone()[0]

    def full_workflow(job, batch, depth):
        """Use every registered turn. The next one, correctly chained, must be refused."""
        token, sealed = "sha256:" + "9" * 64, digest("lov1.ranked-evaluation-fixture")
        named = "select public.collection_consume_evaluation_request_v1(" + ",".join(["%s"] * 14) + ")"
        chain = (None, None)
        for turn in range(depth + 1):
            request, label = f"eval-{turn}", f"{tag}-full-{depth}-{turn}"
            wire, boot, answer = digest("req-" + label), str(uuid4()), digest("resp-" + label)
            reserve = (job["job_id"], token, request, "openrouter", wire, 80)
            consume = (job["job_id"], token, request, wire, sealed, job["miner_hotkey"], job["model"], route,
                       50, boot, batch, job["scenario_id"], *chain)
            if turn == depth:  # Roll back so the refused probe leaves no unsettled call.
                with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
                    cur.execute("SET LOCAL ROLE lab_arena_service")
                    cur.execute("SELECT public.collection_reserve_call_v1(%s,%s,%s,%s,%s,%s)", reserve)
                    assert cur.fetchone()[0]["status"] == "reserved"
                    cur.execute(named, consume)
                    assert cur.fetchone()[0] is None, (depth, turn)
                    conn.rollback()
                break
            assert p.rpc("reserve_call", *reserve)["status"] == "reserved"
            receipt = p.sql(named, consume)
            assert receipt and receipt["authorized"], (depth, turn)
            chain = "sha256:" + digest("prefix-" + label), "sha256:" + digest("content-" + label)
            doc = {"boot_id": boot, "standing_job": job["job_id"], "standing_request": request,
                   "provider": "openrouter", "outcome": "response", "request_sha256": wire,
                   "response_sha256": answer, "response_status": 200, "generation_id": "gen-" + label,
                   "transcript_prefix_sha256": chain[0], "assistant_content_sha256": chain[1]}
            assert p.rpc("record_vault_call", job["job_id"], token, request, answer, "gen-" + label, 40, 200,
                         Json({"signature": "12" * 64, "public_key": "02" + "4" * 64, "document": doc}))
        quality = {"training_status": "evaluation_only", "payment_rule": "verified_actual_cost_v1"}
        assert p.rpc("finish", job["job_id"], token, "accepted", Json(quality),
                     "sha256:" + digest(f"artifact-{tag}-full-{depth}"), 205)["status"] == "accepted"

    grants = "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s"
    before, ledger = p.sql(grants, owner=True), _ledger_fingerprints(p)
    old = _registrations(p, list(p.sql("SELECT jsonb_agg(batch_id) FROM collection_evaluation_rosters", owner=True)))
    with pytest.raises(p.driver.Error, match=f"Sales {label} registration digest differs"):
        migrate(script.replace(f'"cap":{cap}', f'"cap":{cap + 1}'))
    assert p.sql(grants, owner=True) == before
    migrate(script)
    migrate(script)
    after = p.sql(grants, owner=True)
    assert {k: after[k] for k in before} == before and len(after) == len(before) + 71
    assert {k for k in after.keys() - before.keys() if after[k]["enabled"]} == opening
    assert _ledger_fingerprints(p) == ledger
    assert _registrations(p, list(old)) == old

    for i, r in enumerate(row for row in rows if row["wave"] == 1):
        batch, depth = r["bid"], r["depth"]
        if (batch, 1) in receipts:
            with pytest.raises(p.driver.Error, match="receipt is not approved"):
                choose(receipts[batch, 1])
        assert choose(receipts[batch, 0])["changed_count"] == 2
        b = _registrations(p, [batch])[batch]["batch"]
        for slot in range(2):
            job = claim_eval(batch, b["harness_commit"], b["scenario_ids"], b["models"],
                             b["budgets"], {model: route}, model)
            assert (job["slot"], job["attempt"], job["budget_microusd"]) == (slot, 1, r["cap"])
            if slot == 0:
                settle_eval(job, route, f"{tag}-{depth}-{slot}", roster=batch, other_roster="unrelated",
                            plain_refused=True, extra_turn_allowed=depth > 1)
            else:
                full_workflow(job, batch, depth)
        assert state(p, batch, model)["eligible_slots"] == []
    wave2 = next(r["bid"] for r in rows if r["wave"] == 2)
    with pytest.raises(p.driver.Error, match="receipt is not approved"):
        choose(receipts[wave2, 0])
    with pytest.raises(p.driver.Error, match="prior activity"):
        migrate(script)

    # The rest of wave 1 opens only after all five pairs. Waves 2 and 3 need all of wave 1.
    rest, later = ((Path(__file__).resolve().parents[2] / "scripts" / name).read_text() for name in releases)
    enabled = lambda: {k for k, v in p.sql(grants, owner=True).items() if v["enabled"]}
    ids = lambda waves: {s for r in rows if r["wave"] in waves for s in r["scopes"]}
    was, ledger = enabled(), _ledger_fingerprints(p)

    def refused(body, message, change=None, args=()):
        """Break one fact in a transaction that always rolls back, so only its own guard can answer."""
        body = re.sub(r"(?m)^(BEGIN|COMMIT);$", "", body)
        with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
            cur.execute("SET LOCAL session_replication_role=replica")
            if change:
                cur.execute(change, args)
                assert cur.rowcount > 0
            with pytest.raises(p.driver.Error, match=message):
                cur.execute(body)
            conn.rollback()

    unpin = lambda body: re.sub(r"DISTINCT FROM '[0-9a-f]{64}'", f"DISTINCT FROM '{'0' * 64}'", body)
    flip = "UPDATE arena_ops.approved_scopes SET enabled=NOT enabled WHERE scope_sha256=%s"
    first = next(r for r in rows if r["wave"] == 1 and len(r["scopes"]) > 1)
    second = next(r for r in rows if r["wave"] == 2)
    refused(rest, "wave 1 open windows differ", flip, (first["scopes"][0],))
    refused(rest, "wave 1 open windows differ", flip, (second["scopes"][0],))
    refused(rest, "wave 1 open windows differ", flip + " OR scope_sha256=%s",
            (first["scopes"][0], second["scopes"][0]))
    with pytest.raises(p.driver.Error, match="open windows differ"):
        migrate(later)
    with pytest.raises(p.driver.Error, match="windows differ"):
        migrate(unpin(rest))
    unpaid = next(r["bid"] for r in rows if r["wave"] == 2)
    with pytest.raises(p.driver.Error, match="every opening pair"):
        migrate(rest.replace(next(r["bid"] for r in rows if r["wave"] == 1), unpaid))
    assert enabled() == was
    migrate(rest)
    migrate(rest)
    assert enabled() - was == ids({1}) - opening and _ledger_fingerprints(p) == ledger
    with pytest.raises(p.driver.Error, match="need wave 1 finished"):
        migrate(later)
    with pytest.raises(p.driver.Error, match="receipt is not approved"):
        choose(receipts[unpaid, 0])
    for r in (row for row in rows if row["wave"] == 1):
        b = _registrations(p, [r["bid"]])[r["bid"]]["batch"]
        for part, (start, stop) in enumerate(windows(r["slots"])):
            if part == 0:
                continue
            assert choose(receipts[r["bid"], part])["changed_count"] == stop - start
            for slot in range(start, stop):
                job = claim_eval(r["bid"], b["harness_commit"], b["scenario_ids"], b["models"],
                                 b["budgets"], {model: route}, model)
                assert (job["slot"], job["attempt"]) == (slot, 1)
                with pytest.raises(p.driver.Error, match="need wave 1 finished"):
                    migrate(later)
                settle_eval(job, route, f"{tag}-rest-{r['depth']}-{slot}", roster=r["bid"], other_roster="unrelated",
                            length_stop=(r["depth"], slot) == (1, start) and part == 1)
    # One cut reply is under the 5% limit. A stricter limit refuses the same ledger.
    with pytest.raises(p.driver.Error, match="need wave 1 finished"):
        migrate(later.replace(")>95)", ")>99)"))
    one = [r["bid"] for r in rows if r["wave"] == 1]
    if "transcript_prefix_sha256" in later:
        # The worker accepts a cut reply. With the one failure above, three more cut replies pass and four do not.
        # Jobs can have two dispatches. Cut exactly one reply per affected workflow.
        cut = ("UPDATE public.collection_vault_dispatches SET receipt=receipt#-'{{document,transcript_prefix_sha256}}'"
               " WHERE (job_id,request_id) IN (SELECT DISTINCT ON (job_id) job_id,request_id"
               " FROM public.collection_jobs JOIN public.collection_vault_dispatches USING (job_id)"
               " WHERE batch_id=ANY(%s) AND status='accepted' ORDER BY job_id,request_id LIMIT {})")
        refused(later, "need wave 1 finished", cut.format(4), (one,))
        with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
            cur.execute("SET LOCAL session_replication_role=replica")
            cur.execute(cut.format(3), (one,))
            assert cur.rowcount == 3
            cur.execute(re.sub(r"(?m)^(BEGIN|COMMIT);$", "", later))
            conn.rollback()
    pick = "(SELECT job_id FROM public.collection_jobs WHERE batch_id=ANY(%s) AND status='{}' LIMIT 1)"
    refused(unpin(later), "waves 2 and 3 windows differ")
    refused(later, "open windows differ", flip, (first["scopes"][1],))
    refused(later, "need wave 1 finished",
            "DELETE FROM public.collection_call_receipts WHERE job_id=" + pick.format("accepted"), (one,))
    refused(later, "need wave 1 finished",
            "INSERT INTO public.collection_unsettled_standing_calls(job_id,request_id) SELECT "
            + pick.format("accepted") + ",'eval-0'", (one,))
    ledger = _ledger_fingerprints(p)
    migrate(later)
    migrate(later)
    migrate(rest)
    assert enabled() - was == ids({1, 2, 3}) - opening and _ledger_fingerprints(p) == ledger
    assert choose(receipts[unpaid, 0])["changed_count"] == 2


def _check_opus_decision_opening(p, claim_eval, settle_eval, *, first_only=False, withdraw_failed=False):
    """1269 registers one pair. The separate receipt hold must leave only slot zero claimable."""
    from scripts.collection_queue_receipts import prepare as receipt
    from scripts.collection_scorecard import windows

    root = Path(__file__).resolve().parents[2] / "scripts"
    register = (root / "1269-opus-decision-1252-register.sql").read_text()
    (row,) = _read_rows(register, "$pins$")
    batch, model, route, cap = row["bid"], row["model"], row["route"], row["cap"]
    assert (row["slots"], row["depth"], row["wave"], cap, route) == (3168, 1, 1, 192185, "google-vertex/global")
    assert len(row["scopes"]) == 160
    receipts = []
    for part, (start, stop) in enumerate(windows(row["slots"])):
        doc, summary = receipt(f"sales-1000-dev1-{batch[5:21]}-{start}-{stop}", [
            [batch, i, f"OpusOriginalDecisionw1d1-s{i+1}", model, 1, cap] for i in range(start, stop)])
        assert summary["scope_sha256"] == row["scopes"][part]
        receipts.append(json.dumps(doc, sort_keys=True, indent=2) + "\n")

    def migrate(sql):
        with closing(p.driver.connect(**p.dsn)) as conn:
            conn.autocommit = True
            with conn.cursor() as cur:
                cur.execute("SET ROLE rate_test_migrator")
                cur.execute(sql)

    def choose(data):
        with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
            cur.execute("SET LOCAL ROLE arena_queue_priority")
            cur.execute("SELECT arena_ops.prioritize_registered_draws(%s,true)", (data,))
            return cur.fetchone()[0]

    grants = "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s"
    before, ledger = p.sql(grants, owner=True), _ledger_fingerprints(p)
    with pytest.raises(p.driver.Error, match="registration digest differs"):
        migrate(register.replace('"cap":192185', '"cap":192186', 1))
    migrate(register)
    migrate(register)
    after = p.sql(grants, owner=True)
    assert {k: after[k] for k in before} == before
    assert set(after) - set(before) == set(row["scopes"])
    assert {k for k in row["scopes"] if after[k]["enabled"]} == {row["scopes"][0]}
    assert _ledger_fingerprints(p) == ledger
    if first_only:
        hold = (root / "1270-opus-decision-1252-first-receipt.sql").read_text()
        contract = """
            SELECT jsonb_build_array(
              (SELECT to_jsonb(nspacl) FROM pg_namespace WHERE nspname='public'),
              (SELECT jsonb_agg(to_jsonb(f) ORDER BY f.oid) FROM pg_proc f WHERE f.oid IN
                ('public.collection_evaluation_release_v1(text)'::regprocedure,
                 'public.collection_evaluation_job_guard_v1()'::regprocedure)))
        """
        original = p.sql(contract, owner=True)
        with pytest.raises(p.driver.Error, match="opening or registered roster differs"):
            migrate(hold.replace(row["scopes"][0], "0"*64))
        # A failure after the first replacement must roll back that change and the grant.
        with pytest.raises(p.driver.Error, match="1252 unknown predecessor"):
            migrate(hold.replace("(guard,' IF NEW.slot <> ALL(e.canary_slots)'", "(guard,'missing marker'"))
        assert p.sql(contract, owner=True) == original
        migrate(hold)
        installed = p.sql(contract, owner=True)
        assert installed[0] == original[0]
        for old, new in zip(original[1], installed[1], strict=True):
            assert old["prosrc"] != new["prosrc"]
            assert {**old, "prosrc": new["prosrc"]} == new
        migrate(hold)
        assert p.sql(contract, owner=True) == installed
        assert p.sql(grants, owner=True) == after
        assert _ledger_fingerprints(p) == ledger
    with pytest.raises(p.driver.Error, match="receipt is not approved"):
        choose(receipts[1])
    assert choose(receipts[0])["changed_count"] == 2
    registered = _registrations(p, [batch])[batch]["batch"]

    def claim():
        return claim_eval(batch, registered["harness_commit"], registered["scenario_ids"], registered["models"],
                          registered["budgets"], {model: route}, model)

    if first_only:
        assert state(p, batch, model)["eligible_slots"] == [0]
        with pytest.raises(p.driver.Error, match="prior activity"):
            migrate(hold)
    if withdraw_failed:
        assert first_only
        _check_opus_failed_withdrawal(p, batch, model, route, cap, claim, migrate, choose, receipts[0], row["scopes"])
        _check_opus_confirm_disabled(p, migrate, choose, claim_eval)
        return
    for slot in range(1 if first_only else 2):
        job = claim()
        assert job is not None, (slot, state(p, batch, model))
        assert (job["slot"], job["attempt"], job["budget_microusd"]) == (slot, 1, cap)
        if first_only:
            assert claim() is None
            with pytest.raises(p.driver.Error, match="1252 first signed receipt requires review"):
                p.sql("""
                    INSERT INTO public.collection_jobs
                    SELECT new_job.* FROM public.collection_jobs j
                    CROSS JOIN LATERAL jsonb_populate_record(NULL::public.collection_jobs,
                      to_jsonb(j) || jsonb_build_object('job_id', gen_random_uuid(), 'slot', 1,
                                                        'scenario_id', 'OpusOriginalDecisionw1d1-s2')) new_job
                    WHERE j.job_id=%s RETURNING slot
                """, (job["job_id"],), owner=True)
        settle_eval(job, route, f"opus-decision-{slot}", roster=batch, other_roster="unrelated", plain_refused=True)
        if first_only:
            assert state(p, batch, model)["eligible_slots"] == []
            assert claim() is None  # A settled bill alone cannot release the second question.
        current = p.sql(grants, owner=True)
        assert {k for k in row["scopes"] if current[k]["enabled"]} == {row["scopes"][0]}
        for data in receipts[1:]:
            with pytest.raises(p.driver.Error, match="receipt is not approved"):
                choose(data)
        assert p.sql("SELECT count(*) FROM collection_selected_slots WHERE batch_id=%s",
                     (batch,), owner=True) == 2
    with pytest.raises(p.driver.Error, match="prior activity"):
        migrate(register)
    assert {k: current[k] for k in before} == before


def _check_opus_failed_withdrawal(p, batch, model, route, cap, claim, migrate, choose, opening, scopes):
    """Retire the unused selection while preserving the paid failed opening and its audit."""
    root = Path(__file__).resolve().parents[2] / "scripts"
    withdrawal = (root / "1271-withdraw-opus-decision-1252.sql").read_text()
    assert withdrawal.count("a.source_epoch=27281") == 1
    withdrawal = withdrawal.replace("a.source_epoch=27281", "a.source_epoch=205")
    grants = "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s"

    def credits():
        return p.sql("SELECT coalesce(jsonb_agg(to_jsonb(c) ORDER BY job_id,request_id),'[]'::jsonb) "
                     "FROM collection_settled_usage_credits c", owner=True)

    def snapshot():
        return _ledger_fingerprints(p), credits(), p.sql(grants, owner=True)

    def other_selections():
        return p.sql("SELECT coalesce(jsonb_agg(to_jsonb(s) ORDER BY batch_id,slot),'[]'::jsonb) "
                     "FROM collection_selected_slots s WHERE batch_id<>%s", (batch,), owner=True)

    before = snapshot()
    with pytest.raises(p.driver.Error, match="1252"):
        migrate(withdrawal)  # No settled job yet.
    assert snapshot() == before

    job = claim()
    assert (job["slot"], job["attempt"], job["budget_microusd"]) == (0, 1, cap)
    running = snapshot()
    with pytest.raises(p.driver.Error, match="1252"):
        migrate(withdrawal)
    assert snapshot() == running

    token = "sha256:" + "9" * 64
    req_hash, resp_hash = sha256(b"fixture-request").hexdigest(), sha256(b"fixture-response").hexdigest()
    sealed, boot = "lov1.ranked-evaluation-fixture", str(uuid4())
    assert p.rpc("reserve_call", job["job_id"], token, "eval-0", "openrouter", req_hash, 172040)["status"] == "reserved"
    core = (job["job_id"], token, "eval-0", req_hash, sha256(sealed.encode()).hexdigest(),
            job["miner_hotkey"], model, route, 50, boot)
    named = "select public.collection_consume_evaluation_request_v1(" + ",".join(["%s"] * 14) + ")"
    assert p.sql(named, (*core, batch, job["scenario_id"], None, None))["authorized"]
    generation = "gen-opus-1252-failed-fixture"
    doc = dict(boot_id=boot, standing_job=job["job_id"], standing_request="eval-0", provider="openrouter",
               outcome="response", request_sha256=req_hash, response_sha256=resp_hash, response_status=200,
               generation_id=generation)
    receipt = Json(dict(signature="12" * 64, public_key="02" + "4" * 64, document=doc))
    assert p.rpc("record_vault_call", job["job_id"], token, "eval-0", resp_hash, generation, 3108, 200, receipt)
    assert p.rpc("finish", job["job_id"], token, "failed", Json({}), None, 205)["status"] == "failed"
    assert p.sql("SELECT jsonb_build_array(j.status,j.price_microusd,j.artifact_sha256,j.reward_rate_bps,"
                 "c.cost_microusd,c.reward_microusd,c.source_epoch) FROM collection_jobs j "
                 "JOIN collection_settled_usage_credits c USING(job_id) WHERE j.job_id=%s",
                 (job["job_id"],), owner=True) == ["failed", 0, None, 13000, 3108, 4041, 205]

    paid, others = snapshot(), other_selections()
    assert withdrawal.count("r.cost_microusd=3108") == 1
    assert withdrawal.count("c.reserved_microusd=172040") == 1
    assert withdrawal.count("a.reward_microusd=4041") == 1
    for old, new in (("r.cost_microusd=3108", "r.cost_microusd=3109"),
                     ("c.reserved_microusd=172040", "c.reserved_microusd=172041"),
                     ("a.reward_microusd=4041", "a.reward_microusd=4042"),
                     ("a.source_epoch=205", "a.source_epoch=206"),
                     ("count(*)=160", "count(*)=159"),
                     ("1252 first signed receipt requires review", "1252 missing guard"),
                     ("j.price_microusd=0", "j.price_microusd=1"),
                     (scopes[0], "0" * 64)):
        assert old in withdrawal
        with pytest.raises(p.driver.Error, match="1252"):
            migrate(withdrawal.replace(old, new, 1))
        assert snapshot() == paid

    migrate(withdrawal)
    after = snapshot()
    assert {k: v for k, v in after[0].items() if k != "selected"} == {
        k: v for k, v in paid[0].items() if k != "selected"}
    assert after[1] == paid[1]
    assert other_selections() == others
    assert {k: v for k, v in after[2].items() if k not in scopes} == {
        k: v for k, v in paid[2].items() if k not in scopes}
    assert all(not after[2][k]["enabled"] for k in scopes)
    assert p.sql("SELECT jsonb_agg(slot ORDER BY slot) FROM collection_selected_slots WHERE batch_id=%s",
                 (batch,), owner=True) == [0]
    assert state(p, batch, model)["eligible_slots"] == []
    assert claim() is None
    with pytest.raises(p.driver.Error, match="receipt is not approved"):
        choose(opening)
    assert snapshot() == after
    migrate(withdrawal)
    assert snapshot() == after


def _check_opus_confirm_disabled(p, migrate, choose, claim_eval):
    """Register the real 1315 projection after the 1252 withdrawal without reviving any work."""
    from lab_arena import collection_sales_workflows as sales

    path = Path(__file__).resolve().parents[2] / "scripts/1272-opus-confirm-1315-register-disabled.sql"
    sql = path.read_text()
    row, = _read_rows(sql, "$pins$")
    batch, model = row["bid"], row["model"]
    grants = "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s"
    before, ledger = p.sql(grants, owner=True), _ledger_fingerprints(p)
    with pytest.raises(p.driver.Error, match="registration digest differs"):
        migrate(sql.replace('"cap":192185', '"cap":192186', 1))
    migrate(sql)
    migrate(sql)
    after = p.sql(grants, owner=True)
    assert {k: after[k] for k in before} == before
    assert set(after) - set(before) == set(row["scopes"])
    assert len(row["scopes"]) == 73 and all(after[k]["enabled"] is False for k in row["scopes"])
    saved = _registrations(p, [batch])[batch]
    b = saved["batch"]
    assert b["harness_commit"] == sales.STUDIES["opus-confirm-1315"]["source"]
    assert b["scenario_ids"] == [f"OpusOriginalConfirmw1d1-s{i+1}" for i in range(1440)]
    routes = {model: "google-vertex/global"}
    assert saved["roster"]["route_map"] == routes and b["budgets"] == {model: 192185}
    for _, _, doc, summary in sales._receipt_plan(batch, 1, 1, b["scenario_ids"], model, 192185):
        assert summary["scope_sha256"] in row["scopes"]
        with pytest.raises(p.driver.Error, match="receipt is not approved"):
            choose(json.dumps(doc, sort_keys=True, indent=2) + "\n")
    assert claim_eval(batch, b["harness_commit"], b["scenario_ids"], b["models"], b["budgets"], routes, model) is None
    assert _ledger_fingerprints(p) == ledger
    assert p.sql(grants, owner=True) == after


def _check_sales_study_opening(p, claim_eval, settle_eval):
    """Two models on the same toy cases, through the migrations scripts/prepare_sales_study.py writes."""
    import re

    from scripts import prepare_sales_study as prepare
    from scripts.collection_queue_receipts import prepare as receipt
    from scripts.collection_scorecard import windows
    from tests.lab_arena.collection_sales_study_test import NAME, SOURCE, bundle

    entry, rows, scopes = prepare.pin(NAME, SOURCE, *bundle())
    register, rest, later = prepare.migrations("sales-fresh-toy", "Fresh toy", entry, rows, scopes, 1188).values()
    grants = "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s"
    enabled = lambda: {k for k, v in p.sql(grants, owner=True).items() if v["enabled"]}
    first = [r for r in rows if r["wave"] == 1]
    assert len(first) == 4 and {r["model"] for r in first} == set(entry["models"])

    def migrate(sql):
        with closing(p.driver.connect(**p.dsn)) as conn:
            conn.autocommit = True
            with conn.cursor() as cur:
                cur.execute("SET ROLE rate_test_migrator")
                cur.execute(sql)

    def choose(r, part):
        start, stop = list(windows(r["slots"]))[part]
        doc, _ = receipt(f"sales-1000-dev1-{r['bid'][5:21]}-{start}-{stop}", [
            [r["bid"], i, f"{entry['prefix']}w{r['wave']}d{r['depth']}-s{i+1}", r["model"], 1, r["cap"]]
            for i in range(start, stop)])
        with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
            cur.execute("SET LOCAL ROLE arena_queue_priority")
            cur.execute("SELECT arena_ops.prioritize_registered_draws(%s,true)",
                        (json.dumps(doc, sort_keys=True, indent=2) + "\n",))
            assert cur.fetchone()[0]["changed_count"] == stop - start
        return range(start, stop)

    def play(r, slots, **how):
        b = _registrations(p, [r["bid"]])[r["bid"]]["batch"]
        for slot in slots:
            job = claim_eval(r["bid"], b["harness_commit"], b["scenario_ids"], b["models"], b["budgets"],
                             {r["model"]: r["route"]}, r["model"])
            assert (job["slot"], job["attempt"], job["budget_microusd"]) == (slot, 1, r["cap"])
            settle_eval(job, r["route"], f"fresh-{r['bid'][5:13]}-{slot}", roster=r["bid"], other_roster="unrelated",
                        **{k: v == slot for k, v in how.items()})

    before, ledger = p.sql(grants, owner=True), _ledger_fingerprints(p)
    old = _registrations(p, list(p.sql("SELECT jsonb_agg(batch_id) FROM collection_evaluation_rosters", owner=True)))
    with pytest.raises(p.driver.Error, match="Fresh toy registration digest differs"):
        migrate(register.replace(f'"cap":{first[0]["cap"]}', f'"cap":{first[0]["cap"] + 1}'))
    migrate(register)
    migrate(register)
    after = p.sql(grants, owner=True)
    assert {k: after[k] for k in before} == before and len(after) == len(before) + len(scopes)
    assert {k for k in after.keys() - before.keys() if after[k]["enabled"]} == {
        s["scope_sha256"] for s in scopes if s["opening"]}
    assert _ledger_fingerprints(p) == ledger and _registrations(p, list(old)) == old
    new = _registrations(p, [r["bid"] for r in rows])
    assert {b: (v["batch"]["harness_commit"], v["roster"]["route_map"]) for b, v in new.items()} == {
        r["bid"]: (SOURCE, {r["model"]: r["route"]}) for r in rows}

    for i, r in enumerate(first):
        with pytest.raises(p.driver.Error, match="receipt is not approved"):
            choose(r, 1)
        with pytest.raises(p.driver.Error, match="every opening pair"):
            migrate(rest)
        play(r, choose(r, 0))
    with pytest.raises(p.driver.Error, match="prior activity"):
        migrate(register)
    with pytest.raises(p.driver.Error, match="open windows differ"):
        migrate(later)
    migrate(rest)
    migrate(rest)
    assert enabled() - {k for k, v in before.items() if v["enabled"]} == {
        s["scope_sha256"] for s in scopes if s["wave"] == 1}
    for i, r in enumerate(first):
        for part in range(1, len(r["scopes"])):
            with pytest.raises(p.driver.Error, match="need wave 1 finished"):
                migrate(later)
            play(r, choose(r, part), **(dict(length_stop=2) if i == 0 else {}))

    # One workflow has failed. One more cut reply passes, two do not.
    ids = [r["bid"] for r in first]
    for count, passes in ((2, False), (1, True)):
        with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
            cur.execute("SET LOCAL session_replication_role=replica")
            cur.execute("UPDATE public.collection_vault_dispatches SET receipt=receipt#-'{document,transcript_prefix_sha256}'"
                        " WHERE (job_id,request_id) IN (SELECT DISTINCT ON (job_id) job_id,request_id"
                        " FROM public.collection_jobs JOIN public.collection_vault_dispatches USING (job_id)"
                        " WHERE batch_id=ANY(%s) AND status='accepted' ORDER BY job_id,request_id LIMIT %s)", (ids, count))
            assert cur.rowcount == count
            body = re.sub(r"(?m)^(BEGIN|COMMIT);$", "", later)
            if passes:
                cur.execute(body)
            else:
                with pytest.raises(p.driver.Error, match="need wave 1 finished"):
                    cur.execute(body)
            conn.rollback()
    migrate(later)
    migrate(later)
    assert enabled() - {k for k, v in before.items() if v["enabled"]} == {s["scope_sha256"] for s in scopes}
    second = next(r for r in rows if r["wave"] == 2)
    play(second, choose(second, 0))


def _check_precedence_opening(p, batches, grants, operator, block=0):
    import re

    filename = ("1136-approve-precedence-paired-opening.sql",
                "1141-approve-remaining-precedence-01.sql",
                "1145-approve-remaining-precedence-02.sql",
                "1153-approve-precedence-03-held.sql",
                "1168-approve-precedence-04-held.sql",
                "1200-complete-glimmer-precedence-05.sql")[block]
    release = (Path(__file__).resolve().parents[2] / "scripts" / filename).read_text()
    before = p.sql(grants, owner=True)
    ledger = _ledger_fingerprints(p)

    def migrate(body):
        with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
            cur.execute("SET ROLE rate_test_migrator")
            cur.execute(body)

    with pytest.raises(p.driver.Error, match="roster or scope differs"):
        migrate(release)
    # Only substitute the offline fixture batches and the signed bills
    # created above. The production commitments must not accept the fixtures.
    keys = re.findall(r"'(pool-[0-9a-f]{64}|[0-9a-f]{64})'", release)
    arms = "G" if block == 5 else "MGN"
    assert len(keys) == len(set(keys)) == 4 * len(arms)
    held = set()
    for i, batch in enumerate(batches[:len(arms)]):
        bid, first, more, signed = keys[4*i:4*i+4]
        assert batch["prefix"] == f"VP{arms[i]}{block:02d}"
        a, b = batch["canary"]["scope_sha256"], batch["held"]["scope_sha256"]
        held.add(b)
        receipts = p.sql(
            "SELECT jsonb_agg(jsonb_build_array(d.receipt::text,r.cost_microusd,j.price_microusd) ORDER BY j.slot) "
            "FROM collection_jobs j JOIN collection_vault_dispatches d USING(job_id) "
            "JOIN collection_call_receipts r USING(job_id,request_id) WHERE j.batch_id=%s",
            (batch["batch"],), owner=True)
        assert len(receipts) == 2 and all((v[1], v[2]) == (40, 52) for v in receipts)
        receipt_set = sha256(",".join(sha256(v[0].encode()).hexdigest() for v in receipts).encode()).hexdigest()
        release = release.replace(bid, batch["batch"]).replace(first, a).replace(more, b)
        release, count = re.subn(f"'{signed}', [0-9]+, [0-9]+", f"'{receipt_set}', 80, 104", release)
        assert count == 1

    # A failure on the last arm rolls back the other two.
    with pytest.raises(p.driver.Error, match="signed evidence, bill or target differs"):
        migrate(release.replace(receipt_set, "0" * 64))
    assert p.sql(grants, owner=True) == before
    migrate(release)
    migrate(release)
    assert p.sql(grants, owner=True) == {k: dict(v, enabled=True) if k in held else v for k, v in before.items()}
    assert _ledger_fingerprints(p) == ledger
    for batch in batches[:len(arms)]:
        assert state(p, batch["batch"], batch["model"])["eligible_slots"] == []
        assert operator((batch["prefix"], "held"))["changed_count"] == 18
        assert state(p, batch["batch"], batch["model"])["eligible_slots"] == list(range(2, 20))
    if block == 5:
        for prefix in ("VPM05", "VPN05"):
            for phase in ("canary", "held"):
                with pytest.raises(p.driver.Error, match="receipt is not approved"):
                    operator((prefix, phase))
    else:
        with pytest.raises(p.driver.Error, match="receipt is not approved"):
            operator((f"VPM{block+1:02d}", "canary"))
    with pytest.raises(p.driver.Error, match="756 requires only the original opening"):
        migrate(release)


def _check_audience_opening(p, batches, grants, operator, *, block=0):
    import re

    mini_only = block > 0
    size = 1 if block >= 2 else 2
    filename = ("1138-approve-audience-paired-opening.sql",
                "1144-approve-audience-mini-only.sql",
                "1149-approve-mini-scope-02-held.sql",
                "1167-approve-mini-scope-03-held.sql",
                "1195-approve-mini-scope-04-held.sql")[block]
    release = (Path(__file__).resolve().parents[2] / "scripts" / filename).read_text()
    before = p.sql(grants, owner=True)
    ledger = _ledger_fingerprints(p)

    def migrate(body):
        with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
            cur.execute("SET ROLE rate_test_migrator")
            cur.execute(body)

    with pytest.raises(p.driver.Error, match="roster or scope differs"):
        migrate(release)
    # Only substitute the two offline fixture batches and the signed bills
    # created above. The production commitments must not accept the fixtures.
    keys = re.findall(r"'(pool-[0-9a-f]{64}|[0-9a-f]{64})'", release)
    assert len(keys) == len(set(keys)) == size * 4
    held = set()
    for i, batch in enumerate(batches[:size]):
        bid, first, more, signed = keys[4*i:4*i+4]
        assert batch["prefix"] == f"AS{'MN'[i]}{block:02d}"
        a, b = batch["canary"]["scope_sha256"], batch["held"]["scope_sha256"]
        if not mini_only or i == 0:
            held.add(b)
        receipts = p.sql(
            "SELECT jsonb_agg(jsonb_build_array(d.receipt::text,r.cost_microusd,j.price_microusd) ORDER BY j.slot) "
            "FROM collection_jobs j JOIN collection_vault_dispatches d USING(job_id) "
            "JOIN collection_call_receipts r USING(job_id,request_id) WHERE j.batch_id=%s",
            (batch["batch"],), owner=True)
        assert len(receipts) == 2 and all((v[1], v[2]) == (40, 52) for v in receipts)
        receipt_set = sha256(",".join(sha256(v[0].encode()).hexdigest() for v in receipts).encode()).hexdigest()
        release = release.replace(bid, batch["batch"]).replace(first, a).replace(more, b)
        release, count = re.subn(f"'{signed}', [0-9]+, [0-9]+", f"'{receipt_set}', 80, 104", release)
        assert count == 1

    # A bad receipt must roll back every change.
    with pytest.raises(p.driver.Error, match="signed evidence, bill or target differs"):
        migrate(release.replace(receipt_set, "0" * 64))
    assert p.sql(grants, owner=True) == before
    migrate(release)
    migrate(release)
    assert p.sql(grants, owner=True) == {k: dict(v, enabled=True) if k in held else v for k, v in before.items()}
    assert _ledger_fingerprints(p) == ledger
    for batch in batches[:1 if mini_only else 2]:
        assert state(p, batch["batch"], batch["model"])["eligible_slots"] == []
        assert operator((batch["prefix"], "held"))["changed_count"] == 18
        assert state(p, batch["batch"], batch["model"])["eligible_slots"] == list(range(2, 20))
    with pytest.raises(p.driver.Error, match="receipt is not approved"):
        operator((f"ASM{block+1:02d}", "canary"))
    if block == 1:
        with pytest.raises(p.driver.Error, match="receipt is not approved"):
            operator(("ASN01", "held"))
        assert state(p, batches[1]["batch"], batches[1]["model"])["eligible_slots"] == []
    with pytest.raises(p.driver.Error, match="757 requires only the original opening"):
        migrate(release)



def _check_second_block(p, batches, grants, operator, claim_eval, settle_eval, study, *, block=1):
    import re

    if study == "precedence":
        size = 3
        name = ("1140-approve-second-precedence-pairs.sql",
                "1143-approve-precedence-third-pairs.sql",
                "1148-approve-precedence-03-canary.sql",
                "1166-approve-precedence-04-canary.sql",
                "1194-approve-precedence-05-canary.sql")[block-1]
    else:
        size = 2 if block == 1 else 1
        name = ("1142-approve-second-audience-pairs.sql",
                "1146-approve-audience-third-mini-pair.sql",
                "1154-approve-mini-scope-03-canary.sql",
                "1169-approve-mini-scope-04-canary.sql")[block-1]
    script = (Path(__file__).resolve().parents[2] / "scripts" / name).read_text()
    keys = re.findall(r"'(pool-[0-9a-f]{64}|[0-9a-f]{64})'", script)
    assert len(set(keys)) == len(keys) == size * 7
    before = p.sql(grants, owner=True)

    def migrate(body):
        with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
            cur.execute("SET ROLE rate_test_migrator")
            cur.execute(body)

    with pytest.raises(p.driver.Error, match="roster or scope differs"):
        migrate(script)
    allowed = set()
    for i, row in enumerate(batches[:size]):
        bid, first, held, second, pair, tail, _ = keys[7*i:7*i+7]
        new = batches[size+i]
        allowed.add(new["canary"]["scope_sha256"])
        for original, fixture in ((bid, row["batch"]), (first, row["canary"]["scope_sha256"]),
                                  (held, row["held"]["scope_sha256"]), (second, new["batch"]),
                                  (pair, new["canary"]["scope_sha256"]), (tail, new["held"]["scope_sha256"])):
            script = script.replace(original, fixture)
    with pytest.raises(p.driver.Error, match="complete paired block"):
        migrate(script)
    assert p.sql(grants, owner=True) == before
    for i, row in enumerate(batches[:size]):
        bid, model = row["batch"], row["model"]
        b = _registrations(p, [bid])[bid]["batch"]
        for slot in range(2, 20):
            job = claim_eval(bid, b["harness_commit"], b["scenario_ids"], b["models"],
                             b["budgets"], {model: row["route"]}, model)
            assert job["slot"] == slot
            settle_eval(job, row["route"], f"{study}-{block}-later-{i}-{slot}", roster=bid,
                        other_roster="unrelated", plain_refused=True)
        records = p.sql("SELECT jsonb_agg(d.receipt::text ORDER BY j.slot) FROM collection_jobs j "
                        "JOIN collection_vault_dispatches d USING(job_id) WHERE j.batch_id=%s",
                        (bid,), owner=True)
        assert len(records) == 20
        proof = sha256(",".join(sha256(v.encode()).hexdigest() for v in records).encode()).hexdigest()
        script, count = re.subn(f"'{keys[7*i+6]}', [0-9]+, [0-9]+", f"'{proof}', 800, 1040", script)
        assert count == 1
    ledger = _ledger_fingerprints(p)
    with pytest.raises(p.driver.Error, match="signed evidence, bill or target differs"):
        migrate(script.replace(proof, "0"*64))
    assert p.sql(grants, owner=True) == before
    if study == "precedence" and block == 5:
        # Exercise the older three-model approval under rollback. Only the
        # replacement is committed, and the older approval must then fail.
        with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
            cur.execute("SET LOCAL ROLE rate_test_migrator")
            cur.execute(re.sub(r"(?m)^(BEGIN|COMMIT);$", "", script))
            conn.rollback()
        narrower = "1199-approve-glimmer-precedence-05-only.sql"
        replacement = (Path(__file__).resolve().parents[2] / "scripts" / narrower).read_text()
        assert re.findall(r"'(pool-[0-9a-f]{64}|[0-9a-f]{64})'", replacement) == keys
        # Reuse exactly the same fixture inputs and signed receipts in the narrower release.
        start = "  FOR arm IN SELECT * FROM (VALUES"
        end = "  ) AS expected("
        def fixture_values(text):
            return text.split(start, 1)[1].split(end, 1)[0]
        older = script
        script = replacement.replace(fixture_values(replacement), fixture_values(older))
        with pytest.raises(p.driver.Error, match="signed evidence, bill or target differs"):
            migrate(script.replace(proof, "0"*64))
        assert p.sql(grants, owner=True) == before
        allowed = {row["canary"]["scope_sha256"] for row in batches[size:2*size] if row["prefix"] == "VPG05"}
        assert len(allowed) == 1
    migrate(script)
    migrate(script)
    assert p.sql(grants, owner=True) == {k: dict(v, enabled=True) if k in allowed else v for k, v in before.items()}
    assert _ledger_fingerprints(p) == ledger
    if study == "precedence" and block == 5:
        with pytest.raises(p.driver.Error, match="wrong window inventory"):
            migrate(older)
    for row in batches[size:2*size]:
        if row["canary"]["scope_sha256"] not in allowed:
            assert row["prefix"] in ("VPM05", "VPN05")
            for phase in ("canary", "held"):
                with pytest.raises(p.driver.Error, match="receipt is not approved"):
                    operator((row["prefix"], phase))
            continue
        assert operator((row["prefix"], "canary"))["changed_count"] == 2
        assert state(p, row["batch"], row["model"])["eligible_slots"] == [0, 1]
        with pytest.raises(p.driver.Error, match="receipt is not approved"):
            operator((row["prefix"], "held"))
    if len(batches) > 2*size:
        with pytest.raises(p.driver.Error, match="receipt is not approved"):
            operator((batches[2*size]["prefix"], "canary"))
    else:
        assert study == "precedence" and block == 5
    with pytest.raises(p.driver.Error, match="next scope or activity differs"):
        migrate(script)

    if block >= 2 and study == "audience":
        with pytest.raises(p.driver.Error, match="receipt is not approved"):
            operator((f"ASN{block:02d}", "canary"))
    opened = [row for row in batches[size:2*size] if row["canary"]["scope_sha256"] in allowed]
    for i, row in enumerate(opened):
        bid, model = row["batch"], row["model"]
        b = _registrations(p, [bid])[bid]["batch"]
        for slot in range(2):
            job = claim_eval(bid, b["harness_commit"], b["scenario_ids"], b["models"],
                             b["budgets"], {model: row["route"]}, model)
            assert (job["slot"], job["attempt"]) == (slot, 1)
            settle_eval(job, row["route"], f"{study}-{block}-pair-{i}-{slot}", roster=bid,
                        other_roster="unrelated", plain_refused=True)
    if study == "precedence":
        _check_precedence_opening(p, opened, grants, operator, block=block)
        if block < 5:
            _check_second_block(p, batches[3:], grants, operator, claim_eval, settle_eval, study, block=block+1)
    else:
        _check_audience_opening(p, batches[size:], grants, operator, block=block)
        if block == 1:
            _check_second_block(p, batches[2::2], grants, operator, claim_eval, settle_eval, study, block=2)
        elif block < 4:
            _check_second_block(p, batches[1:], grants, operator, claim_eval, settle_eval, study, block=block+1)


def _check_cancel_fresh_sales(p):
    scripts = Path(__file__).resolve().parents[2] / "scripts"

    def migrate(number):
        with closing(p.driver.connect(**p.dsn)) as conn:
            conn.autocommit = True
            with conn.cursor() as cur:
                cur.execute("SET ROLE rate_test_migrator")
                cur.execute(next(scripts.glob(f"{number}-*.sql")).read_text())

    grants = "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s"
    before = p.sql(grants, owner=True)
    migrate(1188)
    with pytest.raises(p.driver.Error, match="832 registration or opening differs"):
        migrate(1201)
    migrate(1191)
    both = p.sql(grants, owner=True)
    new = both.keys() - before.keys()
    assert len(new) == 238
    opened = {k for k in new if both[k]["enabled"]}
    assert len(opened) == 6 and sum(both[k]["slot_count"] for k in opened) == 12
    ledger = _ledger_fingerprints(p)
    migrate(1201)
    migrate(1201)
    assert p.sql(grants, owner=True) == {k: dict(v, enabled=False) if k in opened else v for k, v in both.items()}
    assert _ledger_fingerprints(p) == ledger
    for later in (1189, 1190, 1192, 1193):
        with pytest.raises(p.driver.Error, match="open windows differ"):
            migrate(later)


def _check_disabled_muse_studies(p):
    """Freeze two invented Muse scopes after 1201 and check every opening stays disabled."""
    from scripts import muse_study_registration as registration
    from tests.test_muse_study_registration import synthetic

    def migrate(sql):
        with closing(p.driver.connect(**p.dsn)) as conn:
            conn.autocommit = True
            with conn.cursor() as cur:
                cur.execute("SET ROLE rate_test_migrator")
                cur.execute(sql)

    grants = "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s"
    old = p.sql(grants, owner=True)
    ledger = _ledger_fingerprints(p)
    for stem, sizes in (("WF", (4, 16) + (20,) * 23), ("EO", (2, 4, 20, 6))):
        with TemporaryDirectory() as tmp:
            options = synthetic(Path(tmp), sizes=sizes, stem=stem)
            raw, files, sql = registration.plan(Path(tmp), **options)
            _, _, different_source = registration.plan(Path(tmp), **dict(options, source="c" * 40))
        rows = json.loads(raw)["batches"]
        with pytest.raises(p.driver.Error, match="registration digest mismatch"):
            migrate(sql.replace('"repeat":1', '"repeat":2', 1))
        with pytest.raises(p.driver.Error, match="registration differs"):
            migrate(sql.replace(options["source"], "c" * 40, 1))
        migrate(sql)
        migrate(sql)
        with pytest.raises(p.driver.Error, match="conflicting scenario identity"):
            migrate(different_source)
        new = p.sql(grants, owner=True)
        assert {k: new[k] for k in old} == old
        assert new.keys() - old.keys() == {sha256(v).hexdigest() for v in files.values()}
        assert all(not new[k]["enabled"] for k in new.keys() - old.keys())
        native = _registrations(p, [r["batch"] for r in rows])
        for r in rows:
            registered = native[r["batch"]]
            assert registered["batch"]["harness_commit"] == options["source"]
            assert registered["batch"]["scenario_ids"] == [f"{r['prefix']}-s{i+1}" for i in range(r["slots"])]
            assert registered["roster"]["route_map"] == {registration.MODEL: registration.ROUTE}
            assert registered["roster"]["slot_caps"] == {registration.MODEL: registration.CAP}
            assert state(p, r["batch"], registration.MODEL)["eligible_slots"] == []
        for data in files.values():
            with pytest.raises(p.driver.Error, match="receipt is not approved"):
                with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
                    cur.execute("SET LOCAL ROLE arena_queue_priority")
                    cur.execute("SELECT arena_ops.prioritize_registered_draws(%s,true)", (data.decode(),))
        assert _ledger_fingerprints(p) == ledger
        old = new

    # Apply the exact contract inventory in the migrated disposable ledger.
    sql = (Path(__file__).resolve().parents[2] / "scripts/1238-register-muse-contract-disabled.sql").read_text()
    batches = json.loads(sql.split("$pins$")[1])["batches"]
    assert len(batches) == 30
    migrate(sql)
    migrate(sql)
    after = p.sql(grants, owner=True)
    assert {k: after[k] for k in old} == old
    scopes = {b[k]["scope_sha256"] for b in batches for k in ("canary", "held")}
    assert len(scopes) == 60 and after.keys() - old.keys() == scopes
    assert not any(after[k]["enabled"] for k in scopes)
    assert all(state(p, b["batch"], registration.MODEL)["eligible_slots"] == [] for b in batches)
    assert _ledger_fingerprints(p) == ledger

    _check_investigation_opening(p, migrate, grants)


def _check_investigation_opening(p, migrate, grants):
    """Apply the real IS inventory in the disposable database. No private inputs needed."""
    from scripts.collection_queue_receipts import prepare

    scripts = Path(__file__).resolve().parents[2] / "scripts"
    register = (scripts / "1202-register-muse-investigation-disabled.sql").read_text()
    opening = (scripts / "1203-approve-is000-investigation-opening.sql").read_text()
    batches = json.loads(register.split("$pins$")[1])["batches"]

    def prioritize(index, part, apply=False):
        batch = batches[index]
        prefix, scope = batch["prefix"], batch[part]
        start, stop = scope["start"], scope["stop"]
        label = f"base-skills-muse-{prefix.lower()}-{start}-{stop}"
        slots = [[batch["batch"], i, f"{prefix}-s{i+1}", batch["model"], 1, 22500]
                 for i in range(start, stop)]
        doc, summary = prepare(label, slots)
        assert summary["scope_sha256"] == scope["scope_sha256"]
        raw = json.dumps(doc, indent=2, sort_keys=True) + "\n"
        with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
            cur.execute("SET LOCAL ROLE arena_queue_priority")
            cur.execute("SELECT arena_ops.prioritize_registered_draws(%s,%s)", (raw, apply))
            return cur.fetchone()[0]

    with pytest.raises(p.driver.Error, match="IS scope inventory differs"):
        migrate(opening)
    ledger = _ledger_fingerprints(p)
    # The inventory commits before validation. A crash here must not allow the opening.
    migrate(register.split("-- Release the access-exclusive lock", 1)[0])
    with pytest.raises(p.driver.Error, match="IS registration incomplete"):
        migrate(opening)
    migrate(register)
    before = p.sql(grants, owner=True)
    with pytest.raises(p.driver.Error, match="receipt is not approved"):
        prioritize(0, "canary", True)
    for first, other in (("45000", "45001"), ("deepinfra/fp4", "other"), ("a22f1b81b", "b22f1b81b")):
        with pytest.raises(p.driver.Error, match="IS (scope inventory|batch or route) differs"):
            migrate(opening.replace(first, other))
    migrate(opening)
    migrate(opening)
    before[batches[0]["canary"]["scope_sha256"]]["enabled"] = True
    assert p.sql(grants, owner=True) == before
    assert _ledger_fingerprints(p) == ledger
    for index, part in ((0, "held"), (1, "canary"), (8, "canary")):
        with pytest.raises(p.driver.Error, match="receipt is not approved"):
            prioritize(index, part, True)
    assert prioritize(0, "canary")["action_counts"] == {"add": 2}
    assert prioritize(0, "canary", True)["changed_count"] == 2
    assert prioritize(0, "canary")["action_counts"] == {"already_first": 2}
    with pytest.raises(p.driver.Error, match="already has activity"):
        migrate(opening)


def _check_investigation_continuation(p, claim, settle):
    """Only the two simulated opening signatures can release the next 32 test positions."""
    from scripts.collection_queue_receipts import prepare

    scripts = Path(__file__).resolve().parents[2] / "scripts"
    plan = json.loads((scripts / "1202-register-muse-investigation-disabled.sql").read_text().split("$pins$")[1])
    batches = plan["batches"]
    release = (scripts / "1211-is-pilot-after-opening.sql").read_text()

    def migrate(sql):
        with closing(p.driver.connect(**p.dsn)) as db, db.cursor() as cur:
            db.autocommit = True
            cur.execute("SET ROLE rate_test_migrator")
            cur.execute(sql)

    def window(i, part, apply=False):
        b = batches[i]
        w = b[part]
        prefix, batch, model = b["prefix"], b["batch"], b["model"]
        slots = [[batch, j, f"{prefix}-s{j+1}", model, 1, 22500] for j in range(w["start"], w["stop"])]
        scope = f"base-skills-muse-{prefix.lower()}-{w['start']}-{w['stop']}"
        doc, summary = prepare(scope, slots)
        assert summary["scope_sha256"] == w["scope_sha256"]
        with p.driver.connect(**p.dsn) as db, db.cursor() as cur:
            cur.execute("SET LOCAL ROLE arena_queue_priority")
            cur.execute("SELECT arena_ops.prioritize_registered_draws(%s,%s)",
                        (json.dumps(doc, sort_keys=True, indent=2)+"\n", apply))
            return cur.fetchone()[0]

    with pytest.raises(p.driver.Error, match="approved original activity"):
        migrate(release)
    first = batches[0]
    bid, model = first["batch"], first["model"]
    for j in range(2):
        job = claim(bid, plan["source"], [f"IS000-s{k+1}" for k in range(20)], [model]*20,
                    {model:22500}, {model:first["route"]}, model)
        assert job["slot"] == j and job["attempt"] == 1
        settle(job, first["route"], f"is-opening-{j}", roster=bid, other_roster=batches[1]["batch"],
               plain_refused=True)
    with pytest.raises(p.driver.Error, match="signed evidence"):
        migrate(release)
    values = p.sql("SELECT jsonb_agg(d.receipt::text ORDER BY j.slot) FROM public.collection_jobs j "
                   "JOIN public.collection_vault_dispatches d USING(job_id) WHERE j.batch_id=%s",
                   (bid,), owner=True)
    pin = sha256(",".join(sha256(x.encode()).hexdigest() for x in values).encode()).hexdigest()
    fixture = release.replace("e784442d419c863f55f1b8d023ec8a14340da070e3a89a3adbb1e740f8e80c42", pin)
    with pytest.raises(p.driver.Error, match="signed evidence"):
        migrate(fixture)
    fixture = fixture.replace("bigint := 11564;", "bigint := 80;").replace("bigint := 15034;", "bigint := 104;")
    ledger = _ledger_fingerprints(p)
    migrate(fixture)
    migrate(fixture)
    assert _ledger_fingerprints(p) == ledger
    assert window(0, "held")["action_counts"] == {"add": 18}
    for i in range(1, 8):
        assert window(i, "canary")["action_counts"] == {"add": 2}
        with pytest.raises(p.driver.Error, match="receipt is not approved"):
            window(i, "held")
    for i in (8, 127):
        with pytest.raises(p.driver.Error, match="receipt is not approved"):
            window(i, "canary")
    assert window(0, "held", True)["changed_count"] == 18
    with pytest.raises(p.driver.Error, match="approved original activity"):
        migrate(fixture)

    release = (scripts / "1215-is-investigation-phase-2.sql").read_text()
    with pytest.raises(p.driver.Error, match="approved original activity"):
        migrate(release)
    for i in range(8):
        b = batches[i]
        if i:
            assert window(i, "canary", True)["changed_count"] == 2
        for j in (range(2) if i else range(2, 20)):
            job = claim(b["batch"], plan["source"], [f"{b['prefix']}-s{k+1}" for k in range(20)],
                        [model]*20, {model:22500}, {model:b["route"]}, model)
            assert job["slot"] == j and job["attempt"] == 1
            settle(job, b["route"], f"is-opening-{i}-{j}", roster=b["batch"],
                   other_roster=batches[8]["batch"], plain_refused=True)
    with pytest.raises(p.driver.Error, match="signed evidence"):
        migrate(release)
    values = p.sql('SELECT jsonb_agg(d.receipt::text ORDER BY j.batch_id COLLATE "C", j.slot) '
                   'FROM public.collection_jobs j JOIN public.collection_vault_dispatches d USING(job_id) '
                   'WHERE j.batch_id=ANY(%s)', ([b["batch"] for b in batches[:8]],), owner=True)
    assert len(values) == 34
    pin = sha256(",".join(sha256(x.encode()).hexdigest() for x in values).encode()).hexdigest()
    fixture = release.replace("c8ce33019b04d02559b314c40c6906cb4e3710e5e993538a95ea98572342cc29", pin)
    with pytest.raises(p.driver.Error, match="signed evidence"):
        migrate(fixture)
    fixture = fixture.replace("bigint := 110453;", "bigint := 1360;").replace("bigint := 143604;", "bigint := 1768;")
    ledger = _ledger_fingerprints(p)
    migrate(fixture)
    migrate(fixture)
    assert _ledger_fingerprints(p) == ledger
    for i in range(1,8):
        assert window(i, "held")["action_counts"] == {"add":18}
    for i in (8,127):
        for part in ("canary", "held"):
            with pytest.raises(p.driver.Error, match="receipt is not approved"):
                window(i, part)
    assert window(1, "held", True)["changed_count"] == 18
    with pytest.raises(p.driver.Error, match="approved original activity"):
        migrate(fixture)

    release = (scripts / "1219-is-investigation-phase-3.sql").read_text()
    with pytest.raises(p.driver.Error, match="approved original activity"):
        migrate(release)
    for i in range(1, 8):
        b = batches[i]
        if i > 1:
            assert window(i, "held", True)["changed_count"] == 18
        for j in range(2, 20):
            job = claim(b["batch"], plan["source"], [f"{b['prefix']}-s{k+1}" for k in range(20)],
                        [model]*20, {model:22500}, {model:b["route"]}, model)
            assert job["slot"] == j and job["attempt"] == 1
            settle(job, b["route"], f"is-phase3-{i}-{j}", roster=b["batch"],
                   other_roster=batches[8]["batch"], plain_refused=True)
    with pytest.raises(p.driver.Error, match="signed evidence"):
        migrate(release)
    values = p.sql('SELECT jsonb_agg(d.receipt::text ORDER BY j.batch_id COLLATE "C", j.slot) '
                   'FROM public.collection_jobs j JOIN public.collection_vault_dispatches d USING(job_id) '
                   'WHERE j.batch_id=ANY(%s)', ([b["batch"] for b in batches[:8]],), owner=True)
    assert len(values) == 160
    pin = sha256(",".join(sha256(x.encode()).hexdigest() for x in values).encode()).hexdigest()
    fixture = release.replace("c0fb6054ec0e6f97baadda18aad5466508a3cf5cf1aec6e9809f29bfd236d432", pin)
    with pytest.raises(p.driver.Error, match="signed evidence"):
        migrate(fixture)
    fixture = fixture.replace("bigint := 493100;", "bigint := 6400;").replace("bigint := 641100;", "bigint := 8320;")
    ledger = _ledger_fingerprints(p)
    migrate(fixture)
    migrate(fixture)
    assert _ledger_fingerprints(p) == ledger
    for i in range(8, 128):
        assert window(i, "canary")["action_counts"] == {"add": 2}
        with pytest.raises(p.driver.Error, match="receipt is not approved"):
            window(i, "held")
    assert window(8, "canary", True)["changed_count"] == 2
    with pytest.raises(p.driver.Error, match="approved original activity"):
        migrate(fixture)

    release = (scripts / "1223-is-investigation-phase-4.sql").read_text()
    with pytest.raises(p.driver.Error, match="approved original activity"):
        migrate(release)
    for i in range(8, 128):
        b = batches[i]
        if i > 8:
            assert window(i, "canary", True)["changed_count"] == 2
        for j in range(2):
            job = claim(b["batch"], plan["source"], [f"{b['prefix']}-s{k+1}" for k in range(20)],
                        [model]*20, {model:22500}, {model:b["route"]}, model)
            assert job["slot"] == j and job["attempt"] == 1
            settle(job, b["route"], f"is-phase4-{i}-{j}", roster=b["batch"],
                   other_roster=batches[0]["batch"], plain_refused=True)
    with pytest.raises(p.driver.Error, match="signed evidence"):
        migrate(release)
    values = p.sql('SELECT jsonb_agg(d.receipt::text ORDER BY j.batch_id COLLATE "C", j.slot) '
                   'FROM public.collection_jobs j JOIN public.collection_vault_dispatches d USING(job_id) '
                   'WHERE j.batch_id=ANY(%s)', ([b["batch"] for b in batches[:128]],), owner=True)
    assert len(values) == 400
    pin = sha256(",".join(sha256(x.encode()).hexdigest() for x in values).encode()).hexdigest()
    fixture = release.replace("1b20b355d6ce8db118589b55d8306a12caea2060f885844f4d041c20963649d9", pin)
    with pytest.raises(p.driver.Error, match="signed evidence"):
        migrate(fixture)
    fixture = fixture.replace("bigint := 1183696;", "bigint := 16000;").replace("bigint := 1538981;", "bigint := 20800;")
    ledger = _ledger_fingerprints(p)
    migrate(fixture)
    migrate(fixture)
    assert _ledger_fingerprints(p) == ledger
    for i in range(8, 128):
        assert window(i, "held")["action_counts"] == {"add": 18}
    assert window(8, "held", True)["changed_count"] == 18
    with pytest.raises(p.driver.Error, match="approved original activity"):
        migrate(fixture)
