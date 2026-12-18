"""Migration 1022: the generic job lane's one-time guard branches (approval 1) and its caps at claim time.

Migration 1022 patches guards whose live text comes from the whole roster chain, so these checks run at
the end of collection_evaluation_release_pg_test's end-to-end test, after every named roster is
installed and has paid. That test calls ``spec_lane_after_named_rosters``.
"""

import copy
from contextlib import closing
import json
from pathlib import Path
import re
from uuid import uuid4

from psycopg2.extras import Json
import pytest

from lab_arena import lab_job_spec as lane
from lab_arena.collection_pool import POOL_TERMS_BY_RATE
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_standing_pool_pg_test import digest
from tests.lab_arena.collection_v3_governor_pg_test import capacity
from tests.lab_arena.lab_job_spec1020_postgres_test import PACK, SCHEMA_FORMAT, SIGNER, SOURCES

MIGRATION = next(Path(__file__).resolve().parents[2].joinpath("scripts").glob("1022-*.sql"))
PATCH = re.compile(r"\('public\.(\w+)\(([^']*)\)'::regprocedure,\s*\$m\$(.*?)\$m\$,\s*\$r\$(.*?)\$r\$\)", re.S)
EXPERIMENT_TERMS = POOL_TERMS_BY_RATE[12500][1]   # the terms hash every evaluation roster batch carries
MODEL, ROUTE, CAP = "vendor/model-a", "deepinfra/fp8", 20_000
TARGET = ("SELECT jsonb_build_array(status,public.collection_pool_target_v1(job_id),reward_rate_bps) "
          "FROM collection_jobs WHERE job_id=%s")
UNTOUCHED = (  # reward, quote, rate and release objects the guard change must leave byte-identical
    "public.collection_reward_quotes_v1(bigint)",
    "public.collection_pool_reward_rate_bps_v1()",
    "public.collection_pool_target_v1(uuid)",
    "public.collection_standing_grant_rate_bps_v1(text)",
    "public.collection_evaluation_release_v1(text)",
    "public.collection_held_evaluation_draws_v1()",
    "public.collection_consume_evaluation_request_v2(uuid,text,text,text,text,text,text,text,bigint,uuid,text,text,text)",
    "public.collection_evaluation_canary_complete_v1(text)",
    "public.collection_finish_v1(uuid,text,text,jsonb,text,bigint)",
)


def patches():
    text = MIGRATION.read_text()
    block = text[text.index("CREATE TEMP TABLE spec1022_patches"):text.index(") AS p(fn,marker,replacement);")]
    found = [(f"public.{name}({args})", marker, replacement) for name, args, marker, replacement in PATCH.findall(block)]
    assert len(found) == 9
    return found


def definitions(p, signatures):
    return {s: p.sql("SELECT pg_get_functiondef(%s::regprocedure)", (s,), owner=True) for s in signatures}


def as_migrator(p, *queries):
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
        cur.execute("SET ROLE rate_test_migrator")
        cur.execute("SET LOCAL lab_job_spec.cap_migration='9999'")
        for query in queries:
            cur.execute(query)
        conn.commit()


def spec(experiment, *, max_spend, repeats=2, max_leases=3):
    normalized = lane.normalize_pack(PACK, {"content_sources": SOURCES})
    body = {
        "schema": lane.SCHEMA, "purpose": "evaluation", "use": "evaluation_only", "experiment": experiment,
        "case_pack_sha256": lane.pack_sha256(normalized),
        "arms": [{"provider": "openrouter", "model": MODEL, "route": ROUTE, "revision": MODEL + "-20261201", "path": "E",
                  "settings": {"max_tokens": 4096, "reasoning": None, "temperature": None, "top_p": None,
                               "seed": None, "tool_mode": "json_action", "response_format": SCHEMA_FORMAT},
                  "max_price": {"prompt": 1, "completion": 4, "request": 0}, "slot_cap_microusd": CAP}],
        "repeats": repeats, "max_turns": 4, "canary": copy.deepcopy(lane.CANARY),
        "failure_policy": {"window": 10, "same_issue": 3, "cooldown_s": 900, "max_cooldown_s": 21600,
                           "failed_probes_to_review": 3, "retry_uncharged": 2, "max_leases_per_slot": max_leases},
        "route_max_concurrent": {f"{MODEL}@{ROUTE}": 4},
        "max_spend_microusd": max_spend, "expires_at": "2099-01-01T00:00:00Z", "content_sources": copy.deepcopy(SOURCES),
    }
    document = json.loads(json.dumps(lane.sign_spec(SIGNER, body)))
    slots = lane.slots(lane.normalize_spec(body), lane.check_pack(lane.normalize_spec(body), PACK))
    return document, slots


def spec_lane_after_named_rosters(p, *, token, settle_eval, claim_named, prioritize, named_rosters, rr_batch):
    from lab_arena import collection_p_panel_spec, ranked_campaign

    install(p, 1020)
    found = patches()
    signatures = sorted({fn for fn, _, _ in found})
    before = definitions(p, signatures)
    validated = "SELECT jsonb_object_agg(conname,convalidated) FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass"
    checks_before = p.sql(validated, owner=True)
    untouched = definitions(p, UNTOUCHED)
    install(p, 1022)
    after = definitions(p, signatures)
    install(p, 1022)  # a second run changes nothing
    assert definitions(p, signatures) == after

    # 1. Each guard gained exactly its one spec branch: removing the inserted text restores it byte for byte.
    for fn in signatures:
        restored = after[fn]
        for name, marker, replacement in found:
            if name == fn:
                assert restored.count(replacement) == 1 and before[fn].count(marker) == 1
                restored = restored.replace(replacement, marker)
        assert restored == before[fn], fn
    assert definitions(p, UNTOUCHED) == untouched
    assert p.sql(validated, owner=True) == checks_before   # each CHECK keeps its validation state
    for name in ("collection_synthetic_key_scope", "collection_jobs_check5"):
        expr = p.sql("SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conrelid='public.collection_jobs'::regclass "
                     "AND conname=%s", (name,), owner=True)
        assert expr and "spec-[0-9a-f]{64}" in expr and "13000" in expr

    # 2. Nothing new is callable or readable by a runtime role.
    for role in ("lab_arena_service", "service_role", "anon", "authenticated"):
        assert p.sql("SELECT bool_or(has_function_privilege(%s,p.oid,'EXECUTE')) FROM pg_proc p "
                     "WHERE p.proname LIKE 'lab_job_spec_%%' AND p.proname NOT IN ('lab_job_spec_register_v1',"
                     "'lab_job_spec_disable_v1','lab_job_spec_breaker_reset_v1','lab_job_spec_state_v1',"
                     "'lab_job_spec_cap_v1','lab_job_spec_day_commitment_v1')",
                     (role,), owner=True) is False
        assert p.sql("SELECT has_table_privilege(%s,'public.lab_job_spec_consent_terms','SELECT,INSERT,UPDATE,DELETE')",
                     (role,), owner=True) is False

    # 3. A named roster still claims, settles and pays exactly as before (1018's Kimi r3 retry window).
    stage = "serving_kimi_p10_r3"
    nb_batch, nb_cases = named_rosters[stage][:2]
    (model, route), = collection_p_panel_spec.stage_routes(stage).items()
    window = prioritize(stage, "slots:135-141", True)
    assert (window["applied"], window["slot_count"]) == (True, 6)
    job = claim_named(stage, model)
    assert (job["batch_id"], job["slot"], job["scenario_id"]) == (nb_batch, 135, nb_cases[135])
    rate = job["reward_rate_bps"]
    named_job = job
    settle_eval(job, route, "named-after-1022", extra_turn_allowed=True, roster=nb_batch, other_roster=rr_batch,
                plain_refused=True)
    assert p.sql(TARGET, (job["job_id"],), owner=True) == ["accepted", -(-80 * rate // 10000), rate]
    assert model == ranked_campaign.KIMI_K31_PRO

    # 4. A registered spec writes its batch and roster rows, but no grant may fund it until a migration lists
    #    the grant's terms for the spec's purpose (approval 4).
    doc1, slots1 = spec("guard 1022 caps", max_spend=52_000)
    registered = p.sql("SELECT public.lab_job_spec_register_v1(%s,%s)", (Json(doc1), Json(slots1)))
    assert registered["status"] == "registered" and registered["slots"] == 4
    batch1 = registered["batch_id"]
    row = p.sql("SELECT to_jsonb(b) FROM collection_batches b WHERE batch_id=%s", (batch1,), owner=True)
    assert row["harness_commit"] == batch1[5:45] and row["models"] == [MODEL] * 4
    assert row["scenario_ids"] == ["spec-" + s["case_sha256"][7:] for s in slots1]
    assert row["budgets"] == {MODEL: CAP} and row["prices"] == {MODEL: 0} and row["experiment_terms_hash"] == EXPERIMENT_TERMS
    roster = p.sql("SELECT to_jsonb(e) FROM collection_evaluation_rosters e WHERE batch_id=%s", (batch1,), owner=True)
    assert (roster["route_map"], roster["slot_caps"], roster["canary_slots"]) == ({MODEL: ROUTE}, {MODEL: CAP}, [0, 1])
    is_spec = "SELECT public.lab_job_spec_batch_v1(%s)"
    assert p.sql(is_spec, (batch1,), owner=True) is True
    assert p.sql(is_spec, (named_job["batch_id"],), owner=True) is False

    def claim(batch, expected="*", **override):
        b = p.sql("SELECT to_jsonb(b) FROM collection_batches b WHERE batch_id=%s", (batch,), owner=True)
        args = dict(cases=b["scenario_ids"], models=b["models"], prices=b["prices"], budgets=b["budgets"],
                    terms=EXPERIMENT_TERMS, routes={MODEL: ROUTE})
        args.update(override)
        assert capacity(p, epoch=205, amount=1_000_000_000)
        return p.rpc("governed_claim", str(uuid4()), token, batch, "live", b["harness_commit"],
                     Json(args["cases"]), Json(args["models"]), Json(args["prices"]), Json(args["budgets"]),
                     args["terms"], expected, 205, Json(args["routes"]))

    assert claim(batch1) is None
    grants = p.sql("SELECT jsonb_agg(DISTINCT jsonb_build_array(consent#>>'{body,terms_sha256}',consent#>>'{body,task_scope}')) "
                   "FROM collection_registrations WHERE mode='live' AND revoked_at IS NULL", owner=True)
    assert grants
    as_migrator(p, *("INSERT INTO public.lab_job_spec_consent_terms(terms_sha256,task_scope,purpose,accepted,migration) "
                     f"VALUES('{terms}','{scope}','evaluation',true,'9999')" for terms, scope in grants))
    assert claim(batch1, routes={MODEL: "other/route"}) == {"error": "batch_changed"}

    def settle(job, label, **kwargs):
        settle_eval(job, ROUTE, label, roster=job["batch_id"], other_roster=rr_batch, plain_refused=True, **kwargs)
        return p.sql(TARGET, (job["job_id"],), owner=True)

    # 5. Canary first, then the rest; billed and paid at verified cost x 1.30 through the unchanged rule.
    a = claim(batch1)
    b = claim(batch1)
    assert (a["slot"], a["attempt"], a["reward_rate_bps"], a["scenario_id"]) == (0, 1, 13000, row["scenario_ids"][0])
    assert b["slot"] == 1 and claim(batch1) is None   # slot 2 waits for both canary bills
    assert settle(a, "spec-canary-0", extra_turn_allowed=True) == ["accepted", 104, 13000]
    assert settle(b, "spec-canary-1") == ["accepted", 52, 13000]

    # 6. The per-spec cap holds on actual spend: running jobs count at their full draw, settled ones at cost.
    #    52,000 of emissions = 40,000 of cost: settled 120 + running 20,000 + a further 20,000 is over.
    c = claim(batch1)
    assert c["slot"] == 2 and claim(batch1) is None
    assert settle(c, "spec-2") == ["accepted", 52, 13000]
    d = claim(batch1)
    assert d["slot"] == 3
    assert settle(d, "spec-3")[0] == "accepted"
    assert claim(batch1) is None   # every slot is done

    # 7. The daily cap holds across specs: only a migration lowers or raises it.
    doc2, slots2 = spec("guard 1022 re-lease", max_spend=100_000, repeats=1)
    batch2 = p.sql("SELECT public.lab_job_spec_register_v1(%s,%s)", (Json(doc2), Json(slots2)))["batch_id"]
    spent_today = p.sql("SELECT public.lab_job_spec_exposure_v1(NULL,(clock_timestamp() AT TIME ZONE 'UTC')::date)", owner=True)
    assert 0 < spent_today < 1_000
    as_migrator(p, "INSERT INTO public.lab_job_spec_caps(kind,cap_microusd,migration) "
                   f"VALUES('daily',{(spent_today + CAP) * 13000 // 10000 - 1},'9999')")
    assert claim(batch2) is None
    as_migrator(p, "INSERT INTO public.lab_job_spec_caps(kind,cap_microusd,migration) VALUES('daily',500000000,'9999')")

    # 8. A 429 slot is leased again, at most three times; a charged failure never is.
    sealed = digest("lov1.ranked-evaluation-fixture")

    def fail(job, label, status, cost):
        req = digest("req-" + label)
        boot = str(uuid4())
        assert p.rpc("reserve_call", job["job_id"], token, "eval-0", "openrouter", req, 80)["status"] == "reserved"
        named = "SELECT public.collection_consume_evaluation_request_v1(" + ",".join(["%s"] * 14) + ")"
        core = (job["job_id"], token, "eval-0")
        rest = (sealed, job["miner_hotkey"], job["model"], ROUTE, 50, boot, job["batch_id"], job["scenario_id"], None, None)
        assert p.sql(named, (*core, digest("not-the-reserved-request"), *rest)) is None   # request hash differs
        assert p.sql(named, (*core, req, *rest))["authorized"]
        resp = digest("resp-" + label)
        doc = {"boot_id": boot, "standing_job": job["job_id"], "standing_request": "eval-0", "provider": "openrouter",
               "outcome": "response", "request_sha256": req, "response_sha256": resp, "response_status": status,
               "generation_id": "gen-" + label}
        assert p.rpc("record_vault_call", job["job_id"], token, "eval-0", resp, "gen-" + label, cost, status,
                     Json({"signature": "12" * 64, "public_key": "02" + "4" * 64, "document": doc}))
        assert p.rpc("finish", job["job_id"], token, "failed", Json({}), None, 205)["status"] == "failed"

    p.rpc("route_backoff", MODEL, ROUTE, 300)   # 773's back-off holds the spec's route as it holds any roster's
    assert claim(batch2) is None
    p.sql("UPDATE collection_route_backoff SET unavailable_until=clock_timestamp()-interval '1 hour' "
          "WHERE model=%s AND route=%s", (MODEL, ROUTE), owner=True)
    for attempt in (1, 2, 3):
        job = claim(batch2)
        assert (job["slot"], job["attempt"]) == (0, attempt)
        fail(job, f"spec-429-{attempt}", 429, None)
    job = claim(batch2)
    assert (job["slot"], job["attempt"]) == (1, 1)
    fail(job, "spec-charged", 200, 40)
    assert claim(batch2) is None   # slot 0 used its three leases, slot 1 was charged, the canary never paid

    # 9. A disabled spec stops claims.
    assert p.sql("SELECT public.lab_job_spec_disable_v1(%s,'test')", (doc1["spec_sha256"],))["status"] == "disabled"
    assert p.sql("SELECT public.lab_job_spec_enabled_v1(%s)", (batch1,), owner=True) is False
    assert claim(batch1) is None

    # 10. The job check refuses a forged row: spec marks outside a registered spec, or a slot that differs.
    forged = ("SELECT public.lab_job_spec_check_job_v1(jsonb_populate_record(NULL::public.collection_jobs,"
              "to_jsonb(j) || %s::jsonb)) FROM collection_jobs j WHERE job_id=%s")
    for change, message in (({"batch_id": named_job["batch_id"]}, "spec job outside a registered spec"),
                            ({"budget_microusd": CAP + 1}, "spec job differs from its registered slot"),
                            ({"attempt": 4}, "spec job differs from its registered slot"),
                            ({"reward_rate_bps": 12500}, "spec job differs from its registered slot")):
        with pytest.raises(p.driver.Error, match=message):
            p.sql(forged, (Json(change), d["job_id"]), owner=True)
