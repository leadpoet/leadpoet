"""Migration 1020: spec tables, SQL spend caps that only a migration raises, and usage v2."""

from contextlib import closing
import copy
import datetime
import json

import pytest
from psycopg2.extras import Json

from lab_arena import lab_job_spec as lane
from lab_arena.signing import LocalSigner
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_provider_credit_pg_test import proof, register
from tests.lab_arena.collection_single_cap_claim_pg_test import acquire, current, db, pool  # noqa: F401 (fixtures)
from tests.lab_arena.collection_v3_governor_pg_test import digest

SIGNER = LocalSigner.generate()
SCHEMA_FORMAT = {"type": "json_schema", "json_schema": {"name": "action", "strict": True,
                                                         "schema": {"type": "object"}}}
SOURCES = [{"id": "authored-1", "class": "synthetic_authored", "licence": "leadpoet-authored",
            "training_permitted": False}]
PACK = {"schema": lane.PACK_SCHEMA, "cases": [
    {"case_id": label, "sources": ["authored-1"], "messages": [
        {"role": "system", "content": "You are a sales analyst."}, {"role": "user", "content": text}]}
    for label, text in (("a", "Summarize this account."), ("b", "Rank these accounts."))]}


def spec_document(experiment, max_spend=lane.PER_SPEC_CAP_MICROUSD, expires="2099-01-01T00:00:00Z"):
    normalized = lane.normalize_pack(PACK, {"content_sources": SOURCES})
    body = {
        "schema": lane.SCHEMA, "purpose": "evaluation", "use": "evaluation_only", "experiment": experiment,
        "case_pack_sha256": lane.pack_sha256(normalized),
        "arms": [{"provider": "openrouter", "model": "vendor/model-a", "route": "deepinfra/fp8",
                  "revision": "vendor/model-a-20261201", "path": "E",
                  "settings": {"max_tokens": 4096, "reasoning": None, "temperature": None, "top_p": None,
                               "seed": None, "tool_mode": "json_action", "response_format": SCHEMA_FORMAT},
                  "max_price": {"prompt": 1, "completion": 4, "request": 0}, "slot_cap_microusd": 500_000}],
        "repeats": 2, "max_turns": 4, "canary": copy.deepcopy(lane.CANARY),
        "failure_policy": {"window": 10, "same_issue": 3, "cooldown_s": 900, "max_cooldown_s": 21600,
                           "failed_probes_to_review": 3, "retry_uncharged": 2, "max_leases_per_slot": 3},
        "route_max_concurrent": {"vendor/model-a@deepinfra/fp8": 4},
        "max_spend_microusd": max_spend, "expires_at": expires, "content_sources": copy.deepcopy(SOURCES),
    }
    document = lane.sign_spec(SIGNER, body)
    slots = lane.slots(lane.normalize_spec(body), lane.check_pack(lane.normalize_spec(body), PACK))
    return json.loads(json.dumps(document)), slots


@pytest.fixture
def specs(current):
    install(current, 1020)
    return current


def run(p, query, args=(), *, role="lab_arena_service"):
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
        cur.execute("SET ROLE " + role)
        cur.execute(query, args)
        result = cur.fetchone()[0] if cur.description else None
        conn.commit()
        return result


def registers(p, document, slots):
    return run(p, "SELECT public.lab_job_spec_register_v1(%s,%s)", (Json(document), Json(slots)))


def test_caps_are_seeded_at_100_and_500_dollars(specs):
    assert run(specs, "SELECT public.lab_job_spec_cap_v1('per_spec')") == 100_000_000
    assert run(specs, "SELECT public.lab_job_spec_cap_v1('daily')") == 500_000_000


@pytest.mark.parametrize("role", ["lab_arena_service", "service_role", "anon", "authenticated"])
def test_no_runtime_role_can_read_or_write_the_cap_table(specs, role):
    for query in ("SELECT count(*) FROM public.lab_job_spec_caps",
                  "INSERT INTO public.lab_job_spec_caps(kind,cap_microusd,migration) VALUES('per_spec',999000000,'1020')",
                  "UPDATE public.lab_job_spec_caps SET cap_microusd=999000000",
                  "DELETE FROM public.lab_job_spec_caps"):
        with pytest.raises(specs.driver.Error, match="permission denied"):
            run(specs, query, role=role)
    assert run(specs, "SELECT public.lab_job_spec_cap_v1('per_spec')") == 100_000_000


def test_the_owner_tripwire_and_a_migration_style_cap_raise(specs):
    # The boundary is privileges (above); this trigger catches an owner write made outside a migration.
    with pytest.raises(specs.driver.Error, match="lab_job_spec_caps_written_only_by_migration"):
        run(specs, "INSERT INTO public.lab_job_spec_caps(kind,cap_microusd,migration) VALUES('per_spec',999000000,'1020')",
            role="lab_arena_owner")
    for query in ("UPDATE public.lab_job_spec_caps SET cap_microusd=999000000", "DELETE FROM public.lab_job_spec_caps",
                  "TRUNCATE public.lab_job_spec_caps"):
        with pytest.raises(specs.driver.Error, match="append-only"):
            run(specs, query, role="lab_arena_owner")
    # A migration names itself in its own transaction and appends a row; the latest row wins.
    with closing(specs.driver.connect(**specs.dsn)) as conn, conn.cursor() as cur:
        cur.execute("SET ROLE rate_test_migrator")
        cur.execute("SET LOCAL lab_job_spec.cap_migration='9999'")
        cur.execute("INSERT INTO public.lab_job_spec_caps(kind,cap_microusd,migration) VALUES('per_spec',150000000,'9999')")
        conn.commit()
    assert run(specs, "SELECT public.lab_job_spec_cap_v1('per_spec')") == 150_000_000
    assert run(specs, "SELECT count(*) FROM public.lab_job_spec_caps", role="lab_arena_owner") == 3


def test_register_refuses_a_spec_above_the_per_spec_cap(specs):
    document, slots = spec_document("over", max_spend=lane.PER_SPEC_CAP_MICROUSD)
    document["max_spend_microusd"] = lane.PER_SPEC_CAP_MICROUSD + 1  # a forged body; the signature no longer matters here
    with pytest.raises(specs.driver.Error, match="lab_job_spec_over_per_spec_cap"):
        registers(specs, document, slots)


def test_register_holds_the_daily_cap_and_disabling_never_frees_room(specs):
    first = None
    for index in range(5):
        document, slots = spec_document("day %d" % index)
        result = registers(specs, document, slots)
        assert result["status"] == "registered" and result["slots"] == 4
        first = first or document["spec_sha256"]
    sixth, slots = spec_document("day 5")
    with pytest.raises(specs.driver.Error, match="lab_job_spec_over_daily_cap"):
        registers(specs, sixth, slots)
    # A disabled spec may already have spent, so its commitment stays in the day's sum.
    run(specs, "SELECT public.lab_job_spec_disable_v1(%s,%s)", (first, "test"))
    assert run(specs, "SELECT public.lab_job_spec_state_v1(%s)->'enabled'", (first,)) is False
    with pytest.raises(specs.driver.Error, match="lab_job_spec_over_daily_cap"):
        registers(specs, sixth, slots)


def test_register_is_idempotent_and_never_edits(specs):
    document, slots = spec_document("idempotent", max_spend=1_000_000)
    assert registers(specs, document, slots)["batch_id"] == "pool-" + document["spec_sha256"][7:]
    assert registers(specs, document, slots)["status"] == "already_registered"
    changed = dict(document, experiment="changed")
    with pytest.raises(specs.driver.Error, match="lab_job_spec_conflict"):
        registers(specs, changed, slots)
    assert run(specs, "SELECT count(*) FROM public.lab_job_spec_slots WHERE spec_sha256=%s",
               (document["spec_sha256"],), role="lab_arena_owner") == 4
    for table in ("lab_job_specs", "lab_job_spec_slots"):
        with pytest.raises(specs.driver.Error, match="append-only"):
            run(specs, "DELETE FROM public." + table, role="lab_arena_owner")


@pytest.mark.parametrize("damage,reason", [
    (lambda d, s: d.pop("signature"), "lab_job_spec_document_invalid"),
    (lambda d, s: d.pop("expires_at"), "lab_job_spec_document_invalid"),
    (lambda d, s: d.update(spec_sha256="sha256:nothex"), "lab_job_spec_document_invalid"),
    (lambda d, s: s[1].update(slot=7), "lab_job_spec_slots_invalid"),
    (lambda d, s: s[0].update(arm=1), "lab_job_spec_slots_invalid"),
    (lambda d, s: s[0].update(draw_cap_microusd=1), "lab_job_spec_slot_cap_invalid"),
    (lambda d, s: s[0].update(slot=1.5), "lab_job_spec_slots_invalid"),
    (lambda d, s: s[0].update(job_id="not-a-uuid"), "lab_job_spec_slots_invalid"),
    (lambda d, s: s[0].update(draw_cap_microusd="lots"), "lab_job_spec_slots_invalid"),
    # Path E is evaluation only: a direct RPC cannot pair an evaluation spec with a Path T arm.
    (lambda d, s: d["arms"][0].update(path="T"), "lab_job_spec_document_invalid"),
])
def test_register_refuses_malformed_documents_and_slots(specs, damage, reason):
    document, slots = spec_document("malformed", max_spend=1_000_000)
    damage(document, slots)
    with pytest.raises(specs.driver.Error, match=reason):
        registers(specs, document, slots)
    assert run(specs, "SELECT count(*) FROM public.lab_job_specs", role="lab_arena_owner") == 0


def test_register_refuses_an_expired_spec(specs):
    document, slots = spec_document("expired", max_spend=1_000_000, expires="2099-01-01T00:00:00Z")
    document["expires_at"] = "2001-01-01T00:00:00Z"
    with pytest.raises(specs.driver.Error, match="lab_job_spec_expired"):
        registers(specs, document, slots)


def test_breaker_reset_appends_for_a_known_route_only(specs):
    document, slots = spec_document("reset", max_spend=1_000_000)
    registers(specs, document, slots)
    spec = document["spec_sha256"]
    assert run(specs, "SELECT public.lab_job_spec_breaker_reset_v1(%s,%s,%s,%s)->>'status'",
               (spec, "vendor/model-a", "deepinfra/fp8", "probe fixed")) == "reset"
    with pytest.raises(specs.driver.Error, match="lab_job_spec_route_unknown"):
        run(specs, "SELECT public.lab_job_spec_breaker_reset_v1(%s,%s,%s,%s)", (spec, "vendor/model-a", "other", "x"))


def test_usage_v2_is_bound_to_the_lease_and_the_receipt(specs):
    p = specs
    register(p, 1, 1, 100_000, proof("usage-v2", 100_000))
    token = "sha256:" + digest("usage-v2-token")
    job = acquire(p, "usage-v2", token=token)
    assert job and p.reserve(job, token, "generate-1", 40) == "reserved"
    p.record(job, token, "generate-1", 20, "gen-usage-v2")
    usage = {"generation_id": "gen-usage-v2", "prompt_tokens": 120, "cached_prompt_tokens": 100,
             "completion_tokens": 30, "reasoning_tokens": 12, "finish_reason": "stop",
             "native_finish_reason": "stop", "provider_name": "DeepInfra", "total_cost_microusd": 20}
    call = "SELECT public.collection_record_call_usage_v2(%s,%s,%s,%s)"
    assert run(p, call, (job["job_id"], token, "generate-1", Json(usage)))["status"] == "recorded"
    assert run(p, call, (job["job_id"], token, "generate-1", Json(usage)))["status"] == "recorded"
    with pytest.raises(p.driver.Error, match="collection_usage_conflict"):
        run(p, call, (job["job_id"], token, "generate-1", Json(dict(usage, completion_tokens=31))))
    with pytest.raises(p.driver.Error, match="collection_usage_without_completed_call"):
        run(p, call, (job["job_id"], token, "generate-1", Json(dict(usage, generation_id="gen-other"))))
    with pytest.raises(p.driver.Error, match="invalid_collection_lease"):
        run(p, call, (job["job_id"], "sha256:" + "0" * 64, "generate-1", Json(usage)))
    for bad in (dict(usage, plugin="web"), dict(usage, prompt_tokens=1.5), dict(usage, completion_tokens="30"),
                dict(usage, finish_reason=7)):
        with pytest.raises(p.driver.Error, match="collection_usage_invalid"):
            run(p, call, (job["job_id"], token, "generate-1", Json(bad)))
    with pytest.raises(p.driver.Error, match="append-only"):
        run(p, "DELETE FROM public.collection_call_usage_v2", role="lab_arena_owner")


def test_1020_leaves_every_installed_guard_and_reward_function_unchanged(current):
    # Some of these are created after the fixture's last migration; every one present must stay identical.
    guarded = ("collection_governed_claim_v1", "collection_verified_generator_bill_v1",
               "collection_reward_job_guard_v1", "collection_consume_evaluation_request_v1",
               "collection_dispatch_vault_reservation_v1", "collection_evaluation_job_guard_v1",
               "collection_reward_quotes_v1", "collection_pool_reward_rate_bps_v1")
    query = ("SELECT coalesce(jsonb_object_agg(p.oid::regprocedure::text,md5(pg_get_functiondef(p.oid))),'{}') "
             "FROM pg_proc p WHERE p.proname = ANY(%s)")
    before = run(current, query, (list(guarded),), role="lab_arena_owner")
    install(current, 1020)
    assert run(current, query, (list(guarded),), role="lab_arena_owner") == before
