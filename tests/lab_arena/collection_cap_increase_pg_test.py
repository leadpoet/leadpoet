"""A signed raise lifts an active grant's lifetime limit once, with its keys, terms and history unchanged."""

from uuid import UUID

import pytest
from psycopg2.extras import Json

from lab_arena.collection_pool import LIVE_RESEARCH_POOL_SCOPE, POOL_TERMS_BY_RATE, raisable_terms, research_terms_by_rate
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_provider_credit_pg_test import proof
from tests.lab_arena.collection_rate_independent_pg_test import done, production_shape, rate_of, revoke
from tests.lab_arena.collection_rate_migration_pg_test import draw, enroll, grants, history, read, stack
from tests.lab_arena.collection_v3_governor_pg_test import claim
from tests.lab_arena.ranked_evaluation_vault_postgres_test import (  # noqa: F401 (pytest fixtures)
    current, db, digest, pool, ranked_pool,
)
from tests.lab_arena.collection_ordered_fallback_pg_test import select

OLD = POOL_TERMS_BY_RATE[15000][1]
FIXED = POOL_TERMS_BY_RATE[13000][1]
RAISABLE = raisable_terms(13000)


def signed(rid, hotkey, before, after, request_id):
    return {
        "schema_version": 1, "scope": "lab_arena.collection.increase.v1",
        "round_id": "finney:71:locked-collection:live", "hotkey": hotkey, "request_id": request_id,
        "timestamp": 1, "signature": "0" * 128,
        "body": {"registration_id": rid, "spend_limit_microusd": before,
                 "increase_microusd": after - before, "new_spend_limit_microusd": after},
    }


def raise_limit(p, grant, before, after, *, hotkey=None, owner=None, request_id=None, terms=RAISABLE):
    rid, enrolled = grant[0], grant[1]
    hotkey = hotkey or enrolled
    request_id = request_id or digest(f"{rid}:{before}:{after}:{hotkey}")[:32]
    return p.rpc("increase_cap", str(UUID(hex=request_id)), rid, hotkey, owner or enrolled, "live",
                 before, after, Json(signed(rid, hotkey, before, after, request_id)), terms)


def limit_of(p, rid):
    return p.sql("select array_agg(daily_cap_microusd) from collection_keys where registration_id=%s", (rid,), owner=True)


def statement(p, hotkey, rid):
    entries = p.rpc("statement", hotkey, "live")["enrollments"]
    return next(e for e in entries if e["registration_id"] == rid)


def test_raised_limit_funds_the_reserve_once_and_keeps_everything_else(ranked_pool):
    p = ranked_pool
    stack(p)
    production_shape(p)
    install(p, 880)
    install(p, 882)
    install(p, 886)
    install(p, 886)  # a second run changes nothing
    (old,) = grants(p, OLD)
    (normal,) = grants(p, FIXED)
    reserve = enroll(p, 4, 150, "our-reserve", priority=0)
    read(p, reserve[6].adapted["key_id"], 20_000_000)
    read(p, normal["key"], 0)
    # A grant signed above the published rate keeps its signed limit: a raise would extend that rate.
    legacy, (legacy_limit,) = (old["rid"], old["hotkey"]), limit_of(p, old["rid"])
    assert raise_limit(p, legacy, legacy_limit, legacy_limit + 100) == {"error": "collection_cap_increase_unavailable"}
    assert raise_limit(p, legacy, legacy_limit, legacy_limit + 100, terms=raisable_terms(15000))["status"] == "increased"
    revoke(p, old["rid"])

    # The reserve funds one draw and its spending counts against its signed limit.
    token = "sha256:" + digest("raise-spend")
    select(p, "raise", 0, 0, 100)
    first = claim(p, "raise", epoch=205, token=token)
    assert first["registration_id"] == reserve[0] and rate_of(p, first["job_id"]) == 13000
    assert p.reserve(first, token, "gen", 100) == "reserved"
    p.record(first, token, "gen", 100, "gen-" + first["job_id"])
    p.finish(first, token, passed=False, epoch=205)
    assert statement(p, reserve[1], reserve[0])["available_microusd"] == 50
    before = history(p)
    assert done(p, draw(p, "raise", 1)) is None  # $0.000050 of signed room cannot fund a draw

    # One signed raise of 1,000 adds to the limit; spending so far still counts.
    assert raise_limit(p, reserve, 150, 1150) == {
        "status": "increased", "registration_id": reserve[0], "spend_limit_microusd": 1150}
    assert limit_of(p, reserve[0]) == [1150]
    entry = statement(p, reserve[1], reserve[0])
    assert (entry["spend_limit_microusd"], entry["available_microusd"], entry["priority"]) == (1150, 1050, 0)
    # The same signature again is acknowledged without a second raise.
    assert raise_limit(p, reserve, 150, 1150)["spend_limit_microusd"] == 1150
    assert limit_of(p, reserve[0]) == [1150]
    # Another request signed against the old limit cannot add again.
    assert raise_limit(p, reserve, 150, 1150, request_id="ab" * 16) == {"error": "collection_cap_changed"}
    assert raise_limit(p, reserve, 150, 2150, request_id="cd" * 16) == {"error": "collection_cap_changed"}
    assert limit_of(p, reserve[0]) == [1150]

    # The assignment path uses the raised limit right away, at the same priority and rate.
    job = done(p, claim(p, "raise", epoch=205))  # the slot that could not be funded before
    assert job["registration_id"] == reserve[0] and rate_of(p, job["job_id"]) == 13000
    # Normal funding still comes first once it has a balance.
    read(p, normal["key"], 20_000_000)
    assert done(p, draw(p, "raise", 2))["registration_id"] == normal["rid"]
    assert [row for row in history(p) if row["job"] in {r["job"] for r in before}] == before
    consent = p.sql("select consent from collection_registrations where registration_id=%s", (reserve[0],), owner=True)
    assert consent == reserve[4].adapted and consent["body"]["spend_limit_microusd"] == 150
    assert p.sql("select collection_cap_increases_v1(%s::uuid[])", ([reserve[0]],)) == {
        reserve[0]: [signed(reserve[0], reserve[1], 150, 1150, digest(f"{reserve[0]}:150:1150:{reserve[1]}")[:32])]}

    # Only the enrolled hotkey with its enrolled owner can raise it.
    other = enroll(p, 5, 100, "other-miner")
    assert raise_limit(p, reserve, 1150, 2150, hotkey=other[1]) == {"error": "registration_unknown"}
    assert raise_limit(p, reserve, 1150, 2150, owner=other[1]) == {"error": "collection_cap_increase_owner_changed"}
    # Signed amounts must match the call, and stay within the $10,000 maximum.
    assert raise_limit(p, reserve, 1150, 1150) == {"error": "collection_request_invalid"}
    assert raise_limit(p, reserve, 1150, 10_000_000_001) == {"error": "collection_request_invalid"}
    rid = reserve[0]
    forged = signed(rid, reserve[1], 1150, 9150, "ef" * 16)
    assert p.rpc("increase_cap", str(UUID(hex="ef" * 16)), rid, reserve[1], reserve[1], "live", 1150, 2150,
                 Json(forged), RAISABLE) == {"error": "collection_request_invalid"}
    # An open stored-prompt finding against the owner bars added funding on a sibling grant, as at enrollment.
    key = p.sql("select key_id from collection_keys where registration_id=%s", (reserve[0],), owner=True)
    call = p.sql("select request_id from collection_calls where job_id=%s limit 1", (first["job_id"],), owner=True)
    p.sql("insert into collection_logging_findings(job_id,request_id,registration_id,key_id,miner_hotkey,"
          "owner_coldkey,fingerprint) values (%s,%s,%s,%s,'sibling-hotkey',%s,%s)",
          (first["job_id"], call, reserve[0], key, other[1], "sha256:" + "0" * 64), owner=True)
    assert raise_limit(p, other, 100, 200) == {"error": "collection_logging_barred"}
    assert limit_of(p, other[0]) == [100]
    # A stopped grant cannot be raised.
    revoke(p, other[0])
    assert raise_limit(p, other, 100, 200) == {"error": "collection_cap_increase_revoked"}
    assert limit_of(p, other[0]) == [100]
    assert limit_of(p, reserve[0]) == [1150]

    # The miner service role cannot touch the raise table directly.
    with pytest.raises(Exception, match="permission denied"):
        p.sql("select count(*) from collection_cap_increases")


def test_model_consent_fixes_a_limit_even_when_the_rate_allows_a_raise(ranked_pool):
    from tests.lab_arena.provider_inference_authority_postgres_test import _enroll

    p = ranked_pool
    stack(p)
    production_shape(p)
    for version in (880, 882, 886):
        install(p, version)
    grant, consent, _ = _enroll(p, 7, model="*")
    assert grant[4].adapted["body"]["terms_sha256"] in RAISABLE
    before = consent["spend_limit_microusd"]
    assert raise_limit(p, grant, before, before + 1_000_000) == {"error": "collection_cap_increase_unavailable"}
    assert limit_of(p, grant[0]) == [before]
    assert statement(p, grant[1], grant[0])["revoked_at"] is None


def test_deepline_research_grant_raises_its_own_room(ranked_pool):
    p = ranked_pool
    stack(p)
    production_shape(p)
    install(p, 880)
    install(p, 882)
    install(p, 886)
    terms = research_terms_by_rate("deepline")[13000][1]
    grant = list(p.enrollment(7, 0, 5_000_000, alter={
        "task_scope": LIVE_RESEARCH_POOL_SCOPE, "terms_sha256": terms, "funded_provider": "deepline"}))
    tool = dict(grant[6].adapted, ciphertext_b64="lov1.deepline-fixture", provider_credit=proof("deepline-account", 5_000_000))
    grant[6], grant[7] = None, Json(tool)
    result = p.rpc("register", *grant)
    assert result.get("status") == "enrolled", result
    entry = statement(p, grant[1], grant[0])
    assert (entry["funded_provider"], entry["spend_limit_microusd"], entry["available_microusd"]) == (
        "deepline", 5_000_000, 5_000_000)
    assert raise_limit(p, grant, 5_000_000, 55_000_000)["spend_limit_microusd"] == 55_000_000
    entry = statement(p, grant[1], grant[0])
    assert (entry["spend_limit_microusd"], entry["available_microusd"], entry["priority"]) == (
        55_000_000, 55_000_000, 0)
    assert p.sql("select provider from collection_keys where registration_id=%s", (grant[0],), owner=True) == "deepline"
