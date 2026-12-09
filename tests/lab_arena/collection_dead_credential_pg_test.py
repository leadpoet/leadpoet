"""A priority-1 key that OpenRouter keeps refusing (401) stops receiving work (901)."""

from tests.lab_arena.collection_ordered_fallback_pg_test import install, select
from tests.lab_arena.collection_rate_migration_pg_test import NEW, enroll, grants, read, stack
from tests.lab_arena.collection_standing_pool_pg_test import digest
from tests.lab_arena.collection_v3_governor_pg_test import claim
from tests.lab_arena.ranked_evaluation_vault_postgres_test import (  # noqa: F401 (pytest fixtures)
    current, db, pool, ranked_pool,
)


def draw(p, name, slot):
    select(p, name, slot, 0, 100)
    token = "sha256:" + digest(name + str(slot))
    job = claim(p, name, epoch=205, token=token)
    return dict(job, token=token) if job else job


def answer(p, job, key, request, hours_ago, status):
    p.sql(
        """insert into collection_calls(job_id,request_id,provider,key_id,request_hash,reserved_microusd,created_at)
             values(%s,%s,'openrouter',%s,%s,1,now()-(%s*interval '1 hour'))""",
        (job, request, key, digest(request), hours_ago), owner=True,
    )
    p.sql(
        """insert into collection_call_receipts(job_id,request_id,response_hash,http_status,cost_microusd)
             values(%s,%s,%s,%s,0)""",
        (job, request, digest(request + "reply"), status), owner=True,
    )


def room(p, key):
    return p.sql(
        "select coalesce(jsonb_agg(provider_room),'[]') from collection_provider_rooms_v1() where key_id=%s",
        (key,), owner=True,
    )


def test_dead_priority_one_key_gives_work_to_healthy_then_priority_zero_keys(ranked_pool):
    p = ranked_pool
    stack(p, 880)
    (funder,) = grants(p, NEW)
    dead = enroll(p, 3, 20_000_000, "dead-miner")
    healthy = enroll(p, 4, 5_000_000, "healthy-miner")
    reserve = enroll(p, 5, 5_000_000, "reserve-miner", priority=0)
    dead_key, healthy_key = dead[6].adapted["key_id"], healthy[6].adapted["key_id"]
    read(p, funder["key"], 0)
    read(p, dead_key, 20_000_000)
    read(p, healthy_key, 5_000_000)
    read(p, reserve[6].adapted["key_id"], 5_000_000)
    job = draw(p, "dead-credential", 0)
    assert job["registration_id"] == dead[0]

    # As in production: refused for over a day while OpenRouter served another key,
    # and its credit reading predates the latest refusal.
    for turn, hours_ago in enumerate((30, 20, 2)):
        answer(p, job["job_id"], dead_key, f"refused-{turn}", hours_ago, 401)
    answer(p, job["job_id"], healthy_key, "served-elsewhere", 10, 200)
    read(p, dead_key, 20_000_000, minutes_ago=180)
    read(p, healthy_key, 0)

    # Before 901, the stale priority-1 key wins the fallback over the funded priority-0 key.
    assert room(p, dead_key) == []
    second = draw(p, "dead-credential", 1)
    assert second["registration_id"] == dead[0]

    install(p, 901)
    assert room(p, dead_key) == [0]
    # The priority-0 key takes over while no healthy priority-1 key has room.
    assert draw(p, "dead-credential", 2)["registration_id"] == reserve[0]
    # A healthy priority-1 key is preferred again as soon as it has room.
    read(p, healthy_key, 5_000_000)
    assert draw(p, "dead-credential", 3)["registration_id"] == healthy[0]

    # A replacement grant on a working key starts clean once the dead grant's leases end.
    for finished in (job, second):
        assert p.finish(finished, finished["token"], status="failed", epoch=205)["status"] == "failed"
    replacement = enroll(p, 3, 20_000_000, "dead-miner-fixed", replaces_registration_id=dead[0])
    assert room(p, replacement[6].adapted["key_id"]) == [20_000_000]
    assert draw(p, "dead-credential", 4)["registration_id"] == replacement[0]

    body = "select md5(prosrc) from pg_proc where oid='collection_provider_rooms_v1()'::regprocedure"
    before = p.sql(body, owner=True)
    install(p, 901)
    assert p.sql(body, owner=True) == before


def test_only_a_credential_refused_for_a_day_while_openrouter_works_is_dead(ranked_pool):
    p = ranked_pool
    stack(p, 880)
    job = draw(p, "refusal-patterns", 0)["job_id"]
    install(p, 901)
    # OpenRouter served another key 25 h and 10 h ago, but not 100-60 h ago.
    up = enroll(p, 9, 5_000_000, "account-up")[6].adapted["key_id"]
    answer(p, job, up, "up-0", 25, 200)
    answer(p, job, up, "up-1", 10, 200)
    refused = [(30, 401), (20, 401), (2, 401)]
    cases = {
        "dead": refused,
        # Two refusals are not enough.
        "two_refusals": [(30, 401), (2, 401)],
        # Refusals within one day: the existing one-hour pause only.
        "same_day": [(20, 401), (10, 401), (2, 401)],
        # The credential worked between the refusals.
        "recovered": [(30, 401), (20, 401), (10, 200), (2, 401)],
        # Latest refusal more than 7 days ago: offered again to recheck it.
        "recheck": [(200, 401), (190, 401), (170, 401)],
        # A success after the refusals.
        "restored": refused + [(1, 200)],
        # A fresh credit reading after the latest refusal.
        "fresh_reading": refused,
        # No other key was served while this one was refused: an outage, not the credential.
        "outage": [(100, 401), (80, 401), (60, 401)],
    }
    keys = {}
    for index, (name, history) in enumerate(cases.items(), start=10):
        keys[name] = enroll(p, index, 5_000_000, "account-" + name)[6].adapted["key_id"]
        read(p, keys[name], 5_000_000, minutes_ago=180 if name != "fresh_reading" else 0)
        for turn, (hours_ago, status) in enumerate(history):
            answer(p, job, keys[name], f"{name}-{turn}", hours_ago, status)
    # A stale reading leaves a live key unknown (no row); only the dead key reads 0.
    assert {name: room(p, key) for name, key in keys.items()} == {
        "dead": [0], "two_refusals": [], "same_day": [], "recovered": [], "recheck": [],
        "restored": [], "fresh_reading": [5_000_000], "outage": [],
    }
