"""A priority-1 key that OpenRouter keeps refusing (401) stops receiving work (900)."""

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

    # As in production: refused since a day ago, last refused two hours ago, and its
    # credit reading is stale because nothing has succeeded on it since.
    answer(p, job["job_id"], dead_key, "refused-first", 30, 401)
    answer(p, job["job_id"], dead_key, "refused-latest", 2, 401)
    read(p, dead_key, 20_000_000, minutes_ago=20)
    read(p, healthy_key, 0)

    # Before 900, the stale priority-1 key wins the fallback over the funded priority-0 key.
    assert room(p, dead_key) == []
    second = draw(p, "dead-credential", 1)
    assert second["registration_id"] == dead[0]

    install(p, 900)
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
    install(p, 900)
    assert p.sql(body, owner=True) == before


def test_only_a_refusal_lasting_a_day_without_success_marks_a_key_dead(ranked_pool):
    p = ranked_pool
    stack(p, 880)
    job = draw(p, "refusal-patterns", 0)
    install(p, 900)
    cases = {
        # Refused 30 h and 2 h ago, nothing in between: dead.
        "dead": [(30, 401), (2, 401)],
        # One refusal two hours ago: the existing one-hour pause has passed.
        "single": [(2, 401)],
        # Refused twice within a day: not yet confirmed.
        "same_day": [(20, 401), (2, 401)],
        # A success between the refusals: the credential worked in between.
        "recovered": [(30, 401), (10, 200), (2, 401)],
        # Latest refusal more than 7 days ago: offered again to recheck it.
        "recheck": [(200, 401), (170, 401)],
        # A success after the refusals.
        "restored": [(30, 401), (2, 401), (1, 200)],
    }
    keys = {}
    for index, (name, history) in enumerate(cases.items(), start=10):
        args = enroll(p, index, 5_000_000, "account-" + name)
        keys[name] = args[6].adapted["key_id"]
        read(p, keys[name], 5_000_000)
        for turn, (hours_ago, status) in enumerate(history):
            answer(p, job["job_id"], keys[name], f"{name}-{turn}", hours_ago, status)
    assert {name: room(p, key) for name, key in keys.items()} == {
        "dead": [0], "single": [5_000_000], "same_day": [5_000_000],
        "recovered": [5_000_000], "recheck": [5_000_000], "restored": [5_000_000],
    }
