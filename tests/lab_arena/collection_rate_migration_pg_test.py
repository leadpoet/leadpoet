"""Move a signed 1.50x grant to 1.30x, and keep work moving when one funder's wallet is empty."""

from psycopg2.extras import Json

from lab_arena.collection_pool import POOL_TERMS_BY_RATE
from tests.lab_arena.collection_ordered_fallback_pg_test import install, select
from tests.lab_arena.collection_provider_credit_pg_test import proof
from tests.lab_arena.collection_v3_governor_pg_test import claim
from tests.lab_arena.ranked_evaluation_vault_postgres_test import (  # noqa: F401 (pytest fixtures)
    current, db, digest, pool, ranked_pool,
)

OLD = POOL_TERMS_BY_RATE[15000][1]
NEW = POOL_TERMS_BY_RATE[13000][1]


def stack(p, *later):
    for version in (865, 868, 870, 871, 872, 873, *later):
        install(p, version)


def grants(p, terms):
    return p.sql(
        """select coalesce(jsonb_agg(jsonb_build_object('rid',r.registration_id,'hotkey',r.miner_hotkey,
             'limit',(r.consent#>>'{body,spend_limit_microusd}')::bigint,'key',k.key_id,'fingerprint',k.fingerprint)
             order by r.created_at),'[]')
           from collection_registrations r join collection_keys k using(registration_id)
           where r.revoked_at is null and k.provider='openrouter' and r.consent#>>'{body,terms_sha256}'=%s""",
        (terms,), owner=True,
    )


def history(p):
    return p.sql(
        """select coalesce(jsonb_agg(jsonb_build_object('job',job_id,'grant',registration_id,'status',status,
             'rate',reward_rate_bps,'price',price_microusd) order by created_at,job_id),'[]') from collection_jobs""",
        owner=True,
    )


def read(p, key, room, *, minutes_ago=0):
    p.sql(
        """update collection_provider_credit set account_room=%s,key_room=null,shared_room=null,
             observed_at=now()-make_interval(mins=>%s),checked_at=now()-make_interval(mins=>%s) where key_id=%s""",
        (room, minutes_ago, minutes_ago, key), owner=True,
    )


def enroll(p, index, limit, account, *, priority=1, **alter):
    args = list(p.enrollment(index, priority, limit, fingerprint=alter.pop("fingerprint", None),
                             alter={"terms_sha256": NEW, **alter}))
    args[6] = Json(dict(args[6].adapted, provider_credit=proof(account, limit)))
    result = p.rpc("register", *args)
    assert result == {"status": "enrolled", "registration_id": args[0]}, result
    return args


def draw(p, name, slot):
    select(p, name, slot, 0, 100)
    return claim(p, name, epoch=205)


def test_signed_130_replacement_moves_old_grant_on_same_key_and_keeps_its_history(ranked_pool):
    p = ranked_pool
    stack(p)
    (old,) = grants(p, OLD)
    (funder,) = grants(p, NEW)
    before = history(p)
    assert before

    # The only 1.30x wallet is empty and the 1.50x grant cannot take new work.
    read(p, funder["key"], 0)
    assert draw(p, "rate-migration", 0) is None

    # The miner signs the published 1.30x terms for the same hotkey and key.
    new = enroll(p, 1, old["limit"], "old-rate-miner", fingerprint=old["fingerprint"],
                 replaces_registration_id=old["rid"])
    assert new[1] == old["hotkey"]
    (moved,) = [g for g in grants(p, NEW) if g["rid"] == new[0]]
    assert moved["fingerprint"] == old["fingerprint"] and moved["limit"] == old["limit"]
    assert grants(p, OLD) == []

    job = draw(p, "rate-migration", 1)
    assert job["registration_id"] == new[0] and job["miner_hotkey"] == old["hotkey"]
    assert job["reward_rate_bps"] == 13000
    # Replacement only revokes the old grant: every earlier job keeps its grant, signed rate and price.
    assert [row for row in history(p) if row["job"] != job["job_id"]] == before


def test_empty_shared_wallet_moves_work_to_another_funder_before_idle_siblings(ranked_pool):
    p = ranked_pool
    stack(p, 880)
    (funder,) = grants(p, NEW)
    sibling = enroll(p, 3, 20_000_000, "ranked-original")
    other = enroll(p, 4, 5_000_000, "other-miner")
    read(p, sibling[6].adapted["key_id"], 20_000_000, minutes_ago=20)
    read(p, other[6].adapted["key_id"], 5_000_000, minutes_ago=20)

    def rooms(key):
        return p.sql("select count(*) from collection_provider_rooms_v1() where key_id=%s", (key,), owner=True)

    # While the shared wallet is funded, the freshly read key still pays first and
    # the sibling with an older read stays unknown, as before.
    read(p, funder["key"], 20_000_000)
    assert rooms(sibling[6].adapted["key_id"]) == 0
    assert draw(p, "empty-wallet", 0)["registration_id"] == funder["rid"]

    # A fresh read at zero empties the sibling key too; the other funder takes the work.
    read(p, funder["key"], 0)
    assert draw(p, "empty-wallet", 1)["registration_id"] == other[0]
    assert p.sql(
        "select provider_room from collection_provider_rooms_v1() where key_id=%s",
        (sibling[6].adapted["key_id"],), owner=True,
    ) == 0

    # An account with no fresh read stays unknown.
    assert rooms(other[6].adapted["key_id"]) == 0
    body = "select md5(prosrc) from pg_proc where oid='collection_provider_rooms_v1()'::regprocedure"
    before = p.sql(body, owner=True)
    install(p, 880)
    assert p.sql(body, owner=True) == before
