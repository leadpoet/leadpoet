"""Several separately funded standing grants can share one miner identity."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from psycopg2.extras import Json

from tests.lab_arena.collection_standing_pool_pg_test import digest
from tests.lab_arena.collection_v3_governor_pg_test import (
    NEW_TERMS, capacity, claim, db, gov, pool,
)


@pytest.fixture
def multi(gov):
    sql = Path(__file__).resolve().parents[2] / "scripts/776-standing-multiple-funding-keys.sql"
    with gov.driver.connect(**gov.dsn) as conn, conn.cursor() as cur:
        cur.execute("SET ROLE rate_test_migrator")
        cur.execute(sql.read_text())
    return gov


def test_distinct_standing_keys_share_a_hotkey_and_revoke_independently(multi):
    p = multi
    first = p.register(4, 1, 1000, alter={"terms_sha256": NEW_TERMS})
    second = p.enrollment(4, 1, 1200, alter={"terms_sha256": NEW_TERMS})
    assert p.rpc("register", *second) == {"status": "enrolled", "registration_id": second[0]}
    assert p.rpc("register", *second)["registration_id"] == second[0]
    assert capacity(p)
    token = "sha256:" + digest("distinct-grants")
    a = claim(p, "first-pack", cost=900, token=token)
    b = claim(p, "second-pack", cost=900, token=token)
    assert [(j["registration_id"], j["miner_hotkey"]) for j in (a, b)] == [
        (second[0], first[1]), (first[0], first[1]),
    ]
    for i, job in enumerate((a, b)):
        name = "run-" + str(i)
        assert p.reserve(job, token, name, 300) == "reserved"
        p.record(job, token, name, 100 + i, "gen-distinct-" + str(i))
        assert p.finish(job, token)["status"] == "accepted"
    assert p.rpc("reward_quotes", 202)["quotes_microusd"] == {first[1]: 302}
    [public] = [r for r in p.rpc("public_miners", None) if r["hotkey"] == first[1]]
    assert public["funded_runs"] == 2 and public["epochs"]["202"] == 302
    assert p.rpc("revoke", second[0], second[1], "live")["status"] == "revoked"
    assert claim(p, "third-pack", cost=899, token=token)["registration_id"] == first[0]
    grants = p.rpc("statement", first[1], "live")["enrollments"]
    assert {g["registration_id"] for g in grants} == {first[0], second[0]}


def test_concurrent_enrollment_cannot_duplicate_a_key_or_change_its_owner(multi):
    p = multi
    fp = "sha256:" + digest("one-funded-account")
    grants = [p.enrollment(3, 1, 2000, fingerprint=fp, alter={"terms_sha256": NEW_TERMS}) for _ in range(2)]
    with ThreadPoolExecutor(2) as executor:
        results = list(executor.map(lambda args: p.rpc("register", *args), grants))
    assert sum(r.get("status") == "enrolled" for r in results) == 1
    duplicate = p.enrollment(2, 1, 2000, fingerprint=fp, alter={"terms_sha256": NEW_TERMS})
    assert "error" in p.rpc("register", *duplicate)
    other_owner = list(p.enrollment(3, 1, 2000, alter={"terms_sha256": NEW_TERMS}))
    other_owner[2] = duplicate[2]
    assert "error" in p.rpc("register", *other_owner)


def test_legacy_active_grant_stays_exclusive(multi):
    p = multi
    hotkey = p.sql("""select miner_hotkey from public.collection_registrations
                      where mode='live' and revoked_at is null
                      and consent#>>'{body,task_scope}' is distinct from 'sales_sandbox'
                      limit 1""", owner=True)
    assert hotkey
    grant = list(p.enrollment(4, 1, 1000, alter={"terms_sha256": NEW_TERMS}))
    grant[1] = grant[2] = hotkey
    grant[4] = Json(dict(grant[4].adapted, hotkey=hotkey))
    assert p.rpc("register", *grant) == {"error": "revoke_current_registration_first"}
