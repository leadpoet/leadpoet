"""1260: the watch's funding report names no one, writes nothing and agrees with the ranked claim."""

from contextlib import closing
import json

from psycopg2.extras import Json
import pytest

from lab_arena.store import PsycopgTransport
from scripts import collection_participation_watch as watch
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_provider_credit_pg_test import proof
from tests.lab_arena.collection_rate_independent_pg_test import production_shape, revoke
from tests.lab_arena.collection_rate_migration_pg_test import NEW, OLD, read, stack
from tests.lab_arena.collection_standing_pool_pg_test import digest
from tests.lab_arena.ranked_evaluation_vault_postgres_test import (  # noqa: F401 (pytest fixtures)
    SONNET, _claim, current, db, pool, ranked_pool,
)

FUNCTION = "public.collection_funding_concentration_v1()"
IDLE = dict(starts_24h=0, unattributed_24h=0, accounts_24h=0, top_starts_24h=0,
            backup_accounts=0, backup_verified_minutes=None, backup_room_microusd=None)


def report(p, *, role="lab_arena_service"):
    """Read in a READ ONLY transaction that never gets a transaction id or a lock above ACCESS SHARE."""
    with closing(p.driver.connect(**p.dsn)) as conn, conn, conn.cursor() as c:
        c.execute("set transaction read only")
        c.execute("set local role " + role)
        c.execute("select " + FUNCTION)
        result = c.fetchone()[0]
        c.execute("reset role")
        c.execute("select pg_current_xact_id_if_assigned() is null, (select array_agg(distinct mode) from pg_locks"
                  " where pid=pg_backend_pid() and locktype='relation')")
        assert c.fetchone() == (True, ["AccessShareLock"])
        return result


def replica(p, query, args=()):
    """Shape fixture history directly; the ledger's own triggers forbid these edits."""
    with closing(p.driver.connect(**p.dsn)) as conn, conn, conn.cursor() as c:
        c.execute("set local session_replication_role=replica")
        c.execute(query, args)
        assert c.rowcount


def report_if(p, query, args):
    """The report after one hypothetical ledger edit, rolled back."""
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as c:
        c.execute("set local session_replication_role=replica")
        c.execute(query, args)
        assert c.rowcount == 1
        c.execute("set local role lab_arena_service")
        c.execute("select " + FUNCTION)
        return c.fetchone()[0]


def fund(p, index, account, room, *, vaulted=True, **alter):
    args = list(p.enrollment(index, 1, 20_000_000, alter={"terms_sha256": NEW, **alter}))
    args[6] = Json(dict(args[6].adapted, provider_credit=proof(account, room),
                        ciphertext_b64="lov1.fixture" if vaulted else "local-fixture"))
    assert p.rpc("register", *args)["status"] == "enrolled"
    return args[0], args[6].adapted["key_id"], args[1]


def starts(p, grant, count, *, hours=1, mode="live"):
    """Copy an original finished job onto this grant as live starts."""
    replica(p, """
        insert into collection_jobs select (jsonb_populate_record(null::collection_jobs,to_jsonb(j)||jsonb_build_object(
            'job_id',gen_random_uuid(),'slot',(select max(slot) from collection_jobs)+n,'mode',%s::text,'reward_rate_bps',null,
            'registration_id',%s::text,'openrouter_key_id',%s::text,'miner_hotkey',%s::text,
            'created_at',now()-make_interval(hours=>%s)))).*
        from (select * from collection_jobs where status='accepted' and price_microusd>0 order by created_at limit 1) j,
             generate_series(1,%s) n""", (mode, *grant, hours, count))


@pytest.fixture
def funding(ranked_pool):  # noqa: F811
    p = ranked_pool
    stack(p)
    production_shape(p)
    for version in (880, 882, 901, 904):
        install(p, version)
    install(p, 1260)
    install(p, 1260)  # A second run changes nothing.
    # Only this test's grants and starts count.
    replica(p, "update collection_registrations set revoked_at=now() where revoked_at is null")
    replica(p, "update collection_keys set revoked_at=now() where revoked_at is null")
    replica(p, "update collection_jobs set created_at=created_at-interval '9 days'")
    return p


def test_function_is_private_to_the_watcher_and_read_only(funding):
    p = funding
    assert p.sql("select provolatile='s' and prosecdef and proowner='lab_arena_owner'::regrole"
                 " and proconfig=array['search_path=pg_catalog'] from pg_proc where oid=%s::regprocedure",
                 (FUNCTION,), owner=True)
    for role in ("anon", "authenticated", "service_role", "arena_queue_priority"):
        assert not p.sql("select has_function_privilege(%s,%s,'execute')", (role, FUNCTION), owner=True)
    assert not p.sql("select has_schema_privilege('lab_arena_owner','public','create')", owner=True)


def test_single_account_then_split_then_fallback_to_the_latest_payer(funding):
    p = funding
    assert report(p) == IDLE
    top = fund(p, 3, "top-wallet", 20_000_000)
    sibling = fund(p, 4, "top-wallet", 20_000_000)
    starts(p, top, 100)
    starts(p, sibling, 20)
    # Two keys of one account are one funder, and never each other's backup.
    single = dict(IDLE, starts_24h=120, accounts_24h=1, top_starts_24h=120)
    assert report(p) == single
    # The watcher's own transport, validation and alert, on the real function.
    with closing(PsycopgTransport(lambda: p.driver.connect(**p.dsn))) as transport:
        observed = watch.funding_snapshot(transport)
    assert observed == single and watch.notices({"funding": observed})[watch.FUNDING_ALERT] is True
    starts(p, top, 7, hours=25)
    starts(p, top, 7, mode="pilot")
    assert report(p) == single

    other = fund(p, 5, "other-wallet", 3_000_000)
    starts(p, other, 30)
    unknown = fund(p, 6, "forgotten-wallet", 1)
    replica(p, "delete from collection_provider_credit where key_id=%s", (unknown[1],))
    starts(p, unknown, 5)
    seen = report(p)
    assert seen == dict(starts_24h=155, unattributed_24h=5, accounts_24h=2, top_starts_24h=120,
                        backup_accounts=1, backup_verified_minutes=0, backup_room_microusd=3_000_000)
    assert not any(secret in json.dumps(seen) for secret in (*top, *other, digest("top-wallet"), digest("other-wallet")))

    # No starts for a day: the latest payer (the other account) is the one to back up.
    replica(p, "update collection_jobs set created_at=created_at-interval '30 hours'")
    replica(p, "update collection_jobs set created_at=created_at+interval '1 hour' where openrouter_key_id=%s", (other[1],))
    assert report(p) == dict(IDLE, backup_accounts=1, backup_verified_minutes=0, backup_room_microusd=20_000_000)


def test_backup_reading_ages_and_ineligible_grants_do_not_count(funding):
    p = funding
    top = fund(p, 3, "top-wallet", 20_000_000)
    starts(p, top, 100)
    alone = dict(IDLE, starts_24h=100, accounts_24h=1, top_starts_24h=100)
    unvaulted = fund(p, 4, "unvaulted-wallet", 9_000_000, vaulted=False)
    assert report(p) == alone
    # The live ranked claim refuses the same grant.
    token = "sha256:" + digest("funding-watch")
    revoke(p, top[0])
    assert _claim(p, token, SONNET) is None
    replica(p, "update collection_registrations set revoked_at=null where registration_id=%s", (top[0],))

    backup = fund(p, 5, "backup-wallet", 8_000_000)
    fresh = dict(alone, backup_accounts=1, backup_verified_minutes=0, backup_room_microusd=8_000_000)
    assert report(p) == fresh
    read(p, backup[1], 7_000_000, minutes_ago=6 * 1440)
    # A stale reading still qualifies, as an unknown balance does in the claim, but shows its age.
    assert report(p) == dict(fresh, backup_verified_minutes=6 * 1440, backup_room_microusd=7_000_000)
    second = fund(p, 6, "second-wallet", 5_000_000)
    assert report(p) == dict(fresh, backup_accounts=2, backup_room_microusd=5_000_000)

    # Each rule of the ranked payer removes the second account again.
    stale = dict(fresh, backup_verified_minutes=6 * 1440, backup_room_microusd=7_000_000)
    for table, change in (
        ("registrations", "revoked_at=now()"),
        ("keys", "revoked_at=now()"),
        ("keys", "ciphertext_b64='local-fixture'"),
        ("registrations", "consent=jsonb_set(consent,'{body,terms_sha256}',to_jsonb('%s'::text))" % OLD),
        ("registrations", "consent=jsonb_set(consent,'{body,task_scope}','\"live_gtm_research\"')"),
    ):
        assert report_if(p, f"update collection_{table} set {change} where registration_id=%s", (second[0],)) == stale, change
    assert report(p)["backup_accounts"] == 2
    # Spending under the grant uses up its signed limit.
    starts(p, second, 1, hours=30)
    held = ("update collection_jobs set status='running',finished_at=null,accepted_epoch=null,"
            "budget_microusd=20000000,lease_expires_at=now()+interval '1 hour' where openrouter_key_id=%s")
    assert report_if(p, held, (second[1],)) == stale
    # A fresh empty balance cannot fund work either.
    read(p, second[1], 0)
    assert report(p) == stale

    # With the main payer gone, the ranked claim reaches the backup this report counted.
    revoke(p, top[0])
    assert _claim(p, token, SONNET)["registration_id"] == backup[0]


def test_one_small_recent_read_does_not_hide_another_ready_backup(funding):
    p = funding
    top = fund(p, 3, "top-wallet", 20_000_000)
    starts(p, top, 100)
    room = watch.FUNDING_BACKUP_ROOM
    horizon = watch.FUNDING_BACKUP_MINUTES
    good = fund(p, 4, "backup-wallet", room)
    read(p, good[1], room, minutes_ago=10)
    assert not watch.funding_concentrated(report(p))

    small = fund(p, 5, "small-wallet", room - 1)
    old = report(p)
    assert old["backup_accounts"] == 2 and watch.funding_concentrated(old)
    install(p, 1267)
    install(p, 1267)
    expected = dict(old, backup_room_microusd=room, backup_verified_minutes=10)
    assert report(p) == expected
    assert watch.FUNDING_ALERT not in watch.notices({"funding": expected})
    for role in ("anon", "authenticated", "service_role", "arena_queue_priority"):
        assert not p.sql("select has_function_privilege(%s,%s,'execute')", (role, FUNCTION), owner=True)
    assert not p.sql("select has_schema_privilege('lab_arena_owner','public','create')", owner=True)

    # Never combine new timestamps and old balances, even across keys of the same account.
    read(p, good[1], room * 2, minutes_ago=horizon + 1)
    assert report(p) == old
    read(p, good[1], room, minutes_ago=horizon)
    assert report(p) == dict(expected, backup_verified_minutes=horizon)
    sibling = fund(p, 6, "backup-wallet", room - 2)
    assert report(p) == old
    read(p, sibling[1], room * 2)
    assert not watch.funding_concentrated(report(p))
    # The most recent account reading is shared across keys. Resolve ties
    # exactly like collection_provider_rooms_v1, then check the other backup.
    first, second = sorted([sibling[1], good[1]])
    p.sql("""update collection_provider_credit
                set observed_at=statement_timestamp()-interval '2 minutes 30 seconds',
                    checked_at=statement_timestamp()-interval '2 minutes 30 seconds',
                    account_room=case when key_id=%s then %s else %s end
              where key_id in (%s,%s)""", (first, room - 2, room * 2, first, second), owner=True)
    assert report(p) == old
    read(p, first, room * 2)
    assert not watch.funding_concentrated(report(p))
    # If no balance is current the operator still needs the newest stale observation.
    for key in (sibling[1], good[1]):
        read(p, key, room * 2, minutes_ago=horizon + 60)
    read(p, small[1], room - 1, minutes_ago=horizon + 2)
    assert report(p) == dict(old, backup_verified_minutes=horizon + 2)
    read(p, small[1], room - 1)
    read(p, sibling[1], room * 2)
    revoke(p, sibling[0])
    revoke(p, good[0])
    assert report(p) == dict(old, backup_accounts=1)
    assert watch.funding_concentrated(report(p))
    revoke(p, small[0])
    assert report(p)["backup_accounts"] == 0


def test_warning_names_the_actual_denominator_and_survives_the_label_update(tmp_path):
    from scripts.collection_watch_desktop import deliver

    # 90% of the attributed starts, only 45% of all starts.
    observed = dict(IDLE, starts_24h=1000, unattributed_24h=500, top_starts_24h=450, accounts_24h=2)
    sent = []
    path = tmp_path / "status.json"
    watch.save(tmp_path, {"funding": IDLE})
    watch.save(tmp_path, {"funding": observed})
    snapshot = json.loads(path.read_text())
    assert snapshot["signals"][watch.FUNDING_ALERT]
    deliver(tmp_path / "desktop", lambda: snapshot, sent.append)
    assert len(sent) == 1 and "starts with a known payer" in sent[0]
    # A changed description alone must not clear or resend an active warning.
    legacy = ("one provider account paid for at least 90% of the last day's starts and no backup account "
              "showed at least $25 in 24 hours; idle keys are never polled, so ask a second funder to "
              "renew a grant (enrollment checks its balance)")
    snapshot["signals"][legacy] = snapshot["signals"].pop(watch.FUNDING_ALERT)
    path.write_text(json.dumps(snapshot))
    watch.save(tmp_path, {"funding": observed})
    same = json.loads(path.read_text())
    assert legacy not in same["signals"] and same["signals"][watch.FUNDING_ALERT]
    assert same["event"] == snapshot["event"]
    deliver(tmp_path / "desktop", lambda: same, sent.append)
    assert len(sent) == 1
