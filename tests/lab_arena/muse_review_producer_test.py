"""No live approval. Dedicated publisher through real disposable Postgres."""

from contextlib import closing
import secrets

import pytest
from psycopg2.extras import Json

from tests.lab_arena.muse_epoch_authorization_test import (  # noqa: F401
    controller,
    current,
    db,
    funding,
    install,
    pool,
    ranked_pool,
    prepare,
    EPOCH,
    PIN,
    SIGNER,
    issue,
    READ,
)
from lab_arena import weight_state

LOGIN = "arena_muse_reviewer"
FRAME = "public.muse_review_frame_v1(bigint)"
POST = "public.muse_review_authorize_v1(jsonb,jsonb,text,bigint)"
active = "select public.muse_review_phase_v1(205,%s,%s)"


def test_role_boundary_and_lost_confirmation(controller, monkeypatch):
    p = controller
    event, permit, args = prepare(p, monkeypatch, floor=20_000_000)
    install(p, 1276)
    from lab_arena.store import ArenaStore, PsycopgTransport
    with closing(PsycopgTransport(lambda: p.driver.connect(**p.dsn))) as api:
        assert ArenaStore(api).muse_review_phase(EPOCH,PIN,permit["reviewer_key_hash"])=="ordinary"
    assert p.sql(active, (PIN, permit["reviewer_key_hash"])) == "ordinary"
    for role in ("lab_arena_service", "anon", "authenticated", "service_role", "arena_queue_priority"):
        for f in [FRAME, POST]:
            assert not p.sql("select has_function_privilege(%s,%s,'execute')", (role, f), owner=True)
    # The CI harness uses authenticated TCP, local PG uses a Unix socket.
    # Never inherit the disposable administrator's credential for the reviewer.
    reviewer_dsn = dict(p.dsn, user=LOGIN, password=secrets.token_urlsafe(32))
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as c:
        conn.autocommit = True
        c.execute("create role arena_muse_reviewer login noinherit password %s", (reviewer_dsn["password"],))
        c.execute("grant execute on function " + FRAME + "," + POST + " to arena_muse_reviewer")
    assert p.sql(active, (PIN, permit["reviewer_key_hash"])) == "ordinary"
    with closing(p.driver.connect(**reviewer_dsn)) as conn, conn.cursor() as c:
        conn.autocommit = True
        c.execute("select pg_try_advisory_lock(71591359, 205)")
        assert (
            p.sql(active, (PIN, permit["reviewer_key_hash"])) == "proving"
            and p.sql(active, ("e" * 64, permit["reviewer_key_hash"])) == "ordinary"
        )
        with closing(p.driver.connect(**p.dsn)) as admin, admin.cursor() as ctl:
            admin.autocommit = True
            ctl.execute("grant select(original) on public.muse_signed_entries to arena_muse_reviewer")
            assert p.sql(active, (PIN, permit["reviewer_key_hash"])) == "ordinary"
            ctl.execute("revoke select(original) on public.muse_signed_entries from arena_muse_reviewer")
            ctl.execute("grant execute on function " + FRAME + " to arena_muse_reviewer with grant option")
            assert p.sql(active, (PIN, permit["reviewer_key_hash"])) == "ordinary"
            ctl.execute("revoke grant option for execute on function " + FRAME + " from arena_muse_reviewer")
        c.execute("select pg_try_advisory_lock(71591360, 205)")
        assert p.sql(active, (PIN, permit["reviewer_key_hash"])) == "pricing"
        with pytest.raises(p.driver.Error):
            c.execute("select * from public.muse_epoch_authorizations")
        c.execute("select public.muse_review_frame_v1(205)")
        frame = c.fetchone()[0]
        assert frame["prior"]["epoch"] == 204 and frame["reserve"] == 20_000_000
        assert frame["winner"]["uid"] == 3 and frame["suppliers"] == {}
        execute = (
            "select public.muse_review_authorize_v1(%s,%s,%s,floor(extract(epoch from now()))::bigint+90)"
        )
        with closing(p.driver.connect(**reviewer_dsn)) as other, other.cursor() as oc:
            with pytest.raises(p.driver.Error, match="not the active reviewer"):
                oc.execute(execute, (Json(permit), Json(event), frame["frame_sha256"]))
        for bad in ["1" * 64, None]:
            with pytest.raises(p.driver.Error):
                c.execute(execute, (Json(permit), Json(event), bad))
        c.execute(execute, (Json(permit), Json(event), frame["frame_sha256"]))
        proof = c.fetchone()[0]
        assert proof == p.sql(READ)["award"]
        assert p.sql(active, (PIN, permit["reviewer_key_hash"])) == "ordinary"
        c.execute(execute, (Json(permit), Json(event), frame["frame_sha256"]))
        assert c.fetchone()[0] == proof
        with pytest.raises(p.driver.Error):
            c.execute(execute, (Json(dict(permit, uid=5)), Json(event), frame["frame_sha256"]))
        assert p.sql("select count(*) from muse_epoch_authorizations", owner=True) == 1
        doc = weight_state.build_accepted_weight_state(SIGNER, **args, muse_award=permit)
        assert issue(p, doc) == doc
        c.execute("select public.muse_review_frame_v1(205)")
        assert c.fetchone()[0]["status"] == "accepted"
