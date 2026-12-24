"""Owner-approved auto-refill windows activate one at a time, only when supply runs low."""

from contextlib import closing
import hashlib
import json
from pathlib import Path
import re

import pytest

from tests.lab_arena.collection_hint_rank_floor_pg_test import choice  # noqa: F401
from tests.lab_arena.collection_ordered_fallback_pg_test import install, select
from tests.lab_arena.collection_provider_credit_pg_test import proof, register
from tests.lab_arena.collection_single_cap_claim_pg_test import current, db, pool  # noqa: F401
from tests.lab_arena.collection_standing_pool_pg_test import digest
from tests.lab_arena.collection_v3_governor_pg_test import A, claim

FIELDS = ["batch_id", "slot", "scenario_id", "model", "repeat", "original_cap_microusd"]
VISIT_LOCK = "select pg_advisory_lock(hashtextextended('collection_refill:finney:71',0))"


@pytest.fixture
def refill(choice):  # noqa: F811
    p = choice
    with closing(p.driver.connect(**p.dsn)) as conn, conn, conn.cursor() as c:
        # The same out-of-migration operator bootstrap as the queue-priority test.
        c.execute("CREATE ROLE arena_queue_priority NOLOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE INHERIT")
        c.execute("CREATE SCHEMA IF NOT EXISTS arena_ops AUTHORIZATION lab_arena_owner")
        # Production runs the consented 1.30x phase; this fixture stops before it.
        c.execute(
            "CREATE OR REPLACE FUNCTION public.collection_pool_reward_rate_bps_v1() RETURNS integer"
            " LANGUAGE sql STABLE SET search_path=pg_catalog AS $$ SELECT 13000 $$"
        )
    install(p, 844)
    # 848 needs 847's status reader; its owner registry contract is all 875 reads.
    p.sql(
        "CREATE TABLE arena_ops.collection_queue_scope_registry ("
        " scope_sha256 text PRIMARY KEY REFERENCES arena_ops.approved_scopes(scope_sha256),"
        " queue_scope_receipt text NOT NULL, scope_members jsonb NOT NULL,"
        " registered_at timestamptz NOT NULL DEFAULT clock_timestamp())",
        owner=True,
    )
    install(p, 875)
    install(p, 875)
    register(p, 1, 1, 1_000_000, proof("wallet", 1_000_000))
    return p


def receipt(label, slots, cap=100, model=A):
    rows = [["pool-" + digest(label), i, "P9-s1001", model, 0, cap] for i in slots]
    return json.dumps(
        {"scope": {"id": label}, "slot_fields": FIELDS, "slots": rows},
        sort_keys=True,
        separators=(",", ":"),
    )


def approve(p, text, purpose="auto-refill: test window", enabled=True):
    doc = json.loads(text)
    sha = hashlib.sha256(text.encode()).hexdigest()
    p.sql(
        "insert into arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled)"
        " values(%s,%s,%s,%s,%s)",
        (sha, purpose, len(doc["slots"]), sum(r[5] for r in doc["slots"]), enabled),
        owner=True,
    )
    return sha


def reserve(p, label, slots, **kwargs):
    return register_window(p, receipt(label, slots), **kwargs)


def register_window(p, text, **kwargs):
    sha = approve(p, text, **kwargs)
    assert p.sql("select arena_ops.register_auto_refill_reserve_v1(%s)", (text,), owner=True)[
        "scope_sha256"
    ] == sha
    return sha


def visit(p, *, role="lab_arena_service", isolation="READ COMMITTED"):
    with closing(p.driver.connect(**p.dsn)) as conn:
        conn.set_session(isolation_level=isolation)
        with conn, conn.cursor() as c:
            c.execute("set local role " + role)
            c.execute("select public.collection_auto_refill_v1()")
            return c.fetchone()[0]


@pytest.fixture
def qualification_refill(refill):
    p = refill
    install(p, 878)
    # This limited fixture lacks the unrelated functions 882 patches. Apply its exact refill edit.
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
        cur.execute(
            "DO $$ BEGIN EXECUTE replace(pg_get_functiondef('public.collection_auto_refill_v1()'::regprocedure),"
            " 'OR rate IS DISTINCT FROM 13000 OR', 'OR rate IS NULL OR rate NOT BETWEEN 10000 AND 20000 OR'); END $$"
        )
    for version in (883, 883, 884, 884, 887, 887):
        install(p, version)
    return p


@pytest.mark.parametrize("size,age", [(1, None), (5, None), (1, 14), (1, 16), (5, 16)])
def test_qualification_floor_with_covered_aggregate(qualification_refill, size, age):
    from uuid import uuid4
    from psycopg2.extras import Json
    from tests.lab_arena.collection_v3_governor_pg_test import B, POOL_TERMS_HASH, ROUTES

    p = qualification_refill
    if age is not None:
        reserve(p, "previous", range(1))
        clock = "alter table arena_ops.priority_audit alter column created_at set default "
        p.sql(clock + "now()-make_interval(mins=>%s)", (age,), owner=True)
        assert visit(p)["status"] == "refilled"
        p.sql(clock + "clock_timestamp()", owner=True)
    for i in range(18):
        select(p, "fallback", i, 0, 100)
    for i in range(size):
        select(p, "qualification", i, 0, 100)
    reserve(p, "regression", range(2))
    register_window(p, receipt("held-fit", range(2), model=B).replace("P9-s1001", "P8-s1001"))
    mixed = json.loads(receipt("fit", range(2)).replace("P9-s1001", "P8-s1001"))
    mixed["slots"].extend(json.loads(receipt("paired", range(1)))["slots"])
    mixed["slots"].sort()
    first = register_window(p, json.dumps(mixed, sort_keys=True, separators=(",", ":")))
    register_window(p, receipt("more-fit", range(2)).replace("P9-s1001", "P8-s1002"))
    p.rpc("route_backoff", B, ROUTES[B], 120)
    if age == 16:
        # A probe may be allowed, but its inventory cannot yet cover the pool.
        p.sql("update collection_route_backoff set unavailable_until=now()-interval '1 second'", owner=True)
    assert visit(p)["status"] == "stalled"
    for label in (["qualification"] if age is None else ["qualification", "second"]):
        if label == "second":
            select(p, label, 0, 0, 100)
        count = size if label == "qualification" else 1
        assert p.rpc(
            "governed_claim", str(uuid4()), "sha256:" + digest("lease" + label),
            "pool-" + digest(label), "live", p.harness,
            Json(["P8-s1001"] * count), Json([A] * count), Json({A: 0}),
            Json({A: 100}), POOL_TERMS_HASH, A, 201, Json({A: ROUTES[A]}),
        )
    result = visit(p)
    assert result["ready"] >= result["target"]
    if size == 1 and age != 14:
        assert result["scope_sha256"] == first
        assert len(selected(p, "fit")) == 2
        assert len(selected(p, "paired")) == 1
    else:
        assert result["status"] == "covered"
    assert visit(p)["status"] == "covered"
    assert not selected(p, "regression") and not selected(p, "more-fit")
    assert not selected(p, "held-fit")


def selected(p, label):
    return p.sql(
        "select coalesce(jsonb_agg(jsonb_build_array(slot,work_rank,draw_cap) order by slot),'[]')"
        " from collection_selected_slots where batch_id=%s",
        ("pool-" + digest(label),),
        owner=True,
    )


def audits(p):
    return p.sql(
        "select coalesce(jsonb_agg(jsonb_build_array(scope_sha256,applied,changed_count,action_counts)"
        " order by audit_id),'[]') from arena_ops.priority_audit",
        owner=True,
    )


def test_one_window_per_visit_and_fresh_pack_registers_on_first_claim(refill):
    p = refill
    first = reserve(p, "fresh-1", range(3))
    second = reserve(p, "fresh-2", range(3))
    # Lanes are 4 with no recent starts: 0 ready, then 3, then 6.
    result = visit(p)
    assert result == dict(status="refilled", scope_sha256=first, added=3, ready=0, target=4)
    assert selected(p, "fresh-1") == [[0, 0, 100], [1, 0, 100], [2, 0, 100]]
    assert audits(p) == [[first, True, 3, {"awaiting_native_registration": 3}]]
    assert visit(p)["scope_sha256"] == second
    # Supply covers the target, but nothing has started: report it, never spend on it.
    assert visit(p) == dict(status="stalled", ready=6, target=4)
    assert len(audits(p)) == 2

    # The worker's first claim registers the fresh pack and runs a selected draw.
    job = claim(p, "fresh-1", models=(A,) * 3, expected=A)
    assert job and job["slot"] in (0, 1, 2) and job["model"] == A
    assert p.sql(
        "select count(*) from collection_batches where batch_id=%s", ("pool-" + digest("fresh-1"),), owner=True
    ) == 1
    assert visit(p) == dict(status="covered", ready=5, target=5)


def test_only_untouched_opted_in_windows(refill):
    p = refill
    with pytest.raises(p.driver.Error, match="approved auto-refill"):
        reserve(p, "manual", range(2), purpose="research priority")
    with pytest.raises(p.driver.Error, match="approved auto-refill"):
        reserve(p, "disabled", range(2), enabled=False)
    select(p, "taken", 1, 2, 100)
    with pytest.raises(p.driver.Error, match="untouched"):
        reserve(p, "taken", range(2))

    partial = reserve(p, "partial", range(2))
    later = reserve(p, "later", range(2))
    # The owner selects one draw of the first window after registration.
    select(p, "partial", 0, 2, 100)
    result = visit(p)
    assert result["status"] == "refilled" and result["scope_sha256"] == later
    assert selected(p, "partial") == [[0, 2, 100]]
    assert visit(p) == dict(status="reserve_needed", ready=2, target=4)
    assert [a[0] for a in audits(p)] == [later]

    p.sql("update arena_ops.approved_scopes set enabled=false where scope_sha256=%s", (later,), owner=True)
    p.sql("update collection_worker_limit set lanes=16 where singleton", owner=True)
    assert visit(p)["status"] == "reserve_needed"


def test_paused_unfunded_locked_and_least_privilege(refill):
    p = refill
    reserve(p, "held", range(2))
    p.sql("update lab_arena_restart_claim_control set operator_paused=true where singleton", owner=True)
    assert visit(p) == dict(status="paused_or_unfunded", ready=0, target=4)
    p.sql("update lab_arena_restart_claim_control set operator_paused=false where singleton", owner=True)

    with closing(p.driver.connect(**p.dsn)) as holder:
        holder.autocommit = True
        holder.cursor().execute(VISIT_LOCK)
        assert visit(p) == dict(status="other_visit")
    with pytest.raises(p.driver.Error, match="READ COMMITTED"):
        visit(p, isolation="REPEATABLE READ")
    for role in ("anon", "authenticated", "arena_queue_priority"):
        with pytest.raises(p.driver.errors.InsufficientPrivilege):
            visit(p, role=role)
    for query in (
        "select arena_ops.register_auto_refill_reserve_v1('{}')",
        "select count(*) from arena_ops.collection_auto_refill_reserves",
    ):
        with pytest.raises(p.driver.errors.InsufficientPrivilege):
            p.sql(query)
    assert selected(p, "held") == [] and audits(p) == []
    assert visit(p)["status"] == "refilled"


def test_876_withdraws_only_dead_retired_draws_and_approves_reserves(refill):
    p = refill
    sql = next(Path(__file__).resolve().parents[2].joinpath("scripts").glob("876-*.sql")).read_text()
    block = sql[sql.index("retired constant text[]"):sql.index("removed integer;")]
    retired = re.findall(r"'(pool-[0-9a-f]{64})'", block)
    assert len(retired) == len(set(retired)) == 41
    seed = (
        "insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap)"
        " select (%s::text[])[1 + i %% 41], i / 41, 0, 100 from generate_series(0,%s) i"
    )
    p.sql(seed, (retired, 4), owner=True)
    with pytest.raises(p.driver.Error, match="retired backfill selection differs"):
        install(p, 876)
    p.sql("delete from collection_selected_slots", owner=True)
    p.sql(seed, (retired, 6494), owner=True)
    select(p, "kept-first", 0, 0, 100)
    select(p, "kept-research", 0, 2, 100)
    install(p, 876)
    install(p, 876)
    assert p.sql(
        "select count(*) from collection_selected_slots where batch_id=any(%s)", (retired,), owner=True
    ) == 0
    assert selected(p, "kept-first") == [[0, 0, 100]] and selected(p, "kept-research") == [[0, 2, 100]]
    assert p.sql(
        "select jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd))"
        " from arena_ops.approved_scopes where enabled and purpose like 'auto-refill:%%'",
        owner=True,
    ) == [48, 134_400, 13_728_000_000]
    assert audits(p) == []


def runway(p, *, role="lab_arena_service"):
    with closing(p.driver.connect(**p.dsn)) as conn, conn, conn.cursor() as c:
        c.execute("set local role " + role)
        c.execute("select public.collection_auto_refill_runway_v1()")
        return c.fetchone()[0]


def test_878_takes_correction_windows_first_and_reports_runway(refill):
    p = refill
    install(p, 878)
    install(p, 878)
    approved = (
        "select jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) from arena_ops.approved_scopes"
        " where enabled and purpose like 'auto-refill: correction%%'"
    )
    assert p.sql(approved, owner=True) == [1, 388, 23_890_000]
    # Its private receipt is not registered in this database, so it is never a candidate.
    assert runway(p) == dict(windows=0, draws=0, ready=0, starts_30m=0)

    older = reserve(p, "older-demonstrations", range(3))
    rescue = reserve(p, "distinct-rescues", range(2), purpose="auto-refill: correction test window")
    later = reserve(p, "later-demonstrations", range(2))
    assert runway(p) == dict(windows=3, draws=7, ready=0, starts_30m=0)
    assert visit(p)["scope_sha256"] == rescue
    assert runway(p) == dict(windows=2, draws=5, ready=2, starts_30m=0)
    assert visit(p)["scope_sha256"] == older
    assert visit(p) == dict(status="stalled", ready=5, target=4)
    assert [a[0] for a in audits(p)] == [rescue, older]
    assert selected(p, "later-demonstrations") == []

    # One worker claim counts as a start; the window still waits for low supply.
    assert claim(p, "distinct-rescues", models=(A,) * 2, expected=A)
    assert runway(p) == dict(windows=1, draws=2, ready=4, starts_30m=1)
    for role in ("anon", "authenticated", "arena_queue_priority"):
        with pytest.raises(p.driver.errors.InsufficientPrivilege):
            runway(p, role=role)

def test_acceleration_can_activate_only_one_fresh_approved_window(qualification_refill):
    p = qualification_refill
    for i in range(6):
        select(p, "burst", i, 0, 100)
    reserve(p, "next", range(3))
    reserve(p, "later", range(3))
    job = claim(p, "burst", token="sha256:" + digest("burst"), models=(A,) * 6)
    assert job and visit(p) == dict(status="covered", ready=5, target=5)
    install(p, 981)
    install(p, 981)
    result = visit(p)
    assert (result["status"], result["ready"], result["target"], result["added"]) == ("refilled", 5, 6, 3)
    assert visit(p) == dict(status="covered", ready=8, target=6)
    assert len(audits(p)) == 1


def test_native_stall_interval_preserves_the_reserved_window_and_30_minute_target(qualification_refill):
    p = qualification_refill
    for i in range(25):
        select(p, "fallback", i, 0, 100)
    reserve(p, "must-not-activate", range(2))
    token = "sha256:" + digest("recent-lease")
    job = claim(p, "fallback", token=token, models=(A,) * 25)
    assert job is not None
    # The normal goal is ceil(1 * 144 / 30) == 5. Age only the original claim
    # time in this disposable DB, keeping its live lease until it finishes.
    with p.driver.connect(**p.dsn) as db, db.cursor() as c:
        c.execute("set local session_replication_role=replica")
        c.execute("update collection_jobs set created_at=now()-interval '20 minutes' where job_id=%s", (job["job_id"],))
    assert visit(p) == dict(status="covered", ready=24, target=5)
    assert p.reserve(job, token, "generate-1", 100) == "reserved"
    p.record(job, token, "generate-1", 10, "gen-original")
    assert p.finish(job, token, epoch=201)["status"] == "accepted"
    assert visit(p) == dict(status="stalled", ready=24, target=5)
    with p.driver.connect(**p.dsn) as db, db.cursor() as c:
        c.execute("set local session_replication_role=replica")
        c.execute("update collection_jobs set created_at=now()-interval '9 minutes' where job_id=%s", (job["job_id"],))
    assert visit(p) == dict(status="covered", ready=24, target=5)
    assert not selected(p, "must-not-activate") and not audits(p)


def test_915_withdraws_unissued_c1_base_draws_and_approves_correction_windows(refill):
    p = refill
    p.sql("update collection_worker_limit set lanes=16 where singleton", owner=True)
    base = "auto-refill: fresh C1 base window, test "
    reserve(p, "c1-issued", range(4), purpose=base + "issued")
    reserve(p, "c1-ranked", range(4), purpose=base + "ranked")
    reserve(p, "other-first", range(2))
    assert [visit(p)["status"] for _ in range(3)] == ["refilled"] * 3
    job = claim(p, "c1-issued", models=(A,) * 4, expected=A)
    assert job and job["slot"] in range(4)
    p.sql(
        "update collection_selected_slots set work_rank=1 where batch_id=%s and slot=3",
        ("pool-" + digest("c1-ranked"),),
        owner=True,
    )
    later = reserve(p, "c1-unapplied", range(2), purpose=base + "unapplied")
    before = audits(p)
    # Production's evaluation hold (absent from this fixture) holds one first-priority C1 draw.
    with closing(p.driver.connect(**p.dsn)) as conn, conn, conn.cursor() as c:
        c.execute(
            "create or replace function public.collection_held_evaluation_draws_v1() returns jsonb"
            " language sql stable set search_path=pg_catalog as"
            " $$ select jsonb_build_object('pool-" + digest("c1-ranked") + "',jsonb_build_array('2')) $$"
        )

    install(p, 915)
    install(p, 915)  # A second apply removes nothing and approves nothing new.
    # Only the issued draw, the held draw, the lower-rank draw and non-C1 work stay selected.
    assert selected(p, "c1-issued") == [[job["slot"], 0, 100]]
    assert selected(p, "c1-ranked") == [[2, 0, 100], [3, 1, 100]]
    assert selected(p, "other-first") == [[0, 0, 100], [1, 0, 100]]
    assert p.sql(
        "select count(*) from collection_jobs where batch_id=%s", ("pool-" + digest("c1-issued"),), owner=True
    ) == 1
    assert audits(p) == before
    assert p.sql(
        "select jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) from arena_ops.approved_scopes"
        " where enabled and purpose like 'auto-refill: correction window %%/10,%%'",
        owner=True,
    ) == [10, 25_556, 1_354_550_000]
    # The private correction receipts are not registered here; the unapplied C1 window
    # is still a reserve and nothing else changes.
    assert visit(p)["scope_sha256"] == later


def test_917_approves_capped_c1_windows_after_corrections(refill):
    p = refill
    install(p, 878)
    install(p, 917)
    install(p, 917)
    assert p.sql(
        "select jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) from arena_ops.approved_scopes"
        " where enabled and purpose like 'auto-refill: capped C1 base window %%/6,%%'",
        owner=True,
    ) == [6, 13_829, 1_996_390_000]
    # Correction windows still run first; the capped C1 windows wait behind them.
    c1 = reserve(p, "capped-c1", range(2), purpose="auto-refill: capped C1 base window test")
    rescue = reserve(p, "late-rescues", range(2), purpose="auto-refill: correction late test window")
    assert visit(p)["scope_sha256"] == rescue
    assert visit(p)["scope_sha256"] == c1


def test_919_approves_mixed_outcome_and_correction_windows_in_run_order(refill):
    p = refill
    install(p, 878)
    install(p, 919)
    install(p, 919)
    assert p.sql(
        "select jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) from arena_ops.approved_scopes"
        " where enabled and purpose ~ '^auto-refill: correction window [1-4]/4,'",
        owner=True,
    ) == [4, 5_994, 239_155_000]
    assert p.sql(
        "select jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) from arena_ops.approved_scopes"
        " where enabled and purpose ~ '^auto-refill: (mixed|new-cell) C1 base window [1-7]/7,'",
        owner=True,
    ) == [7, 14_553, 438_565_000]
    # Rows are inserted in run order, so the 878 rule takes them in window order.
    assert p.sql(
        "select jsonb_agg(substring(purpose from 'window ([0-9])/') order by created_at,scope_sha256)"
        " from arena_ops.approved_scopes where purpose ~ '^auto-refill: (mixed|new-cell) C1 base window'",
        owner=True,
    ) == [str(i) for i in range(1, 8)]
    # Correction windows still run before every other window.
    c1 = reserve(p, "mixed-c1", range(2), purpose="auto-refill: mixed C1 base window test")
    rescue = reserve(p, "second-draws", range(2), purpose="auto-refill: correction second-draw test window")
    assert visit(p)["scope_sha256"] == rescue
    assert visit(p)["scope_sha256"] == c1


def test_924_approves_student_then_c1_windows_in_run_order(refill):
    p = refill
    install(p, 878)
    install(p, 924)
    install(p, 924)
    assert p.sql(
        "select jsonb_agg(jsonb_build_array(slot_count,max_spend_microusd) order by created_at,scope_sha256)"
        " from arena_ops.approved_scopes where enabled and purpose ~ '^auto-refill: (Inkling Mini student|C1 base) window,'",
        owner=True,
    ) == [[612, 9_180_000], [842, 26_410_000], [144, 3_600_000]]  # student first, then C1, then Flash


def test_925_approves_mini_student_windows_in_run_order(refill):
    p = refill
    install(p, 878)
    install(p, 925)
    install(p, 925)
    assert p.sql(
        "select jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) from arena_ops.approved_scopes"
        " where enabled and purpose ~ '^auto-refill: Inkling Mini student window [1-7]/7,'",
        owner=True,
    ) == [7, 16_880, 253_200_000]
    assert p.sql(
        "select jsonb_agg(substring(purpose from 'window ([0-9])/') order by created_at,scope_sha256)"
        " from arena_ops.approved_scopes where purpose ~ '^auto-refill: Inkling Mini student window [1-7]/7,'",
        owner=True,
    ) == [str(i) for i in range(1, 8)]


def test_927_approves_mini_brief_review_windows_in_run_order(refill):
    p = refill
    install(p, 878)
    install(p, 927)
    install(p, 927)
    assert p.sql(
        "select jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) from arena_ops.approved_scopes"
        " where enabled and purpose ~ '^auto-refill: Inkling Mini brief and review window [0-9]+/14,'",
        owner=True,
    ) == [14, 33_536, 503_040_000]
    assert p.sql(
        "select jsonb_agg(substring(purpose from 'window ([0-9]+)/') order by created_at,scope_sha256)"
        " from arena_ops.approved_scopes where purpose ~ '^auto-refill: Inkling Mini brief and review window [0-9]+/14,'",
        owner=True,
    ) == [str(i) for i in range(1, 15)]


def test_921_approves_the_uncovered_correction_window(refill):
    p = refill
    install(p, 921)
    install(p, 921)
    assert p.sql(
        "select jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) from arena_ops.approved_scopes"
        " where enabled and purpose like 'auto-refill: correction window, %%unrecovered C4 decisions%%'",
        owner=True,
    ) == [1, 857, 55985000]


def test_935_approves_the_reasoning_off_correction_window(refill):
    p = refill
    install(p, 935)
    install(p, 935)
    assert p.sql(
        "select jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) from arena_ops.approved_scopes"
        " where enabled and purpose like 'auto-refill: correction window, %%reasoning-off teacher draws%%'",
        owner=True,
    ) == [1, 842, 68615000]


def test_936_approves_reasoning_off_c1_base_windows_in_run_order(refill):
    p = refill
    install(p, 878)
    install(p, 936)
    install(p, 936)
    assert p.sql(
        "select jsonb_agg(jsonb_build_array(slot_count,max_spend_microusd) order by created_at,scope_sha256)"
        " from arena_ops.approved_scopes where enabled and purpose like 'auto-refill: C1 base window, reasoning-off lane,%%'",
        owner=True,
    ) == [
        [2500, 62_500_000], [2500, 62_500_000], [2000, 360_000_000], [1000, 45_000_000],
        [2500, 62_500_000], [2500, 62_500_000], [2000, 360_000_000],
        [2500, 62_500_000], [2500, 62_500_000],
    ]  # Flash, Nemotron, Kimi, Qwen, then the second and third passes


def test_941_approves_the_afternoon_reasoning_off_correction_window(refill):
    p = refill
    install(p, 941)
    install(p, 941)
    assert p.sql(
        "select jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd)) from arena_ops.approved_scopes"
        " where enabled and purpose like 'auto-refill: correction window, %%reasoning-off draws, one per%%'",
        owner=True,
    ) == [1, 3141, 252060000]


def test_946_approves_dec13_part_b_fresh_qwen_c1_base_windows_in_run_order(refill):
    p = refill
    install(p, 878)
    install(p, 946)
    install(p, 946)
    assert p.sql(
        "select jsonb_agg(jsonb_build_array(slot_count,max_spend_microusd) order by created_at,scope_sha256)"
        " from arena_ops.approved_scopes where enabled and purpose like 'auto-refill: C1 base Dec 13 window B, reasoning-off lane,%%'",
        owner=True,
    ) == [
        [2322, 104_490_000], [2323, 104_535_000], [2323, 104_535_000], [2322, 104_490_000], [2323, 104_535_000], [2323, 104_535_000],
    ]  # Qwen3.8-27B on fresh ordinals: P9, then P10, then P8


def test_950_approves_dec13_afternoon_part_b_fresh_c1_base_windows_in_run_order(refill):
    p = refill
    install(p, 878)
    install(p, 950)
    install(p, 950)
    assert p.sql(
        "select jsonb_agg(jsonb_build_array(slot_count,max_spend_microusd) order by created_at,scope_sha256)"
        " from arena_ops.approved_scopes where enabled and purpose like 'auto-refill: C1 base Dec 13 afternoon window B, reasoning-off lane,%%'",
        owner=True,
    ) == [
        [2165, 97_425_000], [1850, 46_250_000], [2166, 97_470_000], [1851, 46_275_000], [2166, 97_470_000],
        [1851, 46_275_000], [2165, 97_425_000], [2166, 97_470_000], [2166, 97_470_000],
    ]  # Qwen P9 then P10 interleaved with Nemotron P7, then the last Qwen windows


def test_952_approves_dec14_part_b_fresh_c1_base_windows_in_run_order(refill):
    p = refill
    install(p, 878)
    install(p, 952)
    install(p, 952)
    assert p.sql(
        "select jsonb_agg(jsonb_build_array(slot_count,max_spend_microusd) order by created_at,scope_sha256)"
        " from arena_ops.approved_scopes where enabled and purpose like 'auto-refill: C1 base Dec 14 window B, reasoning-off lane,%%'",
        owner=True,
    ) == [
        [2138, 96_210_000], [2128, 53_200_000], [2138, 96_210_000], [2128, 53_200_000], [2139, 96_255_000],
        [2128, 53_200_000], [2138, 96_210_000], [2128, 53_200_000], [2139, 96_255_000],
    ]  # Qwen P8 then P10 interleaved with Nemotron P7


def test_961_962_approve_dec14_afternoon_fresh_qwen_p9_windows_in_run_order(refill):
    p = refill
    install(p, 878)
    for n in (961, 961, 962, 962):
        install(p, n)
    for part in "AB":
        assert p.sql(
            "select jsonb_agg(jsonb_build_array(slot_count,max_spend_microusd) order by created_at,scope_sha256)"
            " from arena_ops.approved_scopes where enabled"
            f" and purpose like 'auto-refill: C1 base Dec 14 afternoon window {part}, reasoning-off lane,%%'",
            owner=True,
        ) == [[2500, 112_500_000]] * 8  # Qwen P9 only


def test_968_969_approve_dec15_fresh_qwen_p9_windows_in_run_order(refill):
    p = refill
    install(p, 878)
    for n in (968, 968, 969, 969):
        install(p, n)
    for part in "AB":
        assert p.sql(
            "select jsonb_agg(jsonb_build_array(slot_count,max_spend_microusd) order by created_at,scope_sha256)"
            " from arena_ops.approved_scopes where enabled"
            f" and purpose like 'auto-refill: C1 base Dec 15 window {part}, reasoning-off lane,%%'",
            owner=True,
        ) == [[2500, 112_500_000]] * 8  # Qwen P9 only


def test_988_989_approve_dec16_fresh_qwen_p9_windows_in_run_order(refill):
    p = refill
    install(p, 878)
    for n in (988, 988, 989, 989):
        install(p, n)
    for part in "AB":
        assert p.sql(
            "select jsonb_agg(jsonb_build_array(slot_count,max_spend_microusd) order by created_at,scope_sha256)"
            " from arena_ops.approved_scopes where enabled"
            f" and purpose like 'auto-refill: C1 base Dec 16 window {part}, reasoning-off lane,%%'",
            owner=True,
        ) == [[2500, 112_500_000]] * 16  # Qwen P9 only


def test_1037_1038_approve_dec20_fresh_qwen_p9_windows_in_run_order(refill):
    p = refill
    install(p, 878)
    for n in (1037, 1037, 1038, 1038):
        install(p, n)
    for part in "AB":
        assert p.sql(
            "select jsonb_agg(jsonb_build_array(slot_count,max_spend_microusd) order by created_at,scope_sha256)"
            " from arena_ops.approved_scopes where enabled"
            f" and purpose like 'auto-refill: C1 base Dec 20 window {part}, reasoning-off lane,%%'",
            owner=True,
        ) == [[2500, 112_500_000]] * 16  # Qwen P9 only


def test_1028_1029_approve_dec19_fresh_qwen_p9_windows_in_run_order(refill):
    p = refill
    install(p, 878)
    for n in (1028, 1028, 1029, 1029):
        install(p, n)
    for part in "AB":
        assert p.sql(
            "select jsonb_agg(jsonb_build_array(slot_count,max_spend_microusd) order by created_at,scope_sha256)"
            " from arena_ops.approved_scopes where enabled"
            f" and purpose like 'auto-refill: C1 base Dec 19 window {part}, reasoning-off lane,%%'",
            owner=True,
        ) == [[2500, 112_500_000]] * 16  # Qwen P9 only


def test_1014_1015_approve_dec18_fresh_qwen_p9_windows_in_run_order(refill):
    p = refill
    install(p, 878)
    for n in (1014, 1014, 1015, 1015):
        install(p, n)
    for part in "AB":
        assert p.sql(
            "select jsonb_agg(jsonb_build_array(slot_count,max_spend_microusd) order by created_at,scope_sha256)"
            " from arena_ops.approved_scopes where enabled"
            f" and purpose like 'auto-refill: C1 base Dec 18 window {part}, reasoning-off lane,%%'",
            owner=True,
        ) == [[2500, 112_500_000]] * 16  # Qwen P9 only


def test_1000_1001_approve_dec17_fresh_qwen_p9_windows_in_run_order(refill):
    p = refill
    install(p, 878)
    for n in (1000, 1000, 1001, 1001):
        install(p, n)
    for part in "AB":
        assert p.sql(
            "select jsonb_agg(jsonb_build_array(slot_count,max_spend_microusd) order by created_at,scope_sha256)"
            " from arena_ops.approved_scopes where enabled"
            f" and purpose like 'auto-refill: C1 base Dec 17 window {part}, reasoning-off lane,%%'",
            owner=True,
        ) == [[2500, 112_500_000]] * 16  # Qwen P9 only


def test_942_approves_evening_reasoning_off_c1_base_windows_in_run_order(refill):
    p = refill
    install(p, 878)
    install(p, 942)
    install(p, 942)
    assert p.sql(
        "select jsonb_agg(jsonb_build_array(slot_count,max_spend_microusd) order by created_at,scope_sha256)"
        " from arena_ops.approved_scopes where enabled and purpose like 'auto-refill: C1 base evening window, reasoning-off lane,%%'",
        owner=True,
    ) == [
        [2374, 59_350_000], [1996, 49_900_000], [1566, 281_880_000], [2375, 59_375_000], [1996, 49_900_000], [2375, 59_375_000], [1996, 49_900_000],
    ]  # Flash, Nemotron, Kimi, then the second and third Flash and Nemotron passes


def test_943_approves_late_reasoning_off_c1_base_windows_in_run_order(refill):
    p = refill
    install(p, 878)
    install(p, 943)
    install(p, 943)
    assert p.sql(
        "select jsonb_agg(jsonb_build_array(slot_count,max_spend_microusd) order by created_at,scope_sha256)"
        " from arena_ops.approved_scopes where enabled and purpose like 'auto-refill: C1 base late window, reasoning-off lane,%%'",
        owner=True,
    ) == [
        [2431, 60_775_000], [2715, 67_875_000], [1316, 236_880_000], [481, 21_645_000], [2432, 60_800_000], [2716, 67_900_000], [1316, 236_880_000], [2431, 60_775_000], [2715, 67_875_000], [1317, 237_060_000], [2432, 60_800_000], [2716, 67_900_000],
    ]  # Flash, Nemotron, Kimi, Qwen, then the further Flash, Nemotron and Kimi passes


def test_945_approves_dec13_part_a_reasoning_off_c1_base_windows_in_run_order(refill):
    p = refill
    install(p, 878)
    install(p, 945)
    install(p, 945)
    assert p.sql(
        "select jsonb_agg(jsonb_build_array(slot_count,max_spend_microusd) order by created_at,scope_sha256)"
        " from arena_ops.approved_scopes where enabled and purpose like 'auto-refill: C1 base Dec 13 window A, reasoning-off lane,%%'",
        owner=True,
    ) == [
        [2483, 62_075_000], [1944, 48_600_000], [2483, 62_075_000],
    ]  # Flash, Nemotron, then the second Flash pass


def test_949_approves_dec13_afternoon_part_a_fresh_c1_base_windows_in_run_order(refill):
    p = refill
    install(p, 878)
    install(p, 949)
    install(p, 949)
    assert p.sql(
        "select jsonb_agg(jsonb_build_array(slot_count,max_spend_microusd) order by created_at,scope_sha256)"
        " from arena_ops.approved_scopes where enabled and purpose like 'auto-refill: C1 base Dec 13 afternoon window A, reasoning-off lane,%%'",
        owner=True,
    ) == [
        [2419, 60_475_000], [2339, 105_255_000], [2419, 60_475_000], [2340, 105_300_000], [2419, 60_475_000],
        [2339, 105_255_000], [2419, 60_475_000], [2340, 105_300_000], [2420, 60_500_000],
    ]  # Nemotron P8 and Qwen P8 then P9 windows, interleaved


def test_951_approves_dec14_part_a_fresh_c1_base_windows_in_run_order(refill):
    p = refill
    install(p, 878)
    install(p, 951)
    install(p, 951)
    assert p.sql(
        "select jsonb_agg(jsonb_build_array(slot_count,max_spend_microusd) order by created_at,scope_sha256)"
        " from arena_ops.approved_scopes where enabled and purpose like 'auto-refill: C1 base Dec 14 window A, reasoning-off lane,%%'",
        owner=True,
    ) == [
        [2419, 60_475_000], [2175, 97_875_000], [2419, 60_475_000], [2175, 97_875_000], [2419, 60_475_000],
        [2175, 97_875_000], [2419, 60_475_000], [2175, 97_875_000], [2420, 60_500_000],
    ]  # Nemotron P8 and Qwen P8 windows, interleaved


@pytest.fixture
def factory(qualification_refill):
    for version in (981, 1122, 1122):
        install(qualification_refill, version)
    return qualification_refill


def test_factory_waits_for_primary_and_resumes_after_settlement(factory):
    from psycopg2.extras import Json

    p = factory

    def background(name):
        return reserve(p, name, [0], purpose="auto-refill: factory synthetic")

    background("base-skills-guarded")
    disabled = background("factory-disabled")
    p.sql("update arena_ops.approved_scopes set enabled=false where scope_sha256=%s", (disabled,), owner=True)
    first = background("factory-first")
    second = background("factory-next")
    primary = reserve(p, "normal", [0])
    assert visit(p)["scope_sha256"] == primary
    assert selected(p, "normal") == [[0, 0, 100]]
    assert visit(p)["scope_sha256"] == first
    assert selected(p, "factory-first") == [[0, 3, 100]]
    assert not selected(p, "factory-next")
    visit(p)
    assert len(audits(p)) == 2

    # All funded keys can afford primary. Rank 3 must not take any of them.
    assert not claim(p, "factory-first", models=(A,), expected=A)
    token = "sha256:" + digest("normal-token")
    job = claim(p, "normal", models=(A,), expected=A, token=token)
    assert job["slot"] == 0
    assert not claim(p, "factory-first", models=(A,), expected=A)
    p.rpc("finish", job["job_id"], token, "failed", Json({}), None, 201)
    assert claim(p, "factory-first", models=(A,), expected=A)["slot"] == 0
    assert visit(p)["scope_sha256"] == second
    assert selected(p, "factory-next") == [[0, 3, 100]]
    assert [r[0] for r in audits(p)] == [primary, first, second]
    assert not selected(p, "base-skills-guarded")
    assert not selected(p, "factory-disabled")


@pytest.mark.parametrize("scope,purpose", [
    ("base-skills-mini-fragment-9-a135-0-2", "Mini wording"),
    ("base-skills-mini-fragment-12-a135-2-10", "Mini wording"),
    ("guarded", "factory: reviewed canary"),
])
def test_factory_guarded_release_remains_opt_in_and_replay_never_promotes(factory, scope, purpose):
    p = factory
    select(p, "guarded", 0, 0, 100)
    assert claim(p, "guarded", models=(A,) * 4, expected=A)["slot"] == 0
    raw = json.dumps(dict(json.loads(receipt("guarded", [1, 2])), scope=scope))
    sha = approve(p, raw, purpose)
    assert visit(p)["status"] == "reserve_needed"
    assert selected(p, "guarded") == [[0, 0, 100]]

    def operator(text, apply):
        with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
            cur.execute("set local role arena_queue_priority")
            cur.execute("select arena_ops.prioritize_registered_draws(%s,%s)", (text, apply))
            return cur.fetchone()[0]

    # The one-argument form must remain a read-only preview across PG versions.
    preview = p.sql("select arena_ops.prioritize_registered_draws(%s)", (raw,), owner=True)
    assert preview == operator(raw, False)
    assert preview["applied"] is False and preview["action_counts"] == {"add": 2}
    assert selected(p, "guarded") == [[0, 0, 100]]
    assert operator(raw, True)["changed_count"] == 2
    assert operator(raw, True)["action_counts"] == {"already_selected": 2}
    assert selected(p, "guarded") == [[0, 0, 100], [1, 3, 100], [2, 3, 100]]
    assert audits(p) == [[sha, True, 2, {"add": 2}]]
    ordinary = receipt("guarded", [3])
    approve(p, ordinary, "independent foreground")
    assert operator(ordinary, True)["changed_count"] == 1
    assert selected(p, "guarded")[-1] == [3, 0, 100]


def test_factory_uses_only_a_stranded_grant_while_primary_is_covered(factory):
    p = factory
    small = register(p, 3, 1, 45, proof("spare", 45))
    primary = reserve(p, "covered", range(10))
    later = reserve(p, "later", [0])
    spare = register_window(p, receipt("factory-small", [0], cap=40), purpose="auto-refill: factory small")
    assert visit(p)["scope_sha256"] == primary
    assert visit(p)["status"] == "stalled"  # No live demand yet.
    assert not selected(p, "factory-small")
    active = claim(p, "covered", models=(A,) * 10, expected=A)
    assert active["registration_id"] != small[0]
    result = visit(p)
    assert result["ready"] >= result["target"]
    assert result["scope_sha256"] == spare
    assert not selected(p, "later")
    assert visit(p)["status"] == "covered"
    job = claim(p, "factory-small", cost=40, models=(A,), expected=A)
    assert job["registration_id"] == small[0]
    # Two new starts raise the target, so the next ordinary window wins.
    assert visit(p)["scope_sha256"] == later
    assert selected(p, "later") == [[0, 0, 100]]
