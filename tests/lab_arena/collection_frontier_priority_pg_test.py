"""Use the real allocator before and after an operator queue refill."""
from contextlib import closing
from hashlib import sha256
import json
from uuid import uuid4

from psycopg2.extras import Json

from lab_arena.collection_pool import POOL_TERMS_HASH
from scripts.collection_frontier_priority import visit
from tests.lab_arena.collection_frontier_priority_test import QWEN, CAPS, STANDING_ROUTES, pack
from tests.lab_arena.collection_ordered_fallback_pg_test import ordered, select
from tests.lab_arena.collection_provider_credit_pg_test import funded, register, proof
from tests.lab_arena.collection_v3_governor_pg_test import db, gov, pool, digest


def test_native_claim_after_mixed_refill_keeps_signed_cost_and_is_idempotent(ordered, tmp_path):
    p = ordered
    register(p, 1, 1, 5_000_000, proof("frontier-funder", 5_000_000))
    name = "frontier-priority"
    batch = "pool-" + digest(name)
    metadata = pack(QWEN)
    case = metadata["cases"][0]
    cap = CAPS[QWEN]
    doc = tmp_path / "frontier.json"
    doc.write_text(json.dumps({"packs": {batch: metadata}}))
    pin = sha256(doc.read_bytes()).hexdigest()
    for slot in (0, 1):
        select(p, name, slot, 2, cap)
    lease = "sha256:" + digest(str(uuid4()))
    def claim(expected):
        return p.rpc("governed_claim",str(uuid4()),lease, batch,
                     "live",p.harness,Json([case]*2),Json([QWEN]*2),Json({QWEN:0}),Json({QWEN:cap}),
                     POOL_TERMS_HASH,expected,201,Json({QWEN:STANDING_ROUTES[QWEN].tag}))

    assert claim(None) == {"model": QWEN}
    with closing(p.driver.connect(**p.dsn)) as conn:
        assert visit(conn,doc,pin)["proposed"] == 2
        # A catalogue with a different original case can propose work but cannot publish a rank change.
        different = tmp_path / "different.json"
        different.write_text(json.dumps({"packs": {batch: pack(QWEN, ordinal=411)}}))
        assert visit(conn, different, sha256(different.read_bytes()).hexdigest(), apply=True)["promoted"] == 0
        result = visit(conn,doc,pin,apply=True)
        assert result["promoted"] == 2
        assert visit(conn,doc,pin,apply=True)["promoted"] == 0
    actual = claim(QWEN)
    assert actual["job_id"]
    assert p.sql("select budget_microusd from collection_jobs where job_id=%s",
                 (actual["job_id"],),owner=True) == cap
    with closing(p.driver.connect(**p.dsn)) as conn:
        assert p.reserve(actual, lease, "pending", 10) == "reserved"
        assert visit(conn, doc, pin)["funded_starts_30m"] == {}
        for req, cost in (("free", 0), ("paid-a", 1), ("paid-b", 2)):
            assert p.reserve(actual, lease, req, 10) == "reserved"
            p.record(actual, lease, req, cost, "gen-" + req)
            assert visit(conn, doc, pin)["funded_starts_30m"] == ({QWEN: 1} if cost else {})


def test_matched_frontier_priority_respects_the_native_drain(ordered, tmp_path):
    p = ordered
    name = "paused-frontier"
    batch = "pool-" + digest(name)
    metadata = pack(QWEN)
    case = metadata["cases"][0]
    cap = CAPS[QWEN]
    for slot in (0, 1):
        select(p, name, slot, 2, cap)
    doc = tmp_path / "matched.json"
    doc.write_text(json.dumps({"packs": {batch: metadata},
                               "comparisons": {batch: {case: {QWEN: [0, 1]}}}}))
    with p.driver.connect(**p.dsn) as db, db.cursor() as cur:
        cur.execute("create table if not exists lab_arena_restart_claim_control "
                    "(singleton boolean primary key, operator_paused boolean, guard_commitment text)")
        cur.execute("grant select on lab_arena_restart_claim_control to lab_arena_owner")
        cur.execute("insert into lab_arena_restart_claim_control(singleton,operator_paused,guard_commitment) "
                    "values(true,true,'') on conflict(singleton) do update set operator_paused=true")
    with closing(p.driver.connect(**p.dsn)) as conn:
        result = visit(conn, doc, sha256(doc.read_bytes()).hexdigest(), apply=True)
    assert result["gate"] == "native claim drain" and result["promoted"] == 0
    assert p.sql("select count(*) from collection_selected_slots where batch_id=%s and work_rank=2",
                 (batch,), owner=True) == 2


def test_named_reference_draw_keeps_its_original_route_in_the_claim(ordered, tmp_path):
    from lab_arena.collection_broker import REFERENCE_MODEL, REFERENCE_ROUTE

    p = ordered
    register(p, 1, 1, 5_000_000, proof("original-reference-wallet", 5_000_000))
    name, model = "named-reference-frontier", REFERENCE_MODEL
    batch = "pool-" + digest(name)
    doc = pack(model)
    doc["comparison_slots_only"] = True
    for arm in doc["pattern"]:
        arm[2] = REFERENCE_ROUTE
    cap, case = CAPS[model], doc["cases"][0]
    for slot in (0, 1):
        select(p, name, slot, 2, cap)

    def claim(expected):
        return p.rpc("governed_claim", str(uuid4()), "sha256:" + digest(str(uuid4())), batch, "live",
                     p.harness, Json([case] * 2), Json([model] * 2), Json({model: 0}), Json({model: cap}),
                     POOL_TERMS_HASH, expected, 201, Json({model: REFERENCE_ROUTE}))

    assert claim(None) == {"model": model}
    with p.driver.connect(**p.dsn) as db, db.cursor() as c:
        c.execute("create table if not exists lab_arena_restart_claim_control "
                  "(singleton boolean primary key, operator_paused boolean, guard_commitment text)")
        c.execute("grant select on lab_arena_restart_claim_control to lab_arena_owner")
        c.execute("insert into lab_arena_restart_claim_control(singleton,operator_paused,guard_commitment) "
                  "values(true,false,'') on conflict(singleton) do update set operator_paused=false")
    file = tmp_path / "case.json"
    file.write_text(json.dumps({"packs": {batch: doc}, "comparisons": {batch: {case: {model: [0, 1]}}}}))
    # A default-route hold must not block this independently frozen endpoint.
    p.rpc("route_backoff", model, STANDING_ROUTES[model].tag, 60)
    with closing(p.driver.connect(**p.dsn)) as conn:
        result = visit(conn, file, sha256(file.read_bytes()).hexdigest(), apply=True)
    assert result["promoted"] == 2
    job = claim(model)
    assert job["budget_microusd"] == cap
    assert p.sql("select route from collection_governed_jobs where job_id=%s",
                 (job["job_id"],), owner=True) == REFERENCE_ROUTE
