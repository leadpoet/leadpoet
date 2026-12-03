"""Bound evidence lookup by the original pending calls without changing epoch liability."""
from contextlib import closing

from psycopg2.extras import Json

from scripts.reconcile_incomplete_collection import record_evidence
from tests.lab_arena.collection_incomplete_generator_room_pg_test import PROOF
from tests.lab_arena.collection_nonpayable_emission_room_pg_test import publish
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_v3_governor_pg_test import capacity, claim, db, digest, gov, pool


def test_liability_looks_up_evidence_by_pending_identity(gov):
    p = gov
    install(p, 785)
    capacity(p)
    token = "sha256:" + digest("pending-evidence")
    parents = [claim(p, "pending", token=token) for _ in range(2)]
    for job in parents:
        for name in ("generate-1", "generate-2"):
            assert p.reserve(job, token, name, 8) == "reserved"
            p.record(job, token, name, None, "gen-" + job["job_id"] + name, status=502)
        p.rpc("finish", job["job_id"], token, "failed", Json({}), None, 201)
    capacity(p, 202)
    signed = publish(p, 202)
    install(p, 825)
    capacity(p, 203)
    install(p, 851)
    proved, possible = parents
    with closing(p.driver.connect(**p.dsn)) as connection:
        assert record_evidence(connection, [{"job": proved["job_id"], "batch": proved["batch_id"],
                                              "proof": PROOF}]) == 1

    epochs = (200, 201, 202, 203, 204)
    original = [p.rpc("epoch_liability", e) for e in epochs]
    wallet = p.sql("select collection_pool_available_v1(%s,null)", (possible["openrouter_key_id"],), owner=True)
    install(p, 858)
    install(p, 858)
    assert [p.rpc("epoch_liability", e) for e in epochs] == original
    assert original[-2:] == [24, 24]
    assert p.sql("select collection_pool_available_v1(%s,null)", (possible["openrouter_key_id"],), owner=True) == wallet
    assert p.sql("select state_doc from lab_arena_accepted_weight_states where epoch=202", owner=True) == signed

    # Require a parameterized governed lookup driven by pending UUIDs. A
    # join-filter over reiterated pending lists has quadratic work at scale.
    source = p.sql("select prosrc from pg_proc where oid='collection_epoch_liability_v1(bigint)'::regprocedure",
                   owner=True)
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
        cur.execute("set local role lab_arena_owner")
        cur.execute("set local enable_seqscan=off")
        cur.execute("explain (verbose, format json) " + source.replace("p_epoch", "203"))
        plan = cur.fetchone()[0][0]["Plan"]

    def nodes(node):
        yield node
        for child in node.get("Plans", ()):
            yield from nodes(child)

    pending = next(n for n in nodes(plan) if n.get("Subplan Name") == "SubPlan 1")
    assert any(n.get("Relation Name") == "collection_governed_jobs"
               and n.get("Alias") == "pending_evidence"
               and "job_id" in n.get("Index Cond", "") for n in nodes(pending))
