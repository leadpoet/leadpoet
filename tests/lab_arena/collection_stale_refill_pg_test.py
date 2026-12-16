"""A real in-flight priority draw can hide the cheaper student work from every worker."""

from contextlib import closing
from hashlib import sha256
import json
from uuid import uuid4

from psycopg2.extras import Json

from lab_arena.collection_pool import POOL_TERMS_HASH
from scripts import collection_student_priority as priority
from tests.lab_arena.collection_ordered_fallback_pg_test import select
from tests.lab_arena.collection_provider_credit_pg_test import proof, register
from tests.lab_arena.collection_single_cap_claim_pg_test import (
    acquire,
    current,
    db,
    pool,
)
from tests.lab_arena.collection_v3_governor_pg_test import capacity, digest


def test_stale_empty_pool_recovers_while_the_expensive_job_is_still_running(
    current, tmp_path
):
    p = current
    register(p, 1, 1, 4_000_000, proof("normal", 3_500_000))
    name = "student-brief"
    batch = "pool-" + digest(name)
    scenario = "P9-s20000001"
    model = priority.MODEL
    token = "sha256:" + digest("student-token")

    def claim_student(lease):
        return p.rpc(
            "governed_claim",
            str(uuid4()),
            lease,
            batch,
            "live",
            p.harness,
            Json([scenario] * 8),
            Json([model] * 8),
            Json({model: 0}),
            Json({model: priority.CAP}),
            POOL_TERMS_HASH,
            model,
            201,
            Json({model: priority.ROUTE}),
        )

    witness = claim_student(token)
    __import__("time").sleep(8)  # TEMP: delayed-setup proof, remove before merge
    assert p.reserve(witness, token, "first", 40) == "reserved"
    p.record(witness, token, "first", 20, "original-generation")
    p.finish(witness, token, passed=False)
    protected = acquire(p, "higher", cost=40_000)
    select(p, "higher", protected["slot"], 0, 40_000)
    for i in range(8):
        select(p, name, i, 1, priority.CAP)
    # Exercise the actual pinned file and original witness reader during recovery.
    portfolio = tmp_path / "portfolio.json"
    document = {"packs": {batch: ["C3", "P9", "brief", [[model, priority.ROUTE, priority.CAP]], [1]]},
                "gates": {f"C3|P9|brief|{model}|{priority.ROUTE}": witness["job_id"]}}
    portfolio.write_text(json.dumps(document))
    pin = sha256(portfolio.read_bytes()).hexdigest()
    p.sql(
        "update collection_epoch_capacity set validated_at=now()-interval '6 minutes'",
        owner=True,
    )
    assert p.rpc("selected_packs") == []
    calls = []

    def refresh():
        calls.append(201)
        # This is a separate real session; the selector cannot still hold the claim lock.
        assert capacity(p)

    with closing(p.driver.connect(**p.dsn)) as conn:
        preview = priority.visit(conn, portfolio, pin, refresh_epoch=refresh)
        assert preview["needs_epoch_refresh"] and not calls
        p.sql(
            "update lab_arena_restart_claim_control set operator_paused=true where singleton",
            owner=True,
        )
        paused = priority.visit(conn, portfolio, pin, apply=True, refresh_epoch=refresh)
        assert not paused["needs_epoch_refresh"] and not calls
        p.sql(
            "update lab_arena_restart_claim_control set operator_paused=false where singleton",
            owner=True,
        )
        p.rpc("route_backoff", model, priority.ROUTE, 120)
        held = priority.visit(conn, portfolio, pin, apply=True, refresh_epoch=refresh)
        assert not held.get("needs_epoch_refresh") and not calls
        # Expire the hold at the witness's own start, so it counts as work proven
        # since the hold however slowly this setup ran (migration 786).
        p.sql(
            "update collection_route_backoff set unavailable_until="
            "(select created_at from collection_jobs where job_id=%s)",
            (witness["job_id"],),
            owner=True,
        )
        restored = priority.visit(conn, portfolio, pin, apply=True, refresh_epoch=refresh)
    assert (
        restored["epoch_refresh_attempted"]
        and restored["promoted"] == 7
        and calls == [201]
    )
    assert (
        p.sql(
            "select status from collection_jobs where job_id=%s",
            (protected["job_id"],),
            owner=True,
        )
        == "running"
    )
    assert claim_student("sha256:" + digest("next-student"))["slot"] == 1
