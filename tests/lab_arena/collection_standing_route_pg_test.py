"""A standing route successor may buy only a selected, never-issued source draw."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest
from tests.lab_arena.collection_v3_governor_pg_test import (
    A,
    B,
    ROUTES,
    capacity,
    claim,
    db,
    digest,
    gov,
    pool,
)


def test_prospective_route_slot_blocks_both_sides_from_buying_twice(gov):
    p = gov
    assert capacity(p)
    migrations = Path(__file__).resolve().parents[2] / "scripts"
    for migration in (
        "777-collection-program-slot-selection.sql",
        "783-standing-route-slot-successors.sql",
    ):
        with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
            c.execute("SET ROLE rate_test_migrator")
            c.execute((migrations / migration).read_text())
    source = "pool-" + digest("original")
    successor = "pool-" + digest("alternate")
    route = {**ROUTES, A: "deepinfra/fp8", "_standing_route_parent": source}
    assert claim(p, "alternate", routes=route) is None
    assert claim(p, "original", expected=A)["slot"] == 0

    def register(slot):
        return p.sql(
            "insert into public.collection_standing_route_slots(source_batch,successor_batch,slot,"
            "scenario,model,source_route,successor_route,budget_microusd) values (%s,%s,%s,%s,%s,%s,%s,%s)",
            (source, successor, slot, "P9-s1001", A, ROUTES[A], "deepinfra/fp8", 100),
            owner=True,
        )

    with pytest.raises(p.driver.Error, match="already issued"):
        register(0)
    register(2)
    # Restrict the rest of the test to the one explicitly routed slot.
    for b in (source, successor):
        p.sql(
            "insert into public.collection_selected_slots values (%s,2)",
            (b,),
            owner=True,
        )
    assert claim(p, "original") is None
    assert claim(p, "alternate", routes={**route, A: "incorrect/fp8"}) is None
    assert claim(p, "alternate", routes={**ROUTES, A: "deepinfra/fp8"}) is None
    assert claim(p, "alternate", routes=route, cost=101) == {"error": "batch_changed"}
    assert claim(p, "alternate", expected=B, routes=route) is None

    def race(i):
        return (
            claim(p, "original")
            if i % 2
            else claim(p, "alternate", expected=A, routes=route)
        )

    with ThreadPoolExecutor(max_workers=4) as threads:
        results = [
            v
            for v in threads.map(race, range(8))
            if isinstance(v, dict) and v.get("job_id")
        ]
    assert [r["slot"] for r in results] == [2]
    p.sql("delete from public.collection_selected_slots", owner=True)
    assert claim(p, "alternate", routes=route) is None


def test_operator_moves_only_unissued_selected_logical_draws(gov):
    from uuid import uuid4
    from lab_arena import collection_programs as programs
    from lab_arena.collection_experiment import load_experiment
    from lab_arena.collection_governor import GovernedIntake
    from lab_arena.collection_intake import register_signatures
    from lab_arena.store import FUNCTION_SIGNATURES
    from psycopg2.extras import Json
    from scripts.collection_program_schedule import _pack
    from scripts.collection_standing_route import authorize, prepare
    from tests.lab_arena.collection_judge_test import PROMPT

    p = gov
    sql = Path(__file__).resolve().parents[2] / "scripts"
    for file in (
        "774-registered-sales-sandboxes.sql",
        "777-collection-program-slot-selection.sql",
        "783-standing-route-slot-successors.sql",
    ):
        with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
            c.execute("SET ROLE rate_test_migrator")
            c.execute((sql / file).read_text())
    assert capacity(p)
    doc = programs.program("C1", "P7", "base")
    raw = _pack(
        doc,
        [{"scenario_id": "P7-s10000000"}],
        programs.TEACHERS,
        dict.fromkeys(programs.TEACHERS, 100),
    )
    source = load_experiment(raw, PROMPT)
    slots = [
        i for i, (_, arm, _) in enumerate(source.slots) if arm["model"] == programs.FAR
    ]
    source, other = prepare(raw, PROMPT, source.batch_id, slots)
    register_signatures()

    class Native:
        def rpc(self, name, args):
            values = [
                Json(args[k]) if t == "jsonb" else args[k]
                for k, t in FUNCTION_SIGNATURES[name]
            ]
            return p.rpc(name[len("collection_") : -3], *values)

    native = Native()
    c1 = GovernedIntake(native, None, 201, source.routes, lambda: 201)
    c2 = GovernedIntake(native, None, 201, other.routes, lambda: 201)
    for i in slots[:3]:
        p.sql(
            "insert into public.collection_selected_slots values (%s,%s)",
            (source.batch_id, i),
            owner=True,
        )
    first = c1.claim_pool(source, p.harness, expected_model=programs.FAR)
    assert first["slot"] == slots[0]
    assert c2.claim_pool(other, p.harness, expected_model=None) is None
    with closing(p.driver.connect(**p.dsn)) as conn:
        with pytest.raises(ValueError, match="outside the current"):
            authorize(conn, source, other, slots)
        assert not p.sql(
            "select exists (select from public.collection_standing_route_slots)",
            owner=True,
        )
        result = authorize(conn, source, other, slots[:3])
        assert result["already_issued"] == slots[:1] and result["moved"] == slots[1:3]
        assert authorize(conn, source, other, slots[:3])["moved"] == []
    assert c1.claim_pool(source, p.harness, expected_model=None) is None
    assert c2.claim_pool(other, p.harness, expected_model=None)["model"] == programs.FAR
    job = c2.claim_pool(other, p.harness, expected_model=programs.FAR)
    assert (
        job["slot"] == slots[1] and job["reward_rate_bps"] == first["reward_rate_bps"]
    )
    assert (
        p.sql(
            "select route from public.collection_governed_jobs where job_id=%s",
            (job["job_id"],),
            owner=True,
        )
        == "deepinfra/fp8"
    )
