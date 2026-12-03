"""Repeated draws keep their exact slots, with one registry check per distinct input."""
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

from psycopg2.extras import Json

from tests.lab_arena.collection_bounded_invoice_reads_pg_test import install_index
from tests.lab_arena.collection_costly_outcome_admission_pg_test import setup_grant
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_single_cap_claim_pg_test import (
    INKLING, acquire, current, db, first_paid, measured, pool,
)


def check_scenarios(p, scenarios):
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
        cur.execute("set local track_functions='all'")
        cur.execute("set local role lab_arena_service")

        def rpc(fn, *args):
            assert fn == "governed_claim"
            values = list(args)
            values[5] = Json(scenarios)
            cur.execute("select collection_governed_claim_v1(" + ",".join(["%s"] * len(values)) + ")", values)
            return cur.fetchone()[0]

        result = acquire(SimpleNamespace(harness=p.harness, rpc=rpc), expected=None)
        cur.execute("select pg_stat_get_xact_function_calls('collection_trainable_scenario_v1(text)'::regprocedure)")
        return result, cur.fetchone()[0]


def test_current_candidate_contract_bounds_repeated_frozen_slots(current):
    p = current
    install(p, 775)
    registration = setup_grant(p)
    install(p, 824)
    install_index(p)
    for version in (829, 831, 834, 835, 836, 837, 853):
        install(p, version)
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
        conn.autocommit = True
        cur.execute("set role rate_test_migrator")
        cur.execute((Path(__file__).resolve().parents[2] / "scripts/843-index-original-funding-refusals.sql").read_text())
    install(p, 854)
    first_paid(p)
    # The earlier uniform-model guard falls back after the candidate query changed.
    assert measured(p, expected=None) == ({"model": INKLING}, 1)
    repeated = ["P9-s1001"] * 8
    original, calls = check_scenarios(p, repeated)
    alternatives = [repeated[:-1] + [sid] for sid in (None, "P9-s150", "P9-s1002")]
    before = [check_scenarios(p, values)[0] for values in alternatives]
    install(p, 855)
    install(p, 855)
    revised, fewer = check_scenarios(p, repeated)
    assert original == revised == {"model": INKLING} and 0 < fewer < calls
    assert before == [check_scenarios(p, values)[0] for values in alternatives]
    assert [r["error"] for r in before] == [
        "collection_synthetic_scope_required", "collection_synthetic_scope_required", "batch_changed",
    ]
    assert measured(p, expected=None) == ({"model": INKLING}, 0)
    job, maximum_reads = measured(p, expected=INKLING)
    assert job["registration_id"] == registration[0] and job["slot"] == 1
    assert maximum_reads == 0
    # An unknown offer still goes through the full native maximum.
    assert measured(p, "new-offer", expected=None) == ({"model": INKLING}, 1)
