"""The #304 facility roster is inert until separately admitted and selected."""

from contextlib import closing
from pathlib import Path
import re
from uuid import uuid4

import pytest
from psycopg2.extras import Json

from lab_arena.collection_pool import POOL_TERMS_HASH
from tests.lab_arena.collection_rate_independent_pg_test import production_shape
from tests.lab_arena.collection_rate_migration_pg_test import stack
from tests.lab_arena.ranked_evaluation_vault_postgres_test import (  # noqa: F401
    current,
    db,
    digest,
    pool,
    ranked_pool,
)


ROOT = Path(__file__).resolve().parents[2]
MIGRATION = ROOT / "scripts" / "1088-facility-disabled-roster.sql"
MODEL = "thinkingmachines/inkling-2-mini"
ROUTE = "primeintellect/flex"
CAP = 5_000
GUARD_NAMES = (
    "collection_governed_claim_v1",
    "collection_verified_generator_bill_v1",
    "collection_reward_job_guard_v1",
    "collection_evaluation_release_v1",
    "collection_held_evaluation_draws_v1",
    "collection_evaluation_job_guard_v1",
    "collection_consume_evaluation_request_v1",
    "collection_consume_evaluation_request_v2",
    "collection_dispatch_vault_reservation_v1",
)


def _aggregate_ids(sql):
    batches = re.findall(
        r"(?m)^\s*batch\s+constant\s+text\s*:=\s*'(pool-[0-9a-f]{64})';\s*$",
        sql,
    )
    pin_block = re.search(
        r"(?s)\bpins\s+constant\s+text\[\]\s*:=\s*ARRAY\[(.*?)\];",
        sql,
    )
    assert pin_block is not None
    scopes = re.findall(
        r"(?<![A-Za-z0-9_:])'([0-9a-f]{64})'(?![A-Za-z0-9_])",
        pin_block.group(1),
    )
    assert len(batches) == 1 and len(set(batches)) == 1
    assert len(scopes) == 2 and len(set(scopes)) == 2
    return batches[0], scopes


def _apply(p, sql):
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cursor:
        conn.autocommit = True
        cursor.execute("SET ROLE rate_test_migrator")
        cursor.execute(sql)


def _guards(p):
    return p.sql(
        """SELECT jsonb_agg(
                 jsonb_build_array(p.oid::regprocedure::text,
                                   pg_get_functiondef(p.oid),
                                   to_jsonb(p)-'prosrc')
                 ORDER BY p.oid::regprocedure::text)
             FROM pg_proc p JOIN pg_namespace n ON n.oid=p.pronamespace
            WHERE n.nspname='public' AND p.proname=ANY(%s)""",
        (list(GUARD_NAMES),),
        owner=True,
    )


def _native(p, batch):
    return p.sql(
        """SELECT (SELECT jsonb_build_object('batch',to_jsonb(b),'roster',to_jsonb(e))
                    FROM public.collection_batches b
                    JOIN public.collection_evaluation_rosters e USING(batch_id)
                   WHERE b.batch_id=%s)""",
        (batch,),
        owner=True,
    )


def _scope_rows(p, scopes):
    return p.sql(
        """SELECT coalesce(jsonb_agg(
                   jsonb_build_array(scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
                   ORDER BY scope_sha256),'[]'::jsonb)
             FROM arena_ops.approved_scopes
            WHERE scope_sha256=ANY(%s)""",
        (scopes,),
        owner=True,
    )


def _claim_without_selection(p, batch, native):
    row = native["batch"]
    return p.rpc(
        "governed_claim",
        str(uuid4()),
        "sha256:" + digest("facility-disabled-claim"),
        batch,
        row["mode"],
        row["harness_commit"],
        Json(row["scenario_ids"]),
        Json(row["models"]),
        Json(row["prices"]),
        Json(row["budgets"]),
        POOL_TERMS_HASH,
        MODEL,
        205,
        Json(native["roster"]["route_map"]),
    )


def _assert_inert(p, batch, scopes):
    assert p.sql(
        "SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=%s",
        (batch,), owner=True,
    ) == 0
    assert p.sql(
        "SELECT count(*) FROM public.collection_jobs WHERE batch_id=%s",
        (batch,), owner=True,
    ) == 0
    assert p.sql(
        "SELECT count(*) FROM arena_ops.priority_audit WHERE scope_sha256=ANY(%s)",
        (scopes,), owner=True,
    ) == 0
    assert p.sql(
        "SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(%s) AND enabled",
        (scopes,), owner=True,
    ) == 0
    assert p.sql(
        "SELECT count(*) FROM public.collection_evaluation_release_v1(%s)",
        (batch,), owner=True,
    ) == 0


def test_facility_registration_is_idempotent_and_has_no_operational_authority(ranked_pool):
    p = ranked_pool
    stack(p)
    production_shape(p)
    sql = MIGRATION.read_text(encoding="utf-8")
    batch, scopes = _aggregate_ids(sql)
    assert not re.search(r"(?is)\b(?:CREATE|ALTER|DROP)\s+(?:OR\s+REPLACE\s+)?FUNCTION\b", sql)
    assert not re.search(r"(?is)\bINSERT\s+INTO\s+(?:public\.)?(?:collection_selected_slots|collection_jobs)\b", sql)
    assert not re.search(r"(?is)\bSET\s+enabled\s*=\s*true\b", sql)
    assert _native(p, batch) is None
    assert _scope_rows(p, scopes) == []

    before_guards = _guards(p)
    assert {entry[0].split("(", 1)[0].rsplit(".", 1)[-1] for entry in before_guards} == set(GUARD_NAMES)
    _apply(p, sql)
    first_native = _native(p, batch)
    first_scopes = _scope_rows(p, scopes)
    assert first_native is not None
    assert first_native["batch"]["mode"] == "live"
    assert first_native["batch"]["scenario_ids"] == [f"F01304-s{i}" for i in range(1, 11)]
    assert first_native["batch"]["models"] == [MODEL] * 10
    assert first_native["batch"]["prices"] == {MODEL: 0}
    assert first_native["batch"]["budgets"] == {MODEL: CAP}
    assert first_native["batch"]["experiment_terms_hash"] == POOL_TERMS_HASH
    assert first_native["roster"]["route_map"] == {MODEL: ROUTE}
    assert first_native["roster"]["slot_caps"] == {MODEL: CAP}
    assert first_native["roster"]["canary_slots"] == [0, 1]
    assert first_native["roster"]["max_unique_requests"] == 64
    assert sorted((row[2], row[3], row[4]) for row in first_scopes) == [
        (2, 10_000, False),
        (8, 40_000, False),
    ]
    _assert_inert(p, batch, scopes)
    claim = _claim_without_selection(p, batch, first_native)
    assert not isinstance(claim, dict) or "job_id" not in claim
    assert p.sql(
        "SELECT count(*) FROM public.collection_jobs WHERE batch_id=%s",
        (batch,), owner=True,
    ) == 0
    assert _guards(p) == before_guards

    _apply(p, sql)
    assert _native(p, batch) == first_native
    assert _scope_rows(p, scopes) == first_scopes
    _assert_inert(p, batch, scopes)
    assert _guards(p) == before_guards


def test_facility_registration_scope_mismatch_rolls_back_all_new_rows(ranked_pool):
    p = ranked_pool
    stack(p)
    production_shape(p)
    sql = MIGRATION.read_text(encoding="utf-8")
    batch, scopes = _aggregate_ids(sql)
    assert _native(p, batch) is None
    assert _scope_rows(p, scopes) == []
    before_guards = _guards(p)
    assert {entry[0].split("(", 1)[0].rsplit(".", 1)[-1] for entry in before_guards} == set(GUARD_NAMES)

    # The second scope conflicts after the migration has attempted both batch inserts
    # and the first scope. The enclosing transaction must roll those writes back.
    p.sql(
        """INSERT INTO arena_ops.approved_scopes
             (scope_sha256,purpose,slot_count,max_spend_microusd,enabled)
           VALUES (%s,'facility-source-f01304-conflict',8,40000,false)""",
        (scopes[1],),
        owner=True,
    )
    conflict = _scope_rows(p, [scopes[1]])
    with pytest.raises(p.driver.errors.RaiseException, match="facility scope conflict"):
        _apply(p, sql)

    assert _native(p, batch) is None
    assert _scope_rows(p, [scopes[0]]) == []
    assert _scope_rows(p, [scopes[1]]) == conflict
    assert _scope_rows(p, [scopes[1]])[0][1:] == [
        "facility-source-f01304-conflict", 8, 40_000, False,
    ]
    _assert_inert(p, batch, scopes)
    assert _guards(p) == before_guards
