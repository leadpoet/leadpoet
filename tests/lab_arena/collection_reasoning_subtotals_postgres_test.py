"""A provider's impossible reasoning subset cannot become an exact capture total."""
from pathlib import Path

import pytest

from tests.lab_arena.collection_capture_summary801_postgres_test import (
    DAY, MIGRATIONS, POOL, READER, _job, _summary,
)
from tests.lab_arena.lab_arena_pg_harness import database_with_lab_arena_migration


@pytest.fixture(scope="module")
def database():
    yield from database_with_lab_arena_migration(
        (*MIGRATIONS, "802-streamline-collection-summary-page.sql")
    )


def test_invalid_reasoning_preserves_ledger_and_other_models(database):
    pg, dsn = database
    with pg.connect(**dsn) as conn, conn.cursor() as cur:
        cur.execute("SET LOCAL session_replication_role = replica")
        # A plausible batch sum (103 of 200) hides a single impossible turn.
        bad = _job(cur, POOL, DAY, "m/one", "accepted", "a",
                   [("openrouter", 200, 4, 103), ("openrouter", 200, 3, 0)])
        _job(cur, POOL, DAY, "m/two", "accepted", "b",
             [("openrouter", 200, 2, 100), ("deepline", 200, 6)])
    sql = (Path(__file__).resolve().parents[2] / "scripts/1066-bound-reasoning-subtotals.sql").read_text()
    with pg.connect(**dsn) as conn, conn.cursor() as cur:
        cur.execute(sql)
        cur.execute(sql)
    row = _summary(database, DAY, READER)[POOL]
    assert row["reasoning_tokens"] is None and row["reasoning_calls"] is None
    assert (row["completed_model_calls"], row["cost_microusd"], row["tool_cost_microusd"]) == (3, 9, 6)
    assert {m["model"]: m["reasoning_tokens"] for m in row["models"]} == {"m/one": None, "m/two": 100}
    with pg.connect(**dsn) as conn, conn.cursor() as cur:
        cur.execute("SELECT completion_tokens, reasoning_tokens FROM public.collection_call_usage "
                    "WHERE job_id=%s AND request_id='req-0'", (bad,))
        assert cur.fetchone() == (100, 103)
