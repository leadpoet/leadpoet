"""A page selects its own jobs, including jobs with no calls or unresolved charges."""
from pathlib import Path
import pytest

from tests.lab_arena.collection_capture_summary801_postgres_test import (
    MIGRATIONS, DAY, READER, _summary, seeded,
)
from tests.lab_arena.lab_arena_pg_harness import database_with_lab_arena_migration


@pytest.fixture(scope="module")
def database():
    yield from database_with_lab_arena_migration(MIGRATIONS)


def test_replacing_redundant_page_join_preserves_rows_and_acl(database, seeded):
    before = _summary(database, DAY)
    pg, dsn = database
    migration = Path(__file__).resolve().parents[2] / "scripts/802-streamline-collection-summary-page.sql"
    with pg.connect(**dsn) as conn, conn.cursor() as cur:
        function = "public.collection_capture_summary_v1(date,date,text)"
        cur.execute("SELECT to_jsonb(p)-'prosrc'-'proargdefaults', pg_get_expr(proargdefaults,0), prosrc FROM pg_proc p WHERE oid=%s::regprocedure", (function,))
        attrs, defaults, old_body = cur.fetchone()
        for _ in range(2):
            cur.execute(migration.read_text())
            cur.execute("SELECT to_jsonb(p)-'prosrc'-'proargdefaults', pg_get_expr(proargdefaults,0), prosrc FROM pg_proc p WHERE oid=%s::regprocedure", (function,))
            new_attrs, new_defaults, new_body = cur.fetchone()
            assert new_attrs == attrs and new_defaults == defaults and new_body != old_body
            assert _summary(database, DAY, READER) == before
