"""Verify roster membership changes are atomic, repeatable and disabled."""
from contextlib import closing
from pathlib import Path
import re

import pytest

from tests.lab_arena.collection_sales_recovery32_opening_guards_pg_test import OPENING_BATCHES, _register_468
from tests.lab_arena.ranked_evaluation_vault_postgres_test import current, db, pool, ranked_pool  # noqa: F401


SQL = Path(__file__).resolve().parents[2] / "scripts/1107-sales-1000-recovery32-opening-rosters.sql"
ANCHOR = "'pool-cdee88411edaf34cfb9253409c5296d564935aeaf0d4bd493682514521a6c8aa','pool-278d246327e615b545d1c6c16f5999784e8d1f44db49e6227adaabfb33668afd'"


def test_evaluation_list_guards(ranked_pool):
    p = ranked_pool
    _register_468(p)
    migration = SQL.read_text()
    targets = re.findall(r"'(public.collection_\w+\([^)]*\))'::regprocedure,(\d)", migration)
    assert len(targets) == 5
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
        cur.execute("SET ROLE rate_test_migrator")
        cur.execute("GRANT CREATE ON SCHEMA public TO lab_arena_owner")
        cur.execute("SET ROLE lab_arena_owner")
        for signature in ("collection_evaluation_release_v1(text)", "collection_held_evaluation_draws_v1()"):
            cur.execute("SELECT to_regprocedure(%s)", ("public." + signature,))
            if cur.fetchone()[0] is None:
                cur.execute(f"CREATE FUNCTION public.{signature} RETURNS boolean LANGUAGE SQL AS $$SELECT false$$")
        # Use the fixture's real signatures. Insert inert markers only where
        # the compact test database predates a roster or claim result.
        for proc, count in targets:
            cur.execute("SELECT pg_get_functiondef(%s::regprocedure)", (proc,))
            original = cur.fetchone()[0]
            extra = int(count) - original.count(ANCHOR)
            assert extra >= 0
            markers = [ANCHOR] * extra
            if "governed_claim" in proc:
                markers.extend(["sales_recovery_link"] + [f"'{b}'" for b in OPENING_BATCHES] * 2)
            if markers:
                delimiter = re.search(r"AS (\$\w*\$)", original).group(1)
                cur.execute(original.replace(delimiter, delimiter + "/*" + ",".join(markers) + "*/", 1))
        cur.execute("SET ROLE rate_test_migrator")
        cur.execute("REVOKE CREATE ON SCHEMA public FROM lab_arena_owner")
        conn.commit()
        for _ in range(2):
            cur.execute(migration)
        for proc, count in targets:
            cur.execute("SELECT prosrc FROM pg_proc WHERE oid=%s::regprocedure", (proc,))
            source = cur.fetchone()[0]
            expected = int(count) + (2 if "governed_claim" in proc else 0)
            assert all(source.count(batch) == expected for batch in OPENING_BATCHES)
        cur.execute("SELECT count(*) FROM arena_ops.approved_scopes WHERE enabled")
        assert cur.fetchone()[0] == 0
        cur.execute("UPDATE arena_ops.approved_scopes SET enabled=true")
        conn.commit()
        with pytest.raises(p.driver.Error, match="held, unused"):
            cur.execute(migration)
