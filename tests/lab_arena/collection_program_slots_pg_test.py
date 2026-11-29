"""Operator selection narrows existing immutable slots without creating a new spend path."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from tests.lab_arena.collection_v3_governor_pg_test import (
    A, B, capacity, claim, db, digest, gov, pool
)


def test_only_selected_unclaimed_slots_can_spend(gov):
    p = gov
    assert capacity(p)
    batch = "pool-" + digest("panel")
    migration = Path(__file__).resolve().parents[2] / "scripts/777-collection-program-slot-selection.sql"
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
        cur.execute("SET ROLE rate_test_migrator")
        cur.execute(migration.read_text())
    query = "insert into public.collection_selected_slots values (%s,%s)"
    with pytest.raises(p.driver.Error):
        p.sql(query, (batch, 3))
    p.sql(query, (batch, 3), owner=True)
    assert claim(p, "outside") is None
    assert claim(p, "panel", expected=None) == {"model": B}
    assert claim(p, "panel", expected=A) is None
    with ThreadPoolExecutor(max_workers=4) as threads:
        winners = [j for j in threads.map(lambda _: claim(p, "panel", expected=B), range(4)) if j]
    assert [j["slot"] for j in winners] == [3]
    assert claim(p, "panel") is None
    p.sql("delete from public.collection_selected_slots", owner=True)
    assert claim(p, "panel")["slot"] == 0


def test_dispatch_hint_distinguishes_unrestricted_from_spent_selection(gov):
    p = gov
    migrations = Path(__file__).resolve().parents[2] / "scripts"
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
        cur.execute("SET ROLE rate_test_migrator")
        cur.execute((migrations / "777-collection-program-slot-selection.sql").read_text())
        cur.execute((migrations / "778-collection-selected-packs.sql").read_text())
    assert p.rpc("selected_packs") is None
    batch = "pool-" + digest("panel")
    p.sql("insert into public.collection_selected_slots values (%s,1)", (batch,), owner=True)
    assert p.rpc("selected_packs") == [batch]
    assert capacity(p) and claim(p,"panel")["slot"] == 1
    assert p.rpc("selected_packs") == []
