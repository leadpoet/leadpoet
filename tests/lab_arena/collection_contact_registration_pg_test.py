"""Private registration with invented receipts and a disposable ledger only."""
from contextlib import closing
import json
from pathlib import Path

import pytest

from scripts import arena_rds_migration as migration
from scripts import collection_contact_pilot as pilot
from tests.lab_arena.collection_contact_pilot_test import h, record
from tests.lab_arena.collection_rate_independent_pg_test import production_shape
from tests.lab_arena.collection_rate_migration_pg_test import stack
from tests.lab_arena.queue_priority_operator_postgres_test import _call
from tests.lab_arena.ranked_evaluation_vault_postgres_test import current, db, pool, ranked_pool  # noqa: F401


def test_disabled_contact_pilot(ranked_pool, tmp_path, monkeypatch):
    p = ranked_pool
    stack(p)
    production_shape(p)
    raw = json.dumps(record()).encode()
    folder = tmp_path / "review"
    pilot.receipts._publish(tmp_path / "record", raw)
    pins = pilot.prepare(tmp_path / "record", h(raw), folder)
    sql = (Path(migration.__file__).parent / migration.CONTACT_PILOT).read_text()
    assert sql.count(pilot.REGISTRY_SHA256) == sql.count(pilot.RECEIPTS_SHA256) == 1
    # Only the local successful path substitutes the two fixture commitments.
    test_sql = sql.replace(pilot.REGISTRY_SHA256, pins["cases_sha256"]).replace(
        pilot.RECEIPTS_SHA256, pins["pilot_receipts_sha256"])
    monkeypatch.setattr(pilot, "REGISTRY_SHA256", pins["cases_sha256"])
    monkeypatch.setattr(pilot, "RECEIPTS_SHA256", pins["pilot_receipts_sha256"])
    receipts = pilot.registration_receipts(folder)
    digests = list(map(h, receipts))
    batches = [json.loads(b)["slots"][0][0] for b in receipts[::2]]

    def apply(statement, windows):
        with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
            conn.autocommit = True
            cur.execute("SET ROLE rate_test_migrator")
            if windows is not None:
                migration._stage_contact_receipts(cur, windows)
            cur.execute(statement)
            cur.execute("SELECT to_regclass('pg_temp.ci1_receipts')")
            assert cur.fetchone() == (None,)

    def inventory():
        return [p.sql("SELECT count(*) FROM " + table + " WHERE batch_id=ANY(%s)", (batches,), owner=True)
                for table in ("collection_evaluation_rosters", "collection_batches",
                              "collection_selected_slots", "collection_jobs")] + [
            p.sql("SELECT count(*) FROM arena_ops.priority_audit WHERE scope_sha256=ANY(%s)", (digests,), owner=True),
            p.sql("SELECT count(*) FROM arena_ops.approved_scopes WHERE scope_sha256=ANY(%s)", (digests,), owner=True)]

    with pytest.raises(p.driver.errors.UndefinedTable):
        apply(sql, None)
    with pytest.raises(p.driver.errors.RaiseException, match="binding differs"):
        apply(sql, receipts)
    for bad in (receipts[:-1], receipts[::-1], receipts[:7] + receipts[:1], receipts[:7] + (receipts[7] + b" ",)):
        with pytest.raises(p.driver.errors.RaiseException, match="binding differs"):
            apply(test_sql, bad)
    assert inventory() == [0] * 6

    p.sql("GRANT SELECT (scenario_ids) ON collection_batches TO arena_queue_priority", owner=True)
    with pytest.raises(p.driver.errors.RaiseException, match="visibility changed"):
        apply(test_sql, receipts)
    p.sql("REVOKE SELECT (scenario_ids) ON collection_batches FROM arena_queue_priority", owner=True)
    # An inherited owner grant bypasses both the table ACL check and row security.
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
        conn.autocommit = True
        cur.execute("GRANT lab_arena_owner TO arena_queue_priority")
        try:
            with pytest.raises(p.driver.errors.RaiseException, match="visibility changed"):
                apply(test_sql, receipts)
        finally:
            cur.execute("REVOKE lab_arena_owner FROM arena_queue_priority")
    assert inventory() == [0] * 6

    # A conflict on the last window rolls back all four newly inserted rosters.
    p.sql("INSERT INTO arena_ops.approved_scopes(scope_sha256,purpose,slot_count,max_spend_microusd,enabled) "
          "VALUES(%s,'contact-independent-v1-ci1_opus-remainder',18,9000000,true)", (digests[-1],), owner=True)
    with pytest.raises(p.driver.errors.RaiseException, match="scope conflict"):
        apply(test_sql, receipts)
    assert inventory() == [0, 0, 0, 0, 0, 1]
    assert p.sql("SELECT enabled FROM arena_ops.approved_scopes WHERE scope_sha256=%s", (digests[-1],), owner=True)
    p.sql("UPDATE arena_ops.approved_scopes SET enabled=false WHERE scope_sha256=%s", (digests[-1],), owner=True)
    for _ in range(2):
        apply(test_sql, receipts)
        assert inventory() == [4, 4, 0, 0, 0, 8]
    for i, (model, route) in enumerate(pilot.ARMS.values()):
        slots = sum((json.loads(b)["slots"] for b in receipts[2*i:2*i+2]), [])
        assert p.sql("SELECT jsonb_build_array(b.harness_commit,b.scenario_ids,b.models,b.budgets,"
                     "e.route_map,e.canary_slots,b.experiment_terms_hash) FROM collection_batches b "
                     "JOIN collection_evaluation_rosters e USING(batch_id) WHERE b.batch_id=%s",
                     (batches[i],), owner=True) == [
                         pilot.bank.CLEAR_HARNESS_COMMIT, [row[2] for row in slots], [model]*20,
                         {model: slots[0][-1]}, {model: route}, [0, 1], pilot.spec.POOL_TERMS_HASH]
    for digest, receipt in zip(digests, receipts):
        doc = json.loads(receipt)
        assert p.sql("SELECT jsonb_build_array(purpose,slot_count,max_spend_microusd,enabled) "
                     "FROM arena_ops.approved_scopes WHERE scope_sha256=%s", (digest,), owner=True) == [
                         doc["scope"], len(doc["slots"]), sum(slot[-1] for slot in doc["slots"]), False]
        for write in (False, True):
            with pytest.raises(p.driver.errors.RaiseException, match="receipt is not approved"):
                _call(p, receipt.decode(), write, role="arena_queue_priority")
    assert inventory() == [4, 4, 0, 0, 0, 8]
    p.sql("INSERT INTO collection_selected_slots(batch_id,slot,work_rank,draw_cap) VALUES (%s,0,0,150000)",
          (batches[0],), owner=True)
    with pytest.raises(p.driver.errors.RaiseException, match="prior activity"):
        apply(test_sql, receipts)
    assert inventory() == [4, 4, 1, 0, 0, 8]
