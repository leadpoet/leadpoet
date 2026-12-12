"""Apply the scoped 943 repeat trim with real reserve, selection and claim records."""
from hashlib import sha256
import json
from pathlib import Path
import re
from uuid import uuid4

from psycopg2.extras import Json
import pytest

from lab_arena.collection_pool import POOL_TERMS_HASH
from tests.lab_arena.collection_auto_refill_pg_test import (
    FIELDS, approve, choice, current, db, pool, refill, register_window, selected, visit,
)
from tests.lab_arena.collection_ordered_fallback_pg_test import select
from tests.lab_arena.collection_standing_pool_pg_test import digest
from tests.lab_arena.collection_v3_governor_pg_test import B, ROUTES


def test_944_trims_only_frozen_unissued_off_draws(refill):
    p = refill
    label = "P10-repeat-trim"
    batch = "pool-" + digest(label)
    cap = 25000
    off = [i for i in range(40) if int(digest(f"{batch}:{i}")[:8], 16) % 10]
    controls = [i for i in range(40, 192) if int(digest(f"{batch}:{i}")[:8], 16) % 10 == 0]
    cases = ["P10-s1001"] * 192
    for i in (off[4], off[6], off[8]):
        cases[i] = "P9-s1001"

    def claim():
        token = "sha256:" + digest(str(uuid4()))
        job = p.rpc("governed_claim", str(uuid4()), token, batch, "live", p.harness,
                    Json(cases), Json([B] * len(cases)), Json({B: 0}), Json({B: cap}),
                    POOL_TERMS_HASH, B, 201, Json({B: ROUTES[B]}))
        assert job and p.reserve(job, token, "call", 40) == "reserved"
        p.record(job, token, "call", 20, "gen-" + job["job_id"])
        return job, token

    # Two off-mode failures qualify the cell. A passing on-mode control does not disqualify it.
    p.sql("update collection_worker_limit set lanes=16 where singleton", owner=True)
    study_start = p.sql("select clock_timestamp()::text", owner=True)
    for slot, passed in ((off[0], False), (off[1], False), (controls[0], True)):
        select(p, label, slot, 0, cap)
        job, token = claim()
        assert job["slot"] == slot
        p.finish(job, token, passed=passed)
    study_end = p.sql("select clock_timestamp()::text", owner=True)

    def window(number, slots, cut, *, registered=True):
        rows = [[batch, i, cases[i], B, 0, cap] for i in slots]
        doc = {"scope": {"id": str(number)}, "slot_fields": FIELDS, "slots": rows}
        raw = json.dumps(doc, sort_keys=True, separators=(",", ":"))
        purpose = f"auto-refill: C1 base late window, reasoning-off lane, Nemotron {number}/4"
        old = (register_window if registered else approve)(p, raw, purpose=purpose)
        kept = [row for row in rows if row[1] not in cut]
        replacement = p.sql("select %s::jsonb::text", (Json(dict(doc, slots=kept)),), owner=True)
        new = sha256(replacement.encode()).hexdigest()
        return (old, new, len(slots), len(kept)), raw, replacement

    applied, _, _ = window(1, [off[2], off[3], controls[1], off[4]], {off[2], off[3]})
    assert visit(p)["scope_sha256"] == applied[0]
    active, _ = claim()
    assert active["slot"] == off[2]
    fresh, _, fresh_receipt = window(3, [off[5], controls[2], off[6]], {off[5]})
    absent, absent_original, absent_receipt = window(4, [off[7], controls[3], off[8]], {off[7]}, registered=False)
    other, other_raw, _ = window(2, [off[9], controls[4]], set())

    def apply(*windows):
        file, = (Path(__file__).resolve().parents[2] / "scripts").glob("944-*.sql")
        # Replace only the pinned roster VALUES. The decision, digest check, locks, transaction
        # and native reserve-registration code are exactly the migration under review.
        with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
            c.execute("set role rate_test_migrator")
            values = ", ".join(c.mogrify("(%s,%s,%s,%s)", row).decode() for row in windows)
            sql, count = re.subn(r"(INSERT INTO repeat_trim_windows VALUES\s+)[^;]+;",
                                 lambda m: m[1] + values + ";", file.read_text(), flags=re.S)
            assert count == 1
            # Keep the same closed interval around the native fixture grades, without changing immutable jobs.
            sql = sql.replace("'2026-12-12 07:20:00+00'", c.mogrify("%s", (study_start,)).decode())
            sql = sql.replace("'2026-12-12 22:58:06.002472+00'", c.mogrify("%s", (study_end,)).decode())
            c.execute(sql)

    def enabled(key):
        return p.sql("select enabled from arena_ops.approved_scopes where scope_sha256=%s", (key,), owner=True)

    def saved(key):
        return p.sql("select (select receipt from arena_ops.collection_auto_refill_reserves where scope_sha256=%s)",
                     (key,), owner=True)

    def protected_job():
        return p.sql("select to_jsonb(j) from collection_jobs j where job_id=%s", (active["job_id"],), owner=True)

    before = selected(p, label)
    issued = protected_job()
    with pytest.raises(p.driver.DatabaseError, match="frozen repeat decision"):
        apply(applied, (fresh[0], "f" * 64, *fresh[2:]), absent)
    assert selected(p, label) == before and all(enabled(w[0]) for w in (applied, fresh, absent, other))
    apply(applied, fresh, absent)
    assert selected(p, label) == [row for row in before if row[0] != off[3]]
    assert protected_job() == issued and enabled(applied[1]) is False and saved(applied[1]) is None
    assert not any(enabled(w[0]) for w in (applied, fresh, absent))
    assert enabled(fresh[1]) and saved(fresh[1]) == fresh_receipt
    assert enabled(absent[1]) and saved(absent[1]) is None
    assert enabled(other[0]) and saved(other[0]) == other_raw
    with pytest.raises(p.driver.DatabaseError):
        p.sql("select arena_ops.register_auto_refill_reserve_v1(%s)", (absent_original,), owner=True)
    assert p.sql("select arena_ops.register_auto_refill_reserve_v1(%s)", (absent_receipt,), owner=True)["scope_sha256"] == absent[1]
    apply(applied, fresh, absent)
    assert selected(p, label) == [row for row in before if row[0] != off[3]]
    assert saved(absent[1]) == absent_receipt and protected_job() == issued
