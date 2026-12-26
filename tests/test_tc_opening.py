"""Recompute the full TC inventory from the exact disabled registration, without any private requests."""
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path

import pytest

from scripts.collection_queue_receipts import prepare

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
CANARIES_SIGNED = "731ceb8630d75cd86e72b3a7987e50c7bee37a23be53f2faecac3881c295d06a"
PILOT_SIGNED = "8ad99fd731ae961d58b43021ae12bce939b0bd7a62dae37918eed777a311a4a7"
TAIL_SIGNED = "25db477a108d6ca197af4e7dd43f0178a1d90fd0568a4992504975e203c1bc86"
SIGNED = "9079de23bd66567a010c89e5431a40ca59e7cae8137a20a45f6f504dd847f26d"


def test_tc000_opens_only_the_original_pair():
    registration, = SCRIPTS.glob("1236-*.sql")
    registration = registration.read_bytes()
    review = registration.split(b"$pins$")[1]
    plan = json.loads(review)
    opening = (SCRIPTS / "1237-open-tc000-counteroffer.sql").read_text()
    assert plan["card"] == "glimmer-counteroffer-2026-12-26"
    assert plan["stem"] == "TC" and plan["status"] == "review_only"
    assert sha256(registration).hexdigest() in opening and sha256(review).hexdigest() in opening
    assert plan["source"] in opening and plan["roster"] in opening

    batches, scopes = [], []
    for i, row in enumerate(plan["batches"]):
        prefix = f"TC{i:03d}"
        assert row["prefix"] == prefix and row["slots"] == 20 and row["repeat"] == 1
        assert row["model"] == "meta/muse-glimmer-1.5" and row["route"] == "deepinfra/fp4"
        batches.append(row["batch"])
        for part, start, stop in (("canary", 0, 2), ("held", 2, 20)):
            _, summary = prepare(f"base-skills-muse-{prefix.lower()}-{start}-{stop}", [
                [row["batch"], slot, f"{prefix}-s{slot+1}", row["model"], 1, 22500]
                for slot in range(start, stop)
            ])
            assert row[part] == dict(summary, start=start, stop=stop)
            scopes.append(summary["scope_sha256"])
    assert len(set(batches)) == len(batches) == 66
    assert len(set(scopes)) == len(scopes) == 132
    assert f"first_batch constant text := '{batches[0]}'" in opening
    assert f"opening constant text := '{scopes[0]}'" in opening
    for ids in (batches, scopes):
        assert sha256(",".join(ids).encode()).hexdigest() in opening
    guards, write = opening.split("UPDATE arena_ops.approved_scopes")
    assert "WHERE scope_sha256=opening AND purpose=label||'TC000 canary' AND NOT enabled" in write
    assert "slot_count=2 AND max_spend_microusd=45000" in write
    for proof in ("conname='collection_synthetic_key_scope' AND contype='c' AND convalidated",
                  "NOT EXISTS (SELECT FROM public.collection_selected_slots)",
                  "b6ed7e317025b210df07acc94c44ffdd52d2e2d29a00906c808a983ca48dd936",
                  "arena_ops.priority_audit", "public.collection_standing_route_slots",
                  "public.collection_governed_claim_v1", "public.collection_consume_evaluation_request_v2"):
        assert proof in guards and proof in registration.decode()


def test_tc_pilot_continuation_is_exactly_28_unselected_originals():
    registration = (SCRIPTS / "1236-register-muse-counteroffer-disabled.sql").read_bytes()
    review = registration.split(b"$pins$")[1]
    rows = json.loads(review)["batches"]
    sql = (SCRIPTS / "1244-tc-pilot-after-opening.sql").read_text()
    assert sha256(registration).hexdigest() in sql and sha256(review).hexdigest() in sql
    assert "ad53d5db00f99bc82a27a410dccf3fe5216000d9b3c883ad1d198d38aa9e772d" in sql

    def scopes(name):
        body = sql.split(f"{name}_scopes constant text[] := ARRAY[")[1].split("];")[0]
        return [x.strip().strip("'") for x in body.split(",")]

    assert scopes("prior") == [rows[0]["canary"]["scope_sha256"]]
    expected = [rows[0]["held"]] + [r["canary"] for r in rows[1:6]]
    assert scopes("next") == [w["scope_sha256"] for w in expected]
    assert sum(w["slot_count"] for w in expected) == 28
    assert sum(w["max_spend_microusd"] for w in expected) == 630000
    assert sql.count(SIGNED) == 1 and "signed_jobs<>2 OR signed_slots<>2 OR generations<>2" in sql
    assert "verified_provider constant bigint := 4648;" in sql
    assert "verified_target constant bigint := 6043;" in sql


def check_tc_pilot(p, claim, settle, ledger_fingerprints):
    """Run after the other native releases on the disposable migration ledger."""
    registration = (SCRIPTS / "1236-register-muse-counteroffer-disabled.sql").read_text()
    plan = json.loads(registration.split("$pins$")[1])
    rows = plan["batches"]
    release = (SCRIPTS / "1244-tc-pilot-after-opening.sql").read_text()

    def migrate(sql):
        with closing(p.driver.connect(**p.dsn)) as db, db.cursor() as cur:
            db.autocommit = True
            cur.execute("SET ROLE rate_test_migrator")
            cur.execute(sql)

    def window(i, phase, apply=False):
        b = rows[i]
        w = b[phase]
        start, stop = w["start"], w["stop"]
        doc, summary = prepare(f"base-skills-muse-{b['prefix'].lower()}-{start}-{stop}", [
            [b["batch"], slot, f"{b['prefix']}-s{slot+1}", b["model"], 1, 22500]
            for slot in range(start, stop)])
        assert summary["scope_sha256"] == w["scope_sha256"]
        with closing(p.driver.connect(**p.dsn)) as db, db, db.cursor() as cur:
            cur.execute("SET LOCAL ROLE arena_queue_priority")
            cur.execute("SELECT arena_ops.prioritize_registered_draws(%s,%s)",
                        (json.dumps(doc, indent=2, sort_keys=True) + "\n", apply))
            return cur.fetchone()[0]

    migrate(registration)
    with pytest.raises(p.driver.Error, match="TC original scopes"):
        migrate(release)
    migrate((SCRIPTS / "1237-open-tc000-counteroffer.sql").read_text())
    assert window(0, "canary", True)["changed_count"] == 2
    first = rows[0]
    bid, model = first["batch"], first["model"]
    for slot in range(2):
        with pytest.raises(p.driver.Error, match="approved original activity"):
            migrate(release)
        job = claim(bid, plan["source"], [f"TC000-s{i+1}" for i in range(20)], [model]*20,
                    {model: 22500}, {model: first["route"]}, model)
        assert job["slot"] == slot and job["attempt"] == 1
        settle(job, first["route"], f"tc-opening-{slot}", roster=bid,
               other_roster=rows[1]["batch"], plain_refused=True)
    with pytest.raises(p.driver.Error, match="TC signed evidence"):
        migrate(release)
    # The simulated ledger has its own receipt signatures and two 40-micro-USD bills.
    values = p.sql("SELECT jsonb_agg(d.receipt::text ORDER BY j.slot) FROM public.collection_jobs j "
                   "JOIN public.collection_vault_dispatches d USING(job_id) WHERE j.batch_id=%s",
                   (bid,), owner=True)
    pin = sha256(",".join(sha256(v.encode()).hexdigest() for v in values).encode()).hexdigest()
    fixture = release.replace(SIGNED, pin)
    with pytest.raises(p.driver.Error, match="TC signed evidence"):
        migrate(fixture)
    fixture = fixture.replace("bigint := 4648;", "bigint := 80;").replace("bigint := 6043;", "bigint := 104;")
    ledger = ledger_fingerprints(p)
    grants = "SELECT jsonb_object_agg(scope_sha256,to_jsonb(s)) FROM arena_ops.approved_scopes s"
    expected = p.sql(grants, owner=True)
    for item in [first["held"]] + [r["canary"] for r in rows[1:6]]:
        expected[item["scope_sha256"]]["enabled"] = True
    for _ in range(2):
        migrate(fixture)
        assert p.sql(grants, owner=True) == expected
    assert ledger_fingerprints(p) == ledger
    assert window(0, "held")["action_counts"] == {"add": 18}
    for i in range(1, 6):
        assert window(i, "canary")["action_counts"] == {"add": 2}
        with pytest.raises(p.driver.Error, match="receipt is not approved"):
            window(i, "held")
    for i in (6, 65):
        for part in ("canary", "held"):
            with pytest.raises(p.driver.Error, match="receipt is not approved"):
                window(i, part)
    assert window(0, "held", True)["changed_count"] == 18
    with pytest.raises(p.driver.Error, match="approved original activity"):
        migrate(fixture)

    # Migration 1245 requires the original TC000 block and all five other pilot pairs.
    tail = (SCRIPTS / "1245-tc-finish-pilot.sql").read_text()
    for i in range(6):
        b = rows[i]
        if i:
            assert window(i, "canary", True)["changed_count"] == 2
        with pytest.raises(p.driver.Error, match="approved original activity"):
            migrate(tail)
        for slot in (range(2, 20) if i == 0 else range(2)):
            job = claim(b["batch"], plan["source"], [f"{b['prefix']}-s{j+1}" for j in range(20)],
                        [model]*20, {model: 22500}, {model: b["route"]}, model)
            assert job["slot"] == slot and job["attempt"] == 1
            settle(job, b["route"], f"tc-pilot-{i}-{slot}", roster=b["batch"],
                   other_roster=rows[6]["batch"], plain_refused=True)
    with pytest.raises(p.driver.Error, match="TC signed evidence"):
        migrate(tail)
    values = p.sql('SELECT jsonb_agg(d.receipt::text ORDER BY j.batch_id COLLATE "C",j.slot) '
                   'FROM public.collection_jobs j JOIN public.collection_vault_dispatches d USING(job_id) '
                   'WHERE j.batch_id=ANY(%s)', ([r["batch"] for r in rows[:6]],), owner=True)
    assert len(values) == 30
    pin = sha256(",".join(sha256(v.encode()).hexdigest() for v in values).encode()).hexdigest()
    # Only the disposable ledger's signatures and simulated charges differ.
    fixture = tail.replace(TAIL_SIGNED, pin)
    with pytest.raises(p.driver.Error, match="TC signed evidence"):
        migrate(fixture)
    fixture = fixture.replace("bigint := 62499;", "bigint := 1200;")
    with pytest.raises(p.driver.Error, match="TC signed evidence"):
        migrate(fixture)
    fixture = fixture.replace("bigint := 81263;", "bigint := 1560;")
    ledger = ledger_fingerprints(p)
    for r in rows[1:6]:
        expected[r["held"]["scope_sha256"]]["enabled"] = True
    for _ in range(2):
        migrate(fixture)
        assert p.sql(grants, owner=True) == expected
    assert ledger_fingerprints(p) == ledger
    for i in range(1, 6):
        assert window(i, "held")["action_counts"] == {"add": 18}
    for i in (6, 65):
        for part in ("canary", "held"):
            with pytest.raises(p.driver.Error, match="receipt is not approved"):
                window(i, part)
    assert window(1, "held", True)["changed_count"] == 18
    with pytest.raises(p.driver.Error, match="approved original activity"):
        migrate(fixture)

    # Reconcile the 90 remaining pilot positions before any main canary.
    main = (SCRIPTS / "1256-tc-main-canaries.sql").read_text()
    for i in range(1, 6):
        b = rows[i]
        if i > 1:
            assert window(i, "held", True)["changed_count"] == 18
        with pytest.raises(p.driver.Error, match="approved original activity"):
            migrate(main)
        for slot in range(2, 20):
            job = claim(b["batch"], plan["source"], [f"{b['prefix']}-s{j+1}" for j in range(20)],
                        [model]*20, {model: 22500}, {model: b["route"]}, model)
            assert job["slot"] == slot and job["attempt"] == 1
            settle(job, b["route"], f"tc-pilot-{i}-{slot}", roster=b["batch"],
                   other_roster=rows[6]["batch"], plain_refused=True)
    with pytest.raises(p.driver.Error, match="TC signed evidence"):
        migrate(main)
    values = p.sql('SELECT jsonb_agg(d.receipt::text ORDER BY j.batch_id COLLATE "C",j.slot) '
                   'FROM public.collection_jobs j JOIN public.collection_vault_dispatches d USING(job_id) '
                   'WHERE j.batch_id=ANY(%s)', ([r["batch"] for r in rows[:6]],), owner=True)
    assert len(values) == 120
    pin = sha256(",".join(sha256(v.encode()).hexdigest() for v in values).encode()).hexdigest()
    # Preserve the production bindings. Substitute only the simulated signatures and fees here.
    fixture = main.replace(PILOT_SIGNED, pin)
    with pytest.raises(p.driver.Error, match="TC signed evidence"):
        migrate(fixture)
    fixture = fixture.replace("bigint := 245536;", "bigint := 4800;")
    with pytest.raises(p.driver.Error, match="TC signed evidence"):
        migrate(fixture)
    fixture = fixture.replace("bigint := 319248;", "bigint := 6240;")
    ledger = ledger_fingerprints(p)
    for r in rows[6:]:
        expected[r["canary"]["scope_sha256"]]["enabled"] = True
    for _ in range(2):
        migrate(fixture)
        assert p.sql(grants, owner=True) == expected
    assert ledger_fingerprints(p) == ledger
    for i in range(6, 66):
        assert window(i, "canary")["action_counts"] == {"add": 2}
        with pytest.raises(p.driver.Error, match="receipt is not approved"):
            window(i, "held")
    assert window(6, "canary", True)["changed_count"] == 2
    with pytest.raises(p.driver.Error, match="approved original activity"):
        migrate(fixture)

    # Each main opening pair must settle before any remainder becomes available.
    rest = (SCRIPTS / "1257-tc-main-after-canaries.sql").read_text()
    for i in range(6, 66):
        b = rows[i]
        if i > 6:
            assert window(i, "canary", True)["changed_count"] == 2
        for slot in range(2):
            if i == 65 or (i == 6 and slot == 0):
                with pytest.raises(p.driver.Error, match="approved original activity"):
                    migrate(rest)
            job = claim(b["batch"], plan["source"], [f"{b['prefix']}-s{j+1}" for j in range(20)],
                        [model]*20, {model: 22500}, {model: b["route"]}, model)
            assert job["slot"] == slot and job["attempt"] == 1
            settle(job, b["route"], f"tc-main-{i}-{slot}", roster=b["batch"],
                   other_roster=rows[0]["batch"], plain_refused=True)
    with pytest.raises(p.driver.Error, match="TC signed evidence"):
        migrate(rest)
    values = p.sql('SELECT jsonb_agg(d.receipt::text ORDER BY j.batch_id COLLATE "C",j.slot) '
                   'FROM public.collection_jobs j JOIN public.collection_vault_dispatches d USING(job_id) '
                   'WHERE j.batch_id=ANY(%s)', ([r["batch"] for r in rows],), owner=True)
    assert len(values) == 240
    pin = sha256(",".join(sha256(v.encode()).hexdigest() for v in values).encode()).hexdigest()
    # Each simulated receipt bills 40 and earns a 52-micro-USD target.
    fixture = rest.replace(CANARIES_SIGNED, pin)
    with pytest.raises(p.driver.Error, match="TC signed evidence"):
        migrate(fixture)
    fixture = fixture.replace("bigint := 489239;", "bigint := 9600;")
    with pytest.raises(p.driver.Error, match="TC signed evidence"):
        migrate(fixture)
    fixture = fixture.replace("bigint := 636118;", "bigint := 12480;")
    ledger = ledger_fingerprints(p)
    for r in rows[6:]:
        expected[r["held"]["scope_sha256"]]["enabled"] = True
    for _ in range(2):
        migrate(fixture)
        assert p.sql(grants, owner=True) == expected
    assert ledger_fingerprints(p) == ledger
    for i in range(6, 66):
        assert window(i, "held")["action_counts"] == {"add": 18}
    assert window(65, "held", True)["changed_count"] == 18
    with pytest.raises(p.driver.Error, match="approved original activity"):
        migrate(fixture)


def test_tc_main_remainders_match_the_original_sixty_receipts():
    registration = (SCRIPTS / "1236-register-muse-counteroffer-disabled.sql").read_bytes()
    review = registration.split(b"$pins$")[1]
    rows = json.loads(review)["batches"]
    sql = (SCRIPTS / "1257-tc-main-after-canaries.sql").read_text()
    assert sha256(registration).hexdigest() in sql and sha256(review).hexdigest() in sql
    assert "405eb8ab8e20c41a5eb3c2e3924722f65b896bdf8c8760db922a26fd6a027dc4" in sql and sql.count(CANARIES_SIGNED) == 1
    assert "signed_jobs<>240 OR signed_slots<>240 OR generations<>240" in sql
    assert "verified_provider constant bigint := 489239;" in sql
    assert "verified_target constant bigint := 636118;" in sql
    prior = [r[p] for r in rows[:6] for p in ("canary", "held")] + [r["canary"] for r in rows[6:]]
    remainders = [r["held"] for r in rows[6:]]
    assert len(prior) == 72 and sum(w["slot_count"] for w in prior) == 240
    assert len(remainders) == 60 and all((w["start"], w["stop"]) == (2, 20) for w in remainders)
    assert sum(w["slot_count"] for w in remainders) == 1080
    assert sum(w["max_spend_microusd"] for w in remainders) == 24300000
    for name, scopes in (("prior", prior), ("next", remainders)):
        body = sql.split(f"{name}_scopes constant text[] := ARRAY[")[1].split("];")[0]
        assert [x.strip().strip("'") for x in body.split(",")] == [w["scope_sha256"] for w in scopes]


def test_tc_tail_only_releases_the_90_pilot_remainders():
    registration = (SCRIPTS / "1236-register-muse-counteroffer-disabled.sql").read_bytes()
    review = registration.split(b"$pins$")[1]
    rows = json.loads(review)["batches"]
    sql = (SCRIPTS / "1245-tc-finish-pilot.sql").read_text()
    assert sha256(registration).hexdigest() in sql and sha256(review).hexdigest() in sql
    assert "460df8032cd4f44a7e302f0238152d1fde9a3c972bc286496393ffb47923da24" in sql and sql.count(TAIL_SIGNED) == 1
    assert "signed_jobs<>30 OR signed_slots<>30 OR generations<>30" in sql
    assert "verified_provider constant bigint := 62499;" in sql
    assert "verified_target constant bigint := 81263;" in sql
    prior = [rows[0]["canary"], rows[0]["held"]] + [r["canary"] for r in rows[1:6]]
    next_scopes = [r["held"] for r in rows[1:6]]
    assert sum(w["slot_count"] for w in prior) == 30
    assert sum(w["slot_count"] for w in next_scopes) == 90
    assert sum(w["max_spend_microusd"] for w in next_scopes) == 2025000
    for name, scopes in (("prior", prior), ("next", next_scopes)):
        body = sql.split(f"{name}_scopes constant text[] := ARRAY[")[1].split("];")[0]
        assert [x.strip().strip("'") for x in body.split(",")] == [w["scope_sha256"] for w in scopes]


def test_tc_main_only_opens_two_original_slots_per_held_batch():
    registration = (SCRIPTS / "1236-register-muse-counteroffer-disabled.sql").read_bytes()
    review = registration.split(b"$pins$")[1]
    rows = json.loads(review)["batches"]
    sql = (SCRIPTS / "1256-tc-main-canaries.sql").read_text()
    assert sha256(registration).hexdigest() in sql and sha256(review).hexdigest() in sql
    assert "78283dd55d3ee3c8e0aa8ec744eddecc4c45d6145128551c959e017f6f268268" in sql
    assert sql.count(PILOT_SIGNED) == 1
    assert "signed_jobs<>120 OR signed_slots<>120 OR generations<>120" in sql
    assert "verified_provider constant bigint := 245536;" in sql
    assert "verified_target constant bigint := 319248;" in sql
    prior = [r[p] for r in rows[:6] for p in ("canary", "held")]
    openings = [r["canary"] for r in rows[6:]]
    assert len(prior) == 12 and sum(w["slot_count"] for w in prior) == 120
    assert len(openings) == 60 and all((w["start"], w["stop"]) == (0, 2) for w in openings)
    assert sum(w["max_spend_microusd"] for w in openings) == 2700000
    for name, scopes in (("prior", prior), ("next", openings)):
        body = sql.split(f"{name}_scopes constant text[] := ARRAY[")[1].split("];")[0]
        assert [x.strip().strip("'") for x in body.split(",")] == [w["scope_sha256"] for w in scopes]
