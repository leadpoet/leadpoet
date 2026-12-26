"""Apply the actual IV opening to a disposable copy of the reviewed inventory."""
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path

import pytest

from tests.lab_arena.lab_arena_pg_harness import database_with_lab_arena_migration

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
FIRST = "b437f67c7633467acfc88f722bafbde4109f7fc164136a3f1d0ee56c4f3498c7"


@pytest.fixture
def database():
    yield from database_with_lab_arena_migration(())


def test_iv_opening_only(database):
    driver, dsn = database
    source = (SCRIPTS / "1204-register-muse-intervention-disabled.sql").read_bytes()
    review = source.split(b"$pins$")[1]
    assert sha256(review).hexdigest() == "9ca7099f0f40e5a68472086369d5e1842aa32978d938a94d459e1870da8b6c19"
    inventory = json.loads(review)
    assert inventory["batches"][0]["canary"]["scope_sha256"] == FIRST
    activate = (SCRIPTS / "1205-open-iv000-intervention.sql").read_text()
    with closing(driver.connect(**dsn)) as db, db.cursor() as cur:
        db.autocommit = True
        cur.execute("""
            CREATE SCHEMA arena_ops;
            CREATE TABLE arena_ops.approved_scopes
                (scope_sha256 text PRIMARY KEY, purpose text, slot_count int, max_spend_microusd bigint, enabled bool);
            CREATE TABLE arena_ops.priority_audit(scope_sha256 text);
            CREATE TABLE public.collection_selected_slots(batch_id text);
            CREATE TABLE public.collection_standing_route_slots(source_batch text,successor_batch text);
            CREATE TABLE public.collection_jobs(batch_id text CONSTRAINT collection_synthetic_key_scope CHECK(batch_id<>''));
            CREATE TABLE public.collection_batches(batch_id text PRIMARY KEY,mode text,harness_commit text,
                scenario_ids jsonb,models jsonb,prices jsonb,budgets jsonb,experiment_terms_hash text);
            CREATE TABLE public.collection_evaluation_rosters(batch_id text PRIMARY KEY,namespace text,purpose text,
                route_map jsonb,slot_caps jsonb,canary_slots int[],max_unique_requests int);
            INSERT INTO public.collection_selected_slots VALUES ('unrelated');
            INSERT INTO arena_ops.approved_scopes VALUES ('other','unrelated',10,500,true);
        """)
        for b in inventory["batches"]:
            model = b["model"]
            cap = json.dumps({model: 22500})
            cur.execute("""INSERT INTO public.collection_batches VALUES (%s,'live',%s,%s,%s,%s,%s,%s);
                        INSERT INTO public.collection_evaluation_rosters VALUES
                          (%s,'evaluation','evaluation_chat_v1',%s,%s,ARRAY[0,1],64)""",
                        (b["batch"], inventory["source"],
                         json.dumps([b["prefix"]+"-s"+str(i+1) for i in range(b["slots"])]),
                         json.dumps([model]*b["slots"]), json.dumps({model: 0}), cap,
                         "sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1",
                         b["batch"], json.dumps({model:b["route"]}), cap))
            for phase in ("canary", "held"):
                part = b[phase]
                cur.execute("INSERT INTO arena_ops.approved_scopes VALUES (%s,%s,%s,%s,false)",
                            (part["scope_sha256"], f'Muse IV ({inventory["card"]}) {b["prefix"]} {phase}',
                             part["slot_count"], part["max_spend_microusd"]))

        def enabled():
            cur.execute("SELECT scope_sha256 FROM arena_ops.approved_scopes WHERE enabled")
            return {row[0] for row in cur.fetchall()}

        for fault in (
            "DELETE FROM arena_ops.approved_scopes WHERE purpose LIKE '%IV095 held'",
            "UPDATE arena_ops.approved_scopes SET enabled=true WHERE purpose LIKE '%IV006 canary'",
            "UPDATE arena_ops.approved_scopes SET max_spend_microusd=44000 WHERE purpose LIKE '%IV000 canary'",
            "UPDATE public.collection_batches SET harness_commit=repeat('0',40)",
            "UPDATE public.collection_batches SET scenario_ids=jsonb_set(scenario_ids,'{19}','null'::jsonb)",
            "UPDATE public.collection_evaluation_rosters SET route_map='{}'",
            "DELETE FROM public.collection_selected_slots",
            "INSERT INTO public.collection_selected_slots SELECT batch_id FROM public.collection_batches LIMIT 1",
            "INSERT INTO public.collection_jobs SELECT batch_id FROM public.collection_batches LIMIT 1",
            "INSERT INTO public.collection_standing_route_slots SELECT NULL,batch_id FROM public.collection_batches LIMIT 1",
            "INSERT INTO arena_ops.priority_audit SELECT scope_sha256 FROM arena_ops.approved_scopes WHERE NOT enabled LIMIT 1",
        ):
            cur.execute("BEGIN")
            cur.execute(fault)
            with pytest.raises(driver.errors.RaiseException, match="IV approval inventory|IV roster"):
                cur.execute(activate)
            cur.execute("ROLLBACK")
            assert enabled() == {"other"}
        for _ in range(2):
            cur.execute(activate)
            assert enabled() == {"other", FIRST}
        cur.execute("SELECT batch_id FROM public.collection_selected_slots")
        assert cur.fetchall() == [("unrelated",)]


def check_iv_after_canary(p, claim, settle):
    """Native PG fixture only. Preserve the signed production gate until the simulated pair exists."""
    from scripts.collection_queue_receipts import prepare

    registration = (SCRIPTS / "1204-register-muse-intervention-disabled.sql").read_text()
    plan = json.loads(registration.split("$pins$")[1])
    release = (SCRIPTS / "1210-iv-pilot-after-opening.sql").read_text()
    batches = plan["batches"]

    def migrate(statement):
        with closing(p.driver.connect(**p.dsn)) as db, db.cursor() as cur:
            db.autocommit = True
            cur.execute("SET ROLE rate_test_migrator")
            cur.execute(statement)

    def window(i, part, apply=False):
        b = batches[i]
        w = b[part]
        prefix, batch, model = b["prefix"], b["batch"], b["model"]
        slots = [[batch, j, f"{prefix}-s{j+1}", model, 1, 22500] for j in range(w["start"], w["stop"])]
        scope = f"base-skills-muse-{prefix.lower()}-{w['start']}-{w['stop']}"
        doc, summary = prepare(scope, slots)
        assert summary["scope_sha256"] == w["scope_sha256"]
        with closing(p.driver.connect(**p.dsn)) as db:
            with db, db.cursor() as cur:
                cur.execute("SET LOCAL ROLE arena_queue_priority")
                cur.execute("SELECT arena_ops.prioritize_registered_draws(%s,%s)",
                            (json.dumps(doc, sort_keys=True, indent=2)+"\n", apply))
                return cur.fetchone()[0]

    migrate(registration)
    migrate((SCRIPTS / "1205-open-iv000-intervention.sql").read_text())
    with pytest.raises(p.driver.Error, match="approved original activity"):
        migrate(release)
    assert window(0, "canary", True)["changed_count"] == 2
    first = batches[0]
    bid, model = first["batch"], first["model"]
    for j in range(2):
        job = claim(bid, plan["source"], [f"IV000-s{k+1}" for k in range(20)], [model]*20,
                    {model:22500}, {model:first["route"]}, model)
        assert job["slot"] == j and job["attempt"] == 1
        settle(job, first["route"], f"iv-opening-{j}", roster=bid, other_roster=batches[1]["batch"],
               plain_refused=True)
    with pytest.raises(p.driver.Error, match="signed evidence"):
        migrate(release)
    # Only simulated signatures and paid amounts differ in this isolated ledger.
    values = p.sql("SELECT jsonb_agg(d.receipt::text ORDER BY j.slot) FROM public.collection_jobs j "
                   "JOIN public.collection_vault_dispatches d USING(job_id) WHERE j.batch_id=%s",
                   (bid,), owner=True)
    pin = sha256(",".join(sha256(x.encode()).hexdigest() for x in values).encode()).hexdigest()
    fixture = release.replace("7651b9113e049c01e52bbcb5ded65b48cdc72cdd18a21b44e07bf1761395540e", pin)
    with pytest.raises(p.driver.Error, match="signed evidence"):
        migrate(fixture)
    fixture = fixture.replace("bigint := 2613;", "bigint := 80;").replace("bigint := 3398;", "bigint := 104;")
    migrate(fixture)
    migrate(fixture)
    assert window(0, "held")["action_counts"] == {"add": 18}
    for i in range(1, 6):
        assert window(i, "canary")["action_counts"] == {"add": 2}
        with pytest.raises(p.driver.Error, match="receipt is not approved"):
            window(i, "held")
    for i in (6, 95):
        with pytest.raises(p.driver.Error, match="receipt is not approved"):
            window(i, "canary")
    assert window(0, "held", True)["changed_count"] == 18
    with pytest.raises(p.driver.Error, match="approved original activity"):
        migrate(fixture)
    # Advance only after all thirty signed fixture originals. The real
    # commitments must reject these independently generated receipts.
    tail = (SCRIPTS / "1214-iv-complete-excluded-pilot.sql").read_text()
    with pytest.raises(p.driver.Error, match="approved original activity"):
        migrate(tail)
    for i, row in enumerate(batches[:6]):
        if i:
            assert window(i, "canary", True)["changed_count"] == 2
        for j in (range(2, 20) if i == 0 else range(2)):
            job = claim(row["batch"], plan["source"], [row["prefix"]+f"-s{k+1}" for k in range(20)],
                        [model]*20, {model:22500}, {model:row["route"]}, model)
            assert (job["slot"], job["attempt"]) == (j, 1)
            settle(job, row["route"], f"iv-pilot-{i}-{j}", roster=row["batch"],
                   other_roster=batches[7]["batch"], plain_refused=True)
    with pytest.raises(p.driver.Error, match="signed evidence"):
        migrate(tail)
    values = p.sql('SELECT jsonb_agg(d.receipt::text ORDER BY j.batch_id COLLATE "C", j.slot) '
                   'FROM public.collection_jobs j JOIN public.collection_vault_dispatches d USING(job_id) '
                   'WHERE j.batch_id=ANY(%s)', ([b["batch"] for b in batches[:6]],), owner=True)
    assert len(values) == 30
    pin = sha256(",".join(sha256(x.encode()).hexdigest() for x in values).encode()).hexdigest()
    fixture = tail.replace("531f685116182835e8a2eefc3e1cac0bca04f430fada005d6f237430f5a36c6e", pin)
    with pytest.raises(p.driver.Error, match="signed evidence"):
        migrate(fixture)
    fixture = fixture.replace("bigint := 42426;", "bigint := 1200;")
    fixture = fixture.replace("bigint := 55167;", "bigint := 1560;")
    migrate(fixture)
    migrate(fixture)
    for i in range(1, 6):
        assert window(i, "held")["action_counts"] == {"add": 18}
    for i in (6, 95):
        for part in ("canary", "held"):
            with pytest.raises(p.driver.Error, match="receipt is not approved"):
                window(i, part)
    assert window(1, "held", True)["changed_count"] == 18
    with pytest.raises(p.driver.Error, match="approved original activity"):
        migrate(fixture)

    # Complete the six synthetic pilot blocks before testing main canary release.
    main = (SCRIPTS / "1218-iv-main-original-canaries.sql").read_text()
    with pytest.raises(p.driver.Error, match="approved original activity"):
        migrate(main)
    for i in range(1, 6):
        row = batches[i]
        if i > 1:
            assert window(i, "held", True)["changed_count"] == 18
        for j in range(2, 20):
            job = claim(row["batch"], plan["source"], [row["prefix"]+f"-s{k+1}" for k in range(20)],
                        [model]*20, {model:22500}, {model:row["route"]}, model)
            assert (job["slot"], job["attempt"]) == (j, 1)
            settle(job, row["route"], f"iv-pilot-{i}-{j}", roster=row["batch"],
                   other_roster=batches[7]["batch"], plain_refused=True)
    with pytest.raises(p.driver.Error, match="signed evidence"):
        migrate(main)

    def fixture_release(script, count, digest, cost, target, batch_count):
        values = p.sql('SELECT jsonb_agg(d.receipt::text ORDER BY j.batch_id COLLATE "C", j.slot) '
                       'FROM public.collection_jobs j JOIN public.collection_vault_dispatches d USING(job_id) '
                       'WHERE j.batch_id=ANY(%s)', ([b["batch"] for b in batches[:batch_count]],), owner=True)
        assert len(values) == count
        signed = sha256(",".join(sha256(x.encode()).hexdigest() for x in values).encode()).hexdigest()
        candidate = script.replace(digest, signed)
        with pytest.raises(p.driver.Error, match="signed evidence"):
            migrate(candidate)
        candidate = candidate.replace(f"bigint := {cost};", f"bigint := {count*40};")
        candidate = candidate.replace(f"bigint := {target};", f"bigint := {count*52};")
        migrate(candidate)
        migrate(candidate)
        return candidate

    fixture = fixture_release(main, 120, "e4152a956fe36441f1c0b68160493f518780450224b8e1c53aef029f96bd697a",
                              168946, 219685, 6)
    for i in range(6, 96):
        assert window(i, "canary")["action_counts"] == {"add": 2}
        with pytest.raises(p.driver.Error, match="receipt is not approved"):
            window(i, "held")
    assert window(6, "canary", True)["changed_count"] == 2
    with pytest.raises(p.driver.Error, match="approved original activity"):
        migrate(fixture)

    complete = (SCRIPTS / "1222-iv-main-after-canaries.sql").read_text()
    with pytest.raises(p.driver.Error, match="approved original activity"):
        migrate(complete)
    for i in range(6, 96):
        row = batches[i]
        if i > 6:
            assert window(i, "canary", True)["changed_count"] == 2
        for j in range(2):
            job = claim(row["batch"], plan["source"], [row["prefix"]+f"-s{k+1}" for k in range(20)],
                        [model]*20, {model:22500}, {model:row["route"]}, model)
            assert (job["slot"], job["attempt"]) == (j, 1)
            settle(job, row["route"], f"iv-main-{i}-{j}", roster=row["batch"],
                   other_roster=batches[0]["batch"], plain_refused=True)
    with pytest.raises(p.driver.Error, match="signed evidence"):
        migrate(complete)
    checked = fixture_release(complete, 300, "399bfd3e733d1ea1a4daa6d700805faec3bd91bfaf8ad979c5c37f8399f1d388",
                              416573, 541683, 96)
    for i in range(6, 96):
        assert window(i, "held")["action_counts"] == {"add": 18}
    assert window(6, "held", True)["changed_count"] == 18
    with pytest.raises(p.driver.Error, match="approved original activity"):
        migrate(checked)
