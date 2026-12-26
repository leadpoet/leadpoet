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
