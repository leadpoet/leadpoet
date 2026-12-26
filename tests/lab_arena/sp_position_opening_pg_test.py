"""SP000 opens only after the exact disabled inventory exists. No real requests."""
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path

import pytest

from tests.lab_arena.lab_arena_pg_harness import database_with_lab_arena_migration

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
STUDY = "Muse SP (glimmer-stakeholder-positioning-2026-12-26) "
OPEN = (SCRIPTS / "1207-open-sp000-position.sql").read_text()
TARGET = "800ea6358cbf63d8d0269f66eb760867c75432ec69c97dab32852095099298d5"


@pytest.fixture
def db():
    yield from database_with_lab_arena_migration(())


def check_opening(db, review):
    driver, dsn = db
    assert sha256(review).hexdigest() == "aaa727e59e316fb8696701a4f36c3b95a2f2d71ab47218c44fc434961bfe30c6"
    plan = json.loads(review)
    with closing(driver.connect(**dsn)) as conn, conn.cursor() as c:
        conn.autocommit = True
        c.execute("""
            CREATE SCHEMA arena_ops;
            CREATE TABLE arena_ops.approved_scopes(scope_sha256 text PRIMARY KEY, purpose text,
                slot_count integer, max_spend_microusd bigint, enabled boolean);
            CREATE TABLE arena_ops.priority_audit(scope_sha256 text);
            CREATE TABLE public.collection_selected_slots(batch_id text);
            INSERT INTO public.collection_selected_slots VALUES('previous-study');
            CREATE TABLE public.collection_jobs(batch_id text CONSTRAINT collection_synthetic_key_scope CHECK (batch_id <> ''));
            CREATE TABLE public.collection_standing_route_slots(source_batch text, successor_batch text);
            CREATE TABLE public.collection_batches(batch_id text PRIMARY KEY,mode text,harness_commit text,
                scenario_ids jsonb,models jsonb,prices jsonb,budgets jsonb,experiment_terms_hash text);
            CREATE TABLE public.collection_evaluation_rosters(batch_id text PRIMARY KEY,namespace text,
                purpose text, route_map jsonb,slot_caps jsonb,canary_slots integer[],max_unique_requests integer);
            INSERT INTO arena_ops.approved_scopes VALUES('other', 'separate study',2,100,true);
        """)
        for row in plan["batches"]:
            for tag, part in (("canary", "canary"), ("held", "held")):
                w = row[tag]
                c.execute("INSERT INTO arena_ops.approved_scopes VALUES(%s,%s,%s,%s,false)",
                          (w["scope_sha256"], STUDY + row["prefix"] + " " + part,
                           w["slot_count"], w["max_spend_microusd"]))
            model = row["model"]
            budget = json.dumps({model: 22500})
            c.execute("INSERT INTO public.collection_batches VALUES(%s,'live',%s,%s,%s,%s,%s,%s)",
                      (row["batch"], plan["source"],
                       json.dumps([f'{row["prefix"]}-s{j+1}' for j in range(20)]),
                       json.dumps([model]*20), json.dumps({model: 0}), budget,
                       "sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1"))
            c.execute("""INSERT INTO public.collection_evaluation_rosters
                        VALUES(%s,'evaluation','evaluation_chat_v1',%s,%s,ARRAY[0,1],64)""",
                      (row["batch"], json.dumps({model: row["route"]}), budget))

        def enabled():
            c.execute("SELECT scope_sha256 FROM arena_ops.approved_scopes WHERE enabled")
            return {x[0] for x in c.fetchall()}

        for fault in (
            "INSERT INTO public.collection_batches(batch_id,scenario_ids) "
            "SELECT 'collision',scenario_ids FROM public.collection_batches WHERE scenario_ids->>0='SP000-s1'",
            "UPDATE arena_ops.approved_scopes SET enabled=true WHERE purpose LIKE '%SP127 held'",
            "UPDATE arena_ops.approved_scopes SET scope_sha256=repeat('e',64) WHERE purpose LIKE '%SP127 held'",
            "UPDATE arena_ops.approved_scopes SET max_spend_microusd=44000 WHERE purpose LIKE '%SP000 canary'",
            "UPDATE public.collection_evaluation_rosters SET route_map='{}'",
            "UPDATE public.collection_batches SET harness_commit=repeat('0',40)",
            "INSERT INTO public.collection_jobs SELECT batch_id FROM public.collection_batches LIMIT 1",
            "INSERT INTO public.collection_selected_slots SELECT batch_id FROM public.collection_batches LIMIT 1",
            "INSERT INTO arena_ops.priority_audit SELECT scope_sha256 FROM arena_ops.approved_scopes WHERE NOT enabled LIMIT 1",
        ):
            c.execute("BEGIN")
            c.execute(fault)
            with pytest.raises(driver.errors.RaiseException, match="SP inventory"):
                c.execute(OPEN)
            c.execute("ROLLBACK")
            assert enabled() == {"other"}
        for _ in range(2):
            c.execute(OPEN)
            assert enabled() == {TARGET, "other"}
            c.execute("SELECT count(*) FROM public.collection_selected_slots")
            assert c.fetchone() == (1,)
            c.execute("SELECT count(*) FROM public.collection_jobs")
            assert c.fetchone() == (0,)


def test_position_opening(db):
    registration, = SCRIPTS.glob("1206-*.sql")
    _, review, _ = registration.read_bytes().split(b"$pins$")
    check_opening(db, review)
