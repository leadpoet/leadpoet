"""Run the real private readers with controlled worker release and hint inputs."""

from contextlib import closing
import hashlib
import json
from pathlib import Path
import re

import pytest

from scripts.run_locked_collection import _evaluation_waves
from tests.lab_arena.lab_arena_pg_harness import database_with_lab_arena_migration

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
PATCH = SCRIPTS / "982-count-active-collection-queue.sql"
RETIRED = {b for b, width in _evaluation_waves().items() if width == 0}
OLD = sorted(RETIRED)[0]
LIVE = "pool-" + "a" * 64
FLASH = "deepseek/deepseek-v4.1-flash-1017"


@pytest.fixture
def db():
    yield from database_with_lab_arena_migration(())


def read(c):
    c.execute("SET ROLE leadpoet_capture_reader")
    c.execute("SELECT public.collection_queue_status_v1()")
    report = c.fetchone()[0]
    c.execute("RESET ROLE")
    assert "pool-" not in json.dumps(report)
    return report


def install(c):
    c.execute("""
        CREATE ROLE lab_arena_owner NOLOGIN;
        CREATE ROLE leadpoet_capture_reader NOLOGIN NOINHERIT;
        CREATE SCHEMA arena_ops AUTHORIZATION lab_arena_owner;
        CREATE TABLE public.collection_selected_slots(batch_id text,slot int,work_rank int);
        CREATE TABLE public.collection_batches(batch_id text PRIMARY KEY,models jsonb,scenario_ids jsonb);
        CREATE TABLE public.collection_jobs(batch_id text,slot int,job_id int,status text,mode text,
          network text,netuid int,created_at timestamptz,finished_at timestamptz,lease_expires_at timestamptz,
          scenario_id text);
        CREATE TABLE public.collection_evaluation_rosters(batch_id text PRIMARY KEY);
        CREATE TABLE public.collection_worker_limit(singleton bool,park_flash_flex bool,lanes int,changed_at timestamptz);
        INSERT INTO public.collection_worker_limit VALUES(true,true,4,now());
        CREATE TABLE public.collection_route_backoff(unavailable_until timestamptz);
        CREATE TABLE arena_ops.approved_scopes(scope_sha256 text,enabled bool,slot_count int);
        CREATE TABLE arena_ops.collection_queue_scope_registry(scope_sha256 text,queue_scope_receipt text,scope_members jsonb);
        CREATE FUNCTION public.collection_selected_packs_v1() RETURNS jsonb LANGUAGE sql AS $$
          SELECT jsonb_agg(DISTINCT batch_id) FROM public.collection_selected_slots $$;
        CREATE FUNCTION public.collection_evaluation_release_v1(text) RETURNS TABLE(model text, reason text)
          LANGUAGE sql AS $$ VALUES ('review','probe_failed_review'),('open','wave_open'),('cooling','cooldown') $$;
        GRANT SELECT ON ALL TABLES IN SCHEMA public,arena_ops TO lab_arena_owner;
    """)
    c.execute((SCRIPTS / "847-collection-queue-status-reader.sql").read_text())


def register(c, batch, models, selected):
    c.execute("INSERT INTO public.collection_batches VALUES (%s,%s,%s)",
              (batch, json.dumps(models), json.dumps(["P9-case"] * len(models))))
    c.execute("INSERT INTO public.collection_evaluation_rosters VALUES (%s)", (batch,))
    c.execute("INSERT INTO public.collection_selected_slots SELECT %s,i,0 FROM generate_series(0,%s) i",
              (batch, selected - 1))


def test_496_unissued_are_not_496_queued(db):
    driver, dsn = db
    with closing(driver.connect(**dsn)) as conn, conn.cursor() as c:
        conn.autocommit = True
        install(c)
        register(c, OLD, [FLASH] * 446, 446)
        register(c, LIVE, ["review"] * 50 + ["open", FLASH, "open", "open"], 50)
        c.execute(PATCH.read_text())
        c.execute(PATCH.read_text())
        c.execute("SELECT has_function_privilege('leadpoet_capture_reader',"
                  "'arena_ops.collection_queue_pending_v1(jsonb,boolean)','execute')")
        assert c.fetchone() == (False,)
        report = read(c)
        assert report["unissued_slots"] == 496
        assert report["queued_slots"] == report["held_slots"] == report["eligible_packs"] == 0
        assert report["retired_slots"] == 446 and report["review_slots"] == 50
        assert report["workflows"][0]["queued"] == report["workflows"][0]["held"] == 0

        # Same batch, different models. Only one model requires review.
        c.execute("INSERT INTO public.collection_selected_slots SELECT %s,i,0 FROM generate_series(50,52) i", (LIVE,))
        c.execute("""INSERT INTO public.collection_jobs VALUES
          (%s,0,1,'accepted','live','finney',71,now(),now(),null,'P9-case'),
          (%s,52,2,'running','live','finney',71,now(),null,now()+interval '1 hour','P9-case')""", (OLD, LIVE))
        members = [[OLD, 0], [OLD, 1], [LIVE, 0], [LIVE, 50], [LIVE, 51], [LIVE, 52], [LIVE, 53]]
        receipt = json.dumps(dict(scope="example", slots=[m + ["P9-case", "model", 0, 10] for m in members],
                                  slot_fields=["batch_id","slot","scenario_id","model","repeat","original_cap_microusd"]))
        digest = hashlib.sha256(receipt.encode()).hexdigest()
        c.execute("INSERT INTO arena_ops.approved_scopes VALUES (%s,true,7)", (digest,))
        c.execute("INSERT INTO arena_ops.collection_queue_scope_registry VALUES (%s,%s,%s)",
                  (digest, receipt, json.dumps(members)))
        report = read(c)
        assert report["eligible_packs"] == 1
        assert report["retired_slots"] == 445
        assert report["unselected_slots"] == 0
        campaign, = report["campaigns"]
        assert campaign["retired_slots"] == campaign["review_slots"] == campaign["unselected_slots"] == 1
        for scope in (report, campaign):
            assert scope["queued_slots"] == scope["workflows"][0]["queued"] == 2
            assert scope["held_slots"] == scope["workflows"][0]["held"] == 1
            assert scope["issued_selected_slots"] == 2
            assert scope["selected_slots"] == scope["unissued_slots"] + 2
            assert scope["workflows"][0]["accepted"] == scope["workflows"][0]["running"] == 1
        # A temporary cooldown is still backlog. A newly selected batch
        # without a registered manifest belongs to the "other" workflow.
        register(c, "cooling", ["cooling"], 1)
        c.execute("INSERT INTO public.collection_selected_slots VALUES ('unregistered',0,0)")
        mixed = read(c)
        assert mixed["queued_slots"] == sum(w["queued"] for w in mixed["workflows"]) == 4
        assert mixed["held_slots"] == 1
        assert mixed["review_slots"] == 50
        assert mixed["campaigns"][0]["queued_slots"] == 2

        c.execute("TRUNCATE public.collection_selected_slots")
        fallback = read(c)
        assert fallback["selection_mode"] == "fallback_pool"
        assert fallback["queued_slots"] is fallback["retired_slots"] is fallback["review_slots"] is None
        assert fallback["campaigns"][0]["queued_slots"] == 0


def test_latest_queue_catalog_matches_worker_retirements():
    # Any new zero-width stage needs a corresponding reader update.
    latest = max(SCRIPTS.glob("*-count-active-collection-queue.sql"),
                 key=lambda path: int(path.name.split("-")[0]))
    assert set(re.findall(r"'(pool-[a-f0-9]{64})'", latest.read_text())) == RETIRED


def test_billing_hold_excludes_only_its_arm_until_release(db):
    driver, dsn = db
    with closing(driver.connect(**dsn)) as conn, conn.cursor() as c:
        conn.autocommit = True
        install(c)
        register(c, LIVE, ["billing", "open", "cooling"], 3)
        register(c, "other", ["billing"], 1)
        c.execute(PATCH.read_text())
        c.execute("""
            CREATE OR REPLACE FUNCTION public.collection_evaluation_release_v1(text)
            RETURNS TABLE(model text, reason text) LANGUAGE sql AS $$
              VALUES ('billing',CASE WHEN $1='other' THEN 'wave_open' ELSE 'unsettled_charge' END),
                     ('open','wave_open'),('cooling','cooldown') $$;
        """)
        assert read(c)["queued_slots"] == 4
        patch = (SCRIPTS / "1096-exclude-billing-holds-from-active-depth.sql").read_text()
        c.execute(patch)
        c.execute(patch)
        report = read(c)
        assert (report["queued_slots"], report["review_slots"], report["unissued_slots"]) == (3, 1, 4)
        assert sum(w["queued"] for w in report["workflows"]) == 3
        c.execute("""
            CREATE OR REPLACE FUNCTION public.collection_evaluation_release_v1(text)
            RETURNS TABLE(model text, reason text) LANGUAGE sql AS $$ VALUES ('billing','wave_open') $$;
        """)
        assert read(c)["queued_slots"] == 4


def test_zero_width_panels_cannot_protect_funding(db):
    # A retired first-wave slot appears open to the evaluation reader. It must
    # not reserve the last funding account when only background work remains.
    driver, dsn = db
    with closing(driver.connect(**dsn)) as conn, conn.cursor() as c:
        conn.autocommit = True
        install(c)
        c.execute("""
            DROP FUNCTION public.collection_evaluation_release_v1(text);
            CREATE FUNCTION public.collection_evaluation_release_v1(text)
            RETURNS TABLE(eligible_slots int[]) LANGUAGE sql AS $$
                SELECT ARRAY[0,1] $$;
        """)
        # Use the original gate function with a small representative roster.
        gate = (SCRIPTS / "865-evaluation-batch-release.sql").read_text()
        name = "public.collection_held_evaluation_draws_v1()"
        original = gate[gate.index("CREATE OR REPLACE FUNCTION " + name):gate.index("$held$;") + 7]
        roster = sorted(RETIRED) + [LIVE]
        original = re.sub(r"s.batch_id IN \([^)]+\)", "s.batch_id IN (" +
                          ",".join(map(repr, roster)) + ")", original, count=1)
        c.execute(original)
        c.execute(f"ALTER FUNCTION {name} OWNER TO lab_arena_owner")
        c.executemany("INSERT INTO public.collection_selected_slots VALUES (%s,0,0)", [(b,) for b in roster])
        c.execute("INSERT INTO public.collection_selected_slots VALUES (%s,1,0),(%s,2,0)", (OLD, LIVE))
        c.execute("INSERT INTO public.collection_jobs(batch_id,slot,status) VALUES (%s,1,'running')", (OLD,))
        c.execute(f"SELECT {name}")
        assert c.fetchone()[0] == {LIVE: {"2": True}}
        patch = (SCRIPTS / "1124-exclude-retired-evaluations-from-funding-floor.sql").read_text()
        assert set(re.findall(r"'(pool-[a-f0-9]{64})'", patch)) == RETIRED
        c.execute(patch)
        c.execute(patch)
        c.execute(f"SELECT {name}")
        assert c.fetchone()[0] == {**{b: {"0": True} for b in RETIRED}, LIVE: {"2": True}}
        c.execute("SELECT count(*) FROM public.collection_selected_slots WHERE work_rank=0")
        assert c.fetchone()[0] == len(roster) + 2
