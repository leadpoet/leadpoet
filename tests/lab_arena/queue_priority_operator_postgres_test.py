"""Least-privilege integration tests for the scoped queue-priority operator."""

from datetime import date, timedelta
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import pytest
from psycopg2.extras import Json, execute_values

from tests.lab_arena.lab_arena_pg_harness import (
    DEFAULT_MIGRATIONS,
    database_with_lab_arena_migration,
)


CAP = 65_000
SLOT_COUNT = 1_792
TOTAL_SPEND = CAP * SLOT_COUNT
MODEL = "deepseek/deepseek-v4-pro-0813"
ALTERNATE_MODEL = "nvidia/nemotron-3.5-super-vl"
SCENARIO = "P9-s1001"
TERMS_HASH = "sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1"
SCOPE_FIELDS = [
    "batch_id",
    "slot",
    "scenario_id",
    "model",
    "repeat",
    "original_cap_microusd",
]


def _install(p, number):
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    (path,) = scripts.glob(f"{number}-*.sql")
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
        cur.execute("SET ROLE rate_test_migrator")
        cur.execute(path.read_text(encoding="utf-8"))


class _Database:
    def __init__(self, driver, dsn):
        self.driver = driver
        self.dsn = dsn

    def sql(self, query, args=(), *, owner=False):
        with self.driver.connect(**self.dsn) as conn, conn.cursor() as cur:
            cur.execute("SET LOCAL ROLE " + ("lab_arena_owner" if owner else "lab_arena_service"))
            cur.execute(query, args)
            return cur.fetchone()[0] if cur.description else None


@pytest.fixture
def priority_database():
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    collection_migrations = (
        720, 721, 722, 723, 724, 725, 726, 727, 728, 729,
        732, 733, 738, 740, 741, 742, 743, 744, 745, 746, 747,
        748, 749, 750, 751, 752, 753, 754, 755, 756, 757, 758,
    )
    migrations = (
        *DEFAULT_MIGRATIONS,
        *(next(scripts.glob(f"{number}-*.sql")).name for number in collection_migrations),
        "772-standing-pool-reward-rate.sql",
        "773-governed-standing-workers.sql",
    )
    for driver, dsn in database_with_lab_arena_migration(migrations):
        with driver.connect(**dsn) as conn:
            if conn.server_version < 160000:
                pytest.skip(
                    "queue executor membership options require PostgreSQL 16+"
                )
        yield _Database(driver, dsn)


def _create_operator_role(p):
    # The production bootstrap is deliberately outside the numbered migration.
    # The fixture models the owner and executor on separate database roles.
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
        cur.execute(
            "CREATE ROLE arena_queue_priority NOLOGIN NOSUPERUSER NOCREATEDB "
            "NOCREATEROLE INHERIT"
        )
        cur.execute("CREATE ROLE rate_test_migrator NOLOGIN NOINHERIT")
        cur.execute(
            "GRANT lab_arena_owner TO rate_test_migrator "
            "WITH ADMIN FALSE, INHERIT TRUE, SET TRUE"
        )
        cur.execute(
            "GRANT USAGE, CREATE ON SCHEMA public TO rate_test_migrator "
            "WITH GRANT OPTION"
        )
        cur.execute(
            "CREATE ROLE arena_queue_executor NOLOGIN NOSUPERUSER NOCREATEDB "
            "NOCREATEROLE NOINHERIT"
        )
        cur.execute(
            "GRANT arena_queue_priority TO arena_queue_executor "
            "WITH ADMIN FALSE, INHERIT TRUE, SET FALSE"
        )
        cur.execute("CREATE SCHEMA arena_ops AUTHORIZATION lab_arena_owner")


def _batch_id(label):
    return "pool-" + hashlib.sha256(label.encode()).hexdigest()


def _receipt_and_seed(p):
    batch_ids = [_batch_id(f"queue-priority-{i}") for i in range(299)]
    successor = _batch_id("queue-priority-successor")
    issued_batch = "dv-" + hashlib.sha256(b"queue-priority-issued").hexdigest()
    model_rows = []
    for index, batch_id in enumerate(batch_ids):
        models = [ALTERNATE_MODEL] * 6
        if index == 0:
            # Slot 3 is transferred and slot 4 is held; the first three cover
            # promote, already-first and issued classifications.
            models[3] = MODEL
            models[4] = MODEL
        model_rows.append(
            (
                batch_id,
                "live",
                "a" * 40,
                Json([SCENARIO] * 6),
                Json(models),
                Json({ALTERNATE_MODEL: 0, MODEL: 0}),
                Json({ALTERNATE_MODEL: CAP, MODEL: CAP}),
                TERMS_HASH,
            )
        )
    model_rows.append(
        (
            successor,
            "live",
            "a" * 40,
            Json([SCENARIO] * 6),
            Json([MODEL] * 6),
            Json({MODEL: 0}),
            Json({MODEL: CAP}),
            TERMS_HASH,
        )
    )
    model_rows.append(
        (
            issued_batch,
            "live",
            "a" * 40,
            Json([SCENARIO] * 6),
            Json([ALTERNATE_MODEL] * 6),
            Json({ALTERNATE_MODEL: 1}),
            Json({ALTERNATE_MODEL: CAP}),
            None,
        )
    )
    # Pool.sql intentionally has no execute_values helper; use one owner
    # connection so this remains a real PostgreSQL fixture, not a mock.
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
        cur.execute("SET ROLE lab_arena_owner")
        execute_values(
            cur,
            "INSERT INTO public.collection_batches "
            "(batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash) VALUES %s",
            model_rows,
        )

    slots = []
    for i in range(SLOT_COUNT):
        batch = batch_ids[i // 6]
        slot = i % 6
        model = MODEL if (i in (3, 4)) else ALTERNATE_MODEL
        if i == 2:
            batch, model = issued_batch, ALTERNATE_MODEL
        slots.append([batch, slot, SCENARIO, model, 0, CAP])
    receipt = json.dumps(
        {"scope": "queue-priority-test", "slot_fields": SCOPE_FIELDS, "slots": slots},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    scope_hash = hashlib.sha256(receipt.encode("utf-8")).hexdigest()
    p.sql(
        "INSERT INTO arena_ops.approved_scopes "
        "(scope_sha256,purpose,slot_count,max_spend_microusd) "
        "VALUES (%s,%s,%s,%s)",
        (scope_hash, "disposable integration scope", SLOT_COUNT, TOTAL_SPEND),
        owner=True,
    )

    # Existing selection means the operator must remain in restricted mode.
    p.sql(
        "INSERT INTO public.collection_selected_slots(batch_id,slot,work_rank,draw_cap) "
        "VALUES (%s,%s,%s,%s),(%s,%s,%s,%s)",
        (batch_ids[0], 0, 2, CAP, batch_ids[0], 1, 0, CAP),
        owner=True,
    )

    # Make one draw already issued.  The priority function must not touch it.
    registration_id, openrouter_key, deepline_key = (str(uuid4()) for _ in range(3))
    hotkey = "5" + "B" * 47
    p.sql(
        "INSERT INTO public.collection_registrations "
        "(registration_id,miner_hotkey,owner_coldkey,mode,consent) "
        "VALUES (%s,%s,%s,'live',%s)",
        (
            registration_id,
            hotkey,
            "5" + "C" * 47,
            Json({"body": {"task_scope": "sales_sandbox", "terms_sha256": TERMS_HASH}}),
        ),
        owner=True,
    )
    p.sql(
        "INSERT INTO public.collection_keys "
        "(key_id,registration_id,provider,miner_hotkey,submission_id,daily_cap_microusd,"
        "fingerprint,ciphertext_b64) VALUES "
        "(%s,%s,'openrouter',%s,'queue-priority',1000000,%s,'fixture'),"
        "(%s,%s,'deepline',%s,'queue-priority',1000000,%s,'fixture')",
        (
            openrouter_key,
            registration_id,
            hotkey,
            "sha256:" + "1" * 64,
            deepline_key,
            registration_id,
            hotkey,
            "sha256:" + "2" * 64,
        ),
        owner=True,
    )
    p.sql(
        "INSERT INTO public.collection_jobs "
        "(job_id,batch_id,mode,network,netuid,miner_hotkey,registration_id,openrouter_key_id,"
        "deepline_key_id,slot,collection_day,scenario_id,model,harness_commit,budget_microusd,"
        "price_microusd,status,lease_token_hash,lease_expires_at) "
        "VALUES (%s,%s,'pilot','finney',71,%s,%s,%s,%s,2,%s,%s,%s,%s,%s,%s,'running',%s,%s)",
        (
            str(uuid4()),
            issued_batch,
            hotkey,
            registration_id,
            openrouter_key,
            deepline_key,
            date.today(),
            SCENARIO,
            ALTERNATE_MODEL,
            "a" * 40,
            CAP,
            1,
            "sha256:" + "3" * 64,
            date.today() + timedelta(days=1),
        ),
        owner=True,
    )

    # A route successor and a provider backoff are both immutable exclusions.
    p.sql(
        "INSERT INTO public.collection_standing_route_slots "
        "(source_batch,successor_batch,slot,scenario,model,source_route,successor_route,budget_microusd) "
        "VALUES (%s,%s,3,%s,%s,'coreweave/fp8','deepinfra/fp8',%s)",
        (batch_ids[0], successor, SCENARIO, MODEL, CAP),
        owner=True,
    )
    p.sql(
        "INSERT INTO public.collection_route_backoff "
        "(model,route,unavailable_until,observed_at,delay_seconds) "
        "VALUES (%s,'coreweave/fp8',clock_timestamp()+interval '1 hour',clock_timestamp(),3600)",
        (MODEL,),
        owner=True,
    )
    return receipt, scope_hash, batch_ids


@pytest.fixture
def priority(priority_database):
    _create_operator_role(priority_database)
    for migration in (780, 777, 778, 783, 786, 788, 789, 803, 804, 809, 810):
        _install(priority_database, migration)
    _install(priority_database, 844)
    receipt, scope_hash, batch_ids = _receipt_and_seed(priority_database)
    return priority_database, receipt, scope_hash, batch_ids


def _call(p, receipt, apply, role="arena_queue_executor"):
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
        conn.set_session(isolation_level="READ COMMITTED", readonly=not apply)
        cur.execute("SET ROLE " + role)
        cur.execute(
            "SELECT arena_ops.prioritize_registered_draws(%s,%s)",
            (receipt, apply),
        )
        return cur.fetchone()[0]


def test_operator_preview_apply_replay_and_exclusions(priority):
    p, receipt, scope_hash, batch_ids = priority
    preview = _call(p, receipt, False)
    assert preview["scope_sha256"] == scope_hash
    assert preview["applied"] is False
    assert preview["action_counts"]["add"] == SLOT_COUNT - 5
    assert preview["action_counts"]["promote"] == 1
    assert preview["action_counts"]["already_first"] == 1
    assert preview["action_counts"]["issued"] == 1
    assert preview["action_counts"]["route_transfer"] == 1
    assert preview["action_counts"]["provider_hold"] == 1
    assert p.sql(
        "SELECT count(*) FROM public.collection_selected_slots", owner=True
    ) == 2

    applied = _call(p, receipt, True)
    assert applied["applied"] is True
    assert applied["changed_count"] == SLOT_COUNT - 4
    assert p.sql(
        "SELECT count(*) FROM public.collection_selected_slots", owner=True
    ) == SLOT_COUNT - 3
    assert p.sql(
        "SELECT work_rank FROM public.collection_selected_slots WHERE batch_id=%s AND slot=0",
        (batch_ids[0],),
        owner=True,
    ) == 0
    assert p.sql(
        "SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=%s AND slot IN (2,3,4)",
        (batch_ids[0],),
        owner=True,
    ) == 0

    replay = _call(p, receipt, True)
    assert replay["changed_count"] == 0
    assert p.sql(
        "SELECT count(*) FROM arena_ops.priority_audit WHERE scope_sha256=%s",
        (scope_hash,),
        owner=True,
    ) == 1


def test_unauthorized_and_unrestricted_queue_are_denied(priority):
    p, receipt, _, _ = priority
    with pytest.raises(p.driver.errors.InsufficientPrivilege):
        _call(p, receipt, False, role="lab_arena_service")
    p.sql("DELETE FROM public.collection_selected_slots", owner=True)
    with pytest.raises(p.driver.Error, match="existing restricted selection"):
        _call(p, receipt, False)


def test_identity_cap_mismatch_and_tamper_roll_back(priority):
    p, receipt, scope_hash, batch_ids = priority
    before = p.sql(
        "SELECT count(*) FROM public.collection_selected_slots", owner=True
    )
    tampered_doc = json.loads(receipt)
    tampered_doc["slots"][10][5] = CAP + 1
    tampered = json.dumps(tampered_doc, ensure_ascii=False, separators=(",", ":"))
    tampered_hash = hashlib.sha256(tampered.encode("utf-8")).hexdigest()
    p.sql(
        "INSERT INTO arena_ops.approved_scopes "
        "(scope_sha256,purpose,slot_count,max_spend_microusd) VALUES (%s,%s,%s,%s)",
        (tampered_hash, "tampered integration scope", SLOT_COUNT, TOTAL_SPEND),
        owner=True,
    )
    with pytest.raises(p.driver.Error, match="identity|cap|mismatch"):
        _call(p, tampered, True)
    assert p.sql(
        "SELECT count(*) FROM public.collection_selected_slots", owner=True
    ) == before

    # A changed scope without a separately approved digest is rejected before
    # parsing, so the original approved run remains replayable and untouched.
    unapproved_doc = json.loads(receipt)
    unapproved_doc["slots"][0][0] = _batch_id("not-approved")
    unapproved = json.dumps(unapproved_doc, ensure_ascii=False, separators=(",", ":"))
    with pytest.raises(p.driver.Error, match="approved|shape|scope"):
        _call(p, unapproved, True)
    assert p.sql(
        "SELECT count(*) FROM public.collection_selected_slots", owner=True
    ) == before

    p.sql("UPDATE public.collection_selected_slots SET draw_cap=%s WHERE batch_id=%s AND slot=0",
          (CAP - 1, batch_ids[0]), owner=True)
    with pytest.raises(p.driver.Error, match="identity"):
        _call(p, receipt, True)
    assert p.sql("SELECT count(*) FROM public.collection_selected_slots", owner=True) == before
    assert p.sql("SELECT count(*) FROM arena_ops.priority_audit", owner=True) == 0
