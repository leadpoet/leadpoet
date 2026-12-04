"""Database gates for the durable, pending Decision Models enrollment lane."""

from pathlib import Path
from uuid import uuid4

from psycopg2.extras import Json
import pytest

from lab_arena import decisionmodels_keys as dm
from tests.lab_arena.lab_arena_pg_harness import DEFAULT_MIGRATIONS, database_with_lab_arena_migration


HOTKEY = "5" + "A" * 45
OTHER_HOTKEY = "6" + "B" * 45


@pytest.fixture
def decisionmodels_db():
    root = Path(__file__).resolve().parents[2] / "scripts"
    additions = [next(root.glob("864-*.sql")).name]
    yield from database_with_lab_arena_migration((*DEFAULT_MIGRATIONS, *additions))


def _consent(submission_id):
    document = {
        "scope": "leadpoet.decisionmodels_key.v1",
        "submission_id": submission_id,
        "miner_hotkey": HOTKEY,
        "provider": "decisionmodels",
        "model": "reax-1.3",
        "region": "eu",
        "task_scope": "live_gtm_research",
        "opt_in": True,
        "spend_limit_microusd": 400000,
    }
    original_body = {
        "submission_id": submission_id,
        "provider": "decisionmodels",
        "model": "reax-1.3",
        "region": "eu",
        "task_scope": "live_gtm_research",
        "opt_in": True,
        "spend_limit_usd": "0.40",
        "envelope": "lov1." + "x" * 48,
    }
    signed_request = {
        "schema_version": "leadpoet.lab_arena.signed_request.v1",
        "scope": "lab_arena.collection.decisionmodels_register.v1",
        "round_id": "finney:71:locked-collection:live",
        "hotkey": HOTKEY,
        "timestamp": 1,
        "request_id": "a" * 32,
        "body": {key: value for key, value in original_body.items() if key != "envelope"},
        "signature": "0x" + "a" * 128,
    }
    signed_request["body_sha256"] = dm._digest(original_body)
    signed_request["request_sha256"] = dm._digest(signed_request)
    return {
        "document": document,
        "signed_request": signed_request,
    }


def test_register_is_idempotent_private_and_revocable(decisionmodels_db):
    pg, dsn = decisionmodels_db
    submission_id = str(uuid4())
    consent = _consent(submission_id)
    args = (
        submission_id, HOTKEY, "decisionmodels", "reax-1.3", "eu", "live_gtm_research",
        Json(consent), "sha256:" + "b" * 64, "lov1." + "x" * 48, 400000,
    )
    with pg.connect(**dsn) as conn, conn.cursor() as cur:
        cur.execute("SET ROLE lab_arena_service")
        cur.execute("SELECT public.collection_decisionmodels_register_v1(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)", args)
        first = cur.fetchone()[0]
        assert first["status"] == "registered"
        assert first["status_detail"] == "pending_provider_proof"
        cur.execute("SELECT public.collection_decisionmodels_register_v1(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)", args)
        assert cur.fetchone()[0]["status"] == "exists"
        conn.commit()
        with pytest.raises(pg.errors.InsufficientPrivilege):
            cur.execute("SELECT envelope FROM public.collection_decisionmodels_keys")
        conn.rollback()
        cur.execute("SET ROLE lab_arena_service")

        cur.execute(
            "SELECT public.collection_decisionmodels_revoke_v1(%s,%s)",
            (submission_id, HOTKEY),
        )
        assert cur.fetchone()[0]["status"] == "revoked"
        cur.execute("SELECT public.collection_decisionmodels_statement_v1(%s)", (HOTKEY,))
        row = cur.fetchone()[0][0]
        assert row["status"] == "revoked"
        assert "envelope" not in row
        with pytest.raises(pg.errors.InsufficientPrivilege):
            cur.execute("SELECT public.collection_decisionmodels_revoke_v1(%s,%s)", (submission_id, OTHER_HOTKEY))


def test_database_rejects_unsigned_consent_provenance(decisionmodels_db):
    pg, dsn = decisionmodels_db
    submission_id = str(uuid4())
    consent = _consent(submission_id)
    del consent["signed_request"]
    with pg.connect(**dsn) as conn, conn.cursor() as cur:
        cur.execute("SET ROLE lab_arena_service")
        with pytest.raises(pg.errors.InvalidParameterValue):
            cur.execute(
                "SELECT public.collection_decisionmodels_register_v1(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
                (submission_id, HOTKEY, "decisionmodels", "reax-1.3", "eu", "live_gtm_research",
                 Json(consent), "sha256:" + "b" * 64, "lov1." + "x" * 48, 400000),
            )
