"""A miner signs, seals, lists and revokes via the public Arena endpoints and native SQL."""
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import json
import sys

import pytest
from bittensor_wallet import Keypair
from fastapi.testclient import TestClient

from lab_arena import decisionmodels_cli as cli, store
from lab_arena.api import create_app
from lab_arena.service import ArenaService
from lead_order_vault import trust
from tests.lab_arena.lab_arena_pg_harness import DEFAULT_MIGRATIONS, database_with_lab_arena_migration
from tests.lead_order_vault.vault_test import VAULT_KEY


@pytest.fixture(scope="module")
def database():
    yield from database_with_lab_arena_migration((*DEFAULT_MIGRATIONS, "864-decisionmodels-key-enrollment.sql"))


@pytest.mark.parametrize("interrupted", [False, True])
def test_miner_lifecycle_with_original_signature_and_encrypted_storage(database, monkeypatch, capsys, interrupted):
    driver, dsn = database
    def connect():
        connection = driver.connect(**dsn)
        connection.autocommit = True
        return connection

    # Re-apply to ensure a retry preserves privileges and pending/revoked enrollments.
    migration = Path(__file__).parents[2] / "scripts/864-decisionmodels-key-enrollment.sql"
    with connect() as conn, conn.cursor() as cursor:
        cursor.execute(migration.read_text())
        cursor.execute("SELECT has_function_privilege('anon','public.collection_decisionmodels_statement_v1(text)','EXECUTE')")
        assert cursor.fetchone() == (False,)
    database_transport = store.PsycopgTransport(connect, role="lab_arena_service")
    service = object.__new__(ArenaService)
    service._store = SimpleNamespace(_transport=database_transport)
    service._clock = lambda: datetime.now(timezone.utc)
    miner = Keypair.create_from_uri("//TestDecisionModelsEnrollment" + ("Interrupted" if interrupted else ""))
    other = Keypair.create_from_uri("//TestOtherDecisionModelsEnrollment")
    service._config = SimpleNamespace(mode="live", network_name="finney", netuid=71, chain=object(),
        defaults=SimpleNamespace(baseline_hotkey="baseline"), accepted_burn_hotkey="burn", credential_manager=None,
        banned_hotkeys_source=lambda: (), verify_signature=lambda h, sig, message:
        Keypair(ss58_address=h).verify(message.encode(), bytes.fromhex(sig.removeprefix("0x"))))
    monkeypatch.setenv("LAB_ARENA_COLLECTION_MODE", "live")
    monkeypatch.setattr("lab_arena.service.resolve_finalized_owner", lambda chain, hotkey: SimpleNamespace(coldkey=hotkey))
    monkeypatch.setattr(trust, "connect", lambda deployment: ({"encryption": {"public_key": VAULT_KEY}}, "test"))
    monkeypatch.setattr(trust, "on_chain", lambda *args, **kwargs: "test-owner")
    secret = "fixture-only-nonfunctional-DecisionModels-token"
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda: "yes")
    monkeypatch.setattr("getpass.getpass", lambda prompt: secret)
    args = SimpleNamespace(api_base_url="https://testserver", mode="live", spend_limit_usd="1", model="*")
    applied = []

    class Session:
        def post(self, url, json, timeout, allow_redirects):
            assert allow_redirects is False and timeout > 0
            response = client.post(url, json=json)
            if response.status_code == 200 and url.endswith(("decisionmodels_register", "decisionmodels_revoke")):
                applied.append((response.json()["status"], response.json()["submission_id"]))
                if interrupted:
                    raise KeyboardInterrupt
            return response

    session = Session()
    try:
        with TestClient(create_app(service)) as client:
            assert cli.register(args, miner, session=session) == (130 if interrupted else 0)
            output = capsys.readouterr()
            assert secret not in output.out + output.err and "lov1." not in output.out + output.err
            if interrupted:
                assert not output.out and "decisionmodels-statement" in output.err
                assert cli.statement(args, miner, session=session) == 0
                result, = json.loads(capsys.readouterr().out)["enrollments"]
                assert result["submission_id"] in output.err
            else:
                result = json.loads(output.out)
            args.submission_id = result["submission_id"]
            assert (result["status"], result["model"]) == ("pending_provider_proof", "*")
            assert cli.statement(args, other, session=session) == 0
            assert json.loads(capsys.readouterr().out)["enrollments"] == []
            assert cli.revoke(args, other, session=session) != 0
            capsys.readouterr()
            with connect() as conn, conn.cursor() as cursor:
                cursor.execute("SELECT to_jsonb(k)::text FROM public.collection_decisionmodels_keys k WHERE submission_id=%s",
                               (args.submission_id,))
                stored = cursor.fetchone()[0]
                assert secret not in stored and stored.count("lov1.") == 1
            assert cli.revoke(args, miner, session=session) == (130 if interrupted else 0)
            output = capsys.readouterr()
            if interrupted:
                assert not output.out and args.submission_id in output.err and "decisionmodels-statement" in output.err
            else:
                assert json.loads(output.out) == {"status": "revoked", "submission_id": args.submission_id}
            assert applied == [("pending_provider_proof", args.submission_id), ("revoked", args.submission_id)]
            assert cli.statement(args, miner, session=session) == 0
            statement = capsys.readouterr().out
            assert "lov1." not in statement and secret not in statement
            row = json.loads(statement)["enrollments"][0]
            assert (row["status"], row["model"]) == ("revoked", "*")
    finally:
        database_transport.close()
