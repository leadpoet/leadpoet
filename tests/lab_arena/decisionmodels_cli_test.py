import argparse
import getpass
import json
import sys
import uuid
import warnings

import pytest
import requests

from lab_arena import decisionmodels_cli, decisionmodels_keys as dm, miner_cli
from lead_order_vault import trust


HOTKEY = "5" + "A" * 45
SUBMISSION = "00000000-0000-4000-8000-000000000001"
OTHER = "00000000-0000-4000-8000-000000000002"


class Keypair:
    ss58_address = HOTKEY

    def sign(self, message):
        return b"signature"


class Response:
    status_code = 200

    def json(self):
        return {"status": "ok"}


class Session:
    def __init__(self):
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return Response()


def args(**overrides):
    values = {"api_base_url": "https://gateway.example", "mode": "live"}
    values.update(overrides)
    return argparse.Namespace(**values)


def test_post_uses_signed_arena_collection_request(monkeypatch):
    signed = {"scope": "signed", "body": {"submission_id": SUBMISSION}}
    monkeypatch.setattr(decisionmodels_cli, "_signed_request", lambda **kwargs: signed)
    monkeypatch.setattr(Response, "json", lambda self: {"status": "revoked", "submission_id": SUBMISSION})
    session = Session()

    assert decisionmodels_cli.revoke(args(submission_id=SUBMISSION), Keypair(), session=session) == 0
    url, kwargs = session.calls[0]
    assert url == "https://gateway.example/arena/v1/collection/decisionmodels_revoke"
    assert kwargs["json"] is signed
    assert "content" not in kwargs


def test_statement_lost_reply_is_not_retried_and_gives_recovery_guidance(monkeypatch, capsys):
    monkeypatch.setattr(decisionmodels_cli, "_signed_request", lambda **kwargs: {})

    class Lost:
        def post(self, *args, **kwargs):
            raise requests.ConnectionError("lost")

    assert decisionmodels_cli.statement(args(), Keypair(), session=Lost()) == 2
    assert "statement unavailable" in capsys.readouterr().err


def test_revoke_sends_only_submission_id(monkeypatch):
    monkeypatch.setattr(decisionmodels_cli, "_signed_request", lambda **kwargs: kwargs["body"])
    session = Session()
    monkeypatch.setattr(Response, "json", lambda self: {"status": "revoked", "submission_id": SUBMISSION})
    assert decisionmodels_cli.revoke(args(submission_id=SUBMISSION), Keypair(), session=session) == 0
    body = session.calls[0][1]["json"]
    assert body == {"submission_id": SUBMISSION}


@pytest.fixture
def terminal(monkeypatch):
    from tests.lead_order_vault.vault_test import VAULT_KEY

    events = []
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda: events.append("confirm") or "yes")
    monkeypatch.setattr(getpass, "getpass", lambda prompt: events.append("key") or "fixture-input-only")
    monkeypatch.setattr(trust, "load_deployment", lambda: {})
    monkeypatch.setattr(trust, "connect", lambda _: ({"encryption": {"public_key": VAULT_KEY}}, None))
    monkeypatch.setattr(trust, "on_chain", lambda *_: "test-owner")
    monkeypatch.setattr(decisionmodels_cli.envelope, "seal", lambda *_: "fixture-envelope-only")
    monkeypatch.setattr(decisionmodels_cli, "_signed_request", lambda **kwargs: kwargs["body"])
    monkeypatch.setattr(uuid, "uuid4", lambda: uuid.UUID(SUBMISSION))
    return events


def record():
    consent = dm.consent_document(submission_id=SUBMISSION, miner_hotkey=HOTKEY,
                                  spend_limit_microusd=1_500_000, model="*")
    return dm.public_record({**consent, "consent_sha256": dm.consent_sha256(consent),
                             "created_at": "2026-12-04T00:00:00Z"})


@pytest.mark.parametrize("tty", [True, False])
def test_consent_precedes_key_entry_and_explains_the_pending_grant(terminal, monkeypatch, capsys, tty):
    session = Session()
    monkeypatch.setattr(sys.stdin, "isatty", lambda: tty)

    def decline():
        assert tty
        message = capsys.readouterr().err
        assert "all models" in message and "EU" in message and "live_gtm_research" in message
        assert "1.500000" in message and "pending" in message and HOTKEY in message
        terminal.append("decline")
        return "no"

    monkeypatch.setattr("builtins.input", decline)
    assert decisionmodels_cli.register(args(spend_limit_usd="1.50", model="*"), Keypair(), session=session) == 2
    assert not session.calls and terminal == (["decline"] if tty else [])


def test_unmasked_key_input_is_never_submitted(terminal, monkeypatch):
    def fallback(prompt):
        warnings.warn("unsafe terminal", getpass.GetPassWarning)
        return "fixture-input-only"

    monkeypatch.setattr(getpass, "getpass", fallback)
    session = Session()
    assert decisionmodels_cli.register(args(spend_limit_usd="1"), Keypair(), session=session) == 2
    assert not session.calls


@pytest.mark.parametrize("action, options", [
    ("register", ["--spend-limit-usd", "1"]),
    ("revoke", ["--submission-id", SUBMISSION]),
    ("statement", []),
])
def test_wallet_error_shows_local_guidance_without_collecting_a_key(action, options, tmp_path, capsys):
    assert miner_cli.main([
        "decisionmodels-" + action, "--wallet-path", str(tmp_path), "--wallet-name", "missing",
        "--api-base-url", "http://127.0.0.1:9", *options,
    ]) == 2
    output = capsys.readouterr()
    assert not output.out and "--wallet-name" in output.err and "API key" not in output.err


@pytest.mark.parametrize("status, code, guidance", [
    (404, "decisionmodels_submission_unknown", "submission ID"),
    (403, "decisionmodels_submission_not_owned", "hotkey"),
    (422, "sealed_envelope_mismatch", "vault"),
    (422, "record_invalid", None),  # The public record can fail after a committed write.
    (503, "decisionmodels_submission_unknown", None),
    (404, ["private-response-marker"], None),
])
def test_confirmed_refusals_are_distinct_from_unknown_writes(terminal, monkeypatch, capsys, status, code, guidance):
    monkeypatch.setattr(Response, "status_code", status)
    monkeypatch.setattr(Response, "json", lambda self: {
        "status": "rejected", "code": code, "detail": "private-response-marker",
    })
    session = Session()
    if status == 422:
        result = decisionmodels_cli.register(args(spend_limit_usd="1.50", model="*"), Keypair(), session=session)
    else:
        result = decisionmodels_cli.revoke(args(submission_id=SUBMISSION), Keypair(), session=session)
    assert result == 2 and len(session.calls) == 1
    output = capsys.readouterr()
    assert not output.out and "private-response-marker" not in output.err
    if guidance:
        assert "rejected" in output.err and guidance in output.err and "unconfirmed" not in output.err
    else:
        assert "unconfirmed" in output.err and "decisionmodels-statement" in output.err


@pytest.mark.parametrize("change", [
    {"submission_id": OTHER}, {"miner_hotkey": "5" + "B" * 45},
    {"status": "active"}, {"status": "revoked"}, {"model": "other"}, {"region": "other"},
    {"task_scope": "other"}, {"provider": "other"}, {"consent_sha256": "sha256:" + "b" * 64},
    {"spend_limit_usd": "7.000000"}, {"reason": "private-response-marker"},
])
def test_register_matches_the_consent_before_reporting_success(terminal, monkeypatch, capsys, change):
    session = Session()
    monkeypatch.setattr(Response, "json", lambda self: {**record(), **change})
    assert decisionmodels_cli.register(args(spend_limit_usd="1.50", model="*"), Keypair(), session=session) == 2
    assert terminal == ["confirm", "key"] and len(session.calls) == 1
    output = capsys.readouterr()
    assert not output.out and SUBMISSION in output.err and "decisionmodels-statement" in output.err
    assert "private-response-marker" not in output.err and "fixture-" not in output.err


@pytest.mark.parametrize("reply", [
    {}, {"status": "ok"}, {"status": "revoked"}, {"status": "ok", "submission_id": SUBMISSION},
    {"status": "revoked", "submission_id": OTHER},
])
def test_revoke_needs_a_receipt_for_the_selected_submission(terminal, monkeypatch, capsys, reply):
    monkeypatch.setattr(Response, "json", lambda self: reply)
    session = Session()
    assert decisionmodels_cli.revoke(args(submission_id=SUBMISSION), Keypair(), session=session) == 2
    output = capsys.readouterr()
    assert not output.out and SUBMISSION in output.err and "decisionmodels-statement" in output.err
    assert len(session.calls) == 1


@pytest.mark.parametrize("change", [
    {"status": "active"}, {"miner_hotkey": "5" + "B" * 45}, {"model": "other"},
    {"submission_id": OTHER}, {"created_at": "private-response-marker"}, {"spend_limit_usd": "1e99999"},
])
def test_statement_does_not_pass_off_invalid_records_as_the_miners(terminal, monkeypatch, capsys, change):
    monkeypatch.setattr(Response, "json", lambda self: {"enrollments": [{**record(), **change}]})
    assert decisionmodels_cli.statement(args(), Keypair(), session=Session()) == 2
    output = capsys.readouterr()
    assert "private-response-marker" not in output.out + output.err and SUBMISSION not in output.out


@pytest.mark.parametrize("action", ["register", "revoke"])
@pytest.mark.parametrize("error", [KeyboardInterrupt, requests.ReadTimeout, RecursionError])
def test_interrupted_change_provides_recovery_without_resending(terminal, monkeypatch, capsys, action, error):
    def broken(self):
        raise error("private-response-marker")

    monkeypatch.setattr(Response, "json", broken)
    session = Session()
    try:
        status = getattr(decisionmodels_cli, action)(
            args(submission_id=SUBMISSION, spend_limit_usd="1.50", model="*"), Keypair(), session=session,
        )
    except KeyboardInterrupt:
        pytest.fail("unexpected interrupt at the command boundary")
    assert status == (130 if error is KeyboardInterrupt else 2)
    assert len(session.calls) == 1
    output = capsys.readouterr()
    assert not output.out and SUBMISSION in output.err and "decisionmodels-statement" in output.err
    assert "private-response-marker" not in output.err and "fixture-" not in output.err
