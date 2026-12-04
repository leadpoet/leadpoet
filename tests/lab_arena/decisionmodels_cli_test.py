import argparse
import json

import requests

from lab_arena import decisionmodels_cli


HOTKEY = "5" + "A" * 45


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
    signed = {"scope": "signed", "body": {"submission_id": "id"}}
    monkeypatch.setattr(decisionmodels_cli, "_signed_request", lambda **kwargs: signed)
    session = Session()

    result = decisionmodels_cli._post(
        args=args(), keypair=Keypair(), operation="decisionmodels_revoke",
        body={"submission_id": "id"}, session=session,
    )

    assert result == {"status": "ok"}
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
    assert "statement unavailable" in capsys.readouterr().out


def test_revoke_sends_only_submission_id(monkeypatch):
    monkeypatch.setattr(decisionmodels_cli, "_signed_request", lambda **kwargs: kwargs["body"])
    session = Session()
    submission = "00000000-0000-0000-0000-000000000001"
    assert decisionmodels_cli.revoke(args(submission_id=submission), Keypair(), session=session) == 0
    body = session.calls[0][1]["json"]
    assert body == {"submission_id": submission}
