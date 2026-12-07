import sys
from unittest.mock import MagicMock

import pytest

from scripts import queue_priority as queue


@pytest.mark.parametrize("operator,apply", [("gavin", False), ("gavin-admin", True), ("pranav", True)])
def test_existing_operator_identity_runs_only_the_scoped_statement(monkeypatch, tmp_path, operator, apply):
    session = MagicMock()
    sts, secrets = MagicMock(), MagicMock()
    sts.get_caller_identity.return_value = {"Arn": queue.ROLE_PREFIX + operator}
    secrets.get_secret_value.return_value = {"Name": queue.SECRET, "SecretString": "test-only-password"}
    session.client.side_effect = lambda name, **kw: {"sts": sts, "secretsmanager": secrets}[name]
    monkeypatch.setattr(queue, "gateway_iam_session", lambda profile: session)
    ca = tmp_path / "ca.pem"
    ca.touch()
    connect = MagicMock()
    monkeypatch.setattr(queue.psycopg2, "connect", connect)
    conn = connect.return_value
    cursor = conn.cursor.return_value.__enter__.return_value
    cursor.fetchone.return_value = ({"changed": int(apply)},)

    receipt = '{"slots":[]}\n'
    assert queue.change_priority(receipt, 9999, ca, apply) == {"changed": int(apply)}
    secrets.get_secret_value.assert_called_once_with(SecretId=queue.SECRET, VersionStage="AWSCURRENT")
    kwargs = connect.call_args.kwargs
    assert (kwargs["hostaddr"], kwargs["host"], kwargs["user"], kwargs["sslmode"]) == (
        "127.0.0.1", queue.HOST, queue.DB_USER, "verify-full",
    )
    conn.set_session.assert_called_once_with(isolation_level="READ COMMITTED", readonly=not apply)
    cursor.execute.assert_called_with("SELECT arena_ops.prioritize_registered_draws(%s, %s)", (receipt, apply))
    conn.close.assert_called_once()
    if apply:
        cursor.fetchone.return_value = ({'applied': False},)
        with pytest.raises(queue.QueuePriorityError, match="before commit"):
            queue.change_priority(receipt, 9999, ca, True, expected_additions=2)
        assert conn.__exit__.call_args.args[0] is queue.QueuePriorityError


def test_unrelated_session_cannot_request_the_machine_credential(monkeypatch, tmp_path):
    ca = tmp_path / "ca.pem"
    ca.touch()
    session = MagicMock()
    session.client.return_value.get_caller_identity.return_value = {"Arn": queue.ROLE_PREFIX + "other"}
    monkeypatch.setattr(queue, "gateway_iam_session", lambda profile: session)
    with pytest.raises(ValueError, match="LabOperator session"):
        queue.change_priority("{}", 9999, ca, True)
    assert [call.args[0] for call in session.client.call_args_list] == ["sts"]


def test_connection_diagnostics_do_not_expose_private_values(monkeypatch, tmp_path, capsys):
    receipt = tmp_path / "receipt.json"
    receipt.write_text('{"private":true}')
    monkeypatch.setattr(sys, "argv", ["queue_priority", "--receipt", str(receipt),
                                     "--local-port", "9999", "--ca-file", "ca.pem"])
    monkeypatch.setattr(queue, "change_priority", MagicMock(side_effect=ValueError("private-value")))
    assert queue.main() == 1
    assert "private-value" not in capsys.readouterr().err
