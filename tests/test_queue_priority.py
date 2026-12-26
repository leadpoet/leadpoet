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


def test_offline_approval_cannot_select_a_stale_api(monkeypatch, tmp_path):
    """The gateway may lag both the collector and export reader, even after staging."""
    from lab_arena.collection_base_skills import FRAGMENT_ROSTERS
    from scripts.collection_queue_receipts import prepare
    import json

    roster = FRAGMENT_ROSTERS[0]
    slots = [[roster.batch_id(), i, roster.scenario_for(i), roster.MODEL, 1, roster.CAP_MICROUSD]
             for i in (0, 1)]
    raw = json.dumps(prepare(roster.ID + "-0-2", slots)[0], sort_keys=True, indent=2) + "\n"
    ca = tmp_path / "ca.pem"
    ca.touch()
    session = MagicMock()
    session.client.return_value.get_caller_identity.return_value = {"Arn": queue.ROLE_PREFIX + "gavin"}
    session.client.return_value.get_secret_value.return_value = {"Name": queue.SECRET, "SecretString": "example"}
    monkeypatch.setattr(queue, "gateway_iam_session", lambda profile: session)
    connect = MagicMock()
    monkeypatch.setattr(queue.psycopg2, "connect", connect)
    guard = MagicMock(side_effect=ValueError("active API missing roster"))
    monkeypatch.setattr(queue, "_ready_batches", guard, raising=False)
    with pytest.raises(ValueError, match="active API"):
        queue.change_priority(raw, 9999, ca, True)
    guard.assert_called_once_with({roster.batch_id()})
    connect.assert_not_called()

    # A live probe must survive the SQL transaction. Both a lost lock and a changed
    # second window roll back the entire pack, including the first audit entry.
    import hashlib
    guard.side_effect = None
    check = guard.return_value.__enter__.return_value
    conn = connect.return_value
    cur = conn.cursor.return_value.__enter__.return_value
    other = FRAGMENT_ROSTERS[1]
    sibling = raw.replace(roster.batch_id(), other.batch_id()).replace(roster.prefix, other.prefix)
    sibling = sibling.replace(roster.ID, other.ID)
    windows = [(raw, 2), (sibling, 2)]
    results = [(dict(applied=True, slot_count=2, changed_count=2, action_counts={"add": 2},
                     scope_sha256=hashlib.sha256(r.encode()).hexdigest()),) for r, _ in windows]
    cur.fetchone.side_effect = [results[0], results[0]]
    with pytest.raises(queue.QueuePriorityError, match="before commit"):
        queue.change_windows(windows, 9999, ca, True)
    assert conn.__exit__.call_args.args[0] is queue.QueuePriorityError
    guard.assert_called_with({roster.batch_id(), other.batch_id()})
    cur.fetchone.side_effect = results
    check.side_effect = ValueError("readiness lock lost")
    with pytest.raises(ValueError, match="lock lost"):
        queue.change_windows(windows, 9999, ca, True)
    assert conn.__exit__.call_args.args[0] is ValueError
    cur.fetchone.side_effect = results
    check.side_effect = None
    assert queue.change_windows(windows, 9999, ca, True) == [r for r, in results]
    assert conn.__exit__.call_args.args[0] is None
    # Selection may already be durable when the remote lock disappears.
    # Confirm the same channel both before and after the commit. Never repeat SQL.
    events = []
    conn.__exit__.side_effect = lambda *args: events.append("commit")
    cur.fetchone.side_effect = results

    def lost_after_commit():
        events.append("ping")
        if "commit" in events:
            raise BrokenPipeError("private diagnostic")

    check.side_effect = lost_after_commit
    cur.execute.reset_mock()
    with pytest.raises(queue.SelectionCommitted, match="committed.*Do not resubmit") as failure:
        queue.change_windows(windows, 9999, ca, True)
    assert "private diagnostic" not in str(failure.value)
    assert events == ["ping", "commit", "ping"]
    assert conn.__exit__.call_args.args[0] is None
    assert sum("prioritize_registered_draws" in c.args[0] for c in cur.execute.call_args_list) == 2
    events.clear()
    check.side_effect = lambda: events.append("ping")
    cur.fetchone.side_effect = results
    assert queue.change_windows(windows, 9999, ca, True) == [r for r, in results]
    assert events == ["ping", "commit", "ping"]
    guard.reset_mock()
    with pytest.raises(ValueError, match="Unknown skill roster"):
        queue.change_priority(raw.replace(roster.batch_id(), "pool-" + "0" * 64), 9999, ca, True)
    with pytest.raises(ValueError, match="ambiguous receipt"):
        queue.change_priority('{"slots": [], "slots": []}', 9999, ca, True)
    guard.assert_not_called()

    # Exercise the real SSH guard around this same transaction. An empty 255
    # before the proof may reconnect, but neither commit ping may retry.
    import io
    from lab_arena import ranked_campaign
    from scripts import collection_evaluation_readiness as readiness

    monkeypatch.setattr(queue, "_ready_batches", readiness.ready_batches)
    proof = dict(batches=sorted((roster.batch_id(), other.batch_id())), release="a" * 40,
                 reservations_checked=roster.COUNT + other.COUNT,
                 wires_sha256=ranked_campaign.digest(readiness._wires([roster, other])))
    for pongs in (0, 1, 2):
        connect.reset_mock()
        cur.fetchone.side_effect = results
        first, second = MagicMock(), MagicMock()
        first.__enter__.return_value = first
        second.__enter__.return_value = second
        first.stdout = io.StringIO("")
        second.stdout = io.StringIO(json.dumps(proof) + "\n" + "pong\n" * pongs)
        first.wait.return_value = second.wait.return_value = 255

        def launch(*args, **kwargs):
            connect.assert_not_called()
            return first if pongs == 2 and start.call_count == 1 else second

        start = MagicMock(side_effect=launch)
        monkeypatch.setattr(readiness.subprocess, "Popen", start)
        if pongs == 2:
            assert queue.change_windows(windows, 9999, ca, True) == [r for r, in results]
        else:
            with pytest.raises(queue.SelectionCommitted if pongs else ValueError):
                queue.change_windows(windows, 9999, ca, True)
        assert bool(conn.__exit__.call_args.args[0]) == (pongs == 0)
        assert start.call_count == (2 if pongs == 2 else 1) and connect.call_count == 1
        assert sum("prioritize_registered_draws" in c.args[0] for c in cur.execute.call_args_list) == 2
