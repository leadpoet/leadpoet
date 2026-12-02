from pathlib import Path
from tests.lab_arena.collection_v3_governor_pg_test import (
    capacity,
    claim,
    db,
    digest,
    gov,
    pool,
)
from unittest.mock import Mock

import pytest

from lab_arena import collection_broker as cb


def test_only_unreserved_call_waits_within_original_window(monkeypatch):
    broker = object.__new__(cb.CollectionBroker)
    broker._rpc = Mock(
        side_effect=[
            {"status": "route_backoff", "retry_after_seconds": 3},
            {"status": "reserved"},
        ]
    )
    monkeypatch.setattr(cb.time, "sleep", sleep := Mock())
    monkeypatch.setattr(cb.time, "monotonic", Mock(side_effect=[40, 40.25, 43.25]))
    decision, remaining = broker._reserve_for_call("t1", "openrouter", 50, "hash", 20)
    assert decision["status"] == "reserved" and 0 < remaining <= 16.75
    assert broker._rpc.call_args_list[0] == broker._rpc.call_args_list[1]
    sleep.assert_called_once_with(3)


@pytest.mark.parametrize(
    "decision",
    [
        {"status": "already_reserved"},
        {"status": "route_backoff"},
        {"status": "route_backoff", "retry_after_seconds": 240},
        {"status": "budget_exhausted"},
        {"status": "route_backoff", "retry_after_seconds": -1},
    ],
)
def test_ended_window_or_ambiguous_reservation_does_not_retry(monkeypatch, decision):
    broker = object.__new__(cb.CollectionBroker)
    broker._rpc = Mock(return_value=decision)
    monkeypatch.setattr(cb.time, "sleep", sleep := Mock())
    actual, _ = broker._reserve_for_call("t1", "openrouter", 50, "hash", 20)
    assert actual == decision and broker._rpc.call_count == 1
    sleep.assert_not_called()


def test_second_hold_never_loops(monkeypatch):
    b = object.__new__(cb.CollectionBroker)
    b._rpc = Mock(return_value={"status": "route_backoff", "retry_after_seconds": 1})
    monkeypatch.setattr(cb.time, "sleep", sleep := Mock())
    decision, _ = b._reserve_for_call("t", "openrouter", 50, "hash", 20)
    assert decision["status"] == "route_backoff" and b._rpc.call_count == 2
    sleep.assert_called_once()


def test_native_route_hold_returns_delay_without_reserving(gov):
    p = gov
    sql = (
        Path(__file__).resolve().parents[2]
        / "scripts/784-standing-predispatch-route-cooldown.sql"
    )
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as q:
        q.execute("SET ROLE rate_test_migrator")
        q.execute(sql.read_text())
    assert capacity(p)
    token = "sha256:" + digest("window")
    job = claim(p, "window", token=token)
    p.rpc("route_backoff", job["model"], "coreweave/fp8", 30)
    args = (job["job_id"], token, "next", "openrouter", digest("call"), 20)
    wait = p.rpc("reserve_call", *args)
    assert wait["status"] == "route_backoff" and 29 <= wait["retry_after_seconds"] <= 35
    assert (
        p.sql(
            "select count(*) from public.collection_calls where job_id=%s",
            (job["job_id"],),
            owner=True,
        )
        == 0
    )
    p.sql(
        "update public.collection_route_backoff set unavailable_until=now()-interval '1 second'",
        owner=True,
    )
    assert p.rpc("reserve_call", *args)["status"] == "reserved"
    assert p.rpc("reserve_call", *args)["status"] == "already_reserved"


def test_a_deferred_local_reservation_dispatches_once(monkeypatch):
    broker = object.__new__(cb.CollectionBroker)
    broker.intake = None
    broker._rpc = Mock(
        side_effect=[
            {"status": "route_backoff", "retry_after_seconds": 1},
            {"status": "reserved"},
        ]
    )
    broker._credential = lambda _: "example-test-credential"

    class Sent(Exception):
        pass

    broker.transport = Mock()
    broker.transport.send.side_effect = Sent()
    monkeypatch.setattr(cb.time, "sleep", Mock())
    with pytest.raises(Sent):
        broker._call(
            "same-id",
            "openrouter",
            "https://openrouter.ai/api/v1/chat/completions",
            b"{}",
            20,
        )
    assert broker.transport.send.call_count == 1
    assert broker.transport.send.call_args.kwargs["body"] == b"{}"
