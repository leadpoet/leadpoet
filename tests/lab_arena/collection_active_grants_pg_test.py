"""A grant remains manageable even when it ages out of recent history."""
from types import SimpleNamespace

from lab_arena import collection_cli, miner_menu
from tests.lab_arena.collection_evidence_lookup_payer_pg_test import (
    SCRIPTS, apply, db, enroll, pool, research_chain,
)

MIGRATION = SCRIPTS / "948-preserve-active-funding-grants.sql"


def test_active_grants_survive_the_recent_history_window(pool, monkeypatch, capsys):
    p = pool
    research_chain(p)
    oldest = enroll(p, 2, "deepline")
    hk = oldest["hotkey"]
    # Keep the first grant and rotate the other key more than 50 times.
    for _ in range(50):
        temporary = enroll(p, 2, "openrouter")
        assert p.rpc("revoke", temporary["rid"], hk, "live")["status"] == "revoked"
    newest = enroll(p, 2, "openrouter")
    other = enroll(p, 3, "openrouter")
    before = p.rpc("statement", hk, "live")
    assert len(before["enrollments"]) == 50
    assert [r["registration_id"] for r in collection_cli.standing_submissions(before)] == [newest["rid"]]

    apply(p, MIGRATION)
    apply(p, MIGRATION)
    after = p.rpc("statement", hk, "live")
    assert after["enrollments"][:-1] == before["enrollments"]
    assert after["jobs"] == before["jobs"]
    active = collection_cli.standing_submissions(after)
    assert [r["registration_id"] for r in active] == [newest["rid"], oldest["rid"]]
    assert active[-1]["funded_provider"] == "deepline"
    assert "recency" not in active[-1]
    assert p.rpc("statement", hk, "pilot")["enrollments"] == []
    assert [r["registration_id"] for r in p.rpc("statement", other["hotkey"], "live")["enrollments"]] == [other["rid"]]

    monkeypatch.setattr(collection_cli, "read_statement", lambda *_: SimpleNamespace(status_code=200, json=lambda: after))
    monkeypatch.setattr("builtins.input", lambda _: "1")
    selected = miner_menu.Menu(SimpleNamespace(api_base_url="https://example.test"), None)._pick("do you want to stop")
    assert selected["registration_id"] == oldest["rid"]
    assert "Selected registration " + oldest["rid"] in capsys.readouterr().out
    assert p.rpc("revoke", selected["registration_id"], hk, "live")["status"] == "revoked"
    assert p.rpc("statement", hk, "live") == before

    # A history cap must never become an active-grant cap.
    for _ in range(50):
        enroll(p, 2, "openrouter")
    assert len(collection_cli.standing_submissions(p.rpc("statement", hk, "live"))) == 51
