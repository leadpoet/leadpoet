import json

import pytest

from lab_arena import broker
from scripts import reconcile_collection_generation as rc


def test_observer_pages_past_persistent_failures_and_sleeps_after_a_sweep(tmp_path):
    calls = []
    window_calls = []

    class Database:
        def rpc(self, function, params):
            if function == "collection_pending_billing_window_v1":
                window_calls.append(tuple(params.values()))
                return []
            assert function == "collection_pending_billing_v1"
            calls.append(tuple(params.values()))
            items = [
                {
                    "job": f"00000000-0000-0000-0000-00000000000{i}",
                    "request": "generate-1",
                    "provider": "openrouter",
                }
                for i in (1, 2, 3)
            ]
            if params["p_after_job"]:
                items = [i for i in items if i["job"] > params["p_after_job"]]
            return items[:2]

    results = []

    def unresolved(item):
        results.append(item["job"])
        return {"status": "unresolved", "generation_lookup_http": 404}

    state = tmp_path / "billing.json"
    assert (
        rc.reconcile_pending(Database(), unresolved, state, now=10000)["checked"] == 2
    )
    assert (
        rc.reconcile_pending(Database(), unresolved, state, now=10600)["checked"] == 1
    )
    assert (
        rc.reconcile_pending(Database(), unresolved, state, now=11200)["checked"] == 0
    )
    assert len(results) == len(set(results)) == 3
    assert (
        rc.reconcile_pending(Database(), unresolved, state, now=15000)["checked"] == 2
    )
    assert len(calls) == 3
    assert window_calls


def test_owner_generation_requires_control_receipt_from_same_account():
    item = {
        "job": "00000000-0000-0000-0000-000000000001",
        "request": "first",
        "provider": "judge",
        "source": "sha256:" + "a" * 64,
        "generation": "gen-missing",
        "control_generation": "gen-known",
        "control_cost": 900,
    }
    requests = []

    class Http:
        def send(self, **kw):
            assert kw["method"] == "GET" and kw["body"] == b""
            assert kw["headers"] == {"authorization": "Bearer owner-test"}
            gen = kw["url"].split("id=")[1]
            requests.append(gen)
            if gen == "gen-known":
                cost = self.control
            else:
                cost = "0.0003"
            return broker.ProviderResponse(
                200, {}, json.dumps({"data": {"id": gen, "total_cost": cost}}).encode()
            )

    class Db:
        def rpc(self, function, params):
            assert function == "collection_reconcile_launch_judge_v1"
            assert params["p_cost"] == 300 and params["p_source"] == item["source"]
            return {"status": "reconciled"}

    http = Http()
    http.control = "0.01"
    assert rc.reconcile_owner(Db(), http, item, "owner-test")["status"] == "unresolved"
    assert requests == ["gen-known"]
    http.control = "0.0009"
    assert rc.reconcile_owner(Db(), http, item, "owner-test")["status"] == "settled"
    assert requests == ["gen-known", "gen-known", "gen-missing"]


def test_busy_sweep_pages_beyond_two_and_checkpoints_before_deadline(tmp_path):
    from types import SimpleNamespace

    rows = [dict(job=f"00000000-0000-0000-0000-{i:012}", request="generate-1", provider="openrouter")
            for i in range(9)]

    def page(name, args):
        assert name == "collection_pending_billing_v1"
        return [r for r in rows if r["job"] > (args["p_after_job"] or "")][:2]

    consumed = []
    def read(row):
        consumed.append(row["job"])
        return {"status": "unresolved", "generation_lookup_http": 404}

    state = tmp_path / "billing.json"
    db = SimpleNamespace(rpc=page)
    run = lambda limit, deadline: rc.reconcile_pending(
        db, read, state, now=1000, max_calls=limit, deadline=deadline, monotonic=lambda: len(consumed))
    assert run(200, 3)["checked"] == 3
    assert json.loads(state.read_bytes())["cursor"] == [rows[2]["job"], "generate-1"]
    assert run(4, 100)["checked"] == 4
    assert run(200, 100)["checked"] == 2
    assert consumed == [r["job"] for r in rows]
    saved = json.loads(state.read_bytes())
    assert saved["next_sweep_at"] == 4600
    assert set(saved["windows"]) == {str(x) for x in rc.BILLING_AGES_SECONDS}
    assert run(200, 100)["checked"] == 0


@pytest.mark.parametrize("enabled", (True, False))
def test_billing_command_loads_only_the_enabled_vault_caller(tmp_path, monkeypatch, enabled):
    import os
    from lab_arena import collection_intake

    monkeypatch.setattr(os, "environ", os.environ.copy())
    token = "test-billing-caller"
    for name in ("LAB_ARENA_STANDING_VAULT", "LEAD_ORDER_VAULT_CALLER_TOKEN", "OTHER_PRIVATE_SETTING"):
        monkeypatch.delenv(name, raising=False)
    for key in ("LAB_ARENA_SUPABASE_URL", "LAB_ARENA_SERVICE_KEY", "LAB_ARENA_CREDENTIAL_KMS_KEY_ID"):
        monkeypatch.setenv(key, "test-placeholder")
    config = tmp_path / "gateway.env"
    config.write_text(f"LAB_ARENA_STANDING_VAULT={int(enabled)}\nLEAD_ORDER_VAULT_CALLER_TOKEN={token}\nOTHER_PRIVATE_SETTING=ignore\n")
    monkeypatch.setattr(collection_intake, "live_finney_arena", lambda: True)
    monkeypatch.setattr(rc.store, "PostgrestTransport", lambda *a, **kw: None)
    monkeypatch.setattr(rc, "CredentialManager", lambda **kw: None)

    def check(db, vault, http, job, request):
        assert os.environ.get("LEAD_ORDER_VAULT_CALLER_TOKEN") == (token if enabled else None)
        assert "OTHER_PRIVATE_SETTING" not in os.environ
        return {"status": "settled"}

    monkeypatch.setattr(rc, "reconcile", check)
    assert rc.main(["--environment-file", str(config), "--job", "00000000-0000-0000-0000-000000000001",
                    "--request", "generate-5"]) == 0


def test_missing_sealed_caller_preserves_bill_and_other_funders_progress(tmp_path, monkeypatch):
    from lab_arena import collection_vault
    from types import SimpleNamespace

    first = "00000000-0000-0000-0000-000000000001"
    second = "00000000-0000-0000-0000-000000000002"
    calls = [dict(job=j, request="generate-5", provider="openrouter") for j in (first, second)]
    visited = []

    def rpc(name, args):
        if name == "collection_pending_billing_v1":
            return [r for r in calls if r["job"] > (args["p_after_job"] or "")]
        if name == "collection_billing_subject_v1":
            visited.append(args["p_job"])
            if args["p_job"] == second:
                return {"cost_microusd": 22}
            return dict(cost_microusd=None, generation="gen-pending",
                        credential={"provider": "openrouter", "ciphertext_b64": "lov1.test-envelope"})
        if name == "collection_pending_billing_window_v1":
            return []
        assert name == "collection_vault_billing_receipt_v1"
        return {"document": {"generation_id": "gen-pending"}}

    db = SimpleNamespace(rpc=rpc)
    collection_vault.client.cache_clear()
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "1")
    monkeypatch.delenv("LEAD_ORDER_VAULT_CALLER_TOKEN", raising=False)

    def lookup(row):
        return rc.reconcile(db, None, None, row["job"], row["request"])

    result = rc.reconcile_pending(db, lookup, tmp_path / "billing.json", now=1000, max_calls=4)
    assert visited == [first, second]
    assert [r["status"] for r in result["outcomes"]] == ["unresolved", "settled"]
    assert result["outcomes"][0]["reason"] == "standing_vault_unavailable"
    saved = json.loads((tmp_path / "billing.json").read_bytes())
    assert saved["next_sweep_at"] == 4600
    assert set(saved["windows"]) == {str(x) for x in rc.BILLING_AGES_SECONDS}


def test_window_lookup_is_bounded_and_resumes_from_saved_cursor(tmp_path):
    from types import SimpleNamespace

    rows = [
        dict(job=f"00000000-0000-0000-0000-{i:012}", request="r", provider="openrouter",
             created_unix=1000)
        for i in (1, 2)
    ]
    calls = []

    def rpc(name, args):
        if name == "collection_pending_billing_v1":
            return []
        assert name == "collection_pending_billing_window_v1"
        calls.append(dict(args))
        assert args["p_since"] == 1000 and args["p_until"] == 1001
        return [r for r in rows if args["p_after_job"] is None or r["job"] > args["p_after_job"]]

    visited = []

    def unresolved(item):
        visited.append(item["job"])
        return {"status": "unresolved", "reason": "no_exact_cost"}

    state = tmp_path / "billing.json"
    db = SimpleNamespace(rpc=rpc)
    rc.reconcile_pending(db, unresolved, state, now=1000, max_calls=1)
    first = rc.reconcile_pending(db, unresolved, state, now=1301, max_calls=1)
    saved = json.loads(state.read_bytes())
    assert first["outcomes"][0]["age_window_seconds"] == 300
    assert saved["windows"]["300"]["active"]["cursor"] == [rows[0]["job"], "r"]
    second = rc.reconcile_pending(db, unresolved, state, now=1302, max_calls=1)
    saved = json.loads(state.read_bytes())
    assert second["checked"] == 1
    assert saved["windows"]["300"]["active"] is None
    assert saved["windows"]["300"]["covered_until"] == 1301
    assert visited == [r["job"] for r in rows]
    assert calls[0]["p_after_job"] is None
    assert calls[1]["p_after_job"] == rows[0]["job"]


def test_window_rpc_rollout_failure_keeps_regular_sweep_and_checkpoint(tmp_path):
    from types import SimpleNamespace

    def rpc(name, args):
        if name == "collection_pending_billing_v1":
            return []
        raise rc.store.ArenaStoreError("window rpc unavailable")

    state = tmp_path / "billing.json"
    db = SimpleNamespace(rpc=rpc)
    rc.reconcile_pending(db, lambda _: {"status": "settled"}, state, now=1000)
    saved_before = json.loads(state.read_bytes())
    result = rc.reconcile_pending(db, lambda _: {"status": "settled"}, state, now=1301)
    saved_after = json.loads(state.read_bytes())
    assert result["fast_windows"] == "unavailable"
    assert saved_after["windows"]["300"]["active"] == saved_before["windows"]["300"]["active"]


def test_pending_watcher_lock_is_singleton(tmp_path):
    state = tmp_path / "nested" / "billing.json"
    with rc._pending_lock(state) as first:
        assert first
        assert state.parent.is_dir()
        with rc._pending_lock(state) as second:
            assert not second


def test_rotating_windows_advance_later_age_despite_five_minute_backlog(tmp_path):
    from types import SimpleNamespace

    rows = [
        dict(job=f"00000000-0000-0000-0000-{i:012}", request="r", provider="openrouter",
             created_unix=1000)
        for i in range(1, 7)
    ]
    window_calls = []

    def rpc(name, args):
        if name == "collection_pending_billing_v1":
            return []
        assert name == "collection_pending_billing_window_v1"
        delay = 300 if args["p_until"] == 4700 else 1800
        window_calls.append((delay, args["p_after_job"]))
        return [r for r in rows if r["job"] > (args["p_after_job"] or "")][:2]

    db = SimpleNamespace(rpc=rpc)
    state = tmp_path / "billing.json"
    read = lambda _: {"status": "unresolved", "reason": "no_exact_cost"}
    rc.reconcile_pending(db, read, state, now=1000, max_calls=4)
    rc.reconcile_pending(db, read, state, now=5000, max_calls=3)
    # A 5m page is still pending, but the 30m stage gets its page before the
    # 5m backlog is drained. The next invocation rotates again from 2h/24h.
    assert [delay for delay, _ in window_calls[:2]] == [300, 1800]
    saved = json.loads(state.read_bytes())
    assert saved["windows"]["300"]["active"]["cursor"] == [rows[1]["job"], "r"]
    assert saved["windows"]["1800"]["active"]["cursor"] == [rows[1]["job"], "r"]


def test_deadline_before_first_row_does_not_start_hourly_cooldown(tmp_path):
    from types import SimpleNamespace

    row = dict(job="00000000-0000-0000-0000-000000000001", request="r", provider="openrouter")
    calls = []

    def rpc(name, args):
        assert name == "collection_pending_billing_v1"
        calls.append(args)
        return [row]

    state = tmp_path / "billing.json"
    db = SimpleNamespace(rpc=rpc)
    first = rc.reconcile_pending(db, lambda _: {"status": "settled"}, state, now=1000,
                                 max_calls=1, deadline=1, monotonic=lambda: 1)
    saved = json.loads(state.read_bytes())
    assert first["checked"] == 0
    assert "next_sweep_at" not in saved and "cursor" not in saved
    second = rc.reconcile_pending(db, lambda _: {"status": "settled"}, state, now=1001,
                                  max_calls=1, monotonic=lambda: 0)
    assert second["checked"] == 1
    assert "next_sweep_at" in json.loads(state.read_bytes())


def test_hourly_unresolved_items_older_than_a_day_are_escalated(tmp_path):
    from types import SimpleNamespace

    row = dict(job="00000000-0000-0000-0000-000000000001", request="r", provider="openrouter",
               created_unix=1000)
    db = SimpleNamespace(rpc=lambda name, args: [row] if name == "collection_pending_billing_v1" else [])
    result = rc.reconcile_pending(db, lambda _: {"status": "unresolved", "reason": "no_exact_cost"},
                                  tmp_path / "billing.json", now=87400, max_calls=1)
    assert result["escalated_persistent_unresolved"] == 1


def test_lookup_status_does_not_replace_original_inference_status():
    for original in (403, 404, 429, 502):
        result = rc._lookup_outcome(
            lambda _: dict(status="unresolved", generation_lookup_http=404, original_http_status=original),
            {"provider": "openrouter"},
        )
        assert result["original_http_status"] == original
        assert result["generation_lookup_http"] == 404


def test_conflicting_bills_do_not_clear_pending_generation():
    from types import SimpleNamespace

    for payload in (b'{"data":{"id":"g","total_cost":0.1,"total_cost":0}}',
                    b'{"data":{"id":"g","total_cost":0.1,"usage":0}}',
                    b'{"data":{"id":"other","total_cost":0}}'):
        http = SimpleNamespace(send=lambda **kw: SimpleNamespace(status=200, body=payload))
        cost, result = rc.exact_generation(http, "fake", "g")
        assert cost is None and result["status"] == "unresolved"


@pytest.mark.parametrize("seconds_per_call", [1, 12])
def test_live_deadline_cannot_spend_a_whole_tick_on_history(tmp_path, seconds_per_call):
    from types import SimpleNamespace

    # Two RPCs can see the same unresolved receipt. The full sweep still has
    # hundreds of pages when the 5-minute bill is due.
    older = [dict(job=f"j{i:04}", request="r", provider="openrouter", created_unix=1)
             for i in range(300)]
    new = dict(job="j0010", request="r", provider="openrouter", created_unix=1000)
    older[10] = new
    path = tmp_path / "cursor.json"
    path.write_text(json.dumps({"cursor": ["j0000", "r"], "windows": {
        str(age): {"active": None, "covered_until": 1000 + age}
        for age in rc.BILLING_AGES_SECONDS}}))
    calls = []

    def page(name, args):
        if name == "collection_pending_billing_window_v1":
            assert args["p_since"] == 1000 and args["p_until"] == 1001
            return [new]
        assert name == "collection_pending_billing_v1"
        return [r for r in older if r["job"] > args["p_after_job"]][:2]

    def lookup(item):
        calls.append(item["job"])
        return {"status": "unresolved", "generation_lookup_http": 404}

    result = rc.reconcile_pending(SimpleNamespace(rpc=page), lookup, path, now=1301,
                                  max_calls=200, deadline=24, monotonic=lambda: len(calls)*seconds_per_call)
    state = json.loads(path.read_text())
    assert calls[0] == "j0001" and "j0010" in calls
    assert len(set(calls)) == len(calls) == result["checked"] == 24 // seconds_per_call
    assert state["windows"]["300"] == {"active": None, "covered_until": 1301}
    assert state["cursor"] == [max(x for x in calls if x != "j0010"), "r"]
    assert "next_sweep_at" not in state
    assert [x.get("age_window_seconds") for x in result["outcomes"]].count(300) == 1


def test_busy_hourly_pass_continues_if_interleaved_window_is_unavailable(tmp_path):
    from types import SimpleNamespace

    rows = [dict(job=j, request="r", provider="openrouter") for j in ("a", "b", "c", "d")]
    state = tmp_path / "cursor.json"
    state.write_text(json.dumps({"cursor": ["a", "r"], "windows": {
        "300": {"active": None, "covered_until": 1300}}}))
    calls = []

    def page(name, args):
        if name == "collection_pending_billing_window_v1":
            calls.append("unavailable")
            raise rc.store.ArenaStoreError("unavailable")
        return [row for row in rows if row["job"] > args["p_after_job"]][:2]

    def read(row):
        calls.append(row["job"])
        return {"status": "unresolved"}

    result = rc.reconcile_pending(SimpleNamespace(rpc=page), read, state, now=1301,
                                  max_calls=200, deadline=24, monotonic=lambda: 0)
    assert calls == ["b", "unavailable", "c", "d"]
    assert result["fast_windows"] == "unavailable" and result["checked"] == 3
    saved = json.loads(state.read_bytes())
    assert "cursor" not in saved and saved["next_sweep_at"] == 4901
    assert saved["windows"]["300"]["covered_until"] == 1300
