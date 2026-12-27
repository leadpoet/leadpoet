import json
from scripts.collection_participation_watch import notices, save, worker_snapshot


def test_idle_sampling_and_chain_head_updates_do_not_repeat_notifications(tmp_path):
    snapshot = {"edge": {}, "worker": {"result": "success", "timer_enabled_active": True,
                           "worker": "inactive", "recent_arms": {"comparison": "idle", "correction": "idle"},
                           "unit_failed_recently": False},
                "collection": {}, "weights": {"signed_state": True, "block": 1, "champion_ppb": 325000000}}
    def latest():
        return json.loads((tmp_path / "status.json").read_text())["event"]
    save(tmp_path, snapshot)
    before = latest()
    snapshot["weights"]["block"] += 1
    save(tmp_path, snapshot)
    assert latest() == before
    snapshot["collection"]["billing"] = [{"mode": "pilot", "arm": "correction", "funded_runs": 1, "unresolved": 0}]
    save(tmp_path, snapshot)
    event = latest()
    assert event["number"] == before["number"] + 1
    assert event["changes"] == {"pilot correction first billed execution": True}
    del snapshot["collection"]
    save(tmp_path, snapshot)
    assert latest()["changes"] == {"collection read unavailable": 1}
    save(tmp_path, snapshot)
    assert latest()["number"] == event["number"] + 1


def test_recent_failed_unit_still_actionable_after_idle_success(monkeypatch):
    def read(command, **kwargs):
        if command[0] == "journalctl":
            entries = [{"UNIT_RESULT": "exit-code", "MESSAGE": "Failed"},
                       {"MESSAGE": json.dumps({"status": "correction_held", "reason": "private details"})},
                       {"MESSAGE": json.dumps({"batch": "aa", "status": "idle"})}]
            return "\n".join(json.dumps(e) for e in entries)
        if command[2].endswith(".timer"):
            return "UnitFileState=enabled\nActiveState=active"
        return "Result=success\nActiveState=inactive"
    monkeypatch.setattr("subprocess.check_output", read)
    observed = worker_snapshot()
    signals = notices({"worker": observed, "weights": {"signed_state": False}, "collection": {}})
    assert signals["inspect pilot unit and timer"]
    assert signals["inspect correction admission hold"]
    assert signals["current signed state pending; inspect validator publication"]
    assert "private details" not in str(observed)


def test_desktop_retries_failed_delivery_and_only_notifies_on_change(tmp_path):
    import pytest
    from scripts.collection_watch_desktop import deliver

    calls = []
    snapshot = {"event": {"number": 1, "changes": {}}}
    def unavailable():
        raise OSError("no readback")
    def send_failure(_):
        raise OSError("not delivered")
    with pytest.raises(OSError):
        deliver(tmp_path, lambda: snapshot, send_failure)
    assert not (tmp_path / "latest.json").exists()
    for result in (lambda: snapshot, lambda: snapshot, unavailable, unavailable, lambda: snapshot):
        deliver(tmp_path, result, calls.append)
    assert len(calls) == 3
    assert "unavailable" in calls[1]
    assert "restored" in calls[2]


def test_zero_champion_share_requires_collection_job_basis_and_all_three_vectors():
    weights = {"epoch": 100, "signed_state": True, "basis_schema": "legacy",
               "champion_ppb": 0, "quoted_jobs_match": True, "unweighted_funders": 0,
               "validators": {"primary": "matches", "rizzo": "matches", "yuma": "matches"}}
    data = {"collection": {"first_epoch": 100}, "weights": weights}
    verified = "post-cutover collection basis and zero champion component verified on all three validators"
    assert not notices(data).get(verified)
    weights["basis_schema"] = "leadpoet.collection.fixed_run_quotes.v1"
    assert notices(data)[verified]
    weights["validators"]["rizzo"] = "differs"
    assert notices(data)["inspect post-cutover reward evidence"] and not notices(data).get(verified)


def test_edge_counts_only_allowlisted_new_complete_responses_and_detects_rotation(tmp_path):
    from scripts.collection_participation_watch import edge_snapshot
    path = tmp_path / "arena-edge-slot0.log"
    path.write_bytes(b'old POST /arena/v1/collection/register HTTP/1.1" 400\n')
    prior = edge_snapshot(tmp_path, {})
    assert prior["http"] == {}
    with path.open("ab") as f:
        f.write(b'private-peer "GET /arena/v1/collection/terms?private-value HTTP/1.1" 200 OK\n')
        f.write(b'"POST /arena/v1/collection/register HTTP/1.1"')
    first = edge_snapshot(tmp_path, prior)
    assert first["http"] == {"GET terms 200": 1}
    with path.open("ab") as f:
        f.write(b' 400 bad\n"PUT /arena/v1/collection/terms HTTP/1.1" 501\n')
    second = edge_snapshot(tmp_path, first)
    assert second["http"] == {"GET terms 200": 1, "POST register 400": 1}
    assert edge_snapshot(tmp_path, second) == second and "private" not in str(second)
    path.rename(tmp_path / "old")
    path.write_bytes(b'"POST /arena/v1/collection/register HTTP/1.1" 200 OK\n')
    third = edge_snapshot(tmp_path, second)
    assert third["windows_with_gap"] == 1 and third["http"]["POST register 200"] == 1


def test_edge_same_inode_regrowth_surfaces_one_gap_without_storing_requests(tmp_path):
    from scripts.collection_participation_watch import edge_snapshot

    path = tmp_path / "arena-edge-slot0.log"
    path.touch()
    baseline = edge_snapshot(tmp_path, {})
    path.write_bytes(b'private "GET /arena/v1/collection/terms HTTP/1.1" 200 OK\n')
    first = edge_snapshot(tmp_path, baseline)
    assert "private" not in str(first)
    path.write_bytes(b'"POST /arena/v1/collection/register HTTP/1.1" 503 failed\n' + b"x" * 100 + b"\n")
    second = edge_snapshot(tmp_path, first)
    assert second["http"] == {"GET terms 200": 1, "POST register 503": 1}
    assert second["windows_with_gap"] == 1
    assert edge_snapshot(tmp_path, second) == second
    save(tmp_path, {"edge": first})
    save(tmp_path, {"edge": second})
    event = json.loads((tmp_path / "status.json").read_text())["event"]
    assert event["changes"]["public request log windows with gaps"] == 1
    save(tmp_path, {"edge": second})
    assert json.loads((tmp_path / "status.json").read_text())["event"] == event


def test_edge_fingerprint_read_stays_bounded_with_invalid_state(tmp_path):
    import pytest
    from scripts.collection_participation_watch import edge_snapshot

    path = tmp_path / "arena-edge-slot0.log"
    path.write_bytes(b"x" * 8200)
    prior = edge_snapshot(tmp_path, {})
    prior["cursors"][path.name].extend([8192, "untrusted"])
    with pytest.raises(ValueError, match="invalid edge cursor"):
        edge_snapshot(tmp_path, prior)


def test_edge_preserves_one_absent_log_cursor_and_accepts_old_cursors(tmp_path):
    from scripts.collection_participation_watch import edge_snapshot

    path = tmp_path / "arena-edge-slot0.log"
    path.touch()
    (tmp_path / "arena-edge-slot1.log").touch()
    prior = edge_snapshot(tmp_path, {})
    prior["cursors"][path.name] = [path.stat().st_ino, 0]
    away = path.rename(tmp_path / "away")
    partial = edge_snapshot(tmp_path, prior)
    assert notices({"edge": partial})["public request log temporarily unavailable"] == 1
    away.write_bytes(b'"POST /arena/v1/collection/register HTTP/1.1" 429 retry\n')
    away.rename(path)
    restored = edge_snapshot(tmp_path, partial)
    assert restored["http"] == {"POST register 429": 1}
    assert "public request log temporarily unavailable" not in notices({"edge": restored})


def test_readback_uses_the_private_rpc_through_normal_scoped_transport():
    import httpx
    from lab_arena.store import PostgrestTransport

    def respond(request):
        assert request.method == "POST"
        assert request.url.path == "/rest/v1/rpc/collection_participation_v1"
        assert json.loads(request.content) == {}
        return httpx.Response(200, json={"enrollments": []})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        db = PostgrestTransport("https://arena.example", service_key="sb_secret_test", http_client=client)
        assert db.rpc("collection_participation_v1", {}) == {"enrollments": []}


def test_retirement_before_paid_collection_requires_the_actual_burn_vectors(tmp_path):
    weights = {"epoch": 99, "weight_start_epoch": 100, "signed_state": True,
               "basis_schema": "leadpoet.collection.fixed_run_quotes.v1",
               "champion_ppb": 0, "quoted_jobs_match": True, "unweighted_funders": 0,
               "signed_burn_only": True, "validators": dict.fromkeys(("primary", "rizzo", "yuma"), "matches")}
    data = {"weights": weights, "collection": {"first_epoch": None}}
    proved = "retired champion weights verified at the designated burn hotkey on all three validators"
    inspect = "inspect burn-only retirement weights"
    assert not notices(data).get(proved)
    weights["epoch"] = 100
    assert notices(data).get(proved)
    save(tmp_path, data)
    first = json.loads((tmp_path / "status.json").read_text())["event"]
    weights["epoch"] = 101
    save(tmp_path, data)
    assert json.loads((tmp_path / "status.json").read_text())["event"] == first
    for field, wrong in (("signed_burn_only", False), ("basis_schema", "legacy"),
                         ("champion_ppb", 325000000), ("quoted_jobs_match", False)):
        altered = dict(weights, **{field: wrong})
        signals = notices(dict(data, weights=altered))
        assert signals.get(inspect) and not signals.get(proved)
    weights["validators"]["rizzo"] = "differs"
    assert notices(data).get(inspect) and not notices(data).get(proved)
    weights["validators"]["rizzo"] = "matches"
    data["collection"]["first_epoch"] = 102
    assert notices(data).get(proved)
    weights["epoch"] = 102
    weights["signed_burn_only"] = False
    signals = notices(data)
    assert signals["post-cutover collection basis and zero champion component verified on all three validators"]
    assert not signals.get(proved) and not signals.get(inspect)


def test_validator_snapshot_authenticates_original_burn_hotkey(monkeypatch):
    from hashlib import sha256
    from types import SimpleNamespace
    from lab_arena import chain, signing, store, weight_state, local_weight_signer
    from leadpoet_canonical import chain_source_v2, arena_weights
    from scripts.collection_participation_watch import VALIDATORS, validator_snapshot

    signer = signing.LocalSigner.generate()
    hotkeys = list(VALIDATORS.values())
    epoch = 100

    def signed(epoch_id, burn):
        return weight_state.build_accepted_weight_state(
            signer, network="finney", netuid=71, genesis_hash="1" * 64, epoch=epoch_id,
            valid_from_block=1000, valid_until_block=1359, burn_hotkey=burn,
            reward_basis={"schema_version": arena_weights.COLLECTION_BASIS_SCHEMA,
                          "source_epoch": epoch_id - 1, "job_count": 0,
                          "job_set_sha256": sha256(b"").hexdigest(), "quotes_microusd": {}, "valuation": None},
            slot_eligibility=None, issued_at="2026-11-25T00:00:00Z")

    states = {epoch: signed(epoch, hotkeys[0]), epoch-1: signed(epoch-1, hotkeys[0])}
    db = SimpleNamespace(rpc=lambda name, params: {k: v for k, v in states[epoch]["reward_basis"].items()
                                                   if k != "valuation"})
    snapshot = SimpleNamespace(current_block=1002, last_epoch_block=1000, block_hash="0x" + "b" * 64, network_genesis_hash="0x" + "1" * 64,
                               settlement_epoch_id=lambda _: epoch)
    def reply(method, **kwargs):
        if method == "chain_getFinalizedHead":
            return snapshot.block_hash
        if method == "state_call":
            return {"netuid": 71, "block": 1002, "hotkeys": hotkeys}
        return [(0, 65535)]
    rpc = SimpleNamespace(call=reply, close=lambda: None)
    monkeypatch.setattr(chain, "connect_substrate", lambda _:None)
    monkeypatch.setattr(chain, "ArenaChain", lambda *_:SimpleNamespace(close=lambda:None))
    monkeypatch.setattr(chain, "finalized_epoch_snapshot", lambda _:snapshot)
    monkeypatch.setattr(chain, "load_arena_cutover", lambda _:None)
    monkeypatch.setattr(local_weight_signer, "HttpsJsonRpcTransport", lambda *a, **k:rpc)
    monkeypatch.setattr("lab_arena.collection_distributions.decode_selective_metagraph_result", lambda x:x)
    monkeypatch.setattr("lab_arena.collection_distributions.decode_weights_storage", lambda x:x)
    monkeypatch.setattr(signing, "KmsSigner", lambda *a, **k:signer)
    monkeypatch.setattr(store, "ArenaStore", lambda _:SimpleNamespace(collection_reward_start_epoch=lambda:epoch,
                        get_weight_state=lambda network, netuid, idx:{"state_doc":states[idx]}))
    env = {"LAB_ARENA_CHAIN_ENDPOINT": "wss://example.invalid", "LAB_ARENA_SIGNING_KEY_ID": "fixture"}
    healthy = validator_snapshot(env, db)
    assert healthy["signed_burn_only"] and healthy["quoted_jobs_match"]
    assert healthy["weight_start_epoch"] == epoch and set(healthy["validators"].values()) == {"matches"}
    states[epoch-1] = signed(epoch-1, hotkeys[1])
    assert not validator_snapshot(env, db)["signed_burn_only"]


def test_desktop_keeps_failed_attempts_private_and_reports_work_after_recovery(tmp_path):
    import subprocess
    from scripts.collection_watch_desktop import deliver

    def snapshot(number, enrollments, billed):
        return {"event": {"number": number, "changes": {"current epoch": number}}, "collection": {
            "enrollments": [{"registrations": enrollments}], "billing": [{"funded_runs": billed}]}}

    def disconnected():
        raise subprocess.CalledProcessError(255, ['aws'], stderr='Could not connect to the endpoint URL: private-detail')

    sent = []
    first = snapshot(8, 1, 2)
    deliver(tmp_path, lambda: first, sent.append)
    deliver(tmp_path, disconnected, sent.append)
    deliver(tmp_path, disconnected, sent.append)
    record = json.loads((tmp_path / 'latest.json').read_text())
    assert record['delivery'] == 'offline' and record['snapshot'] == first
    assert record['readback_failure']['attempts'] == 2
    assert record['readback_failure']['reason'] == 'operator_connection_unavailable'
    assert record['readback_failure']['checked_at']
    assert 'private-detail' not in str((record, sent)) and len(sent) == 2
    deliver(tmp_path, lambda: snapshot(12, 2, 3), sent.append)
    assert len(sent) == 3 and 'restored' in sent[-1] and '1 new enrollment' in sent[-1] and '1 newly billed run' in sent[-1]
    assert 'readback_failure' not in json.loads((tmp_path / 'latest.json').read_text())


def test_desktop_retries_poll_timeout_using_the_same_read_command(monkeypatch):
    from datetime import datetime, timezone
    from types import SimpleNamespace
    import subprocess
    from scripts import collection_watch_desktop as watcher

    data = {'observed_at': datetime.now(timezone.utc).isoformat()}
    calls = []
    def check_output(args, **kwargs):
        calls.append('submit'); return 'example-read-command'
    def run(args, **kwargs):
        assert args[args.index('--command-id') + 1] == 'example-read-command'
        calls.append('poll')
        if calls.count('poll') == 1:
            raise subprocess.TimeoutExpired(args, 20)
        return SimpleNamespace(returncode=0, stdout=json.dumps({'Status':'Success','StandardOutputContent':json.dumps(data)}))
    monkeypatch.setattr(watcher.subprocess, 'check_output', check_output)
    monkeypatch.setattr(watcher.subprocess, 'run', run)
    monkeypatch.setattr(watcher.time, 'sleep', lambda _:None)
    assert watcher.fetch() == data and calls == ['submit','poll','poll']


def test_desktop_retries_a_disconnected_submit_and_preserves_credential_errors(monkeypatch):
    from datetime import datetime, timezone
    from types import SimpleNamespace
    import subprocess
    import pytest
    from scripts import collection_watch_desktop as watcher

    data = {'observed_at': datetime.now(timezone.utc).isoformat()}
    attempts = []
    def submit(*args, **kwargs):
        attempts.append(True)
        if len(attempts) == 1:
            raise subprocess.CalledProcessError(255, 'aws', stderr='Could not connect to the endpoint URL: hidden')
        return 'one-accepted-command'
    monkeypatch.setattr(watcher.subprocess, 'check_output', submit)
    monkeypatch.setattr(watcher.time, 'sleep', lambda _: None)
    monkeypatch.setattr(watcher.subprocess, 'run', lambda *a, **kw: SimpleNamespace(
        returncode=0, stdout=json.dumps({'Status': 'Success', 'StandardOutputContent': json.dumps(data)})))
    assert watcher.fetch() == data and len(attempts) == 2
    monkeypatch.setattr(watcher.subprocess, 'run', lambda *a, **kw: SimpleNamespace(
        returncode=254, stderr='An error occurred (AccessDeniedException): hidden'))
    with pytest.raises(subprocess.CalledProcessError) as refused:
        watcher.fetch()
    assert watcher.failure_reason(refused.value) == 'operator_access_denied' and len(attempts) == 3


def test_current_commit_on_prior_vector_is_pending_without_claiming_payment():
    weights = {
        "epoch": 101, "weight_start_epoch": 100, "signed_state": True,
        "basis_schema": "leadpoet.collection.fixed_run_quotes.v1",
        "quoted_jobs_match": True, "unweighted_funders": 0, "champion_ppb": 0,
        "validators": {"primary": "pending_reveal", "rizzo": "matches", "yuma": "pending_reveal"},
    }
    data = {"collection": {"first_epoch": 100}, "weights": weights}
    observed = notices(data)
    assert observed.get("validator commitments pending reveal")
    assert not observed.get("inspect post-cutover reward evidence")
    assert not any("verified on all three validators" in key for key in observed)
    weights["validators"]["primary"] = "differs"
    assert notices(data)["primary finalized vector differs"]
    assert notices(data)["inspect post-cutover reward evidence"]
    weights["validators"]["primary"] = "pending_reveal"
    weights["quoted_jobs_match"] = False
    assert notices(data)["inspect post-cutover reward evidence"]


def test_worker_reports_real_standing_claims_and_idle_polls(monkeypatch):
    def read(command, **kwargs):
        if command[0] == "journalctl":
            assert "leadpoet-collection-shard@*.service" in command
            rows = [{"batch": "pool-"+"a"*64, "job": "ordinary", "status": "accepted"},
                    {"batch": "pool-"+"b"*64, "status": "idle"}]
            return "\n".join(json.dumps({"MESSAGE":json.dumps(row)}) for row in rows)
        return "UnitFileState=enabled\nActiveState=active" if command[2].endswith(".timer") else "Result=success\nActiveState=inactive"
    monkeypatch.setattr("subprocess.check_output", read)
    result = worker_snapshot()
    assert result["recent_arms"] == {"pool":"idle"}
    assert "no queue readback in 20 minutes" not in notices({"worker":result})


def test_pending_reveal_needs_registered_recipient_signed_prior_vector_and_unique_live_commit(monkeypatch):
    from types import SimpleNamespace
    import pytest
    from lab_arena import collection_distributions, signing, weight_state
    from leadpoet_canonical import arena_weights, chain_source_v2
    from hashlib import sha256
    from scripts.collection_participation_watch import VALIDATORS, pending_reveals

    signer = signing.LocalSigner.generate()
    keys = list(VALIDATORS.values())

    def state(epoch, start, burn):
        return weight_state.build_accepted_weight_state(
            signer, network="finney", netuid=71, genesis_hash="1" * 64, epoch=epoch,
            valid_from_block=start, valid_until_block=start+359, burn_hotkey=burn,
            reward_basis={"schema_version": arena_weights.COLLECTION_BASIS_SCHEMA, "source_epoch": epoch-1,
                          "job_count": 0, "job_set_sha256": sha256(b"").hexdigest(), "quotes_microusd": {},
                          "valuation": None}, slot_eligibility=None, issued_at="2026-11-25T00:00:00Z")

    previous, current = state(100, 1000, keys[0]), state(101, 1360, keys[0])
    old_hash = arena_weights.derive_arena_weights(previous, keys)["weights_hash"]
    matches = dict.fromkeys(VALIDATORS, "differs")
    meta = SimpleNamespace(current_block=1400, block_hash="block")
    db = SimpleNamespace(get_weight_state=lambda *_: {"state_doc": previous})
    cut = SimpleNamespace(subnet_epoch_index=lambda _: 100)
    queue = [{"submitted_at": 1368, "hotkey_public_key": (bytes([i])*32).hex()} for i in range(len(keys))]
    monkeypatch.setattr(chain_source_v2, "ss58_encode_account_id", lambda value: keys[value[0]])
    monkeypatch.setattr(chain_source_v2, "decode_timelocked_weight_commits", lambda data: data)
    rpc = SimpleNamespace(call=lambda method, **kw: queue if method=="state_getStorage" else "parent")
    monkeypatch.setattr(collection_distributions, "registry_at", lambda *a: keys)

    def vectors(_, block, registry, epoch, expected, validators):
        assert epoch == 100 and expected == old_hash and block == meta.block_hash
        return {"primary":"matches", "rizzo":"matches", "yuma":"differs"}

    monkeypatch.setattr(collection_distributions, "validator_vectors", vectors)
    def sample(registry=None):
        return pending_reveals(rpc, db, signer, cut, meta, current, registry or keys, matches)

    assert sample() == {"primary":"pending_reveal", "rizzo":"pending_reveal", "yuma":"differs"}
    queue.append(queue[0])
    queue[1]["submitted_at"] = 1359
    assert sample() == matches
    queue.pop()
    assert sample(registry=list(reversed(keys))) == matches
    previous["burn_hotkey"] = keys[2]
    with pytest.raises(ValueError):
        sample()


def test_monitor_uses_an_exact_block_finalized_by_both_sources(monkeypatch):
    from types import SimpleNamespace
    import pytest
    from lab_arena import chain
    from Leadpoet.utils import subnet_epoch
    from scripts import collection_participation_watch as watch

    live_hash, older_hash, other_hash = ("0x" + s * 64 for s in ("1", "2", "3"))
    live = SimpleNamespace(current_block=120, block_hash=live_hash)
    earlier = SimpleNamespace(current_block=99, block_hash=older_hash)
    reader = SimpleNamespace(epoch_subtensor=lambda: "live", finalized_block_hash=lambda n: older_hash if n == 99 else live_hash)
    monkeypatch.setattr(chain, "finalized_epoch_snapshot", lambda r: live)
    # The live node can attest this old header even after it prunes the scheduler state.
    archive_reader = SimpleNamespace(epoch_subtensor=lambda: "archive", close=lambda: None)
    archive_connections = []
    def connect(config):
        assert config.endpoint == subnet_epoch.OFFICIAL_BITTENSOR_ARCHIVE_ENDPOINT
        archive_connections.append(config.endpoint)
        return object()
    monkeypatch.setattr(chain, "connect_substrate", connect)
    monkeypatch.setattr(chain, "ArenaChain", lambda config, substrate: archive_reader)

    def exact(reader, *, netuid, block_hash):
        assert reader == "archive" and netuid == 71 and block_hash == older_hash
        return earlier
    monkeypatch.setattr(subnet_epoch, "read_subnet_epoch_snapshot", exact)

    def rpc(height, digest, live_at_height=live_hash):
        def call(*, method, params, request_id):
            if method == "chain_getFinalizedHead":
                return digest
            if method == "chain_getHeader":
                assert params == [digest]
                return {"number":hex(height)}
            assert method == "chain_getBlockHash" and params == [120]
            return live_at_height
        return SimpleNamespace(call=call)
    assert watch.shared_finalized_snapshot(reader, rpc(99, older_hash)) == (earlier, live, 99)
    assert watch.shared_finalized_snapshot(reader, rpc(120, live_hash)) == (live, live, 120)
    assert watch.shared_finalized_snapshot(reader, rpc(121, other_hash)) == (live, live, 121)
    for archive in (rpc(99, other_hash), rpc(120, other_hash), rpc(121, other_hash, other_hash)):
        with pytest.raises(ValueError, match="finalized hash"):
            watch.shared_finalized_snapshot(reader, archive)
    assert len(archive_connections) == 1
    earlier.block_hash = other_hash
    with pytest.raises(ValueError, match="different finalized block"):
        watch.shared_finalized_snapshot(reader, rpc(99, older_hash))


def test_export_and_case_map_read_the_same_signed_registry_as_workers(tmp_path, monkeypatch):
    import base64
    import json
    import os
    import sys
    import pytest
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from lab_arena import collection_programs as programs, store
    from scripts import collection_daily_case_map, collection_participation_watch

    key = Ed25519PrivateKey.generate()
    public = tmp_path / "public.pem"
    public.write_bytes(key.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo))
    # Evaluation-only fixture proves file/signature parity without granting a paid slot.
    entry = dict(programs.sandbox("P9"), family="P77", kind="evaluation", allowed_variants=["heldout"], aliases={"heldout": {}})
    entry["evidence"] = {"partition": {"split_sha256": entry["partition"]}}
    record = dict(entry, signature=base64.b64encode(key.sign(programs.judge._json(entry).encode())).decode())
    (tmp_path / "P77.json").write_text(json.dumps(record))
    (tmp_path / "P77.json").chmod(0o600)
    pin = "LAB_ARENA_COLLECTION_TRAINER_PUBLIC_KEY_FILE"
    registry = "LAB_ARENA_SANDBOX_REGISTRY"
    env = tmp_path / "gateway.env"
    env.write_text(f"{pin}={public}\n{registry}={tmp_path}\nLAB_ARENA_SUPABASE_URL=https://example.invalid\n"
                   "LAB_ARENA_SERVICE_KEY=test-value\nOPENROUTER_API_KEY=test-value\n")
    env.chmod(0o600)
    class Inspected(BaseException):
        pass
    def inspect(*args, **kwargs):
        assert programs.sandbox("P77") == entry
        assert "LAB_ARENA_SERVICE_KEY" not in os.environ and "OPENROUTER_API_KEY" not in os.environ
        raise Inspected()
    for cli, location in [(collection_participation_watch, "--state-directory"), (collection_daily_case_map, "--collection-root")]:
        with monkeypatch.context() as m:
            for name in (pin, registry, "LAB_ARENA_SERVICE_KEY", "OPENROUTER_API_KEY"):
                m.delenv(name, raising=False)
            m.setattr(sys, "argv", ["read", "--environment-file", str(env), location, str(tmp_path)])
            m.setattr(store, "PostgrestTransport", inspect)
            with pytest.raises(Inspected):
                cli.main()


def test_logging_grace_transition_and_forfeit_counts_are_visible_without_miner_data(tmp_path):
    from scripts.collection_participation_watch import save
    key = "logging_enforcement"
    before = {"enforcing": False, "enforce_from": "2026-12-03T20:00:00+00:00",
              "open_hotkeys": 0, "forfeited_jobs": 0, "forfeited_microusd": 0, "early_forfeits": 0}
    save(tmp_path, {key: before})
    def status():
        return json.loads((tmp_path / "status.json").read_text())
    assert status()["last_read"][key] == before
    after = {**before, "enforcing": True, "open_hotkeys": 1, "forfeited_jobs": 2, "forfeited_microusd": 123}
    save(tmp_path, {key: after})
    assert status()["signals"]["stored-prompt policy active"] is True
    assert status()["signals"]["collection jobs forfeited"] == 2
    save(tmp_path, {"read_errors": {key: "ArenaStoreError"}})
    assert status()["last_read"][key] == after
    assert status()["signals"]["logging_enforcement read unavailable"] == 1
    save(tmp_path, {key: {**before, "early_forfeits": 1}})
    assert status()["signals"]["inspect early collection forfeitures"] == 1



def test_incomplete_logging_status_cannot_report_an_empty_grace_period():
    from types import SimpleNamespace
    import pytest
    from scripts.collection_participation_watch import logging_policy_snapshot
    with pytest.raises(ValueError, match="invalid logging enforcement readback"):
        logging_policy_snapshot(SimpleNamespace(rpc=lambda *_: {"enforcing": False}))


def test_new_inspection_changes_event_after_an_intervening_good_settlement(tmp_path):
    from scripts import collection_participation_watch as watch

    def write(epoch, result, open_epochs):
        watch.save(tmp_path, {"settlement": {"through": epoch, "inspection_epochs": open_epochs,
                   "last_paid": {"quote_epoch":epoch, "distribution_epoch":epoch+1, "result":result}}})
        return json.loads((tmp_path/"status.json").read_text())["event"]

    first=write(63,"inspect",[63])
    assert first["changes"]["unreconciled paid collection distribution"] is True
    second=write(64,"collection_recipients_observed",[63])
    third=write(65,"inspect",[63,65])
    assert third["number"] > second["number"] and third["changes"]["collection quote epochs under review"]==2
    assert "unreconciled paid collection distribution" not in third["changes"]
    assert write(65,"inspect",[63,65])==third


def test_low_emission_use_over_three_finalized_epochs_raises_one_queue_alert(tmp_path):
    from scripts import collection_participation_watch as watch

    burn = "5Burn"
    receipts = tmp_path / "distributions"
    receipts.mkdir()

    def close(epoch, collection_u16):
        weights = {burn: 65535 - collection_u16, "5Miner": collection_u16} if collection_u16 else {burn: 65535}
        (receipts / f"{epoch}.json").write_text(json.dumps(
            {"epoch": epoch, "burn_hotkey": burn, "expected_weights_u16": weights}))

    def signals():
        watch.save(tmp_path, {"utilization": watch.utilization_snapshot(tmp_path)})
        return json.loads((tmp_path / "status.json").read_text())["signals"]

    alert = ("collection used under 25% of its 90% emission limit for 3 finalized epochs; fund only"
             " decision-changing work, never more repeats of the 200 V3 patterns; otherwise let it burn")
    close(100, 40000)  # ~68% of the limit
    close(101, 0)      # burn-only epoch: no collection work at all
    close(102, 3000)
    assert watch.utilization_snapshot(tmp_path) == {"epochs": {"100": 0.6782, "101": 0.0, "102": 0.0509}}
    assert alert not in signals()
    close(103, 3000)
    assert signals()[alert] is True
    event = json.loads((tmp_path / "status.json").read_text())["event"]
    assert event["changes"] == {alert: True}
    close(104, 1000)
    assert signals()[alert] is True
    assert json.loads((tmp_path / "status.json").read_text())["event"] == event
    close(105, 30000)
    assert alert not in signals()


def test_emission_use_without_closed_epochs_is_quiet(tmp_path):
    from scripts import collection_participation_watch as watch

    assert watch.utilization_snapshot(tmp_path) == {"epochs": {}}
    assert not any("emission limit" in key for key in watch.notices({"utilization": {"epochs": {}}}))


def test_approved_queue_reserve_warns_a_day_before_it_runs_out(tmp_path):
    from types import SimpleNamespace
    import pytest
    from scripts import collection_participation_watch as watch

    alert = ("approved queue windows cover under 24 hours of starts; fund only decision-changing work,"
             " never more repeats of the 200 V3 patterns; otherwise let it burn")

    def signals(runway=None, error=None):
        data = {"reserve": runway} if runway is not None else {"read_errors": {"reserve": error}}
        watch.save(tmp_path, data)
        return json.loads((tmp_path / "status.json").read_text())["signals"]

    # 100 starts in 30 minutes need 4,800 draws for a day.
    assert alert not in signals({"windows": 2, "draws": 4000, "ready": 800, "starts_30m": 100})
    assert signals({"windows": 2, "draws": 4000, "ready": 799, "starts_30m": 100})[alert] is True
    # An idle pool with approved windows left is not a reserve problem; none left is.
    assert alert not in signals({"windows": 1, "draws": 10, "ready": 0, "starts_30m": 0})
    assert signals({"windows": 0, "draws": 0, "ready": 9000, "starts_30m": 0})[alert] is True
    # A failed read keeps the last observation and says it is stale.
    stale = signals(error="ArenaStoreError")
    assert stale[alert] is True and stale["reserve read unavailable"] == 1
    assert alert not in watch.notices({})

    good = {"windows": 1, "draws": 2, "ready": 3, "starts_30m": 4}
    assert watch.reserve_snapshot(SimpleNamespace(rpc=lambda name, params: dict(good))) == {
        "windows": 1, "draws": 2, "unissued": 3, "starts_30m": 4}
    for bad in ({**good, "draws": -1}, {**good, "ready": "3"}, {"windows": 1}, [], None):
        with pytest.raises(ValueError, match="invalid auto-refill runway readback"):
            watch.reserve_snapshot(SimpleNamespace(rpc=lambda name, params, bad=bad: bad))


def test_one_funding_account_without_a_recently_checked_backup_warns_once(tmp_path):
    from types import SimpleNamespace
    import pytest
    from scripts import collection_participation_watch as watch

    def reading(starts=129871, top=None, unattributed=0, accounts=1, backups=0, minutes=None, room=None):
        return {"starts_24h": starts, "unattributed_24h": unattributed, "accounts_24h": accounts,
                "top_starts_24h": starts - unattributed if top is None else top,
                "backup_accounts": backups, "backup_verified_minutes": minutes, "backup_room_microusd": room}

    def warned(**values):
        payload = reading(**values)
        assert watch.funding_snapshot(SimpleNamespace(rpc=lambda name, params: dict(payload))) == payload
        return watch.FUNDING_ALERT in watch.notices({"funding": payload})

    assert warned()  # One account, no backup at all.
    assert warned(backups=1, minutes=10_000, room=25_000_000)  # The only backup was last checked a week ago.
    assert warned(backups=1, minutes=1441, room=25_000_000)
    assert not warned(backups=1, minutes=1440, room=25_000_000)
    # A fresh reading of too little money is not a backup. An empty account must not end the warning.
    assert warned(backups=1, minutes=1, room=0) and warned(backups=1, minutes=1, room=24_999_999)
    assert not warned(accounts=2, starts=1000, top=899)
    assert warned(accounts=2, starts=1000, top=900)
    # Starts without a known account are left out of the share.
    assert warned(accounts=2, starts=1000, top=450, unattributed=500)
    assert not warned(accounts=0, starts=1000, unattributed=1000)
    assert warned(starts=100) and not warned(starts=99)
    assert not warned(starts=0, accounts=0)

    def signals(**data):
        watch.save(tmp_path, data)
        return json.loads((tmp_path / "status.json").read_text())["signals"]

    assert signals(funding=reading())[watch.FUNDING_ALERT] is True
    # A failed read keeps the last observation and says it is stale.
    failed = signals(read_errors={"funding": "ArenaStoreError"})
    assert failed[watch.FUNDING_ALERT] is True and failed["funding read unavailable"] == 1
    cleared = signals(funding=reading(backups=1, minutes=3, room=25_000_000))
    assert watch.FUNDING_ALERT not in cleared and "funding read unavailable" not in cleared
    assert "enrollment checks its balance" in watch.FUNDING_ALERT and "never polled" in watch.FUNDING_ALERT

    good = reading(backups=1, minutes=3, room=25_000_000)
    for bad in ({**good, "starts_24h": -1}, {**good, "accounts_24h": True}, {**good, "top_starts_24h": "1"},
                {**good, "backup_verified_minutes": 1.5}, {**good, "backup_room_microusd": -1},
                {**good, "backup_room_microusd": None}, {**good, "backup_accounts": 0},
                {**good, "backup_accounts": None}, {**good, "top_starts_24h": good["starts_24h"] + 1},
                {**good, "accounts_24h": 0}, {**good, "account": "x"},
                {k: v for k, v in good.items() if k != "accounts_24h"}, [], None):
        with pytest.raises(ValueError, match="invalid funding concentration readback"):
            watch.funding_snapshot(SimpleNamespace(rpc=lambda name, params, bad=bad: bad))


def test_dispatch_distinguishes_retired_open_mixed_and_unrestricted_hints():
    from types import SimpleNamespace
    from scripts import collection_participation_watch as watch
    from lab_arena import collection_p_panel_spec as panels

    retired = panels.batch_id("sol_p10")
    live = panels.batch_id("kimi_p10_off")

    def read(packs):
        def rpc(name, params):
            assert name == "collection_routable_packs_v1" and params["p_single_routes"]
            return packs
        return watch.dispatch_snapshot(SimpleNamespace(rpc=rpc))

    assert read([retired]) == {"preview_batches": 0, "filtered_batches": 1, "wave_slot_ceiling": 0}
    assert read([live, retired, live]) == {"preview_batches": 1, "filtered_batches": 1, "wave_slot_ceiling": 20}
    assert read([live, "pool-" + "b" * 64])["wave_slot_ceiling"] is None
    assert read(None) == dict.fromkeys(("preview_batches", "filtered_batches", "wave_slot_ceiling"))
    reserve = {"unissued": 576, "windows": 1, "draws": 1, "starts_30m": 10}
    assert watch.notices({"reserve": reserve, "dispatch": read([retired])})[watch.RESERVE_ALERT]
    assert watch.RESERVE_ALERT not in watch.notices({"reserve": reserve, "dispatch": read(None)})


def test_capacity_reconciles_overlaps_holds_and_worker_filters_without_retries(tmp_path):
    from types import SimpleNamespace
    from scripts import collection_participation_watch as watch
    from lab_arena import collection_p_panel_spec as panels

    retired = panels.batch_id("sol_p10")
    live = panels.batch_id("sol_openai_p10")
    def pending(batch, n, candidates, overlap=0, reason="wave_open", kind=None):
        return dict(batch_id=batch, model="x", unissued=n, candidates=candidates,
                    possible_overlap=overlap, reason=reason, failure_kind=kind)

    def rpc(name, args):
        assert name == "collection_capacity_v1" and not args
        return dict(starts_5m=50, lanes=256, fundable=True,
                    inventory=[pending(retired, 446, 10, 446),
                               pending("kimi", 26, 0, 0, "probe_failed_review", "http_429"),
                               pending("small", 15, 0, 0, "probe_failed_review", "post_dispatch_failure"),
                               pending("sonnet", 9, 0, 0, "probe_failed_review", "post_dispatch_failure"),
                               pending("billing", 69, 0, 0, "unsettled_charge"),
                               pending(live, 50, 20, 4)],
                    hour=[dict(batch_id=live, accepted=5, failed=1)],
                    held_failures=[dict(batch_id=b, model="x", unresolved_calls=count)
                                   for b, count in (("kimi", 0), ("small", 0), ("sonnet", 1), ("billing", 5))])

    reserve = dict(starts_30m=50, draws=1, windows=1, unissued=5000)
    db = SimpleNamespace(rpc=rpc)
    observed = watch.capacity_snapshot(db, {live}, reserve)
    assert (observed["retired_slots"], observed["review_slots"], observed["preview_slots"]) == (446, 119, 20)
    assert (observed["target_slots"], observed["preview_shortfall"], observed["preview_minutes"]) == (300, 280, 2)
    assert [x["disposition"] for x in observed["inventory"]] == [
        "retired", "review_rate_limit", "review_dispatched_attempts", "reconcile_receipts",
        "reconcile_receipts", "preview"]
    assert observed["hour"][0]["stage"] == "sol_openai_p10"
    assert watch.notices(dict(reserve=reserve, capacity=observed))[watch.RESERVE_ALERT]
    assert watch.capacity_snapshot(db, set(), reserve)["preview_slots"] == 0
    assert watch.capacity_snapshot(db, None, None)["preview_slots"] == 20
    assert watch.capacity_snapshot(db, {live}, dict(reserve, starts_30m=0))["preview_minutes"] is None
    observed["hour"] = []
    watch.save(tmp_path, dict(capacity=observed, reserve=reserve))
    saved = json.loads((tmp_path / "status.json").read_text())
    detail = json.loads((tmp_path / "capacity.json").read_text())
    assert detail["observed_at"] == saved["observed_at"]
    assert detail["capacity"]["inventory"] == observed["inventory"]
    assert "inventory" not in saved["capacity"]
    assert saved["capacity"]["held_unresolved_calls"] == 6
    assert "held_failures" not in saved["capacity"]
    assert saved["signals"][watch.RESERVE_ALERT]


def test_unavailable_environment_still_records_the_outage(tmp_path, monkeypatch):
    import sys
    from scripts import collection_participation_watch as watch

    monkeypatch.setattr(sys, "argv", ["watch", "--environment-file", "unused", "--state-directory", str(tmp_path)])
    monkeypatch.setattr(watch, "_read_scoped_environment", lambda _: (_ for _ in ()).throw(OSError("private")))
    monkeypatch.setattr(watch, "worker_snapshot", lambda: {})
    monkeypatch.setattr(watch, "edge_snapshot", lambda *_: {})
    assert watch.main()
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["read_errors"]["collection"] == "OSError"
    assert status["signals"]["dispatch read unavailable"] and status["signals"]["capacity read unavailable"]
    assert status["signals"]["collection read unavailable"] and "private" not in str(status["read_errors"])


def test_advisory_failures_reach_saved_signals_until_recovery(tmp_path):
    def signals():
        return json.loads((tmp_path / "status.json").read_bytes())["signals"]

    save(tmp_path, {"read_errors": {"settled_usage_sweep": "TimeoutError", "research_exports": "ValueError"}})
    assert signals()["settled_usage_sweep read unavailable"] == 1
    assert signals()["research_exports read unavailable"] == 1
    save(tmp_path, {"research_exports": {"skipped": "no time left in this tick"}})
    assert signals()["research_exports read unavailable"] == 1
    save(tmp_path, {"settled_usage_sweep": {"credited_calls": 0, "jobs": 0},
                    "research_exports": {"unresolved": 1, "failed": {"private-job": "ValueError"}}})
    alert = "research training exports awaiting successful retry"
    assert signals()[alert] == 1 and "private-job" not in str(signals())
    assert "settled_usage_sweep read unavailable" not in signals()
    for skipped in ({"skipped": "another research export is running"}, {"skipped": "no time left in this tick"}):
        save(tmp_path, {"research_exports": skipped})
        assert signals()[alert] == 1 and "research_exports read unavailable" not in signals()
    save(tmp_path, {"research_exports": {"unresolved": 0}})
    assert alert not in signals() and "research_exports read unavailable" not in signals()


def test_finalized_alpha_shortfall_follows_the_paid_quote_and_clears_on_recovery(tmp_path):
    label = "last paid quote below 95% of reference ALPHA (epoch)"

    def observe(epoch, actual, reference, through=None, result="collection_recipients_observed"):
        last = dict(quote_epoch=epoch, distribution_epoch=epoch + 1, result=result,
                    actual_rao=actual, reference_target_rao=reference)
        save(tmp_path, {"settlement": {"through": through or epoch, "last_paid": last}})
        return json.loads((tmp_path / "status.json").read_text())

    low = observe(27020, 25_493_904_790, 27_956_305_820)
    assert low["signals"][label] == 27020
    assert low["event"]["changes"][label] == 27020
    assert "unreconciled paid collection distribution" not in low["signals"]
    assert observe(27020, 25_493_904_790, 27_956_305_820, through=27021)["event"] == low["event"]
    assert observe(27022, 31_058_416_012, 34_059_729_473)["event"]["changes"][label] == 27022
    # A price move alone must not keep the allocation warning active.
    assert observe(27023, 95, 100)["event"]["changes"][label] == 0
    assert label not in observe(27024, 100, 100)["signals"]
    assert label not in observe(27025, None, None)["signals"]  # shared supplier
    assert label not in observe(27026, 0, 0)["signals"]
    assert label not in observe(27027, 0, 100, result="inspect")["signals"]
    assert observe(27028, 0, 100)["signals"][label] == 27028


def test_runway_projects_exhaustion_at_peak_pace_and_never_reads_a_stall_as_runway(tmp_path):
    from datetime import datetime, timedelta, timezone
    from scripts import collection_participation_watch as watch

    now = datetime(2026, 12, 18, 5, 0, tzinfo=timezone.utc)
    capacity = {"preview_slots": 8700, "lanes": 128}

    def project(draws, starts, previous=None, capacity=capacity, unissued=9000, at=now):
        data = {"reserve": {"windows": 23, "draws": draws, "unissued": unissued, "starts_30m": starts}}
        if capacity is not None:
            data["capacity"] = capacity
        return watch.runway_projection(data, previous, at)

    # 68,700 startable at 3,000 an hour is about 23 hours: no escalation.
    steady = project(60000, 1500)
    assert (steady["stage"], steady["supply"], steady["pace_per_hour"], steady["hours"]) == ("ok", 68700, 3000, 22.9)
    assert steady["supply_source"] == "preview" and steady["exhaust_at"] == "2026-12-19T03:54+00:00"
    # A faster hour in the last six raises the pace; the projection uses it.
    peak = {"history": [[(now - timedelta(hours=1)).isoformat(), 1800]]}
    assert project(31500, 1500, peak) == dict(
        project(31500, 1800), history=[peak["history"][0], [now.isoformat(), 1500]])
    assert project(31500, 1500, peak)["stage"] == "under_12h"
    assert project(4000, 1500, peak)["stage"] == "under_4h"

    # Dec 15-16: draws gone, 496 gross unissued all retired or under review, starts near zero.
    stalled = project(0, 28, peak, capacity={"preview_slots": 0, "lanes": 128}, unissued=496)
    assert stalled["stage"] == "exhausted" and stalled["pace_per_hour"] == 3600
    # Without the capacity preview the gross count still escalates at the remembered pace.
    gross = project(0, 28, peak, capacity=None, unissued=496)
    assert (gross["stage"], gross["supply_source"], gross["hours"]) == ("under_4h", "gross", 0.14)
    # The old 24-hour reserve check went quiet in the same stall; the projection did not.
    assert not watch.reserve_short({"windows": 1, "draws": 0, "unissued": 496, "starts_30m": 0})
    assert project(0, 0, peak, capacity=None, unissued=496)["stage"] == "under_4h"
    # No starts in six hours and ample supply is idle demand, not a supply problem.
    idle = project(60000, 0)
    assert (idle["stage"], idle["hours"], idle["exhaust_at"]) == ("ok", None, None)

    # One sample per ten minutes, kept for six hours.
    old = [(now - timedelta(hours=7)).isoformat(), 9999]
    recent = [(now - timedelta(minutes=5)).isoformat(), 10]
    assert project(60000, 1500, {"history": [old, recent]})["history"] == [recent]
    assert project(60000, 1500, {"history": [old]})["history"] == [[now.isoformat(), 1500]]
    # An unread reserve keeps the last stage instead of clearing the escalation.
    assert watch.runway_projection({}, dict(stalled, history=[recent]), now) == dict(
        stalled, history=[recent], stale=True)
    assert watch.runway_projection({}, None, now) == {"stage": "unknown", "history": [], "stale": True}


def test_runway_stage_reaches_saved_signals_once_per_change(tmp_path, capsys):
    from scripts import collection_participation_watch as watch

    stages = {name: text for name, _, text in watch.RUNWAY_STAGES}

    def save(draws, preview, starts=1500):
        watch.save(tmp_path, {"reserve": {"windows": 2, "draws": draws, "unissued": preview, "starts_30m": starts},
                              "capacity": {"preview_slots": preview, "lanes": 128,
                                           "inventory": [], "held_failures": [], "hour": []}})
        status = json.loads((tmp_path / "status.json").read_text())
        return status["runway"]["stage"], status["signals"], status["event"]["number"]

    stage, signals, first = save(60000, 8700)
    assert stage == "ok" and not set(stages.values()) & set(signals)
    stage, signals, number = save(30000, 3000)
    assert stage == "under_12h" and signals[stages["under_12h"]] is True and number == first + 1
    assert save(30000, 3000)[2] == number
    stage, signals, number = save(0, 100, starts=10)
    assert stage == "exhausted" and signals[stages["exhausted"]] is True
    assert stages["under_12h"] not in signals
    stage, signals, _ = save(80000, 8700)
    assert stage == "ok" and not set(stages.values()) & set(signals)
    capsys.readouterr()


def test_runway_stall_longer_than_six_hours_keeps_the_last_peak(tmp_path):
    from datetime import datetime, timedelta, timezone
    from scripts import collection_participation_watch as watch

    now = datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc)
    # The six-hour samples aged out, but the remembered peak still prices the dry queue.
    previous = {"stage": "under_4h", "peak_starts_30m": 1500,
                "history": [[(now - timedelta(hours=7)).isoformat(), 1500]]}
    gross = watch.runway_projection(
        {"reserve": {"windows": 0, "draws": 0, "unissued": 496, "starts_30m": 0}}, previous, now)
    assert (gross["stage"], gross["pace_per_hour"], gross["peak_starts_30m"]) == ("under_4h", 3000, 1500)
    later = watch.runway_projection(
        {"reserve": {"windows": 0, "draws": 0, "unissued": 496, "starts_30m": 0}}, gross, now + timedelta(hours=8))
    assert later["stage"] == "under_4h" and later["peak_starts_30m"] == 1500
    # Workers filtering out every batch means nothing registered can start.
    filtered = watch.runway_projection(
        {"reserve": {"windows": 0, "draws": 0, "unissued": 496, "starts_30m": 0},
         "dispatch": {"preview_batches": 0}}, previous, now)
    assert (filtered["stage"], filtered["supply"]) == ("exhausted", 0)


def test_runway_names_unfunded_keys_instead_of_a_missing_window(tmp_path):
    from datetime import datetime, timezone
    from scripts import collection_participation_watch as watch

    now = datetime(2026, 12, 18, 5, 0, tzinfo=timezone.utc)
    unfunded = watch.runway_projection(
        {"reserve": {"windows": 3, "draws": 0, "unissued": 9000, "starts_30m": 0},
         "capacity": {"preview_slots": 0, "lanes": 128, "fundable": False}}, None, now)
    assert unfunded["stage"] == "unfunded"
    watch.save(tmp_path, {"reserve": {"windows": 3, "draws": 0, "unissued": 9000, "starts_30m": 0},
                          "capacity": {"preview_slots": 0, "lanes": 128, "fundable": False,
                                       "inventory": [], "held_failures": [], "hour": []}})
    signals = json.loads((tmp_path / "status.json").read_text())["signals"]
    assert not {text for _, _, text in watch.RUNWAY_STAGES} & set(signals)


def test_runway_failure_never_stops_the_status_write(tmp_path, capsys):
    from scripts import collection_participation_watch as watch

    reserve = {"windows": 1, "draws": 30000, "unissued": 3000, "starts_30m": 1500}
    (tmp_path / "status.json").write_text(json.dumps(
        {"runway": {"stage": "under_12h", "history": [["not-a-time", 5]]}}))
    watch.save(tmp_path, {"reserve": reserve})
    status = json.loads((tmp_path / "status.json").read_text())
    assert status["read_errors"]["runway"] == "ValueError"
    assert status["runway"] == {"stage": "under_12h", "history": [], "stale": True}
    assert status["signals"][dict((n, t) for n, _, t in watch.RUNWAY_STAGES)["under_12h"]] is True
    watch.save(tmp_path, {"reserve": reserve})
    status = json.loads((tmp_path / "status.json").read_text())
    assert "runway" not in status.get("read_errors", {}) and status["runway"]["stage"] == "under_12h"
    # A non-dict saved block is ignored rather than raised.
    (tmp_path / "status.json").write_text(json.dumps({"runway": ["bad"]}))
    watch.save(tmp_path, {"reserve": reserve})
    assert json.loads((tmp_path / "status.json").read_text())["runway"]["stage"] == "under_12h"
    capsys.readouterr()
