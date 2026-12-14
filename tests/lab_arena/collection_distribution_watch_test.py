"""Use genuine signed weight states and synthetic chain fixtures to test the observer."""
import json
from hashlib import sha256
from types import SimpleNamespace

import pytest
from lab_arena import signing, weight_state
from lab_arena import collection_distributions as sampler
from scripts import collection_participation_watch as watch
from leadpoet_canonical.arena_weights import COLLECTION_BASIS_SCHEMA


def test_closed_epoch_event_is_distinct_from_the_current_signed_target():
    def event(netuid, amounts):
        return {"phase": "Initialization", "event": {"module_id":"SubtensorModule",
                "event_id":"IncentiveAlphaEmittedToMiners",
                "attributes":{"netuid":netuid,"emissions":amounts}}}
    events = [event(70,[7,4]), event(71,[90,10]), event(4167,[0,3])]
    actual = sampler.miner_events(events, {2})
    assert actual == {0:(1,[90,10]), 1:(2,[0,3])}
    for bad in (events[:1], [events[1],events[1]], [event(71,[True,1])],
                [event(71,[24])], [dict(events[1],phase="ApplyExtrinsic")]):
        with pytest.raises(ValueError):
            sampler.miner_events(bad,{2})


@pytest.fixture
def evidence(monkeypatch):
    keys = list(watch.VALIDATORS.values())
    signer = signing.LocalSigner.generate()
    snapshots = {"parent": SimpleNamespace(current_block=1359, network_genesis_hash="0x"+"1"*64,
                                           observed_at="2026-11-25T01:00:00Z", settlement_epoch_id=lambda _:100),
                 "close": SimpleNamespace(current_block=1360, last_epoch_block=1360, observed_at="2026-11-25T01:00:12Z",
                                          settlement_epoch_id=lambda _:101)}
    graph = SimpleNamespace(finalized_block_hash=lambda n: {1359:"parent",1360:"close"}[n], epoch_subtensor=lambda:None)
    monkeypatch.setattr(sampler, "read_subnet_epoch_snapshot", lambda _client, netuid, block_hash: snapshots[block_hash])
    matches = dict.fromkeys(watch.VALIDATORS, "matches")
    monkeypatch.setattr(sampler, "validator_vectors", lambda *args: dict(matches))
    config = {"actual": [2000,0,0], "ledger_mismatch": False}
    monkeypatch.setattr(sampler, "registry_at", lambda _rpc, n, h: config.get("new_registry", keys) if h == "close" else keys)
    def signed(epoch):
        basis = {"schema_version": COLLECTION_BASIS_SCHEMA, "source_epoch": epoch-1, "job_count":0,
                 "job_set_sha256":sha256(b"").hexdigest(), "quotes_microusd":{}, "valuation":None}
        snapshot = {"block":1000, "block_hash":"0x"+"2"*64, "miner_alpha_rao":10**9,
                    "tao_rao_per_alpha":10**9, "tao_price_microusd":100, "price_updated_at":1,
                    "observed_at":1, "emission_microusd":100}
        market = None
        if epoch == 100 and config.get("market"):
            market = {"epoch": epoch, "schema_version": "leadpoet.tool_market.supplier_allocations.v1",
                      "emission_microusd": 100, "allocations_microusd": {keys[2]: 25}}
            if not config.get("paid"):
                market["valuation"] = snapshot
        if epoch == 100 and config.get("paid"):
            basis.update(job_count=1, job_set_sha256="b"*64, quotes_microusd={keys[1]:50},
                         valuation=snapshot)
        return weight_state.build_accepted_weight_state(
            signer, network="finney", netuid=71, genesis_hash="1"*64, epoch=epoch,
            valid_from_block=1000, valid_until_block=1359, reward_basis=basis,
            burn_hotkey=keys[0], issued_at="2026-11-25T00:00:00Z", slot_eligibility=None, tool_market=market)
    monkeypatch.setattr(sampler, "ArenaStore", lambda _: SimpleNamespace(
        collection_reward_start_epoch=lambda:100, get_weight_state=lambda _net, _uid, e: {"state_doc":signed(e)}))
    def billing(name, params):
        assert name == "collection_reward_quotes_v1" and params == {"p_epoch":100}
        basis = signed(100)["reward_basis"].copy()
        basis.pop("valuation")
        if config["ledger_mismatch"]:
            basis["job_count"] += 1
        return basis
    graph.client = SimpleNamespace(get_events=lambda _: [
        {"phase":"Initialization","event":{"module_id":"SubtensorModule","event_id":"IncentiveAlphaEmittedToMiners",
                                         "attributes":{"netuid":71,"emissions":config["actual"]}}}])
    return config, matches, keys, lambda: sampler.receipt_at(
        graph, None, SimpleNamespace(rpc=billing), signer, None, 1360, 100, watch.VALIDATORS)


def test_supplier_only_and_mixed_recipients_keep_separate_signed_targets(evidence):
    config, matches, keys, receipt = evidence
    config.update(market=True, actual=[1500, 0, 500])
    row = receipt()
    assert row["result"] == "supplier_recipients_observed"
    assert row["quotes_microusd"] == {} and row["supplier_targets_microusd"] == {keys[2]: 25}
    config.update(paid=True, actual=[500, 1000, 500])
    row = receipt()
    assert row["result"] == "collection_recipients_observed"
    assert row["quotes_microusd"] == {keys[1]: 50} and row["supplier_targets_microusd"] == {keys[2]: 25}
    matches["yuma"] = "differs"
    assert receipt()["result"] == "inspect"


def test_actual_burn_and_paid_recipients_require_ledger_both_vector_checks_and_event(evidence):
    config, matches, keys, receipt = evidence
    row = receipt()
    assert row["result"] == "burn_only" and row["miner_emissions_rao"] == {keys[0]:2000}
    config["actual"] = [1000,1000,0]
    assert receipt()["result"] == "inspect"
    config["paid"] = True
    row = receipt()
    assert row["result"] == "collection_recipients_observed" and row["quotes_microusd"] == {keys[1]:50}
    assert row["miner_emissions_rao"] == {keys[0]:1000,keys[1]:1000}
    config["actual"] = [2000,0,0]
    assert receipt()["result"] == "inspect"
    config["paid"] = False
    matches["yuma"] = "differs"
    assert receipt()["result"] == "inspect"
    matches["yuma"] = "matches"
    config["new_registry"] = [keys[2],keys[1],keys[0]]
    ambiguous = receipt()
    assert ambiguous["result"] == "inspect" and ambiguous["miner_emissions_rao"] == {}
    assert ambiguous["ambiguous_recipient_uids"] == [
        {"uid":0,"parent_hotkey":keys[0],"boundary_hotkey":keys[2],"rao":2000}]
    config["ledger_mismatch"] = True
    with pytest.raises(ValueError, match="accepted jobs"):
        receipt()


def test_epoch_files_are_idempotent_and_missing_epochs_are_processed_in_order(monkeypatch, tmp_path):
    fetches = []
    signer = object()
    monkeypatch.setattr(sampler.chain, "load_arena_cutover", lambda _:None)
    monkeypatch.setattr(sampler, "ArenaStore", lambda _:SimpleNamespace(
        collection_reward_start_epoch=lambda:100,
        get_weight_state=lambda _net,_uid,epoch:{"state_doc":{"valid_from_block":1000+360*epoch}}))
    monkeypatch.setattr(sampler.chain, "connect_substrate", lambda _:None)
    monkeypatch.setattr(sampler.chain, "ArenaChain", lambda *a:SimpleNamespace(close=lambda:None, finalized_head=lambda:SimpleNamespace(number=10**9)))
    monkeypatch.setattr(sampler.signing, "KmsSigner", lambda *a, **kw:signer)
    monkeypatch.setattr(sampler, "HttpsJsonRpcTransport", lambda *a, **kw:SimpleNamespace(close=lambda:None))
    def collect(graph, rpc, db, key, cutover, boundary, epoch, validators):
        fetches.append(epoch)
        return {"epoch":epoch,"boundary":boundary,"result":"burn_only","miner_emissions_rao":{"burn":3}}
    monkeypatch.setattr(sampler,"receipt_at",collect)
    def observe(previous, current):
        return sampler.observe({"LAB_ARENA_SIGNING_KEY_ID":"test"}, object(), tmp_path, previous,
                               {"epoch":current,"last_epoch_block":1000+current*360}, watch.VALIDATORS)
    assert observe({},99) == {"result":"before_retirement"}
    first = observe({},102)
    assert first["epoch"] == 101 and not first["epochs_to_catch_up"]
    assert observe(first,102) == first and fetches==[101]
    second = observe(first,104)
    assert second["epoch"] == 102 and second["epochs_to_catch_up"]==1
    third = observe(second,104)
    assert third["epoch"] == 103 and not third["epochs_to_catch_up"]
    assert fetches==[101,102,103]
    path = tmp_path / "distributions" / "103.json"
    assert json.loads(path.read_text())["miner_emissions_rao"] == {"burn":3}
    path.write_text("{}")
    with pytest.raises(ValueError,match="receipt|differs"):
        observe(third,104)
    with pytest.raises(ValueError,match="changed"):
        observe(second,104)


def test_payable_epoch_does_not_wait_for_archive_catchup(tmp_path, monkeypatch):
    """Same lag as 26920: the live boundary is final while the archive still serves an older epoch."""
    from contextlib import contextmanager
    seen = []
    @contextmanager
    def reader(env, db, signer, cutover, epoch, boundary):
        seen.append(boundary)
        yield "finalized", "rpc"

    weights = {"weight_start_epoch": 26910, "epoch": 26920, "last_epoch_block": 9695556,
               "live_epoch": 26922, "live_last_epoch_block": 9696276}
    monkeypatch.setattr(sampler, "receipt_reader", reader, raising=False)
    monkeypatch.setattr(sampler.chain, "load_arena_cutover", lambda _: None)
    monkeypatch.setattr(sampler, "ArenaStore", lambda _: None)
    monkeypatch.setattr(sampler.signing, "KmsSigner", lambda *_a, **_kw: None)
    monkeypatch.setattr(sampler, "receipt_at", lambda g, r, db, s, c, n, e, v: {"epoch": e, "boundary": n, "result": "inspect"})
    result = sampler.observe({"LAB_ARENA_SIGNING_KEY_ID": "test"}, None, tmp_path, {"epoch":26920},
                             weights, watch.VALIDATORS)
    assert result["epoch"] == 26921 and seen == [9696276]


def test_ready_payment_verified_while_another_distribution_is_available(tmp_path, monkeypatch):
    from lab_arena import collection_settlement
    distributions, payments = [], []

    def distribution(env, db, directory, previous, weights, validators):
        distributions.append(previous["epoch"] + 1)
        epoch = distributions[-1]
        raw = json.dumps({"epoch":epoch, "boundary":epoch * 360}).encode()
        path = tmp_path / "distributions" / f"{epoch}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(raw)
        path.chmod(0o600)
        return {"epoch":epoch, "boundary":epoch * 360, "receipt_sha256":sha256(raw).hexdigest()}

    def settle(env, db, directory, previous, closed, first, validators):
        payments.append(previous["through"] + 1)
        return {"through": payments[-1]}

    monkeypatch.setattr(sampler, "observe", distribution)
    monkeypatch.setattr(collection_settlement, "observe", settle)
    prior = {"distribution": {"epoch": 26920}, "settlement": {"through": 26919}}
    previous = {"last_read": prior}
    for _ in range(4):
        data = {"read_errors": {}, "collection": {"first_epoch": 26645}}
        watch.observe_payments({}, object(), tmp_path, previous, data)
        previous = {**data, "last_read": {k: data[k] for k in ("distribution", "settlement")}}
    assert distributions == [26921, 26922] and payments == [26920, 26921]


@pytest.mark.parametrize("archive_height", [90, None, 101])
def test_receipt_source_requires_a_finalized_signed_live_boundary(monkeypatch, archive_height):
    from lab_arena import collection_rewards
    live_url = "wss://entrypoint-finney.opentensor.ai:443"
    archive_url = sampler.OFFICIAL_BITTENSOR_ARCHIVE_ENDPOINT
    opened, closed = [], []
    state = {"valid_from_block":100, "reward_basis":{"valuation":{"block":100,"block_hash":"block100"}}}
    def connect(url):
        opened.append(url)
        if url == archive_url and archive_height is None:
            raise sampler.chain.ArenaChainError("unavailable")
        height = archive_height if url == archive_url else 110
        def block(n, *, head):
            assert n <= head.number
            return f"block{n}"
        return SimpleNamespace(config=SimpleNamespace(endpoint=url),
                               finalized_head=lambda: SimpleNamespace(number=height, hash=f"block{height}"),
                               finalized_block_hash=block, close=lambda:closed.append(url))
    monkeypatch.setattr(sampler, "_graph", connect)
    monkeypatch.setattr(sampler, "HttpsJsonRpcTransport", lambda url, **kw:SimpleNamespace(endpoint=url,close=lambda:None))
    monkeypatch.setattr(sampler, "ArenaStore", lambda db:SimpleNamespace(get_weight_state=lambda n,u,e: {"state_doc":state}))
    def signed(row, *, epoch, genesis_hash, signer):
        assert (epoch, genesis_hash, signer) == (12, "abc", "pinned")
        return row["state_doc"]
    monkeypatch.setattr(collection_rewards, "existing_collection_state", signed)
    args = ({"LAB_ARENA_CHAIN_ENDPOINT":live_url}, object(), "pinned", SimpleNamespace(network_genesis_hash="0xabc"), 11, 100)
    chosen = archive_url if archive_height == 101 else live_url
    with sampler.receipt_reader(*args) as (graph,rpc):
        assert graph.config.endpoint == rpc.endpoint == chosen
    assert chosen in closed
    if chosen == live_url:
        if archive_height is not None:
            original_graph = sampler._graph
            def disagree(url):
                g = original_graph(url)
                if url == archive_url:
                    g.finalized_head = lambda: SimpleNamespace(number=90, hash="different")
                return g
            monkeypatch.setattr(sampler, "_graph", disagree)
            with pytest.raises(ValueError, match="disagree"), sampler.receipt_reader(*args):
                pytest.fail("conflicting finalized hash was accepted")
            monkeypatch.setattr(sampler, "_graph", original_graph)
        priced = state["reward_basis"]["valuation"]
        state["reward_basis"].update(valuation=None, job_count=0, quotes_microusd={}, job_set_sha256=sha256(b"").hexdigest())
        if archive_height is None:
            with pytest.raises(ValueError,match="pending archive"), sampler.receipt_reader(*args):
                pytest.fail("empty successor without signed hash or common finalized prefix")
        else:
            with sampler.receipt_reader(*args) as (graph, rpc):
                assert graph.config.endpoint == live_url
        state["reward_basis"]["valuation"] = priced
        state["reward_basis"]["valuation"]["block_hash"]="fork"
        with pytest.raises(ValueError,match="differs from signed valuation"), sampler.receipt_reader(*args):
            pytest.fail("unverified live branch returned")
        with pytest.raises(ValueError,match="official live"), sampler.receipt_reader({"LAB_ARENA_CHAIN_ENDPOINT":"wss://other.invalid"},*args[1:]):
            pytest.fail("unexpected provider was trusted")


def test_inconclusive_live_payment_stays_pending_until_archive_can_verify(monkeypatch):
    from contextlib import contextmanager
    from lab_arena import collection_settlement as settlement
    endpoints = [f"wss://{sampler.PRODUCTION_CHAIN_HOST}:443", sampler.OFFICIAL_BITTENSOR_ARCHIVE_ENDPOINT,
                 sampler.OFFICIAL_BITTENSOR_ARCHIVE_ENDPOINT]

    @contextmanager
    def reader(env, db, signer, cutover, closing_epoch, boundary):
        assert (closing_epoch, boundary) in ((26920, 9695916), (26921, 9696276))
        yield SimpleNamespace(config=SimpleNamespace(endpoint=endpoints.pop(0))), object()

    monkeypatch.setattr(sampler, "receipt_reader", reader)
    monkeypatch.setattr(sampler.chain, "load_arena_cutover", lambda _: None)
    monkeypatch.setattr(sampler.signing, "KmsSigner", lambda *a, **kw: None)
    monkeypatch.setattr(settlement, "payment_receipt", lambda *a, **kw: {"result":"inspect"})
    args = ({"LAB_ARENA_SIGNING_KEY_ID":"test"}, object(), {"epoch":26920,"boundary":9695916},
            {"boundary":9696276}, watch.VALIDATORS)
    with pytest.raises(ValueError, match="pending archive"):
        settlement.verify_closed_payment(*args)
    assert settlement.verify_closed_payment(*args) == {"result":"inspect"}


def test_newer_pruned_read_does_not_starve_ready_receipt_or_trust_modified_cache(tmp_path, monkeypatch):
    from lab_arena import collection_settlement
    raw = b'{"epoch":26921,"boundary":9696276}'
    path = tmp_path / "distributions" / "26921.json"
    path.parent.mkdir()
    path.write_bytes(raw)
    path.chmod(0o600)
    prior = {"distribution":{"epoch":26921,"boundary":9696276,"receipt_sha256":sha256(raw).hexdigest()},
             "settlement":{"through":26919}}
    def pruned(*args):
        raise ConnectionError("newer history unavailable")
    monkeypatch.setattr(sampler, "observe", pruned)
    monkeypatch.setattr(collection_settlement, "observe", lambda *a: {"through":26920})
    def tick(prev):
        data={"read_errors":{}, "collection":{"first_epoch":26645}}
        watch.observe_payments({},object(),tmp_path,prev,data)
        return data
    missed=tick({"last_read":prior})
    assert missed["read_errors"] == {"distribution":"ConnectionError"} and missed["settlement_deferred"]
    ready=tick({**missed,"last_read":prior})
    assert ready["settlement"] == {"through":26920} and not ready["read_errors"]
    path.write_bytes(b"{}")
    refused=tick({**missed,"last_read":prior})
    assert refused["read_errors"] == {"distribution":"ValueError"} and "settlement" not in refused


@pytest.mark.parametrize("schedule", [
    {"first_epoch": 11}, {"first_epoch": 11, "staged": True}, {}, {"first_epoch": True}, None,
])
def test_participation_timeout_does_not_block_an_independently_provable_receipt(tmp_path, monkeypatch, schedule):
    from lab_arena import collection_settlement

    def rpc(name, params):
        assert (name, params) == ("collection_reward_schedule_v1", {})
        if schedule is None:
            raise ConnectionError("schedule unavailable")
        return schedule

    payments = []

    def settle(env, db, directory, previous, closed, first, validators):
        payments.append((previous["through"], closed, first))
        return {"through": 12}

    monkeypatch.setattr(sampler, "observe", lambda *args: {"epoch": 13})
    monkeypatch.setattr(collection_settlement, "observe", settle)
    prior = {"distribution": {"epoch": 13}, "settlement": {"through": 11},
             "collection": {"first_epoch": 7}}
    data = {"read_errors": {"collection": "ArenaStoreUnavailable"},
            "weights": {"signed_state": True, "epoch": 14, "weight_start_epoch": 6,
                        "validators": dict.fromkeys(watch.VALIDATORS, "matches"),
                        "quoted_jobs_match": True, "basis_schema": COLLECTION_BASIS_SCHEMA,
                        "unweighted_funders": 0, "champion_ppb": 0}}
    watch.observe_payments({}, SimpleNamespace(rpc=rpc), tmp_path, {"last_read": prior}, data)
    alerts = watch.notices(data)
    assert alerts["collection read unavailable"] and "collection" not in data
    assert data["distribution"]["epoch"] == 13
    if schedule == {"first_epoch": 11}:
        assert payments == [(11, 13, 11)] and data["settlement"]["through"] == 12
        assert alerts["post-cutover collection basis and zero champion component verified on all three validators"]
        assert "inspect burn-only retirement weights" not in alerts
    else:
        assert not payments and "settlement" not in data
        assert alerts["settlement read unavailable"]
        assert alerts["collection payment schedule unavailable"]
        assert "inspect burn-only retirement weights" not in alerts


@pytest.mark.parametrize("old_epoch, live_epoch", [(7, None), (None, 11), (20, 11), (7, 20)])
def test_saved_payment_signals_use_only_the_current_schedule(tmp_path, old_epoch, live_epoch):
    verified = "post-cutover collection basis and zero champion component verified on all three validators"
    burn = "retired champion weights verified at the designated burn hotkey on all three validators"
    weights = {"signed_state": True, "signed_burn_only": True, "epoch": 14, "weight_start_epoch": 6,
               "validators": dict.fromkeys(watch.VALIDATORS, "matches"),
               "quoted_jobs_match": True, "basis_schema": COLLECTION_BASIS_SCHEMA,
               "unweighted_funders": 0, "champion_ppb": 0}
    old = {"first_epoch": old_epoch, "billing": [{"mode": "live", "arm": "pool", "funded_runs": 1, "unresolved": 3}]}
    watch.save(tmp_path, {"collection": old, "weights": weights})
    outage = {"weights": weights, "read_errors": {"collection": "TimeoutError"}}
    if live_epoch is not None:
        outage["settlement_first_epoch"] = live_epoch
    watch.save(tmp_path, outage)
    saved = json.loads((tmp_path / "status.json").read_bytes())
    signals = saved["signals"]
    assert signals["collection read unavailable"]
    assert signals["live pool bills unresolved after two hours"] == 3
    assert saved["last_read"]["collection"] == old and "collection" not in saved
    assert ("collection payment schedule unavailable" in signals) == (live_epoch is None)
    assert (verified in signals) == (live_epoch == 11)
    assert (burn in signals) == (live_epoch == 20)
    watch.save(tmp_path, {"collection": {"first_epoch": 11}, "weights": weights})
    restored = json.loads((tmp_path / "status.json").read_bytes())["signals"]
    assert restored[verified] and "collection read unavailable" not in restored
    assert "collection payment schedule unavailable" not in restored

    watch.save(tmp_path, {"collection": {"first_epoch": 20}, "read_errors": {"weights": "TimeoutError"}})
    stale = json.loads((tmp_path / "status.json").read_bytes())
    assert stale["last_read"]["weights"] == weights and stale["signals"]["weights read unavailable"]
    assert burn not in stale["signals"] and verified not in stale["signals"]


def test_schedule_fallback_still_verifies_deferred_distribution(tmp_path):
    prior = {"distribution": {"epoch": 102, "boundary": 36720, "receipt_sha256": "0" * 64},
             "settlement": {"through": 100}}
    path = tmp_path / "distributions" / "102.json"
    path.parent.mkdir()
    path.write_bytes(b"{}")
    path.chmod(0o600)
    data = {"read_errors": {"collection": "ArenaStoreUnavailable"}}
    db = SimpleNamespace(rpc=lambda *_: {"first_epoch": 80})
    watch.observe_payments({}, db, tmp_path, {"last_read": prior, "settlement_deferred": True}, data)
    assert data["read_errors"]["distribution"] == "ValueError"
    assert "settlement" not in data and prior["settlement"]["through"] == 100
