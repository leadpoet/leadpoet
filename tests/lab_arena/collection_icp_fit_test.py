import base64
import copy
from hashlib import sha256
import json
from types import SimpleNamespace
from urllib.parse import urlsplit
from unittest.mock import Mock

import pytest

from lab_arena import broker, collection_icp_fit as measure, collection_vault as gateway
from lab_arena.collection_broker import CollectionCallError
from lab_arena.collection_journal import WorkflowJournal
from lead_order_vault import envelope, icp_fit as study
from lead_order_vault.vault import Vault, VaultError


def job_for(slot):
    return dict(slot=slot, batch_id=study.batch_id(), mode="live", harness_commit=measure.SOURCE,
                scenario_id=f"ICP-s{slot//2+1}", model=list(study.ROUTES)[slot%2], budget_microusd=500,
                price_microusd=0, job_id=f"job-{slot}", miner_hotkey="hotkey", owner_coldkey="owner", lease_token="test")


@pytest.mark.parametrize("canary,count", [(False,96),(True,4)])
def test_operator_receipt_covers_exact_paired_slots(tmp_path, capsys, canary, count):
    from scripts.collection_icp_fit import cli
    path = tmp_path / "scope.json"
    args = ["plan","--receipt",str(path)] + (["--canary"] if canary else [])
    assert cli(args) == 0
    plan = json.loads(capsys.readouterr().out)
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == plan["scope_sha256"]
    slots = json.loads(raw)["slots"]
    assert plan["selected_cap_microusd"] == sum(row[-1] for row in slots) == count*study.CAP
    assert [row[1] for row in slots] == list(range(count))
    assert len({tuple(row) for row in slots}) == count


def test_staged_pack_reaches_normal_worker_preflight(tmp_path):
    pytest.importorskip("fcntl")  # The standing worker and its directory locks run on Linux.
    from scripts import prepare_collection_experiment, run_locked_collection
    offers = tmp_path / "offers"
    batch = study.batch_id()
    args = ["icp-fit","stage","--batch",batch,"--directory",str(offers)]
    assert prepare_collection_experiment.main(args) == 0
    assert prepare_collection_experiment.main(args) == 0
    prompt = tmp_path / "prompt.json"
    prompt.write_text("{}")
    assert run_locked_collection.main(["--batch",str(offers / (batch+".json")),"--prompt",str(prompt),"--preflight"]) == 0


def test_single_edit_pairs_and_frozen_manifest():
    bank = study.cases()
    assert len(bank) == 48 and len(study.request_hashes()) == 96
    for left, right in zip(list(bank.values())[::2], list(bank.values())[1::2]):
        assert left[2:] == right[2:]
        assert sum(left[0][k] != right[0][k] for k in left[0]) == 1
        assert (left[1] == right[1]) == (left[3] == "irrelevant_fact")
    for cid, (state, _, _, _) in bank.items():
        assert json.loads(study.request(study.MINI,cid)["messages"][1]["content"]) == study.request(study.JEV,cid)["state"] == state
    changed = copy.deepcopy(study.manifest())
    changed["arms"][0]["budget_microusd"] += 1
    with pytest.raises(ValueError):
        measure.load(changed)


@pytest.mark.parametrize("model,path", [(study.JEV,study.DECISIONS),(study.MINI,study.CHAT)])
def test_vault_and_gateway_accept_exact_wire_only(monkeypatch, model, path):
    cid = "ICP-s4"
    header = SimpleNamespace(provider="openrouter", miner_hotkey="miner")
    scope = dict(job="job",lease="lease",request="icp-"+cid)
    wire = study.encoded(study.request(model,cid))
    token = "fixture-token"*4
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT","1")
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN",token)
    monkeypatch.setattr(gateway,"route_prices",lambda *args,**kwargs:dict.fromkeys(broker.PRICED_COMPONENTS,"0"))
    def native(name, params):
        assert name == "collection_consume_vault_call_v1" and 0 < params["p_minimum"] <= study.CAP
        assert params["p_request"] == scope["request"] and params["p_route"] == study.ROUTES[model]
        return {"authorized":True,"request_hash":params["p_hash"],"boot":params["p_boot"]}
    db = SimpleNamespace(rpc=Mock(side_effect=native))
    def consume(doc):
        return gateway.consume(db, doc, envelope.reservation_mac(token.encode(),doc))
    vault = SimpleNamespace(boot_id="boot", _standing_decision=consume)
    assert Vault._authorize_standing(vault,scope,"POST",urlsplit(path),wire,"sealed",header) is False
    for body, target, request in [(wire,path+"?x=1",scope), (wire+b" ",path,scope),
            (wire, path, dict(scope,request="icp-ICP-s3")), (wire, "/api/v1/responses",scope)]:
        with pytest.raises(VaultError):
            Vault._authorize_standing(vault,request,"POST",urlsplit(target),body,"sealed",header)
    assert db.rpc.call_count == 1


@pytest.mark.parametrize("fault", [None,"provider","revision","choice","missing_cost","raw_key","usage","receipt","publish","checkpoint"])
def test_real_decisions_broker_settles_only_verified_evidence(monkeypatch, fault):
    job = job_for(1)
    gen = "gen-dec-example"
    result = {"id":gen,"model":study.REVISIONS[study.JEV],"provider":"TypeSafe","usage":{"cost":0.000009},
              "answers":{"action":{"type":"choice","choice":"reject"}}}  # Wrong, but verifiable.
    if fault == "provider": result["provider"] = "Different"
    if fault == "revision": result["model"] = study.JEV
    if fault == "choice": result["answers"]["action"]["choice"] = "unknown"
    if fault == "missing_cost": result.pop("usage")
    intake = Mock(spec=["claim_pool","credential","complete"])
    intake.claim_pool.side_effect = [{"model":study.JEV},job]
    intake.credential.return_value = "raw-fixture" if fault == "raw_key" else "lov1.test"
    costs = dict.fromkeys(broker.PRICED_COMPONENTS,"0")
    prices = {"models":{study.JEV:{**costs,"prompt":"0.000000042"}}, "endpoint_providers":{study.JEV:"TypeSafe"}}
    from lab_arena import collection_broker
    monkeypatch.setattr(gateway,"client",lambda:object())
    def record_bill(self, *args, **fields):
        ledger.append(fields)
        if fault == "receipt":
            raise RuntimeError("receipt unavailable")
    monkeypatch.setattr(collection_broker.CollectionBroker, "_record_call", record_bill)
    sends,ledger = [],[]
    def send(**kwargs):
        sends.append(kwargs)
        if kwargs["method"] == "GET": return broker.ProviderResponse(404,{},b"{}")
        assert kwargs["url"] == "https://openrouter.ai"+study.DECISIONS
        study.check_wire(study.JEV,"ICP-s1",study.DECISIONS,kwargs["body"])
        return broker.ProviderResponse(200,{},study.encoded(result))
    monkeypatch.setattr(gateway,"VaultTransport",lambda scoped:SimpleNamespace(send=send))
    def rpc(name, params):
        if name == "collection_reserve_call_v1":
            assert params["p_request"] == "icp-ICP-s1" and 0 < params["p_amount"] <= 500
            return {"status":"reserved"}
        assert name == "collection_job_usage_v1"
        return {"settled_microusd":8 if fault == "usage" else 9,"inflight_calls":0,"reserved_or_uncertain_microusd":0,
                "providers":{"openrouter":{"used":1,"inflight":0}}}
    storage = {}
    def put(key, value):
        if fault == "checkpoint" and "/decision-exchange-" in key:
            raise RuntimeError("checkpoint unavailable")
        if fault == "publish" and "/icp-decision-" in key:
            raise RuntimeError("publication failed")
        storage[key] = value

    objects = SimpleNamespace(put=put, get_bounded=lambda key, limit:storage[key])
    args = (measure.load(study.manifest()),intake,SimpleNamespace(rpc=rpc),objects,None,lambda model:prices,
            lambda hk:SimpleNamespace(coldkey="owner"),lambda:201)
    if fault in ("receipt", "usage", "publish"):
        with pytest.raises((ValueError, RuntimeError), match="unavailable|differs|publication"):
            measure.run(*args)
        assert intake.complete.call_args.args[2:5] == ("failed", {}, None)
        [post] = sends
        [bill] = ledger
        assert bill["p_cost"] == 9 and not any("/icp-decision-" in k for k in storage)
        assert any(k.endswith("/saved/decision-exchange.json") for k in storage)
        doc = WorkflowJournal(objects, job["batch_id"], job["job_id"]).read_decision_exchange(
            "icp-ICP-s1", sha256(post["body"]).hexdigest()
        )
        assert doc["request_utf8"].encode() == post["body"]
        assert doc["response"].encode() == study.encoded(result)
        assert doc["response_sha256"] == bill["p_hash"]
        assert doc["generation_id"] == gen and doc["cost_microusd"] == bill["p_cost"]
        assert "action" not in doc and "lov1.test" not in json.dumps(doc)
    elif fault:
        with pytest.raises((ValueError,CollectionCallError)):
            measure.run(*args)
        assert intake.complete.call_args.args[2:5] == ("failed", {}, None)
        posts = [s for s in sends if s["method"] == "POST"]
        if fault == "raw_key":
            assert not posts and not ledger and not storage
            return
        [post] = posts
        [receipt] = ledger
        journal = WorkflowJournal(objects, job["batch_id"], job["job_id"])
        doc = journal.read_interrupted_call("icp-ICP-s1", sha256(post["body"]).hexdigest())
        assert doc["outcome"] == "unverified_response" and doc["complete"] is False
        assert base64.b64decode(doc["body_b64"]) == study.encoded(result)
        assert doc["response_sha256"] == receipt["p_hash"]
        # Only the raw failure and its recovery pointer, never a decision.
        assert len(storage) == 2 and all("/interrupted-" in key for key in storage)
        if fault == "checkpoint":
            assert receipt["p_cost"] == 9
        if fault=="missing_cost": assert ledger[0]["p_cost"] is None
    else:
        assert measure.run(*args) == 1
        _,_,status,quality,artifact,_ = intake.complete.call_args.args
        assert quality["training_status"] == "evaluation_only" and status == "accepted"
        summary = measure.report([dict(job, status=status,artifact_sha256=artifact)],objects)["models"][study.JEV]
        assert (summary["verified"],summary["correct"],summary["missed_submits_on_verified"]) == (1,0,1)
        assert summary["verified_call_cost_microusd"] == 9 and summary["total_microusd_per_correct"] is None
        key = next(k for k in storage if "/icp-decision-" in k)
        storage[key] += b" "
        with pytest.raises(ValueError,match="did not match"):
            measure.report([dict(job,status=status,artifact_sha256=artifact)],objects)


def test_frontier_hashes_build_one_bank_per_pass(monkeypatch):
    bank = study.cases()
    cases = Mock(return_value=bank)
    monkeypatch.setattr(study, "cases", cases)
    initial = measure.frontier_initial_hashes.__wrapped__()
    assert cases.call_count == 1
    requests = measure.frontier_request_hashes.__wrapped__()
    assert cases.call_count == 2

    assert initial == {study.digest(measure.frontier_messages(cid)): cid for cid in bank}
    assert requests == {
        (model, cid): study.digest(measure.frontier_request(model, cid))
        for cid in bank for model in measure.all_frontier_routes()
    }


def test_frontier_icp_vault_gateway_worker_and_report(tmp_path, monkeypatch, capsys):
    from lab_arena import collection_broker, ranked_campaign
    from scripts.collection_icp_fit import cli
    canary_path = tmp_path / "frontier-canary.json"
    rem_path = tmp_path / "frontier-rem.json"
    assert cli(["plan", "--frontier", "--canary", "--receipt", str(canary_path)]) == 0
    canary_plan = json.loads(capsys.readouterr().out)
    assert canary_plan["selected_slots"] == 2 and canary_plan["selected_cap_microusd"] == 30_000
    assert cli(["plan", "--frontier", "--receipt", str(rem_path)]) == 0
    rem_plan = json.loads(capsys.readouterr().out)
    assert rem_plan["selected_slots"] == 94 and rem_plan["selected_cap_microusd"] == 1_410_000

    token = "x" * 40
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "1")
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", token)
    monkeypatch.setattr(gateway, "route_prices", lambda *a, **kw: {
        **dict.fromkeys(broker.PRICED_COMPONENTS, "0"), "prompt": "0.000002", "completion": "0.00001"})
    model = ranked_campaign.SOL
    wire = ranked_campaign.wire_bytes(measure.frontier_request(model, "ICP-s1"))
    scope = {"namespace": "evaluation", "purpose": "evaluation_chat_v1", "job": "job-f0",
             "lease": "sha256:" + "a" * 64, "request": "eval-0"}
    header = SimpleNamespace(provider="openrouter", miner_hotkey="hk")

    def native_consume(name, params):
        assert name == "collection_consume_evaluation_request_v2"
        assert params["p_scenario"] == "ICP-s1" and params["p_route"] == "azure"
        assert 0 < params["p_minimum"] <= ranked_campaign.ICP_FRONTIER_CAP_MICROUSD
        return {"authorized": True, "request_hash": params["p_hash"], "boot": params["p_boot"]}

    db_vault = SimpleNamespace(rpc=Mock(side_effect=native_consume))
    vault = object.__new__(Vault)
    vault.boot_id = "boot"
    vault._standing_decision = lambda doc: gateway.consume(db_vault, doc, envelope.reservation_mac(token.encode(), doc))
    assert vault._authorize_standing(scope, "POST", urlsplit("/api/v1/chat/completions"), wire, "sealed", header) is False

    job = dict(slot=0, batch_id=measure.frontier_batch_id(), mode="live", harness_commit=measure.SOURCE,
               scenario_id="ICP-s1", model=model, budget_microusd=15_000, price_microusd=0,
               reward_rate_bps=13000, job_id="job-f0", miner_hotkey="hotkey", owner_coldkey="owner", lease_token="test")
    reply = {"id": "gen-sol-1", "model": ranked_campaign.REVISIONS[model], "provider": "Azure",
             "openrouter_metadata": {"endpoints": {"available": [
                 {"selected": True, "model": ranked_campaign.REVISIONS[model], "provider": "Azure", "tag": "azure"}]}},
             "usage": {"cost": 0.0012}, "choices": [{"finish_reason": "stop",
                                                     "message": {"role": "assistant", "content": '{"action":"submit"}'}}]}
    intake = Mock(spec=["claim_pool", "credential", "complete"])
    intake.claim_pool.side_effect = [{"model": model}, job]
    intake.credential.return_value = "lov1.test"
    prices = {"models": {model: {**dict.fromkeys(broker.PRICED_COMPONENTS, "0"),
                                 "prompt": "0.000002", "completion": "0.00001"}},
              "endpoint_providers": {model: "Azure"}}
    monkeypatch.setattr(gateway, "client", lambda: object())
    monkeypatch.setattr(collection_broker.CollectionBroker, "_record_call", lambda self, *a, **kw: None)

    def send(**kwargs):
        if kwargs["method"] == "GET":
            return broker.ProviderResponse(404, {}, b"{}")
        assert kwargs["body"] == wire
        return broker.ProviderResponse(200, {}, ranked_campaign.wire_bytes(reply))

    monkeypatch.setattr(gateway, "VaultTransport", lambda scoped: SimpleNamespace(send=send))

    def worker_rpc(name, params):
        if name == "collection_reserve_call_v1":
            assert params["p_request"] == "eval-0" and 0 < params["p_amount"] <= 15_000
            return {"status": "reserved"}
        assert name == "collection_job_usage_v1"
        return {"settled_microusd": 1200, "inflight_calls": 0, "reserved_or_uncertain_microusd": 0,
                "providers": {"openrouter": {"used": 1, "inflight": 0}}}

    storage = {}
    objects = SimpleNamespace(put=storage.__setitem__, get_bounded=lambda key, limit: storage[key])
    spec = measure.load_frontier(measure.frontier_manifest())
    assert measure.run(spec, intake, SimpleNamespace(rpc=worker_rpc), objects, None, lambda m: prices,
                       lambda hk: SimpleNamespace(coldkey="owner"), lambda: 205) == 1
    _, _, status, quality, artifact, _ = intake.complete.call_args.args
    assert status == "accepted" and quality["training_status"] == "evaluation_only"
    summary = measure.report([dict(job, status=status, artifact_sha256=artifact)], objects, frontier=True)["models"][model]
    assert (summary["verified"], summary["correct"], summary["verified_call_cost_microusd"]) == (1, 1, 1200)


@pytest.mark.parametrize("roster", tuple(measure.FRONTIER_ROSTERS))
def test_every_frontier_icp_roster_loads_and_prices_cleanly(roster):
    import io
    from lab_arena import collection_prices, ranked_campaign
    from lab_arena.collection_governor import GovernedIntake
    from lab_arena.collection_intake import correction_pair

    _, models, routes, cap = measure.frontier_roster_config(roster)
    raw = measure.frontier_manifest(roster)
    spec = measure.load_frontier(raw)
    assert spec.batch_id == measure.frontier_batch_id(roster)
    assert measure.frontier_roster_for_batch(spec.batch_id) == roster
    assert len(spec.slots) == 96
    assert correction_pair(routes) is None

    from decimal import Decimal
    rows = {}
    for model, tag in routes.items():
        limits = ranked_campaign.provider_policy(model)["max_price"]
        rows[model] = dict(
            model_id=model, tag=tag, name="Provider | " + ranked_campaign.REVISIONS[model], status=0,
            safety_retention=False, quantization="fp8", provider_name="Provider " + tag,
            supported_parameters=sorted(ranked_campaign.REQUIRED_PARAMETERS),
            pricing={
                "prompt": str(Decimal(str(limits["prompt"])) / 1_000_000),
                "completion": str(Decimal(str(limits["completion"])) / 1_000_000),
            },
        )

    def catalog(request, timeout):
        url = request.full_url
        if url.endswith("/zdr"):
            return io.BytesIO(json.dumps({"data": list(rows.values())}).encode())
        model = url.split("/models/", 1)[1].rsplit("/endpoints", 1)[0]
        return io.BytesIO(json.dumps({"data": {"id": model, "endpoints": [rows[model]]}}).encode())

    governor = GovernedIntake(SimpleNamespace(), SimpleNamespace(), 1, routes, lambda: 1)
    orig_open = collection_prices.broker._DIRECT_URLOPEN
    collection_prices.broker._DIRECT_URLOPEN = catalog
    try:
        for model in models:
            priced = governor.prices(model)
            assert priced["endpoint_providers"] == {model: "Provider " + routes[model]}
            body = measure.frontier_request(model, "ICP-s1")
            reserve = broker.max_openrouter_cost_microusd(priced, model, body, max_output_tokens=body["max_tokens"])
            assert 0 < reserve <= cap
    finally:
        collection_prices.broker._DIRECT_URLOPEN = orig_open
