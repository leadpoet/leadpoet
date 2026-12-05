import copy
from hashlib import sha256
import json
from types import SimpleNamespace
from urllib.parse import urlsplit
from unittest.mock import Mock

import pytest

from lab_arena import broker, collection_icp_fit as measure, collection_vault as gateway
from lab_arena.collection_broker import CollectionCallError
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
    monkeypatch.setattr(gateway,"route_prices",lambda *args:dict.fromkeys(broker.PRICED_COMPONENTS,"0"))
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


@pytest.mark.parametrize("fault", [None,"provider","revision","choice","missing_cost","raw_key"])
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
    monkeypatch.setattr(collection_broker.CollectionBroker,"_record_call",lambda self,*a,**kw: ledger.append(kw))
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
        return {"settled_microusd":9,"inflight_calls":0,"reserved_or_uncertain_microusd":0,
                "providers":{"openrouter":{"used":1,"inflight":0}}}
    storage = {}
    objects = SimpleNamespace(put=storage.__setitem__, get_bounded=lambda key, limit:storage[key])
    args = (measure.load(study.manifest()),intake,SimpleNamespace(rpc=rpc),objects,None,lambda model:prices,
            lambda hk:SimpleNamespace(coldkey="owner"),lambda:201)
    if fault:
        with pytest.raises((ValueError,CollectionCallError)):
            measure.run(*args)
        assert intake.complete.call_args.args[2] == "failed" and not storage
        assert len([s for s in sends if s["method"]=="POST"]) == (0 if fault=="raw_key" else 1)
        if fault=="missing_cost": assert ledger[0]["p_cost"] is None
    else:
        assert measure.run(*args) == 1
        _,_,status,quality,artifact,_ = intake.complete.call_args.args
        assert quality["training_status"] == "evaluation_only" and status == "accepted"
        summary = measure.report([dict(job, status=status,artifact_sha256=artifact)],objects)["models"][study.JEV]
        assert (summary["verified"],summary["correct"],summary["missed_submits_on_verified"]) == (1,0,1)
        assert summary["verified_call_cost_microusd"] == 9 and summary["total_microusd_per_correct"] is None
        key = next(iter(storage))
        storage[key] += b" "
        with pytest.raises(ValueError,match="did not match"):
            measure.report([dict(job,status=status,artifact_sha256=artifact)],objects)


def test_paired_jev_report_uses_the_same_verified_cases_for_both_models():
    storage = {}
    objects = SimpleNamespace(put=storage.__setitem__, get_bounded=lambda key, limit: storage[key])
    jobs = []
    # Both right, Mini only right, Jev only right, both wrong, then one-sided cases.
    for slot, correct in enumerate((True, True, True, False, False, True, False, False, True, None, None, True)):
        job = job_for(slot)
        if correct is None:
            jobs.append(dict(job, status="failed"))
            continue
        model, cid = job["model"], job["scenario_id"]
        expected = study.cases()[cid][1]
        action = expected if correct else next(key for key in study.CHOICES if key != expected)
        if model == study.JEV:
            response = {"answers": {"action": {"type": "choice", "choice": action}}}
        else:
            response = {"choices": [{"finish_reason": "stop", "message": {"content": action}}]}
        wire = study.encoded(response)
        receipt = dict(job, case_id=cid, action=action, response=wire.decode(),
                       response_sha256=sha256(wire).hexdigest(), request_sha256=study.request_hashes()[model, cid],
                       cost_microusd=slot + 1, elapsed_ms=5)
        ref = measure.store_artifact(objects, job["batch_id"], job["job_id"], "icp-decision", receipt)
        jobs.append(dict(job, status="accepted", artifact_sha256=ref["sha256"]))
    result = measure.report(list(reversed(jobs)), objects)
    paired = result["paired_with_jev"]
    assert paired["coverage"] == {"both_verified": 4, "mini_only_verified": 1, "jev_only_verified": 1, "neither_verified": 42}
    assert paired["exact_action"] == {"both_correct": 1, "mini_only_correct": 1, "jev_only_correct": 1, "neither_correct": 1}
    assert paired["verified_cost_microusd"] == {study.MINI: 16, study.JEV: 20}
    assert paired["completed_edit_pairs"] == 2
    assert result["models"][study.MINI]["total_microusd_per_correct"] is None
    empty = measure.report([], objects)["paired_with_jev"]
    assert empty["coverage"]["neither_verified"] == 48
    assert empty["coverage"]["both_verified"] == empty["completed_edit_pairs"] == 0
