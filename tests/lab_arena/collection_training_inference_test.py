"""Exercise the production correction path with no network, paid key or provider."""
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from lab_arena import collection_vault
from lab_arena.api import create_app
from lab_arena.collection_broker import CollectionBroker, CollectionCallError
from lab_arena.collection_intake import STANDING_ROUTES
from lab_arena.lead_orders.vault_client import VaultClient, VaultUnavailable
from lab_arena.service import ArenaService
from lead_order_vault import envelope, provider_inference as inference
from lead_order_vault.vault import UpstreamResponse
from tests.lab_arena import collection_small_teacher_test as fixture
from tests.lead_order_vault import provider_inference_test as miner


def setup_worker(model, monkeypatch):
    spec = fixture.load_experiment(fixture.pack(), fixture.PROMPT)
    pricing = fixture.collection_prices.endpoint_prices(
        spec.routes, models=[fixture.SMALL], open_url=fixture.catalog(),
    )
    pricing["models"][model] = pricing["models"][fixture.SMALL]
    pricing["endpoint_providers"][model] = "Particle" if model != fixture.SMALL else "DeepInfra"
    job = dict(batch_id=spec.batch_id, mode="live", model=model, job_id=str(uuid4()),
               miner_hotkey=miner.HOTKEY, lease_token="lease1")
    signed = miner._document("openrouter", model, spec.batch_id, 1)
    vault = miner._vault(None)
    client = object.__new__(VaultClient)
    client._identity = dict(vault.identity(), boot_id=vault.boot_id, receipts={"public_key": vault.receipts_public_key})
    monkeypatch.setattr(client, "_pinned", lambda: None)
    monkeypatch.setattr(collection_vault, "client", lambda: client)
    monkeypatch.setattr(collection_vault, "route_prices", lambda m, *args, **kwargs: pricing["models"][m])
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "1")
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", miner.TOKEN)
    calls = {}

    def rpc(name, params):
        assert name not in calls
        calls[name] = params
        if name == "collection_reserve_call_v1":
            return {"status": "reserved", "logging_enforced": False}
        if name == "collection_consume_provider_inference_v1":
            c = params["p_claim"]
            reservation = calls["collection_reserve_call_v1"]
            assert c["request_hash"] == "sha256:" + reservation["p_hash"].removeprefix("sha256:")
            assert c["liability"]["max_charge_microusd"] == reservation["p_amount"]
            return {"authorized": True, "boot": c["boot"], "request_hash": c["request_hash"][7:],
                    "observe_credit": True}
        assert name in {"collection_record_vault_call_v1", "collection_record_call_usage_v1",
                        "collection_observe_job_credit_v1"}
        return True

    database = SimpleNamespace(rpc=rpc)
    intake = SimpleNamespace(training_credential=lambda *args: (signed["envelope"], signed["registration"]))
    worker = CollectionBroker(intake, database, None, job, pricing, objects=None, routes=spec.routes)
    service = object.__new__(ArenaService)
    service._store = SimpleNamespace(_transport=database)
    return worker, vault, client, service, signed, calls


def turn(model):
    return dict(model=model, max_tokens=8192, messages=[
        {"role": "user", "content": "Check fit"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "No evidence"},
    ], tools=[{"type": "function", "function": {"name": "lookup", "description": "Local lookup",
                                               "parameters": {"type": "object", "properties": {}}}}],
        tool_choice="auto", parallel_tool_calls=False)


@pytest.mark.parametrize("model", fixture.PAIR)
def test_worker_to_vault_to_http_gateway_and_signed_settlement(model, monkeypatch):
    worker, vault, client, service, signed, calls = setup_worker(model, monkeypatch)
    pin = STANDING_ROUTES[model]
    provider = worker.pricing["endpoint_providers"][model]
    proof = {"credit": 123}
    vault._standing_credit = lambda *args: proof
    with TestClient(create_app(service)) as gateway:
        def send(method, host, path, headers, body, timeout, maximum):
            if host == "gateway.subnet71.com":
                response = gateway.request(method, path, headers=headers, content=body)
                return UpstreamResponse(response.status_code, [], response.content)
            assert host == "openrouter.ai" and path == "/api/v1/chat/completions"
            assert "provider" not in calls and "collection_consume_provider_inference_v1" in calls
            calls["provider"] = json.loads(body)
            selected = dict(selected=True, provider=provider, model=pin.revision, tag=pin.tag)
            return UpstreamResponse(200, [("content-type", "application/json")], envelope.canonical({
                "id": "gen-test-123", "provider": provider, "model": model,
                "openrouter_metadata": {"endpoints": {"available": [selected]}},
                "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 12, "total_tokens": 32, "cost": 0.00002},
            }))

        def dispatch(path, document, timeout):
            assert path == "/v1/provider-inference"
            calls["request"] = document
            calls["response"] = vault.provider_inference_call(document)
            return calls["response"]

        vault._upstream = send
        monkeypatch.setattr(client, "_post", dispatch)
        assert worker.model_call("generate-2", turn(model))["id"] == "gen-test-123"
    assert calls["provider"]["provider"]["only"] == [pin.tag]
    claim = calls["collection_consume_provider_inference_v1"]["p_claim"]
    assert claim["training"]["catalog"] is (model != fixture.SMALL)
    assert claim["training"]["tokens"] == calls["provider"]["max_tokens"]
    assert claim["training"]["wire_bytes"] == len(envelope.canonical(calls["provider"]))
    receipt = calls["collection_record_vault_call_v1"]["p_receipt"]["document"]
    assert receipt["standing_request"] == "generate-2" and receipt["inference_model"] == model
    assert calls["collection_observe_job_credit_v1"]["p_proof"] == proof

    # A valid MAC over the wrong amount still cannot spend the reservation.
    low = {**claim, "liability": {**claim["liability"], "max_charge_microusd": 1}}
    with pytest.raises(ValueError, match="training_liability_too_low"):
        collection_vault.consume(worker.database, low, envelope.reservation_mac(miner.TOKEN.encode(), low))
    monkeypatch.setattr(client, "_post", lambda *args: dict(calls["response"], standing_credit={}))
    with pytest.raises(VaultUnavailable, match="receipt_invalid"):
        client.provider_inference(calls["request"])


@pytest.mark.parametrize("bad", ["vault", "unsealed", "consent", "purpose", "price", "effort", "tools"])
def test_rejection_happens_before_reservation(monkeypatch, bad):
    model = fixture.SMALL
    worker, vault, client, service, signed, calls = setup_worker(model, monkeypatch)
    body = turn(model)
    if bad == "vault":
        client._identity.pop("training_chat")
    elif bad == "unsealed":
        signed["envelope"] = "runtime-key"
    elif bad == "consent":
        signed["registration"]["body"]["provider_inference_consent"]["model"] = "other/name"
    elif bad == "price":
        monkeypatch.setattr(collection_vault, "route_prices", lambda *args, **kwargs: dict(
            worker.pricing["models"][model], prompt="10"))
    elif bad == "effort":
        body["reasoning"] = {"effort": "high", "exclude": False}
    elif bad == "tools":
        body["tools"] = [{"type": "web_search"}]
    with pytest.raises((VaultUnavailable, CollectionCallError, inference.InferenceError, ValueError)):
        worker.model_call("inference-x" if bad == "purpose" else "generate-1", body)
    assert not calls


def test_reasoning_surcharge_drift_is_rejected_before_reservation(monkeypatch):
    model = fixture.SMALL
    worker, _, _, _, _, calls = setup_worker(model, monkeypatch)
    # The three price ceilings on the wire are unchanged. The fresh catalog
    # charges additionally for reasoning, so the stale quote no longer covers it.
    monkeypatch.setattr(collection_vault, "route_prices", lambda *args, **kwargs: dict(
        worker.pricing["models"][model], internal_reasoning="0.000001"))
    monkeypatch.setattr(worker, "_reserve_for_call", lambda *args: pytest.fail("underfunded reservation"))
    with pytest.raises(ValueError, match="training_liability_too_low"):
        worker.model_call("generate-1", turn(model))
    assert not calls


def test_missing_capability_holds_only_paired_jobs_before_any_lease(monkeypatch):
    from lab_arena.collection_governor import GovernedIntake, HeldRoute
    from lab_arena.collection_intake import CollectionIntake

    spec = fixture.load_experiment(fixture.pack(), fixture.PROMPT)
    intake = GovernedIntake(None, None, 1, spec.routes, lambda: 1)
    client = object.__new__(VaultClient)
    client._identity = {"boot_id": str(uuid4())}
    monkeypatch.setattr(client, "_pinned", lambda: None)
    monkeypatch.setattr(collection_vault, "client", lambda: client)
    checked = []
    monkeypatch.setattr(intake, "_route_prices", lambda m, **kw: checked.append(m))
    monkeypatch.setattr(CollectionIntake, "claim_pool", lambda *args, **kw: "ordinary")
    with pytest.raises(HeldRoute) as failure:
        intake.prices(fixture.PAIR[1])
    assert checked == list(fixture.PAIR)
    assert failure.value.model == fixture.SMALL and failure.value.whole_pack
    assert failure.value.cause.code == "training_vault_unavailable"
    source = SimpleNamespace(raw={"followups": {"C4": list(fixture.PAIR)}})
    with pytest.raises(HeldRoute):
        intake.claim_pool(source, "harness", expected_model=fixture.programs.INKLING_STUDENT)
    source.raw["followups"] = ["C4"]
    assert intake.claim_pool(source, "harness", expected_model=fixture.programs.INKLING_STUDENT) == "ordinary"


def test_pair_hold_does_not_retry_the_control_or_stop_the_lane(tmp_path):
    from lab_arena.collection_governor import HeldRoute
    from lab_arena.collection_prices import CatalogError
    from scripts.prepare_collection_experiment import store_private_json
    from scripts.run_locked_collection import poll_pool_experiments

    raw = fixture.pack()
    spec = fixture.load_experiment(raw, fixture.PROMPT)
    store_private_json(tmp_path / (spec.batch_id + ".json"), raw)
    attempts = []

    def run(pack, *, before_claim):
        attempts.append(pack)
        raise HeldRoute(fixture.SMALL, CatalogError("training_vault_unavailable", "fixture"), whole_pack=True)

    db = SimpleNamespace(rpc=lambda *args: "open")
    assert poll_pool_experiments(fixture.PROMPT, tmp_path, db, run, lane=1, fundable=100000) == 0
    assert len(attempts) == 1


def test_generic_inference_cannot_claim_training_wire_options(monkeypatch):
    model = fixture.SMALL
    worker, _, _, _, signed, calls = setup_worker(model, monkeypatch)
    requests = []

    def capture(request_id, provider, url, content, reserve, **kwargs):
        requests.append(content)
        return {"choices": [{"message": {"content": "ok"}}]}

    worker._call = capture
    worker.model_call("generate-1", turn(model))
    wire, = requests
    assert inference.training_chat(wire, "generate-1")["provider_route"] == fixture.PIN.tag
    with pytest.raises(inference.InferenceError):
        inference.training_chat(wire, "inference-1")
    for extra in [{"plugins": [{"id": "web"}]}, {"tools": [{"type": "web_search"}]},
                  {"messages": [{"role": "assistant", "content": ""}]},
                  {"provider": {**json.loads(wire)["provider"], "allow_fallbacks": True}}]:
        with pytest.raises(inference.InferenceError):
            inference.training_chat(envelope.canonical(dict(json.loads(wire), **extra)), "generate-1")
    assert not calls


def test_training_wire_takes_every_shared_chat_option(monkeypatch):
    model = fixture.SMALL
    worker, _, _, _, signed, calls = setup_worker(model, monkeypatch)
    requests = []
    worker._call = lambda request_id, provider, url, content, reserve, **kwargs: (
        requests.append(content) or {"choices": [{"message": {"content": "ok"}}]})
    worker.model_call("generate-1", turn(model))
    base = json.loads(requests[0])
    for extra in [{"top_k": 40, "stop": ["END"], "verbosity": "high", "min_p": 0.05},
                  {"reasoning": {"effort": "xhigh", "exclude": False}},
                  {"reasoning": {"effort": "none", "exclude": False}},
                  {"max_tokens": 131_072}]:
        inference.training_chat(envelope.canonical(dict(base, **extra)), "generate-1")
    blocks = [{"type": "reasoning.text", "text": "t", "signature": "s", "format": "anthropic-claude-v1",
               "index": 0}, {"type": "reasoning.encrypted", "data": "opaque", "id": None}]
    turns = base["messages"] + [{"role": "assistant", "content": "ok", "reasoning_details": blocks},
                                {"role": "user", "content": "next"}]
    inference.training_chat(envelope.canonical(dict(base, messages=turns)), "generate-1")
    for details in ("x", [], [{"type": "web"}], [{"type": "reasoning.text", "text": {"nested": 1}}],
                    [{"type": "reasoning.x"}], [{"type": "reasoning.text", "cache_control": "ephemeral"}]):
        bad = base["messages"] + [{"role": "assistant", "content": "ok", "reasoning_details": details},
                                  {"role": "user", "content": "next"}]
        with pytest.raises(inference.InferenceError):
            inference.training_chat(envelope.canonical(dict(base, messages=bad)), "generate-1")
    # Search-billed models charge per search, outside max_price.
    for model in ("future/model:online", "openrouter/auto", "perplexity/sonar-deep-research",
                  "perplexity/sonar", "openai/o3-deep-research", "openai/gpt-4o-mini-search-preview"):
        with pytest.raises(inference.InferenceError):
            inference.training_chat(envelope.canonical(dict(base, model=model)), "generate-1")
    # The claim reports the effort, so reasoning keeps its exact visible shape.
    for extra in [{"reasoning": {"effort": "low", "exclude": True}}, {"reasoning": {"enabled": False}},
                  {"reasoning": {"effort": "ultra", "exclude": False}}, {"verbosity": "loud"},
                  {"logprobs": True}, {"max_tokens": 131_073}, {"logit_bias": {}},
                  {"temperature": 10**400}]:
        with pytest.raises(inference.InferenceError):
            inference.training_chat(envelope.canonical(dict(base, **extra)), "generate-1")
    assert not calls
