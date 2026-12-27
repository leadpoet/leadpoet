"""Exercise the production worker, replay, settlement and gateway admission without provider calls."""
import json
import os
from hashlib import sha256
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest

from lab_arena import collection_ranked_spec as spec
from lab_arena import collection_ranked_worker as worker
from lab_arena import collection_vault as gateway
from lab_arena import ranked_campaign, ranked_cases
from lead_order_vault import envelope


class Objects(dict):
    def put(self, key, value):
        self[key] = value

    def get_bounded(self, key, maximum):
        value = self[key]
        assert len(value) <= maximum
        return value


def test_report_compares_only_cases_completed_by_both_models(monkeypatch):
    batch = spec.batch_id(True)
    jobs = []
    artifacts = {}
    for slot, accepted in [(0, 4), (1, 6), (2, 9), (5, 3)]:
        job_id = str(slot)
        jobs.append(dict(job_id=job_id, slot=slot, batch_id=batch, model=ranked_campaign.MODELS[slot % 2],
                         scenario_id=f"RP-s{slot // 2 + 1}", status="accepted", artifact_sha256="a" * 64))
        grade = {"accepted": accepted, "violations": []}
        artifacts[job_id] = dict(job_id=job_id, slot=slot, grade=grade, settled_microusd=5,
                                 exchanges=[{"cost_microusd": 5, "grade": grade}])
    monkeypatch.setattr(worker, "read_artifact", lambda objects, batch, job, *rest: artifacts[job])
    monkeypatch.setattr(worker.native, "load_case", lambda *args, **kwargs: None)
    def replay(fixture, model, exchanges, *, public_actions):
        assert public_actions
        return exchanges[0]["grade"]
    monkeypatch.setattr(worker, "replay", replay)
    report = worker.report_jobs(None, jobs, {}, public_actions=True)
    assert report["matched_cases_verified"] == 1
    assert report["mini_accepted_on_matched_cases"] == 1
    assert report["accepted_lead_difference_vs_mini"] == {ranked_campaign.SONNET: 3, ranked_campaign.OPUS: 5}


@pytest.mark.parametrize("finish,mini,ready", [
    ("invalid_actions", None, False), ("submitted", None, True), ("submitted", 1, True)
])
def test_bounded_report_retains_zero_scores_and_requires_real_bills_and_submissions(monkeypatch, finish, mini, ready):
    batch = spec.batch_id(bounded_actions=True)
    jobs = [dict(job_id=str(i), slot=i, batch_id=batch, model=model, scenario_id="RP-s1",
                 status="accepted", artifact_sha256="a" * 64) for i, model in enumerate(ranked_campaign.MODELS)]
    def read(objects, batch, job, *args):
        grade = {"finish": finish, "accepted": 0, "violations": []}
        return dict(slot=int(job), job_id=job, grade=grade, exchanges=[dict(cost_microusd=5, grade=grade)],
                    settled_microusd=5)
    monkeypatch.setattr(worker, "read_artifact", read)
    monkeypatch.setattr(worker.native, "load_case", lambda *args, **kwargs: None)
    monkeypatch.setattr(worker, "replay", lambda fixture, model, xs, **kwargs: xs[0]["grade"])
    report = worker.report_jobs(None, jobs, {}, bounded_actions=True, mini_canary=mini)
    assert report["total_slots"] == 2
    assert report["both_canary_submissions_and_bills_verified"] is ready
    assert report["matched_cases_verified"] == 1 and report["mini_accepted_on_matched_cases"] == mini
    assert all(delta == (None if mini is None else -1) for delta in report["accepted_lead_difference_vs_mini"].values())


@pytest.mark.parametrize("bounded", [False, True])
def test_gateway_binds_model_case_schema_lease_and_bill(monkeypatch, bounded):
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "1")
    token = "unit-test-only-gateway-authentication"
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", token)
    monkeypatch.setattr(gateway, "route_prices", lambda *args, **kwargs: {"internal_reasoning": "0"})
    monkeypatch.setattr(gateway, "_ranked_wire_hash", lambda *args: "a" * 64)
    case = ranked_cases.cases(bounded)[0]
    model = ranked_campaign.SONNET
    doc = dict(namespace="evaluation", purpose="evaluation_chat_v1", request="eval-1",
               job="job", lease="lease", boot="boot", envelope_hash="b" * 64, hotkey="miner",
               request_hash="a" * 64, model=model, route=ranked_campaign.ROUTES[model],
               limits=ranked_campaign.provider_policy(model)["max_price"], tokens=4096,
               initial_messages_sha256="sha256:" + case.ranked_initial_messages_sha256,
               response_schema_sha256="sha256:" + ranked_cases.ACTION_SCHEMA_SHA256, wire_bytes=512,
               assistant_history=["visible previous action"], previous_transcript_prefix_sha256="sha256:" + "c" * 64,
               previous_assistant_content_sha256="sha256:" + "d" * 64)
    calls = []

    def rpc(name, args):
        calls.append((name, args))
        return dict(authorized=True, request_hash=args["p_hash"], boot=args["p_boot"])

    def consume(document, db=rpc):
        return gateway.consume(SimpleNamespace(rpc=db), document, envelope.reservation_mac(token.encode(), document))

    accepted = consume(doc)
    name, args = calls[0]
    if bounded:
        assert name == "collection_consume_evaluation_request_v1"
        assert args["p_batch"] == spec.batch_id(bounded_actions=True)
    else:
        assert name == "collection_consume_evaluation_request_v2"
        assert "p_batch" not in args
    assert (args["p_scenario"], args["p_model"]) == ("RP-s1", model)
    assert args["p_previous_transcript_prefix_sha256"] == doc["previous_transcript_prefix_sha256"]
    assert args["p_previous_assistant_content_sha256"] == doc["previous_assistant_content_sha256"]
    assert args["p_minimum"] > 0
    assert all(accepted[field] == doc[field] for field in ("request_hash", "limits", "initial_messages_sha256"))
    for change in [dict(request="eval-64"), dict(model="other"), dict(initial_messages_sha256="unassigned"),
                   dict(response_schema_sha256="different"), dict(namespace="training"), dict(assistant_history=[]),
                   dict(request_hash="f" * 64)]:
        with pytest.raises(ValueError):
            consume(dict(doc, **change))
    assert len(calls) == 1
    with pytest.raises(ValueError, match="receipt"):
        consume(doc, lambda *args: dict(authorized=True, request_hash="wrong", boot="boot"))


@pytest.mark.parametrize("failure", [None, "uncertain", "wrong_rate", "duplicate_generation", "first_call", "stop"])
@pytest.mark.parametrize("revised", [False, True])
def test_worker_replays_each_turn_and_settles_only_a_complete_original_bill(monkeypatch, failure, revised):
    experiment = spec.load(spec.plan(public_actions=revised)[0])
    case, arm, _ = experiment.slots[0]
    model = arm["model"]
    job = dict(job_id="job-1", lease_token="lease", slot=0, mode="live", batch_id=experiment.batch_id,
               model=model, scenario_id=case["scenario_id"], harness_commit=ranked_cases.HARNESS_COMMIT,
               price_microusd=0, budget_microusd=arm["budget_microusd"], reward_rate_bps=13000,
               miner_hotkey="miner", owner_coldkey="owner")
    if failure == "wrong_rate":
        job["reward_rate_bps"] = 12500
    completed = []
    intake = SimpleNamespace(claim_pool=lambda *args, **kw: job, complete=lambda *args: completed.append(args))
    objects = Objects()
    monkeypatch.setattr(worker.native, "load_case", lambda *args, **kwargs: case)

    def native_loop(fixture, model, call, *, public_actions):
        # A small stateful loop exercises production replay independently of the protected fixture checkout.
        assert public_actions is revised
        first = call({"model": model, "messages": ["start"]})
        second = call({"model": model, "messages": ["start", first["action"]]})
        return {"finish": "submitted", "counts": {"requests": 2}, "accepted": second["accepted"], "violations": []}

    def routed(broker, index, body, timeout):
        assert 0 < timeout <= 100
        if failure == "first_call" and index == 0:
            raise RuntimeError("provider response must stay private")
        response = {"action": "verify"} if index == 0 else {"accepted": 3}
        wire, raw = ranked_campaign.wire_bytes(body), json.dumps(response).encode()
        broker.record_exchange(f"eval-{index}", sha256(wire).hexdigest(), sha256(raw).hexdigest(),
                               200, 25, "gen-" + str(0 if failure == "duplicate_generation" else index), wire, raw,
                               vault_receipt={"signature": f"private-{index}"})
        if failure == "stop":
            raise SystemExit(19)
        return response

    def usage(adapter):
        return {"providers": {"openrouter": {"used": 2, "inflight": 0}}, "settled_microusd": 50,
                "reserved_or_uncertain_microusd": 25 if failure == "uncertain" else 0, "inflight_calls": 0}

    monkeypatch.setattr(worker.native, "run_case", native_loop)
    monkeypatch.setattr(worker.CollectionBroker, "ranked_evaluation_call", routed)
    monkeypatch.setattr(worker.CollectionBroker, "usage", usage)
    args = (experiment, None, intake, None, objects, None, {}, lambda _: SimpleNamespace(coldkey="owner"), lambda: 1)
    if failure == "stop":
        from lab_arena.collection_journal import WorkflowJournal

        with pytest.raises(SystemExit) as stop:
            worker.execute(*args)
        assert stop.value.code == 19 and not completed
        pointer = f"collection/{job['batch_id']}/{job['job_id']}/saved/wire-eval-0.json"
        assert pointer in objects and len(objects) == 2
        wire = ranked_campaign.wire_bytes({"model": model, "messages": ["start"]})
        journal = WorkflowJournal(objects, job["batch_id"], job["job_id"])
        doc = journal.read_campaign_exchange("eval-0", sha256(wire).hexdigest())
        assert doc["request_utf8"].encode() == wire
        assert doc["body_utf8"] == json.dumps({"action": "verify"})
        assert doc["vault_receipt"] == {"signature": "private-0"}
        assert doc["miner_cost_microusd"] == 25 and doc["provider_generation_id"] == "gen-0"
        with pytest.raises(ValueError):
            journal.read_campaign_exchange("eval-0", "1" * 64)
        return
    if failure:
        with pytest.raises(RuntimeError if failure == "first_call" else ValueError):
            worker.execute(*args)
        assert len(completed) == 1 and completed[0][2] == "failed"
        if failure == "first_call":
            [artifact] = objects.values()
            stored = json.loads(artifact)
            assert stored["exchanges"] == []
            assert stored["usage"]["settled_microusd"] == 50
            assert b"provider response must stay private" not in artifact
            assert completed[0][4] == "sha256:" + sha256(artifact).hexdigest()
        if failure == "uncertain":
            [artifact] = [v for k, v in objects.items() if "/ranked-interruption-" in k]
            assert [turn.get("vault_receipt") for turn in json.loads(artifact)["exchanges"]] == [
                {"signature": "private-0"}, {"signature": "private-1"}
            ]
        return
    assert worker.execute(*args) == 1
    [graded] = [v for k, v in objects.items() if "/ranked-evaluation-" in k]
    assert len(objects) == 5 and b"private-" not in graded
    assert sha256(graded).hexdigest() == completed[0][4].removeprefix("sha256:")
    assert all(b"private-" not in v for k, v in objects.items() if "/wire-eval-" not in k)
    assert len(completed) == 1 and completed[0][2] == "accepted"
    assert completed[0][3]["training_status"] == "evaluation_only"
    report = worker.report_jobs(None, [dict(job, status="accepted", artifact_sha256=completed[0][4])],
                                objects, public_actions=revised)
    result = report["models"][model]
    assert "private-" not in json.dumps(report)
    assert report["matched_cases_verified"] == 0
    assert all(delta is None for delta in report["accepted_lead_difference_vs_mini"].values())
    assert (result["accepted_leads"], result["lead_slots_graded"], result["settled_microusd_on_verified"]) == (3, 20, 50)


@pytest.mark.skipif(not os.getenv("LEADPOET_RANKED_HARNESS"), reason="requires the pinned Poet checkout")
@pytest.mark.parametrize("bounded", [False, True])
def test_original_two_turn_wire_is_accepted_by_vault_and_gateway(monkeypatch, bounded):
    from lead_order_vault.vault import Vault
    harness = worker.native.load_harness(os.environ["LEADPOET_RANKED_HARNESS"])
    monkeypatch.setenv("LAB_ARENA_RANKED_HARNESS", os.environ["LEADPOET_RANKED_HARNESS"])
    first = ranked_cases.cases(bounded)[0]
    fixture = worker.native.load_case(harness, first.market, first.seed, bounded_actions=bounded)
    token = "unit-test-only-gateway-authentication"
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "1")
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", token)
    monkeypatch.setattr(gateway, "route_prices", lambda *args, **kwargs: {"internal_reasoning": "0"})
    paid = []

    def consume(name, args):
        assert args["p_scenario"] == "RP-s1"
        if bounded:
            assert name == "collection_consume_evaluation_request_v1"
            assert args["p_batch"] == spec.batch_id(bounded_actions=True)
        else:
            assert name == "collection_consume_evaluation_request_v2"
            assert "p_batch" not in args
        paid.append(args["p_request"])
        return dict(authorized=True, request_hash=args["p_hash"], boot=args["p_boot"], observe_credit=True)

    vault = object.__new__(Vault)
    vault.boot_id = "boot1"
    vault._standing_decision = lambda doc: gateway.consume(SimpleNamespace(rpc=consume), doc,
                                                           envelope.reservation_mac(token.encode(), doc))

    def recorded_provider(body):
        scope = {"namespace": "evaluation", "purpose": "evaluation_chat_v1", "job": "job1",
                 "lease": "lease", "request": "eval-" + str(len(paid))}
        header = SimpleNamespace(provider="openrouter", miner_hotkey="miner")
        if len(paid) == 1:
            edited = json.loads(ranked_campaign.wire_bytes(body))
            wrapper = json.loads(edited["messages"][-1]["content"])
            wrapper["tool_results"][0]["result"]["extra"] = "out-of-scope test input"
            edited["messages"][-1]["content"] = json.dumps(wrapper, sort_keys=True, separators=(",", ":"))
            from lead_order_vault.vault import VaultError
            with pytest.raises(VaultError, match="evaluation_reservation_unavailable"):
                vault._authorize_standing(scope, "POST", urlsplit("/api/v1/chat/completions"),
                                          ranked_campaign.wire_bytes(edited), "sealed", header)
            assert paid == ["eval-0"]
        assert vault._authorize_standing(scope, "POST", urlsplit("/api/v1/chat/completions"),
                                         ranked_campaign.wire_bytes(body), "sealed", header)
        action = {"name": "list_directory", "arguments": {}} if len(paid) == 1 else {"name": "submit", "arguments": {"slots": []}}
        return {"model": body["model"], "usage": {"prompt_tokens": 5, "completion_tokens": 2,
                "completion_tokens_details": {"reasoning_tokens": 1}},
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant",
                              "reasoning": "private provider metadata",
                              "content": json.dumps({"calls": [action]})}}]}

    grade = worker.native.run_case(fixture, ranked_campaign.SONNET, recorded_provider, public_actions=True)
    assert grade["finish"] == "submitted" and paid == ["eval-0", "eval-1"]
    assert grade["counts"]["output_tokens"] == 4 and "private provider metadata" not in json.dumps(grade)
    for g0_model in ranked_campaign.GATE0_MODELS:
        g0_grade = worker.native.run_case(
            fixture,
            g0_model,
            lambda body: {
                "model": body["model"],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant",
                              "content": json.dumps({"calls": [{"name": "submit", "arguments": {"slots": []}}]})}}],
            },
            public_actions=True,
        )
        assert g0_grade["finish"] == "submitted" and g0_grade["model"] == g0_model


def test_gate0_mini_sol_gateway_and_paired_report(monkeypatch):
    monkeypatch.setenv("LAB_ARENA_STANDING_VAULT", "1")
    token = "unit-test-only-gateway-authentication"
    monkeypatch.setenv("LEAD_ORDER_VAULT_CALLER_TOKEN", token)
    monkeypatch.setattr(gateway, "route_prices", lambda *args, **kwargs: {"internal_reasoning": "0"})
    monkeypatch.setattr(gateway, "_ranked_wire_hash", lambda *args, **kwargs: "a" * 64)
    case = ranked_cases.cases(True)[0]
    for model, expected_route in (
        (ranked_campaign.MINI, "primeintellect/flex"),
        (ranked_campaign.SOL, "azure"),
        (ranked_campaign.QWEN27B, "deepinfra/fp8"),
        (ranked_campaign.DEEPSEEK_V4_PRO, "deepinfra/fp8"),
    ):
        doc = dict(namespace="evaluation", purpose="evaluation_chat_v1", request="eval-0",
                   job="job-g0", lease="lease", boot="boot", envelope_hash="b" * 64, hotkey="miner",
                   request_hash="a" * 64, model=model, route=expected_route,
                   limits=ranked_campaign.provider_policy(model)["max_price"],
                   tokens=ranked_campaign.ranked_max_output_tokens(model),
                   initial_messages_sha256="sha256:" + case.ranked_initial_messages_sha256,
                   response_schema_sha256="sha256:" + ranked_cases.STRICT_ACTION_SCHEMA_SHA256, wire_bytes=512,
                   assistant_history=[])
        calls = []
        def rpc(name, args):
            calls.append((name, args))
            return dict(authorized=True, request_hash=args["p_hash"], boot=args["p_boot"])
        accepted = gateway.consume(SimpleNamespace(rpc=rpc), doc, envelope.reservation_mac(token.encode(), doc))
        assert calls[0][0] == "collection_consume_evaluation_request_v2"
        assert (calls[0][1]["p_model"], calls[0][1]["p_route"], accepted["authorized"]) == (model, expected_route, True)

    batch = spec.batch_id(gate0=True)
    jobs = [
        dict(job_id="0", slot=0, batch_id=batch, model=ranked_campaign.MINI, scenario_id="RP-s1",
             status="accepted", artifact_sha256="a" * 64),
        dict(job_id="1", slot=1, batch_id=batch, model=ranked_campaign.SOL, scenario_id="RP-s1",
             status="accepted", artifact_sha256="a" * 64),
    ]
    grades = {"0": {"finish": "submitted", "accepted": 5, "violations": []},
              "1": {"finish": "submitted", "accepted": 12, "violations": []}}
    monkeypatch.setattr(worker, "read_artifact", lambda objects, b, job, *r: dict(
        slot=int(job), job_id=job, grade=grades[job], exchanges=[dict(cost_microusd=10, grade=grades[job])],
        settled_microusd=10))
    monkeypatch.setattr(worker.native, "load_case", lambda *a, **kw: None)
    monkeypatch.setattr(worker, "replay", lambda fixture, model, xs, **kw: xs[0]["grade"])
    rep = worker.report_jobs(None, jobs, {}, gate0=True)
    assert rep["both_canary_submissions_and_bills_verified"] is True
    assert rep["matched_cases_verified"] == 1 and rep["mini_accepted_on_matched_cases"] == 5
    assert rep["accepted_lead_difference_vs_mini"] == {ranked_campaign.MINI: 0, ranked_campaign.SOL: 7}
    v1_manifest, v1_batch, _ = spec.plan(gate0=True, cohort="gate0_mini_sol_v1")
    assert spec.load(v1_manifest).batch_id == v1_batch != batch


@pytest.mark.parametrize(
    ("plan_kwargs", "slot", "expected_model", "expected_timeout", "expected_episode_seconds"),
    [
        ({"mini_qwen": True}, 1, ranked_campaign.QWEN27B, 300, ranked_campaign.LONG_SECONDS_PER_EPISODE),
        ({"kimi_flash": True}, 0, ranked_campaign.KIMI_K31_PRO, 240, ranked_campaign.EXTENDED_SECONDS_PER_EPISODE),
        ({"sonnet_kimi_recovery": True}, 0, ranked_campaign.KIMI_K31_PRO, 240, ranked_campaign.LONG_SECONDS_PER_EPISODE),
        ({"sonnet_kimi_recovery": True}, 1, ranked_campaign.SONNET, 240, ranked_campaign.LONG_SECONDS_PER_EPISODE),
        ({"small_nemotron_recovery": True}, 0, ranked_campaign.INKLING_SMALL, 240, ranked_campaign.LONG_SECONDS_PER_EPISODE),
        ({"small_nemotron_recovery": True}, 1, ranked_campaign.NEMOTRON_SUPER, 240, ranked_campaign.LONG_SECONDS_PER_EPISODE),
        ({"small_nemotron": True}, 1, ranked_campaign.NEMOTRON_SUPER, 240, ranked_campaign.EXTENDED_SECONDS_PER_EPISODE),
        ({"mini_luna": True}, 1, ranked_campaign.LUNA, 240, ranked_campaign.EXTENDED_SECONDS_PER_EPISODE),
        ({"submit_checks": True}, 1, ranked_campaign.MINI, 240, ranked_campaign.EXTENDED_SECONDS_PER_EPISODE),
        ({"qwen_submit_checks": True}, 1, ranked_campaign.QWEN27B, 300, ranked_campaign.LONG_SECONDS_PER_EPISODE),
    ],
)
def test_extended_ranked_episode_uses_reasoning_per_call_timeout_within_vault_ceiling(
    monkeypatch, plan_kwargs, slot, expected_model, expected_timeout, expected_episode_seconds
):
    from lead_order_vault import provider_inference

    experiment = spec.load(spec.plan(**plan_kwargs)[0])
    case, arm, _ = experiment.slots[slot]
    assert arm["model"] == expected_model
    job = dict(
        job_id="job-ext", lease_token="lease", slot=slot, mode="live", batch_id=experiment.batch_id,
        model=expected_model, scenario_id=case["scenario_id"], harness_commit=ranked_cases.HARNESS_COMMIT,
        price_microusd=0, budget_microusd=arm["budget_microusd"], reward_rate_bps=13000,
        miner_hotkey="miner", owner_coldkey="owner",
    )
    completed = []
    seen_timeouts = []
    intake = SimpleNamespace(claim_pool=lambda *args, **kw: job, complete=lambda *args: completed.append(args))
    objects = Objects()
    monkeypatch.setattr(worker.native, "load_case", lambda *args, **kwargs: case)

    def native_loop(fixture, model, call, *, public_actions, contract=None, checks=None, provider_routes=None):
        assert provider_routes == ({ranked_campaign.KIMI_K31_PRO: "fireworks"}
                                   if plan_kwargs.get("sonnet_kimi_recovery") else None)
        assert public_actions is True
        assert contract is not None and contract.SECONDS_PER_EPISODE == expected_episode_seconds
        call({"model": model, "messages": ["start"]})
        return {"finish": "submitted", "counts": {"requests": 1}, "accepted": 2, "violations": []}

    def routed(broker, index, body, timeout):
        seen_timeouts.append(timeout)
        assert expected_timeout - 5 < timeout <= expected_timeout <= provider_inference.MAX_TIMEOUT_SECONDS
        response = {"accepted": 2}
        wire, raw = ranked_campaign.wire_bytes(body), json.dumps(response).encode()
        broker.record_exchange(f"eval-{index}", sha256(wire).hexdigest(), sha256(raw).hexdigest(),
                               200, 25, f"gen-{index}", wire, raw)
        return response

    monkeypatch.setattr(worker.native, "run_case", native_loop)
    monkeypatch.setattr(worker, "replay", lambda *a, **kw: {
        "finish": "submitted", "counts": {"requests": 1}, "accepted": 2, "violations": []})
    monkeypatch.setattr(worker.CollectionBroker, "ranked_evaluation_call", routed)
    monkeypatch.setattr(worker.CollectionBroker, "usage", lambda _self: {
        "providers": {"openrouter": {"used": 1, "inflight": 0}},
        "settled_microusd": 25, "reserved_or_uncertain_microusd": 0, "inflight_calls": 0,
    })
    assert worker.execute(
        experiment, None, intake, None, objects, None, {}, lambda _: SimpleNamespace(coldkey="owner"), lambda: 1
    ) == 1
    assert len(seen_timeouts) == 1 and completed[0][2] == "accepted"
