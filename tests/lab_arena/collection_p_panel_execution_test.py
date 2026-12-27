"""The P-panel worker, its broker turn and its report, without provider calls."""
from contextlib import nullcontext
from hashlib import sha256
import json
from types import SimpleNamespace

import pytest

from lab_arena import collection_broker
from lab_arena import collection_p_panel_spec as spec
from lab_arena import collection_p_panel_worker as worker
from lab_arena import p_panel_campaign as campaign
from lab_arena import p_panel_cases as cases
from lab_arena import ranked_campaign
from lab_arena.collection_workflow import store_artifact
from lab_arena.ranked_campaign import MINI, REVISIONS, SONNET, digest

# Built before any test replaces the engine, so the frozen plans never see a stub.
EXPERIMENT = spec.load(spec.plan("price_check")[0])
TEACHER = {stage: spec.load(spec.plan(stage)[0]) for stage in spec.TEACHER_STAGES if stage.endswith("_price_check")}
worker.stage_batches()
OPENING = [{"role": "system", "content": "Use the tools, then answer."}, {"role": "user", "content": "Find it."}]
FORMAT = {"type": "json_schema", "json_schema": {"name": "actions", "strict": True, "schema": {"type": "object"}}}
LOOKUP = json.dumps({"calls": [{"name": "lookup", "arguments": {"q": "owner"}}], "answer": None})
FINAL = json.dumps({"calls": [], "answer": "Dana Reyes"})


class Objects(dict):
    def put(self, key, value):
        self[key] = value

    def get_bounded(self, key, maximum):
        value = self[key]
        assert len(value) <= maximum
        return value


def stub_engine(monkeypatch):
    def registered(unit, protocol="v1"):
        return {"unit": unit, "scenario_id": cases.scenario_id(unit), "task_sha256": "a" * 64,
                "initial_messages_sha256": digest(OPENING), "action_schema_sha256": digest(FORMAT)}

    def advance(root, unit, contents, *, end=None, protocol="v1"):
        assert protocol == "v1"
        messages = [dict(m) for m in OPENING]
        for index, content in enumerate(contents):
            action = json.loads(content)
            if not action["calls"]:
                passed = action["answer"] == "Dana Reyes"
                return {**{k: registered(unit)[k] for k in ("unit", "task_sha256", "initial_messages_sha256",
                                                            "action_schema_sha256")},
                        "state": "terminal", "finish": "answered", "turns": len(contents),
                        "tool_call_counts": {"lookup": index}, "passed": passed, "score": 1.0 if passed else 0.0,
                        "hard_fail": not passed, "verdict": {"reason": "private grader text"}}
            messages += [{"role": "assistant", "content": content},
                         {"role": "user", "content": json.dumps({"tool_results": [index]})}]
        return {**{k: registered(unit)[k] for k in ("unit", "task_sha256", "initial_messages_sha256",
                                                    "action_schema_sha256")},
                "state": "open", "messages": messages, "response_format": FORMAT, "tool_call_counts": {}}

    monkeypatch.setattr(campaign, "cases", SimpleNamespace(
        advance=advance, replay_session=lambda *_: nullcontext(advance), case=registered, pins=cases.pins,
        scenario_id=cases.scenario_id, MAX_TURNS=cases.MAX_TURNS,
        HARNESS_COMMIT=cases.HARNESS_COMMIT, harness_commit=cases.harness_commit, CASES_SHA256=cases.CASES_SHA256, ENGINE_SHA256=cases.ENGINE_SHA256))


def lease(slot, experiment=EXPERIMENT, **changes):
    case, arm, _ = experiment.slots[slot]
    return {**dict(job_id=f"job-{slot}", lease_token="lease", slot=slot, mode="live", batch_id=experiment.batch_id,
                   model=arm["model"], scenario_id=case["scenario_id"], harness_commit=cases.HARNESS_COMMIT,
                   price_microusd=0, budget_microusd=spec.slot_cap(experiment.raw["stage"], slot, arm["model"]),
                   reward_rate_bps=13000,
                   miner_hotkey="miner", owner_coldkey="owner"), **changes}


def reply_for(model, index, content):
    return {"id": f"gen-{index}", "model": REVISIONS[model], "usage": {"prompt_tokens": 100, "completion_tokens": 10},
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": content}}]}


def run_worker(monkeypatch, job, failure=None, experiment=EXPERIMENT):
    stub_engine(monkeypatch)
    completed, timeouts = [], []
    intake = SimpleNamespace(claim_pool=lambda *args, **kw: job, complete=lambda *args: completed.append(args))
    objects = Objects()

    def routed(broker, turn, body, timeout):
        timeouts.append(timeout)
        content = [LOOKUP, FINAL][turn]
        recorded = reply_for(body["model"], turn, content)
        if failure == "replay_mismatch" and turn == 1:
            recorded = reply_for(body["model"], turn, json.dumps({"calls": [], "answer": "someone else"}))
        wire, raw = ranked_campaign.wire_bytes(body), json.dumps(recorded).encode()
        generation = "gen-0" if failure == "duplicate_generation" else recorded["id"]
        broker.record_exchange(f"eval-{turn}", sha256(wire).hexdigest(), sha256(raw).hexdigest(),
                               200, 25, generation, wire, raw, vault_receipt={"signature": f"private-{turn}"})
        if failure == "stop" and turn == 1:
            raise KeyboardInterrupt
        if failure == "receipt" and turn == 1:
            raise RuntimeError("receipt unavailable")
        return reply_for(body["model"], turn, content)

    def usage(adapter):
        return {"providers": {"openrouter": {"used": 2, "inflight": 0}}, "settled_microusd": 50,
                "reserved_or_uncertain_microusd": 25 if failure == "uncertain" else 0, "inflight_calls": 0}

    monkeypatch.setattr(worker.CollectionBroker, "p_panel_evaluation_call", routed)
    monkeypatch.setattr(worker.CollectionBroker, "usage", usage)
    args = (experiment, "root", intake, None, objects, None, {}, lambda _: SimpleNamespace(coldkey="owner"), lambda: 1)
    return args, completed, objects, timeouts


@pytest.mark.parametrize("mismatch", ["batch", "unit"])
def test_worker_binds_the_loaded_draw_to_its_own_frozen_stage(monkeypatch, mismatch):
    from dataclasses import replace

    experiment = spec.load(spec.plan("price_check")[0])
    if mismatch == "batch":
        # A valid batch from another stage is not this experiment's batch.
        experiment = replace(experiment, batch_id=spec.batch_id("remainder"))
    else:
        experiment.slots[0][0]["unit"] = experiment.slots[2][0]["unit"]
    job = lease(0, experiment)
    args, completed, objects, timeouts = run_worker(monkeypatch, job, experiment=experiment)
    with pytest.raises(ValueError, match="differs from its original lease"):
        worker.execute(*args)
    assert not timeouts and not objects and completed[0][2:5] == ("failed", {}, None)


def test_worker_does_not_plan_unrelated_stages(monkeypatch):
    def unexpected_batches():
        raise AssertionError("one lease only needs its own stage")

    monkeypatch.setattr(worker, "stage_batches", unexpected_batches)
    args, completed, _, _ = run_worker(monkeypatch, lease(0))
    assert worker.execute(*args) == 1
    assert completed[0][2] == "accepted"


@pytest.mark.parametrize("slot", [0, 1])
def test_worker_replays_and_settles_only_a_complete_original_bill(monkeypatch, slot, capsys):
    from lead_order_vault import provider_inference
    job = lease(slot)
    args, completed, objects, timeouts = run_worker(monkeypatch, job)
    assert worker.execute(*args) == 1
    timing = json.loads(capsys.readouterr().err)
    assert timing.pop("event") == "collection_panel_settled" and timing.pop("calls") == 2
    assert set(timing) == {"engine_ms", "broker_ms", "replay_ms", "usage_ms", "store_ms", "settle_ms"}
    assert all(type(n) is int and n >= 0 for n in timing.values())
    assert len(completed) == 1 and completed[0][2] == "accepted"
    assert completed[0][3] == {"training_status": "evaluation_only", "payment_rule": EXPERIMENT.raw["payment_rule"]}
    assert timeouts == [worker.CALL_TIMEOUT_SECONDS] * 2
    assert worker.CALL_TIMEOUT_SECONDS <= provider_inference.MAX_TIMEOUT_SECONDS
    [key] = [k for k in objects if "/p-panel-evaluation-" in k]
    assert len(objects) == 5
    assert key.startswith(f"collection/{EXPERIMENT.batch_id}/{job['job_id']}/p-panel-evaluation-")
    assert b"private-" not in objects[key]
    stored = json.loads(objects[key])
    assert (stored["slot"], stored["unit"], stored["settled_microusd"]) == (slot, EXPERIMENT.slots[slot][0]["unit"], 50)
    assert [row["id"] for row in stored["exchanges"]] == ["eval-0", "eval-1"]
    assert stored["grade"]["model"] == job["model"] and stored["grade"]["passed"] is True

    report = worker.report_jobs("root", [dict(job, status="accepted", artifact_sha256=completed[0][4])],
                                objects, "price_check")
    assert (report["schema"], report["batch"], report["use"]) == (
        worker.REPORT_SCHEMA, EXPERIMENT.batch_id, "evaluation_only")
    assert len(report["rows"]) == 80 and [row["slot"] for row in report["rows"]] == list(range(80))
    row = report["rows"][slot]
    assert row == {"slot": slot, "unit": EXPERIMENT.slots[slot][0]["unit"], "scenario_id": job["scenario_id"],
                   "model": job["model"], "status": "accepted", "finish": "answered", "passed": True, "score": 1.0,
                   "hard_fail": False, "turns": 2, "requests": 2, "input_tokens": 200, "output_tokens": 20,
                   "settled_microusd": 50}
    assert all(other["status"] == "not_run" for other in report["rows"] if other["slot"] != slot)
    assert "private grader text" not in json.dumps(report) and "Dana Reyes" not in json.dumps(report)


def test_a_report_carries_the_replayed_reference_row(monkeypatch):
    job = lease(0)
    args, completed, objects, _ = run_worker(monkeypatch, job)
    assert worker.execute(*args) == 1
    accepted = [dict(job, status="accepted", artifact_sha256=completed[0][4])]
    assert "reference_row" not in worker.report_jobs("root", accepted, objects, "price_check")["rows"][0]
    reference, replay = {"case_id": "case-1", "desk_served": "clear"}, worker.replay
    monkeypatch.setattr(worker, "replay", lambda *a: {**replay(*a), "reference_row": reference})
    monkeypatch.setattr(worker, "_same_grade", lambda *_: True)
    assert worker.report_jobs("root", accepted, objects, "price_check")["rows"][0]["reference_row"] == reference


def test_audited_report_carries_the_rescore_beside_the_frozen_grade(monkeypatch):
    slot = next(i for i, (case, _, _) in enumerate(EXPERIMENT.slots) if case["unit"].startswith("contact-"))
    job = lease(slot)
    args, completed, objects, _ = run_worker(monkeypatch, job)
    assert worker.execute(*args) == 1
    accepted = [dict(job, status="accepted", artifact_sha256=completed[0][4])]
    seen = []

    def rescore(harness, requests, protocol="v1"):
        seen.extend(requests)
        return [{"frozen_passed": True, "frozen_hard_fail": False, "passed": True, "tie_excused": False,
                 "serious": False, "serious_records": [], "summary_ok": False, "passed_with_summary": False}]

    monkeypatch.setattr(worker, "rescore", rescore)
    row = worker.report_jobs("root", accepted, objects, "price_check", audit=True)["rows"][slot]
    assert row["passed"] is True and row["audited"]["passed_with_summary"] is False
    [(unit, contents, end)] = seen
    assert unit == EXPERIMENT.slots[slot][0]["unit"] and len(contents) == 2 and end is None
    assert "audited" not in worker.report_jobs("root", accepted, objects, "price_check")["rows"][slot]
    monkeypatch.setattr(worker, "rescore", lambda *a, **k: [dict(rescore(*a, **k)[0], frozen_passed=False)])
    with pytest.raises(ValueError, match="differs from the replayed grade"):
        worker.report_jobs("root", accepted, objects, "price_check", audit=True)


@pytest.mark.parametrize("failure,changes,evidence", [
    ("uncertain", {}, True),
    ("duplicate_generation", {}, True),
    ("replay_mismatch", {}, True),
    (None, {"reward_rate_bps": 12500}, False),
    (None, {"model": MINI}, False),
    (None, {"budget_microusd": 2_000_001}, False),
    (None, {"harness_commit": "0" * 40}, False),
    (None, {"mode": "pilot"}, False),
    (None, {"price_microusd": 1}, False),
    (None, {"owner_coldkey": "someone-else"}, False),
])
def test_worker_fails_the_lease_and_keeps_the_paid_exchanges(monkeypatch, failure, changes, evidence):
    job = lease(0, **changes)
    args, completed, objects, _ = run_worker(monkeypatch, job, failure)
    with pytest.raises(Exception):
        worker.execute(*args)
    assert len(completed) == 1 and completed[0][2] == "failed" and completed[0][3] == {}
    if not evidence:
        assert completed[0][4] is None and not objects
        return
    [key] = [k for k in objects if "/p-panel-interruption-" in k]
    assert key.startswith(f"collection/{EXPERIMENT.batch_id}/job-0/p-panel-interruption-")
    assert completed[0][4] == "sha256:" + sha256(objects[key]).hexdigest()
    report = worker.report_jobs("root", [dict(job, status="failed", artifact_sha256=completed[0][4])],
                                objects, "price_check")
    assert {k: report["rows"][0][k] for k in ("status", "finish", "passed", "settled_microusd")} == {
        "status": "failed", "finish": None, "passed": None, "settled_microusd": 50}


def test_report_marks_unfinished_and_unbilled_slots_and_refuses_a_changed_roster(monkeypatch):
    stub_engine(monkeypatch)
    jobs = [dict(lease(2), status="failed", artifact_sha256=None), dict(lease(3), status="running")]
    rows = worker.report_jobs("root", jobs, Objects(), "price_check")["rows"]
    assert (rows[2]["status"], rows[2]["settled_microusd"], rows[3]["status"]) == ("failed", None, "not_run")
    for bad in ([dict(lease(2), status="running")] * 2, [dict(lease(2), status="running", model=MINI)],
                [dict(lease(2), status="running", slot=80)], [dict(lease(2), status="running", batch_id=spec.batch_id("remainder"))]):
        with pytest.raises(ValueError):
            worker.report_jobs("root", bad, Objects(), "price_check")


def test_report_refuses_an_artifact_whose_grade_or_bill_was_edited(monkeypatch):
    stub_engine(monkeypatch)
    job = lease(0)
    sent = []

    def provider(body):
        sent.append((body, reply_for(SONNET, len(sent), [LOOKUP, FINAL][len(sent)])))
        return sent[-1][1]

    grade = campaign.run_case("root", EXPERIMENT.slots[0][0]["unit"], SONNET, provider)
    exchanges = [{"id": f"eval-{i}", "request_sha256": digest(body), "response": json.dumps(reply),
                  "response_sha256": sha256(json.dumps(reply).encode()).hexdigest(), "cost_microusd": 25,
                  "generation_id": reply["id"]} for i, (body, reply) in enumerate(sent)]
    for edit in ({"grade": dict(grade, passed=False)}, {"settled_microusd": 49},
                 {"exchanges": [dict(exchanges[0], cost_microusd=-1), exchanges[1]]},
                 {"exchanges": [dict(exchanges[0], response_sha256="0" * 64), exchanges[1]]}):
        objects = Objects()
        artifact = {"job_id": job["job_id"], "slot": 0, "unit": EXPERIMENT.slots[0][0]["unit"], "grade": grade,
                    "exchanges": exchanges, "settled_microusd": 50, **edit}
        ref = store_artifact(objects, EXPERIMENT.batch_id, job["job_id"], worker.EVALUATION_KIND, artifact)
        with pytest.raises(ValueError):
            worker.report_jobs("root", [dict(job, status="accepted", artifact_sha256=ref["sha256"])], objects,
                               "price_check")


class _Broker(collection_broker.CollectionBroker):
    def _call(self, request_id, provider, url, content, reserve, *, model=None, timeout=120, **kwargs):
        self.sent = (request_id, provider, url, json.loads(content), reserve, model, timeout)
        return {"ok": True}


@pytest.mark.parametrize("slot", [0, 1])
def test_broker_turn_binds_lease_route_budget_and_request_shape(monkeypatch, slot):
    monkeypatch.setattr(collection_broker.broker, "max_openrouter_cost_microusd", lambda *a, **kw: 1234)
    job = lease(slot)
    model = job["model"]
    body = {"model": model, "messages": OPENING, "response_format": FORMAT, "max_tokens": 8192,
            "provider": campaign.provider_policy(model), "usage": {"include": True}}

    def broker(**changes):
        return _Broker(None, None, None, dict(job, **changes), {}, objects=Objects(), routes=campaign.ROUTES)

    adapter = broker()
    assert adapter.p_panel_evaluation_call(3, body, 300) == {"ok": True}
    assert adapter.sent == ("eval-3", "openrouter", "https://openrouter.ai/api/v1/chat/completions",
                            body, 1234, model, 300)
    for changes, turn, request, routes in [
        ({"mode": "pilot"}, 0, body, None),
        ({"batch_id": "pool-" + "0" * 64}, 0, body, None),
        ({"budget_microusd": campaign.CAPS_MICROUSD[model] + 1}, 0, body, None),
        ({"model": "openai/gpt-6.2-sol"}, 0, dict(body, model="openai/gpt-6.2-sol"), None),
        ({}, cases.MAX_TURNS, body, None),
        ({}, True, body, None),
        ({}, -1, body, None),
        ({}, 0, dict(body, model=MINI if model == SONNET else SONNET), None),
        ({}, 0, dict(body, max_tokens=4096), None),
        ({}, 0, dict(body, provider={**body["provider"], "allow_fallbacks": True}), None),
        ({}, 0, body, {model: campaign.ROUTES[model]}),
    ]:
        adapter = broker(**changes)
        if routes is not None:
            adapter.routes = routes
        with pytest.raises(collection_broker.CollectionCallError, match="P-panel evaluation lease"):
            adapter.p_panel_evaluation_call(turn, request, 300)
        assert not hasattr(adapter, "sent")
    # The ranked turn never pays for a P-panel lease.
    with pytest.raises(collection_broker.CollectionCallError, match="ranked evaluation lease"):
        broker().ranked_evaluation_call(0, body, 300)


@pytest.mark.parametrize("stage", sorted(TEACHER))
@pytest.mark.parametrize("slot", [0, 1, 2, 3])
def test_worker_settles_a_teacher_lease_as_evaluation_only_and_reports_its_stage(monkeypatch, stage, slot):
    experiment = TEACHER[stage]
    models = spec.stage_models(stage)
    job = lease(slot, experiment)
    # The canary pair keeps the model's ranked cap; every later price-check slot is capped at 0.15 USD.
    cap = ranked_campaign.CAPS_MICROUSD[models[slot % 2]] if slot < 2 else 150_000
    assert (job["model"], job["budget_microusd"]) == (models[slot % 2], cap)
    args, completed, objects, timeouts = run_worker(monkeypatch, job, experiment=experiment)
    assert worker.execute(*args) == 1 and len(timeouts) == 2
    assert completed[0][2] == "accepted"
    assert completed[0][3] == {"training_status": "evaluation_only", "payment_rule": EXPERIMENT.raw["payment_rule"]}
    report = worker.report_jobs("root", [dict(job, status="accepted", artifact_sha256=completed[0][4])],
                                objects, stage)
    assert (report["batch"], report["stage"], report["use"]) == (experiment.batch_id, stage, "evaluation_only")
    assert [(row["unit"], row["scenario_id"]) for row in report["rows"]] == [
        (row["unit"], row["scenario_id"]) for row in worker.report_jobs("root", [], Objects(), "price_check")["rows"]]
    assert [row["model"] for row in report["rows"]] == list(models) * 40
    assert (report["rows"][slot]["status"], report["rows"][slot]["settled_microusd"]) == ("accepted", 50)
    assert set(worker.blinded_summary(report)["arms"]) == set(models)
    # The stage's own arm, cap and batch, or nothing: no provider call is made for another lease.
    lease_differs, rate = "P-panel job differs from its original lease", "signed 1.30x reward rate"
    for changes, refusal in (({"model": SONNET}, lease_differs), ({"model": models[1 - slot % 2]}, lease_differs),
                             ({"budget_microusd": job["budget_microusd"] + 1}, lease_differs),
                             ({"budget_microusd": ranked_campaign.CAPS_MICROUSD[models[slot % 2]] + (slot < 2)},
                              lease_differs),
                             ({"batch_id": EXPERIMENT.batch_id}, lease_differs),
                             ({"scenario_id": EXPERIMENT.slots[2 if slot < 2 else 0][0]["scenario_id"]}, lease_differs),
                             ({"reward_rate_bps": 12500}, rate)):
        args, completed, objects, timeouts = run_worker(monkeypatch, lease(slot, experiment, **changes),
                                                        experiment=experiment)
        with pytest.raises(ValueError, match=refusal):
            worker.execute(*args)
        assert timeouts == [] and not objects and completed[0][2:5] == ("failed", {}, None)


@pytest.mark.parametrize("stage", sorted(TEACHER))
@pytest.mark.parametrize("slot", [0, 1, 2, 3])
def test_broker_turn_binds_a_teacher_lease_to_its_own_pair_routes_and_caps(monkeypatch, stage, slot):
    monkeypatch.setattr(collection_broker.broker, "max_openrouter_cost_microusd", lambda *a, **kw: 1234)
    experiment = TEACHER[stage]
    job = lease(slot, experiment)
    model = job["model"]
    assert experiment.routes == {arm: ranked_campaign.ALL_ROUTES[arm] for arm in spec.stage_models(stage)}
    body = {"model": model, "messages": OPENING, "response_format": FORMAT, "max_tokens": 8192,
            "provider": ranked_campaign.provider_policy(model), "usage": {"include": True}}

    def broker(routes=experiment.routes, **changes):
        return _Broker(None, None, None, dict(job, **changes), {}, objects=Objects(), routes=routes)

    adapter = broker()
    assert adapter.p_panel_evaluation_call(0, body, 300) == {"ok": True}
    assert adapter.sent == ("eval-0", "openrouter", "https://openrouter.ai/api/v1/chat/completions",
                            body, 1234, model, 300)
    others = [other for name, other in TEACHER.items() if name != stage]
    sonnet_body = dict(body, model=SONNET, provider=campaign.provider_policy(SONNET))
    # The broker itself takes only a reviewed route set, so never all eight models at once.
    with pytest.raises(ValueError, match="incomplete collection route set"):
        broker(dict(campaign.ROSTER_ROUTES))
    # One arm alone is a reviewed single-model roster for some teachers; the lease still needs its pair.
    alone = {model: experiment.routes[model]}
    for adapter, request in [
        *([(broker(alone), body)] if alone in ranked_campaign.EVALUATION_ROUTE_SETS else []),
        (broker(campaign.ROUTES), body),
        (broker(others[0].routes), body),
        (broker(batch_id=EXPERIMENT.batch_id), body),
        (broker(batch_id=others[0].batch_id), body),
        (broker(batch_id=others[1].batch_id, routes=others[1].routes), body),
        (broker(budget_microusd=job["budget_microusd"] + 1), body),
        (broker(budget_microusd=ranked_campaign.CAPS_MICROUSD[model] + (slot < 2)), body),
        (broker(mode="pilot"), body),
        (broker(model=SONNET), sonnet_body),
        (broker(model=SONNET, budget_microusd=campaign.CAPS_MICROUSD[SONNET], routes=campaign.ROUTES), sonnet_body),
        (broker(), dict(body, max_tokens=4096)),
        (broker(), dict(body, provider={**body["provider"], "allow_fallbacks": True})),
    ]:
        with pytest.raises(collection_broker.CollectionCallError, match="P-panel evaluation lease"):
            adapter.p_panel_evaluation_call(0, request, 300)
        assert not hasattr(adapter, "sent")
    # A gap-read lease never runs a teacher model or a teacher route map.
    gap = lease(slot)
    for adapter, request in [
        (_Broker(None, None, None, gap, {}, objects=Objects(), routes=experiment.routes),
         dict(body, model=gap["model"], provider=campaign.provider_policy(gap["model"]))),
        (_Broker(None, None, None, dict(gap, model=model, budget_microusd=job["budget_microusd"]), {}, objects=Objects(),
                 routes=campaign.ROUTES), body),
    ]:
        with pytest.raises(collection_broker.CollectionCallError, match="P-panel evaluation lease"):
            adapter.p_panel_evaluation_call(0, request, 300)
        assert not hasattr(adapter, "sent")


def test_a_failed_lease_reports_the_database_bill_not_only_captured_exchanges():
    job = lease(0)
    objects = Objects()
    usage = {"settled_microusd": 777, "reserved_or_uncertain_microusd": 0, "inflight_calls": 0}
    ref = store_artifact(objects, EXPERIMENT.batch_id, job["job_id"], worker.INTERRUPTION_KIND,
                         {"slot": 0, "grade": None, "exchanges": [], "usage": usage})
    report = worker.report_jobs("root", [dict(job, status="failed", artifact_sha256=ref["sha256"])],
                                objects, "price_check")
    assert (report["rows"][0]["status"], report["rows"][0]["settled_microusd"]) == ("failed", 777)


def test_the_printed_summary_never_shows_an_outcome():
    rows = [{"slot": 0, "unit": "contact-P9:40000131", "scenario_id": "PC9-s40000131", "model": SONNET,
             "status": "accepted", "finish": "answered", "passed": True, "score": 1.0, "hard_fail": False,
             "turns": 6, "requests": 6, "input_tokens": 9000, "output_tokens": 600, "settled_microusd": 41000},
            {"slot": 1, "unit": "contact-P9:40000131", "scenario_id": "PC9-s40000131", "model": MINI,
             "status": "failed", "finish": None, "passed": None, "score": None, "hard_fail": None, "turns": None,
             "requests": None, "input_tokens": None, "output_tokens": None, "settled_microusd": 900}]
    summary = worker.blinded_summary({"batch": EXPERIMENT.batch_id, "stage": "price_check",
                                      "use": "evaluation_only", "rows": rows})
    text = json.dumps(summary)
    assert not any(f'"{word}"' in text for word in ("passed", "score", "hard_fail", "verdict"))
    assert summary["arms"][SONNET]["settled_microusd"] == 41000
    assert summary["arms"][MINI]["status"] == {"failed": 1}


@pytest.mark.parametrize("case", ["unpriced", "opaque", "wrong_identity", "receipt_outage", "storage_outage"])
def test_panel_preserves_original_before_billing_without_certifying_failures(monkeypatch, case):
    from lab_arena import broker as provider, collection_vault
    from lab_arena.collection_journal import WorkflowJournal
    from lab_arena.collection_workflow import read_artifact

    job = lease(0)
    real_turn = worker.CollectionBroker.p_panel_evaluation_call
    args, completed, objects, _ = run_worker(monkeypatch, job)
    monkeypatch.setattr(worker.CollectionBroker, "p_panel_evaluation_call", real_turn)
    model = job["model"]
    route = campaign.ROSTER_ROUTES[model]
    args[6]["endpoint_providers"] = {model: "provider"}
    monkeypatch.setattr(provider, "max_openrouter_cost_microusd", lambda *a, **kw: 25000)
    monkeypatch.setattr(worker.CollectionBroker, "_credential", lambda *a: "lov1.fixture")
    monkeypatch.setattr(worker.CollectionBroker, "_reserve_for_call",
                        lambda self, req, p, amount, h, t: ({"status": "reserved"}, t))
    ledger = []
    paid = case in ("receipt_outage", "storage_outage")
    pointer = f"collection/{job['batch_id']}/{job['job_id']}/saved/wire-eval-0.json"
    if case == "storage_outage":
        put = objects.put

        def lose_pointer(key, data):
            if key == pointer:
                raise OSError("pointer unavailable")
            put(key, data)

        monkeypatch.setattr(objects, "put", lose_pointer)

    def record(self, req, scoped, **fields):
        ledger.append(fields)
        if case == "receipt_outage":
            assert pointer in objects
            raise OSError("lost receipt")

    monkeypatch.setattr(worker.CollectionBroker, "_record_call", record)
    monkeypatch.setattr(worker.CollectionBroker, "usage", lambda _: {
        "settled_microusd": 0, "reserved_or_uncertain_microusd": 25000, "inflight_calls": 0,
    })
    monkeypatch.setattr(collection_vault, "client", lambda: object())
    monkeypatch.setattr(collection_vault, "StandingRequest", lambda *a, **kw: SimpleNamespace(post_started_ms=None))
    sent = {}
    methods = []

    def send(**request):
        methods.append(request["method"])
        if request["method"] == "GET":
            assert request["url"].startswith("https://openrouter.ai/api/v1/generation?")
            return provider.ProviderResponse(404, {}, b"{}")
        assert request["method"] == "POST"
        reply = reply_for(model, 0, FINAL)
        if paid:
            reply["usage"]["cost"] = "0.000025"
        else:
            reply.pop("usage")
        revision = "other" if case == "wrong_identity" else REVISIONS[model]
        reply["openrouter_metadata"] = {"endpoints": {"available": [
            {"selected": True, "model": revision, "provider": "provider", "tag": route},
        ]}}
        if case == "opaque":
            reply["choices"][0]["message"]["encrypted_content"] = "opaque-provider-only"
        sent.update(wire=request["body"], response=json.dumps(reply).encode())
        return provider.ProviderResponse(200, {}, sent["response"])
    monkeypatch.setattr(collection_vault, "VaultTransport", lambda _: SimpleNamespace(send=send))

    if paid:
        with pytest.raises(OSError if case == "receipt_outage" else collection_broker.CollectionCallError):
            worker.execute(*args)
        assert methods == ["POST"] and len(ledger) == len(completed) == 1
        assert ledger[0]["p_cost"] == 25 and completed[0][2:4] == ("failed", {})
        journal = WorkflowJournal(objects, job["batch_id"], job["job_id"])
        request_hash = sha256(sent["wire"]).hexdigest()
        if case == "receipt_outage":
            doc = journal.read_campaign_exchange("eval-0", request_hash)
            assert doc["body_utf8"].encode() == sent["response"] and doc["miner_cost_microusd"] == 25
        else:
            import base64

            assert pointer not in objects
            doc = journal.read_interrupted_call("eval-0", request_hash)
            assert not doc["complete"] and base64.b64decode(doc["body_b64"]) == sent["response"]
        assert doc["response_sha256"] == ledger[0]["p_hash"]
        assert not any("/p-panel-evaluation-" in key for key in objects)
        return
    with pytest.raises(collection_broker.CollectionCallError):
        worker.execute(*args)
    assert len(ledger) == 1 and ledger[0]["p_cost"] is None and ledger[0]["p_provider_id"] == "gen-0"
    assert len(completed) == 1 and completed[0][2:4] == ("failed", {})
    artifact = read_artifact(objects, job["batch_id"], job["job_id"], worker.INTERRUPTION_KIND,
                             {"sha256": completed[0][4]}, worker.ARTIFACT_LIMIT)
    assert artifact["grade"] is None and not artifact["exchanges"]
    assert artifact["usage"]["reserved_or_uncertain_microusd"] == 25000
    assert not any("/p-panel-evaluation-" in key for key in objects)
    if case != "unpriced":
        assert pointer not in objects and all(b"opaque-provider-only" not in value for value in objects.values())
        return
    saved = read_artifact(objects, job["batch_id"], job["job_id"], "wire-eval-0",
                          json.loads(objects[pointer]), worker.ARTIFACT_LIMIT)
    assert saved["run_id"] == job["job_id"] and saved["request_id"] == "eval-0"
    assert saved["request_sha256"] == sha256(sent["wire"]).hexdigest()
    assert saved["response_sha256"] == sha256(sent["response"]).hexdigest() == ledger[0]["p_hash"]
    assert saved["request_utf8"].encode() == sent["wire"] and saved["body_utf8"].encode() == sent["response"]
    assert saved["miner_cost_microusd"] is None and saved["provider_generation_id"] == "gen-0"


def test_panel_shutdown_before_receipt_retains_only_original_turns(monkeypatch):
    from lab_arena.collection_journal import WorkflowJournal

    job = lease(0)
    args, completed, objects, calls = run_worker(monkeypatch, job, failure="stop")
    with pytest.raises(KeyboardInterrupt):
        worker.execute(*args)
    assert not completed and len(calls) == 2 and len(objects) == 4
    journal = WorkflowJournal(objects, job["batch_id"], job["job_id"])
    for index, content in enumerate((LOOKUP, FINAL)):
        kind = f"wire-eval-{index}"
        pointer = f"collection/{job['batch_id']}/{job['job_id']}/saved/{kind}.json"
        doc = json.loads(objects[json.loads(objects[pointer])["key"]])
        req_hash = sha256(doc["request_utf8"].encode()).hexdigest()
        assert journal.read_campaign_exchange(f"eval-{index}", req_hash) == doc
        assert doc["body_utf8"] == json.dumps(reply_for(job["model"], index, content))
        assert doc["miner_cost_microusd"] == 25
        assert doc["vault_receipt"] == {"signature": f"private-{index}"}


def test_private_campaign_reader_checks_identity_and_hashes_even_with_a_new_pointer(monkeypatch):
    from lab_arena.collection_journal import WorkflowJournal

    job = lease(0)
    args, _, objects, _ = run_worker(monkeypatch, job, failure="stop")
    with pytest.raises(KeyboardInterrupt):
        worker.execute(*args)
    journal = WorkflowJournal(objects, job["batch_id"], job["job_id"])
    pointer = f"collection/{job['batch_id']}/{job['job_id']}/saved/wire-eval-0.json"
    original = json.loads(objects[json.loads(objects[pointer])["key"]])
    for invalid in ("eval-00", "eval-../1", "eval-1/judge", "turn-0", None):
        with pytest.raises(ValueError, match="request ID"):
            journal.read_campaign_exchange(invalid, original["request_sha256"])
    for edit in (dict(request_id="eval-1"), dict(run_id="another-job"), dict(request_utf8="{}"),
                 dict(body_utf8="{}"), dict(http_status=500), dict(miner_cost_microusd=True),
                 dict(miner_cost_microusd=-1), dict(provider_generation_id=123)):
        journal.save("wire-eval-0", {**original, **edit})
        with pytest.raises(ValueError):
            journal.read_campaign_exchange("eval-0", original["request_sha256"])


@pytest.mark.parametrize("fault", ["object", "pointer", "readback", "lost_reply"])
def test_corrupt_panel_checkpoint_cannot_be_replayed_or_scored(monkeypatch, fault):
    from lab_arena.collection_journal import WorkflowJournal

    job = lease(0)
    args, completed, objects, calls = run_worker(monkeypatch, job)
    put, read = objects.put, objects.get_bounded
    pointer = f"collection/{job['batch_id']}/{job['job_id']}/saved/wire-eval-0.json"

    def save(key, data):
        if (fault == "object" and "/wire-eval-0-" in key) or (fault == "pointer" and key == pointer):
            raise OSError("private checkpoint unavailable")
        put(key, data)
        if fault == "lost_reply" and key == pointer:
            raise OSError("lost pointer confirmation")

    monkeypatch.setattr(objects, "put", save)
    if fault == "readback":
        monkeypatch.setattr(objects, "get_bounded",
                            lambda key, limit: b"corrupt" if key == pointer else read(key, limit))
    with pytest.raises(ValueError if fault == "readback" else OSError):
        worker.execute(*args)
    assert len(calls) == len(completed) == 1 and completed[0][2:4] == ("failed", {})
    assert not any("/p-panel-evaluation-" in key for key in objects)
    [failure] = [json.loads(data) for key, data in objects.items() if "/p-panel-interruption-" in key]
    assert not failure["exchanges"] and failure["grade"] is None
    if fault == "object":
        assert "unindexed" not in failure
        assert not any(k.endswith(".unindexed.json") for k in objects)
    else:
        ref = failure["unindexed"]["wire-eval-0"]
        assert ref["sha256"] == "sha256:" + sha256(objects[ref["key"]]).hexdigest()
        doc = json.loads(objects[ref["key"]])
        assert doc["vault_receipt"] == {"signature": "private-0"}
        journal = WorkflowJournal(objects, job["batch_id"], job["job_id"])
        for source in (failure["unindexed"], None):
            reader = journal.unindexed_calls(source)
            assert reader.read_campaign_exchange("eval-0", doc["request_sha256"]) == dict(doc, unindexed=True)
        assert len(calls) == len(completed) == 1
        assert completed[0][4] != ref["sha256"]


def test_panel_receipt_failure_keeps_each_signed_turn_private(monkeypatch):
    job = lease(0)
    args, completed, objects, _ = run_worker(monkeypatch, job, failure="receipt")
    with pytest.raises(RuntimeError, match="receipt unavailable"):
        worker.execute(*args)
    assert completed[0][2:4] == ("failed", {})
    [key] = [k for k in objects if "/p-panel-interruption-" in k]
    assert "/p-panel-interruption-" in key
    artifact = json.loads(objects[key])
    assert artifact["grade"] is None
    assert [turn.get("vault_receipt") for turn in artifact["exchanges"]] == [
        {"signature": "private-0"}, {"signature": "private-1"}
    ]
    report = worker.report_jobs("root", [dict(job, status="failed", artifact_sha256=completed[0][4])],
                                objects, EXPERIMENT.raw["stage"])
    assert "private-" not in json.dumps(report)


def test_report_replays_each_unit_at_the_price_ceiling_it_was_sent_with(monkeypatch):
    """inceptron/fp8 raised GLM 5.3 Flash's prompt ceiling 0.15 -> 0.16 after units ran (December 18)."""
    stage = "serving_glm53flash_inceptron_p10"
    experiment = spec.load(spec.plan(stage)[0])
    model, frozen = ranked_campaign.GLM_53_FLASH, spec.stage_routes(stage)[ranked_campaign.GLM_53_FLASH]
    key = (model, frozen)
    stub_engine(monkeypatch)
    monkeypatch.setitem(ranked_campaign.ROUTE_PRICE_LIMITS, key, (0.15, 0.5))
    job, unit = lease(0, experiment), experiment.slots[0][0]["unit"]
    sent = []

    def provider(body):
        sent.append((body, reply_for(model, len(sent), [LOOKUP, FINAL][len(sent)])))
        return sent[-1][1]

    grade = json.loads(json.dumps(campaign.run_case("root", unit, model, provider, frozen_route=frozen)))
    assert grade["provider"]["max_price"] == {"prompt": 0.15, "completion": 0.5, "request": 0}
    exchanges = [{"id": f"eval-{i}", "request_sha256": digest(body), "response": json.dumps(reply),
                  "response_sha256": sha256(json.dumps(reply).encode()).hexdigest(), "cost_microusd": 25,
                  "generation_id": reply["id"]} for i, (body, reply) in enumerate(sent)]

    def report(stored_grade):
        objects = Objects()
        ref = store_artifact(objects, experiment.batch_id, job["job_id"], worker.EVALUATION_KIND,
                             {"job_id": job["job_id"], "slot": 0, "unit": unit, "grade": stored_grade,
                              "exchanges": exchanges, "settled_microusd": 50})
        return worker.report_jobs("root", [dict(job, status="accepted", artifact_sha256=ref["sha256"])],
                                  objects, stage)

    monkeypatch.setitem(ranked_campaign.ROUTE_PRICE_LIMITS, key, (0.16, 0.5))
    # Rebuilt at today's ceiling, the original requests no longer match their digests.
    with pytest.raises(campaign.PPanelCampaignError, match="replay differs"):
        campaign.replay("root", unit, model, exchanges, frozen_route=frozen)
    row = report(grade)["rows"][0]
    assert (row["status"], row["passed"], row["requests"]) == ("accepted", True, 2)

    # The digests stay strict: a recorded ceiling the requests were not sent with is refused, and so is
    # one above the route's current ceiling or with other fields.
    for ceiling, refusal in (({"prompt": 0.16, "completion": 0.5, "request": 0}, "replay differs"),
                             ({"prompt": 0.17, "completion": 0.5, "request": 0}, "ceiling"),
                             ({"prompt": 0.15, "completion": 0.5}, "ceiling"),
                             ({"prompt": True, "completion": 0.5, "request": 0}, "ceiling")):
        edited = dict(grade, provider=dict(grade["provider"], max_price=ceiling))
        with pytest.raises(campaign.PPanelCampaignError, match=refusal):
            report(edited)
    # A ceiling cut below what a unit was sent with is refused rather than trusted.
    monkeypatch.setitem(ranked_campaign.ROUTE_PRICE_LIMITS, key, (0.14, 0.5))
    with pytest.raises(campaign.PPanelCampaignError, match="ceiling"):
        report(grade)
