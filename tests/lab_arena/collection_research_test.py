import base64
import io
import json
import uuid
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from lab_arena import collection_research as research, contracts


def job():
    return dict(
        job_id=str(uuid.uuid4()),
        model=research.collection_intake.MODELS[0],
        batch_id="test",
        harness_commit=research.CHAMPION_REV,
        scenario_id="research-case",
    )


def params(model):
    return {
        "model": model,
        "input": [{"type": "message", "role": "user", "content": "Find the company."}],
        "tools": [
            {
                "type": "function",
                "name": "lookup",
                "parameters": {"type": "object", "properties": {}},
            }
        ],
        "max_output_tokens": 2048,
    }


def test_gateway_projects_only_bound_model_turns_and_keeps_labels_separate(
    monkeypatch, tmp_path
):
    j = job()
    c = {
        "reference": {"scorer_image_digest": "sha256:" + "1" * 64},
        "icp": {"output_schema_version": "leadpoet.lab_arena.output.v6"},
        "deepline_catalog": None,
        "evaluation_date": "2026-11-23",
    }
    from lab_arena.collection_research_capture import ResearchGrant, REQUIRED_APPROVALS
    from lab_arena.service import LocalObjectStore

    j.update(
        task_scope="licensed_research",
        deepline_key_id="test",
        terms_sha256="sha256:" + "b" * 64,
        miner_hotkey="5" + "A" * 47,
        owner_coldkey="5" + "B" * 47,
        registration_id=str(uuid.uuid4()),
    )
    grant_doc = {
        "schema": "collection.research-grant.v1",
        "approvals": dict.fromkeys(REQUIRED_APPROVALS, "sha256:" + "b" * 64),
        **{
            k: j[k]
            for k in (
                "batch_id",
                "registration_id",
                "miner_hotkey",
                "owner_coldkey",
                "terms_sha256",
                "scenario_id",
                "model",
            )
        },
        "expires_at": 4102444800,
        "hosts": ["example.com"],
        "deepline_requests": [],
        "icp_sha256": contracts.document_hash(c["icp"]),
    }
    grant = ResearchGrant(grant_doc, contracts.document_hash(grant_doc))
    objects = LocalObjectStore(tmp_path)
    source = io.BytesIO()
    req = params(j["model"])
    research.send(
        source,
        {
            "type": "provider",
            "frame": {
                "operation_id": "openrouter.responses",
                "parameters": req,
                "action_sequence": 0,
                "timeout_ms": 90000,
            },
        },
    )
    research.send(
        source,
        {
            "type": "research_result",
            "job_id": j["job_id"],
            "companies": [],
            "execution_completed": True,
            "http_capture": {"recorder_complete": True, "direct_connections": 0},
        },
    )
    source.seek(0)
    upstream = io.BytesIO()

    @contextmanager
    def channel(_):
        yield source, upstream

    def fetch(request_id, body, *, api, with_cost):
        assert with_cost
        assert body["model"] == j["model"] and api == "responses"
        return {
            "model": j["model"],
            "status": "completed",
            "usage": {"cost": 0.4},
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Found none."}],
                }
            ],
        }, 400000

    run = research.RemoteResearch(
        channel,
        lambda _: c,
        lambda _j, x, companies, _channel: {
            "icp_sha256": contracts.document_hash(x["icp"]),
            "output_sha256": contracts.document_hash(companies),
            "facts": "No evidence",
            "reference_answer": "No example",
            "grading_notes": "No verified native result",
            "checks": {"native_coverage": False},
        },
        grant=grant,
        objects=objects,
    )
    row, packet = run(j, SimpleNamespace(job=j, model_call=fetch))
    assert (
        row["teacher"] == j["model"]
        and row["native_review_required"]
        and not all(packet["checks"].values())
    )
    assert row["research_rows"][0]["messages"][-1]["content"] == "Found none."
    assert not any("reference_answer" in x for x in row["research_rows"])
    upstream.seek(0)
    started = research.receive(upstream)
    reply = research.receive(upstream)
    assert "lease_token" not in started and reply["document"]["status"] == 200


def test_agent_request_cannot_borrow_judge_role_or_change_provider(monkeypatch):
    j = job()
    calls = []
    b = SimpleNamespace(catalog=None, job=j, model_call=lambda *a, **k: calls.append(a))
    frame = {
        "operation_id": "openrouter.responses",
        "action_sequence": 1,
        "timeout_ms": 100000,
        "parameters": params("openai/gpt-6.2-astra"),
    }
    with pytest.raises(ValueError, match="unassigned"):
        research._public_call(frame, b, {})
    assert not calls
    frame.update(operation_id="judge")
    assert research._public_call(frame, b, {})["status"] == 403


@pytest.mark.parametrize("reason", [
    {"reasoning": "Look up the source."},
    {"reasoning_content": "Look up the source."},
    {"reasoning_details": [{"type": "reasoning.text", "text": "Look up the source."}]},
])
def test_licensed_chat_uses_poet_reasoning_field(reason):
    response = {"role": "assistant", "content": "Inspect the directory.", **reason}
    row = research.decision_row({
        "op": "openrouter.chat", "request": {"messages": [{"role": "user", "content": "Research."}]},
        "response": {"choices": [{"finish_reason": "stop", "message": response}]},
    })
    assert row["messages"][-1]["reasoning_content"] == "Look up the source."


def test_research_exports_one_sample_for_each_independent_conversation():
    j = job()
    row = {"run": j["job_id"], "research_rows": []}
    for n in (1, 2):
        segment = research.decision_row(
            {
                "op": "openrouter.responses",
                "request": params(j["model"]),
                "response": {
                    "status": "completed",
                    "output": [
                        {
                            "type": "reasoning",
                            "content": [{"text": "Reasoning " + str(n)}],
                        },
                        {
                            "type": "function_call",
                            "name": "lookup",
                            "call_id": str(n),
                            "arguments": "{}",
                        },
                    ],
                },
            }
        )
        row["research_rows"].append(segment)
    accepted = {
        "run_id": j["job_id"],
        "status": "accepted",
        "keep_steps": 2,
        "hard_steps": [1],
    }
    short = research.export_research_rows(row, accepted, "hard_steps")
    assert len(short) == 2
    assert short[0]["messages"][-1]["reasoning_content"] == "Reasoning 1"
    assert "reasoning_content" not in short[1]["messages"][-1]
    assert len(short[1]["messages"]) == 2  # does not learn a sibling worker's history
    assert (
        len(
            research.export_research_rows(
                row, dict(accepted, status="salvaged", keep_steps=1), "decisions"
            )
        )
        == 1
    )
    assert not research.export_research_rows(
        row, dict(accepted, status="rejected"), "reasoning"
    )


def test_historical_labels_never_supply_a_native_verdict(tmp_path):
    """Even a byte-identical historical company is unverified without a fresh grade."""
    from lab_arena.service import LocalObjectStore

    same = [{"company_name": "Exact", "company_website": "a.com", "intent": "funded"}]
    c = {
        "icp": {},
        "labels": {
            contracts.document_hash(same[0]): {
                "company": "Exact",
                "class": "qualified",
                "source_evidence": ["independently verified source"],
            }
        },
    }
    checker = object.__new__(research.FrozenResearchCases)
    checker.objects, checker.grade_broker = LocalObjectStore(tmp_path), None
    checked = checker.grade(job(), c, same, None)
    assert checked["checks"]["native_coverage"] is False
    assert checked["native_grade"]["summary"]
    empty = checker.grade(job(), c, [], None)
    assert empty["checks"]["native_coverage"] and "native_grade" not in empty


def test_wire_rejects_bad_frames_and_image_identity(tmp_path):
    from scripts import collection_research_worker as worker

    with pytest.raises(ValueError, match="protocol"):
        research.receive(io.BytesIO(b'{"model":"malicious"}\n'))
    j = job()
    with pytest.raises(ValueError, match="assignment"):
        worker.run_assignment(None, {**j, "harness_commit": "b" * 40}, None, None)


def test_public_worker_rejects_unbound_sources_before_opening_sandbox():
    from scripts import collection_research_worker as worker
    from lab_arena.collection_workflow import PUBLIC_COMPANY_AGENT_REV
    from lab_arena.public_pages import plain_html_payload

    url = "https://example.com/quarterly-report.htm"
    request = {"tool": "firecrawl_scrape", "payload": plain_html_payload(url)}
    assignment = dict(type="research_start", job_id=str(uuid.uuid4()), scenario_id="research-case",
                      model=research.collection_intake.MODELS[0], harness_commit=PUBLIC_COMPANY_AGENT_REV,
                      evaluation_date="2026-11-05", allowed_hosts=[], expires_at=4102444800,
                      icp={}, deepline_catalog={}, scorer_image_digest="sha256:" + "1" * 64)
    for patch in ({}, {"public_company_requests": [request, request]},
                  {"public_company_requests": [dict(request, tool="other")]},
                  {"public_company_requests": [dict(request, payload={"url": url})]},
                  {"public_company_requests": [request], "allowed_hosts": ["example.com"]},
                  {"public_company_requests": [request], "harness_commit": worker.CHAMPION_REV}):
        with pytest.raises(ValueError, match="assignment|sources"):
            worker.run_assignment(None, {**assignment, **patch}, None, None)


def test_research_worker_gives_the_agent_the_arena_checkpoint_wall_clock(tmp_path, monkeypatch):
    from scripts import collection_research_worker as worker

    rootfs = tmp_path / "images" / "digest" / "rootfs"
    rootfs.mkdir(parents=True)
    seen = []
    monkeypatch.setattr(worker, "receive", lambda stream, allow_eof=False: None if allow_eof else {"type": "research_start"})
    monkeypatch.setattr(worker, "send", lambda wire, value: None)
    monkeypatch.setattr(worker.runtime, "RunscRuntime", lambda config: None)
    monkeypatch.setattr(worker, "workspace_cache_lock", lambda *a, **kw: contextmanager(lambda: (yield))())
    monkeypatch.setattr(worker, "run_assignment", lambda args, *rest: seen.append(args.seconds) or {})
    monkeypatch.setattr(worker.sys, "stdout", io.TextIOWrapper(io.BytesIO()))
    monkeypatch.setattr(worker.sys, "stdin", io.TextIOWrapper(io.BytesIO()))
    base = ["--champion-checkout", str(tmp_path), "--rootfs", str(rootfs), "--image-digest", "sha256:" + "0" * 64,
            "--dependencies", str(tmp_path), "--work-dir", str(tmp_path)]
    assert worker.main(base) == 0
    # The legacy five-minute ICP limit left the agent no time to validate its final review.
    assert seen == [contracts.CHECKPOINT_WALL_CLOCK_SECONDS]
    with pytest.raises(SystemExit):
        worker.main(base + ["--seconds", str(contracts.CHECKPOINT_WALL_CLOCK_SECONDS + 1)])


def test_native_exit_requires_completed_review_even_for_empty_results():
    from scripts.collection_research_worker import validated_completion

    def result(doc):
        return SimpleNamespace(stderr=json.dumps(doc).encode(), stderr_truncated=False)

    proof = {
        "tyche_arena_exit": {
            "final_review_status": "validated",
            "published_count": 0,
            "held_published_count": 0,
            "unconfirmed_published_count": 0,
        }
    }
    assert validated_completion(result(proof), 0)
    assert not validated_completion(result(proof), 1)
    assert not validated_completion(
        result({"tyche_arena_exit": {"final_review_status": "missing_approval"}}), 0
    )
    assert not validated_completion(
        SimpleNamespace(stderr=json.dumps(proof).encode(), stderr_truncated=True), 0
    )
    assert not validated_completion(
        result({"tyche_arena_error": "provider_unavailable"}), 0
    )


def test_codex_mcp_namespace_trains_as_flat_functions():
    namespace = {
        "type": "namespace", "name": "mcp__tyche", "description": "Tools in the mcp__tyche namespace.",
        "tools": [{"type": "function", "name": "tyche_inspect", "description": "Inspect saved evidence",
                   "strict": False, "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}],
    }
    request = {
        "model": research.collection_intake.MODELS[0],
        "tools": [{"type": "function", "name": "exec_command", "parameters": {"type": "object"}}, namespace],
        "input": [
            {"type": "message", "role": "user", "content": "Research."},
            # Exact Codex 0.154 replay of an earlier namespaced call and its output.
            {"type": "function_call", "id": "fc_1", "name": "tyche_inspect", "namespace": "mcp__tyche",
             "arguments": "{\"q\":\"x\"}", "call_id": "call_1"},
            {"type": "function_call_output", "id": "fco_1", "call_id": "call_1",
             "output": [{"type": "input_text", "text": "inspected"}]},
        ],
    }
    row = research.decision_row({
        "op": "openrouter.responses", "request": request,
        "response": {"status": "completed", "output": [
            {"type": "function_call", "name": "tyche_inspect", "namespace": "mcp__tyche",
             "call_id": "call_2", "arguments": "{}"},
        ]},
    })
    assert [t["function"]["name"] for t in row["tools"]] == ["exec_command", "mcp__tyche__tyche_inspect"]
    assert row["tools"][1]["function"]["parameters"] == namespace["tools"][0]["parameters"]
    assert row["messages"][1]["tool_calls"][0]["function"]["name"] == "mcp__tyche__tyche_inspect"
    assert row["messages"][-1]["tool_calls"][0]["function"]["name"] == "mcp__tyche__tyche_inspect"

    custom = dict(namespace, tools=[{"type": "custom", "name": "exec"}])
    with pytest.raises(ValueError, match="unsupported tool shape"):
        research.decision_row({"op": "openrouter.responses", "request": dict(request, tools=[custom]),
                               "response": {"status": "completed", "output": []}})
    clash = {"type": "function", "name": "mcp__tyche__tyche_inspect", "parameters": {"type": "object"}}
    with pytest.raises(ValueError, match="ambiguous"):
        research.decision_row({"op": "openrouter.responses", "request": dict(request, tools=[clash, namespace]),
                               "response": {"status": "completed", "output": []}})


def remote_case(tmp_path):
    from lab_arena.collection_research_capture import ResearchGrant, REQUIRED_APPROVALS
    from lab_arena.service import LocalObjectStore

    j = job()
    c = {
        "reference": {"scorer_image_digest": "sha256:" + "1" * 64},
        "icp": {"output_schema_version": "leadpoet.lab_arena.output.v6"},
        "deepline_catalog": None,
        "evaluation_date": "2026-11-23",
    }
    j.update(
        task_scope="licensed_research",
        deepline_key_id="test",
        terms_sha256="sha256:" + "b" * 64,
        miner_hotkey="5" + "A" * 47,
        owner_coldkey="5" + "B" * 47,
        registration_id=str(uuid.uuid4()),
    )
    grant_doc = {
        "schema": "collection.research-grant.v1",
        "approvals": dict.fromkeys(REQUIRED_APPROVALS, "sha256:" + "b" * 64),
        **{
            k: j[k]
            for k in (
                "batch_id",
                "registration_id",
                "miner_hotkey",
                "owner_coldkey",
                "terms_sha256",
                "scenario_id",
                "model",
            )
        },
        "expires_at": 4102444800,
        "hosts": ["example.com"],
        "deepline_requests": [],
        "icp_sha256": contracts.document_hash(c["icp"]),
    }
    grant = ResearchGrant(grant_doc, contracts.document_hash(grant_doc))
    objects = LocalObjectStore(tmp_path)
    return j, c, grant, objects


@pytest.mark.parametrize("frame", [
    None,
    ["malformed"],
    {"operation_id": "openrouter.responses", "action_sequence": 7, "timeout_ms": 500,
     "parameters": {"model": "fixture", "invalid": "original attempted value",
                    "reasoning": {"effort": "medium", "summary": "auto"}}},
    {"operation_id": "openrouter.responses", "action_sequence": 9, "timeout_ms": 500,
     "parameters": {"authorization": "fixture-secret-never-store", "invalid": "kept"}},
])
def test_rejected_research_frames_are_private_and_distinct_from_provider_calls(tmp_path, frame):
    j, case, grant, objects = remote_case(tmp_path)
    src = io.BytesIO()
    research.send(src, {"type": "provider", "frame": frame})
    src.seek(0)

    @contextmanager
    def channel(_):
        yield src, io.BytesIO()

    run = research.RemoteResearch(channel, lambda _: case, lambda *_: pytest.fail("graded"),
                                  grant=grant, objects=objects)
    broker = SimpleNamespace(job=j, model_call=lambda *_a, **_kw: pytest.fail("dispatched"))
    error = research.operations.OperationRequestError if isinstance(frame, dict) else ValueError
    with pytest.raises(error):
        run(j, broker)
    base = tmp_path / "collection" / j["batch_id"] / j["job_id"]
    index = json.loads((base / "research-events/index.json").read_text())
    assert index["status"] == "interrupted" and not index["complete"]
    events = [json.loads((base / f"research-events/{i:05d}.json").read_text())
              for i in range(len(index["event_hashes"]))]
    assert [e["authority"] for e in events] == ["gateway_input", "gateway_frame", "gateway_failure"]
    assert events[-1]["data"]["error_type"] == error.__name__
    ref = events[1]["data"]["frame_ref"]
    assert ref == json.loads((base / "saved/research-frame-00001.json").read_text())
    saved = json.loads((tmp_path / ref["key"]).read_text())
    assert saved["frame_sha256"] == contracts.hash_bytes(research.encode(frame))
    if "fixture-secret" in str(frame):
        assert "fixture-secret" not in json.dumps([events, saved])
        assert saved["redactions"] == ["credential"]
        assert saved["frame"]["parameters"]["invalid"] == "kept"
    else:
        assert saved["frame"] == frame
    pointer = json.loads((base / "saved/research-interruption.json").read_text())
    recovery = json.loads((tmp_path / pointer["key"]).read_text())
    assert recovery["event_hashes"] == index["event_hashes"]
    assert recovery["provider_calls"] == []


def test_unscannable_frame_keeps_a_private_digest_without_dispatch(tmp_path):
    from lab_arena import training_capture

    j, case, grant, objects = remote_case(tmp_path)
    payload = "private-unscannable-fixture"
    for _ in range(65):
        payload = [payload]
    frame = {"operation_id": "openrouter.chat", "action_sequence": 3, "timeout_ms": 500,
             "parameters": {"model": "fixture", "messages": payload}}
    src = io.BytesIO()
    research.send(src, {"type": "provider", "frame": frame})
    src.seek(0)

    @contextmanager
    def channel(_):
        yield src, io.BytesIO()

    run = research.RemoteResearch(channel, lambda _: case, lambda *_: pytest.fail("graded"),
                                  grant=grant, objects=objects)
    with pytest.raises(training_capture.CaptureError, match="request_structure_limit"):
        run(j, SimpleNamespace(job=j, model_call=lambda *_a, **_kw: pytest.fail("dispatched")))
    base = tmp_path / "collection" / j["batch_id"] / j["job_id"]
    ptr = json.loads((base / "saved/research-frame-00001.json").read_text())
    assert json.loads((tmp_path / ptr["key"]).read_text()) == {
        "frame": None, "frame_sha256": contracts.hash_bytes(research.encode(frame)),
        "redactions": ["privacy_scan_failed"],
    }
    recovery = json.loads((base / "saved/research-interruption.json").read_text())
    interrupted = json.loads((tmp_path / recovery["key"]).read_text())
    assert interrupted["cause"] == "CaptureError" and len(interrupted["event_hashes"]) == 2
    assert not interrupted["provider_calls"]
    assert all(b"private-unscannable-fixture" not in f.read_bytes() for f in base.rglob("*.json"))


def test_interruption_keeps_safe_index_when_trace_cannot_be_scanned(tmp_path):
    j, case, grant, objects = remote_case(tmp_path)
    journal = grant.bind(j, case, objects)
    journal.append("gateway_input", None, {"case_ref": case["reference"]})
    body = "private-unscannable-response"
    for _ in range(65):
        body = [body]
    trace = {0: {"op": "openrouter.chat", "request": {}, "response": body}}
    journal.interrupt(cause="KeyboardInterrupt", trace=trace)
    base = tmp_path / "collection" / j["batch_id"] / j["job_id"]
    ptr = json.loads((base / "saved/research-interruption.json").read_text())
    doc = json.loads((tmp_path / ptr["key"]).read_text())
    assert doc["privacy_redacted"] and not doc["complete"] and not doc["provider_calls"]
    assert doc["event_hashes"] == journal.hashes and doc["cause"] == "KeyboardInterrupt"
    assert all(b"private-unscannable-response" not in f.read_bytes() for f in base.rglob("*.json"))


@pytest.mark.parametrize("failed_write", ["00001.json", "index.json"])
def test_frame_survives_event_or_index_outage(tmp_path, monkeypatch, failed_write):
    j, case, grant, objects = remote_case(tmp_path)
    stream = io.BytesIO()
    research.send(stream, {"type": "provider", "frame": None})
    stream.seek(0)

    @contextmanager
    def channel(_):
        yield stream, io.BytesIO()

    put = objects.put
    def fail_write(key, value):
        if key.endswith(f"research-events/{failed_write}"):
            raise OSError("upload unavailable")
        put(key, value)

    monkeypatch.setattr(objects, "put", fail_write)
    run = research.RemoteResearch(channel, lambda _: case, lambda *_: pytest.fail("graded"),
                                  grant=grant, objects=objects)
    with pytest.raises(OSError, match="upload unavailable") as err:
        run(j, SimpleNamespace(job=j))
    base = tmp_path / "collection" / j["batch_id"] / j["job_id"]
    ptr = json.loads((base / "saved/research-interruption.json").read_text())
    recovery = json.loads((tmp_path / ptr["key"]).read_text())
    assert not recovery["complete"] and not recovery["provider_calls"]
    frame = json.loads((base / "saved/research-frame-00001.json").read_text())
    if failed_write == "00001.json":
        assert recovery["cause"] == "OSError" and len(recovery["event_hashes"]) == 1
        assert recovery["unindexed_frame"] == frame
    else:
        assert isinstance(err.value.__context__, ValueError)
        assert recovery["cause"] == "ValueError" and len(recovery["event_hashes"]) == 3
        assert "unindexed_frame" not in recovery
        event = json.loads((base / "research-events/00001.json").read_text())
        assert event["data"]["frame_ref"] == frame


@pytest.mark.parametrize("target", ["artifact", "pointer"])
@pytest.mark.parametrize("failure", ["upload", "readback"])
def test_frame_survives_storage_fault_before_its_event(tmp_path, monkeypatch, target, failure):
    from lab_arena.collection_workflow import read_artifact

    j, case, grant, objects = remote_case(tmp_path)
    frame = {"action_sequence": 0, "parameters": {"authorization": "fixture-secret", "invalid": "kept"}}
    stream = io.BytesIO()
    research.send(stream, {"type": "provider", "frame": frame})
    stream.seek(0)

    @contextmanager
    def channel(_):
        yield stream, io.BytesIO()

    method = "put" if failure == "upload" else "get_bounded"
    original = getattr(objects, method)
    kind = "research-frame-00001"

    def broken(key, arg):
        selected = key.endswith(f"/saved/{kind}.json") if target == "pointer" else f"/{kind}-" in key
        if selected:
            if failure == "upload":
                raise OSError("storage unavailable")
            return b"corrupt"
        return original(key, arg)

    monkeypatch.setattr(objects, method, broken)
    run = research.RemoteResearch(channel, lambda _: case, lambda *_: pytest.fail("graded"),
                                  grant=grant, objects=objects)
    error = OSError if failure == "upload" else (ValueError if target == "pointer" else RuntimeError)
    with pytest.raises(error):
        run(j, SimpleNamespace(job=j, model_call=lambda *_a, **_kw: pytest.fail("dispatched")))
    base = tmp_path / "collection" / j["batch_id"] / j["job_id"]
    ptr = json.loads((base / "saved/research-interruption.json").read_text())
    recovery = read_artifact(objects, j["batch_id"], j["job_id"], "research-interruption", ptr, 65536)
    assert not recovery["complete"] and not recovery["provider_calls"]
    assert len(recovery["event_hashes"]) == 1 and recovery["cause"] == error.__name__
    assert not (base / "research-events/00001.json").exists()
    if target == "pointer":
        saved = read_artifact(objects, j["batch_id"], j["job_id"], kind, recovery["unindexed_frame"], 65536)
        assert "unsaved_frame" not in recovery
    else:
        assert "unindexed_frame" not in recovery
        saved = recovery["unsaved_frame"]
    assert saved["frame_sha256"] == contracts.hash_bytes(research.encode(frame))
    assert saved["redactions"] == ["credential"]
    assert saved["frame"]["parameters"]["invalid"] == "kept"
    assert all(b"fixture-secret" not in f.read_bytes() for f in base.rglob("*.json"))


@pytest.mark.parametrize("stop", [ValueError, KeyboardInterrupt, SystemExit])
def test_interrupted_remote_research_persists_event_index_and_recovery_pointer(tmp_path, monkeypatch, stop):
    j, c, grant, objects = remote_case(tmp_path)
    source = io.BytesIO()
    research.send(
        source,
        {
            "type": "provider",
            "frame": {
                "operation_id": "openrouter.responses",
                "parameters": params(j["model"]),
                "action_sequence": 0,
                "timeout_ms": 90000,
            },
        },
    )
    # Truncate stream without research_result to simulate mid-run worker crash after a paid turn.
    source.seek(0)
    upstream = io.BytesIO()
    if stop is not ValueError:
        receive = research.receive

        def interrupted(reader):
            if reader.tell():
                raise stop(93)
            return receive(reader)

        monkeypatch.setattr(research, "receive", interrupted)

    @contextmanager
    def channel(_):
        yield source, upstream

    def fetch(request_id, body, *, api, with_cost):
        return {
            "model": j["model"],
            "status": "completed",
            "usage": {"cost": 0.4},
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Partial turn."}],
                }
            ],
        }, 400000

    run = research.RemoteResearch(
        channel,
        lambda _: c,
        lambda *_a: pytest.fail("grade should not run after channel interruption"),
        grant=grant,
        objects=objects,
    )
    with pytest.raises(stop, match="missing or oversized research frame" if stop is ValueError else "93"):
        run(j, SimpleNamespace(job=j, model_call=fetch))

    base = tmp_path / "collection" / j["batch_id"] / j["job_id"]
    idx_doc = json.loads((base / "research-events" / "index.json").read_text())
    assert idx_doc["status"] == "interrupted"
    assert idx_doc["cause"] == stop.__name__
    assert idx_doc["complete"] is False
    assert len(idx_doc["event_hashes"]) == 4  # input, original frame, admitted request, result

    ptr_doc = json.loads((base / "saved" / "research-interruption.json").read_text())
    interruption_doc = json.loads((tmp_path / ptr_doc["key"]).read_text())
    assert interruption_doc["cause"] == stop.__name__
    assert interruption_doc["event_hashes"] == idx_doc["event_hashes"]
    assert len(interruption_doc["provider_calls"]) == 1
    assert interruption_doc["provider_calls"][0]["action_sequence"] == 0


@pytest.mark.parametrize("stop", [TimeoutError, KeyboardInterrupt, SystemExit])
def test_comparison_worker_keeps_interruption_when_index_upload_fails(tmp_path, monkeypatch, stop):
    from lab_arena import collection_judge as judge, collection_worker
    from lab_arena.service import LocalObjectStore
    from tests.lab_arena.collection_judge_test import PROMPT

    class FailedIndex(LocalObjectStore):
        def put(self, key, value):
            if key.endswith("/events/index.json"):
                raise OSError("index unavailable")
            super().put(key, value)

    def interrupted(*args, record, **kwargs):
        record({"index": 0, "data": "partial"})
        raise stop("worker stopped")

    monkeypatch.setattr(collection_worker, "play_workflow", interrupted)
    j = dict(job(), scenario_id="P7-s1", mode="pilot")
    policy = judge.BatchPolicy(j["batch_id"], "fixed", judge.digest(PROMPT), pilot=True)
    expected = OSError if stop is TimeoutError else stop
    with pytest.raises(expected, match="index unavailable" if expected is OSError else "worker stopped"):
        collection_worker.process_job(
            job=j, assignment={"run_id": j["job_id"]}, policy=policy, prompt=PROMPT,
            intake=None, broker=None, objects=FailedIndex(tmp_path), sources=(None, None), epoch=lambda: 1,
        )
    base = tmp_path / "collection" / j["batch_id"] / j["job_id"]
    ptr = json.loads((base / "saved/interruption.json").read_text())
    saved = json.loads((tmp_path / ptr["key"]).read_text())
    assert saved == {"cause": stop.__name__, "job_id": j["job_id"],
                     "events": [contracts.hash_bytes((base / "events/00000.json").read_bytes())]}


@pytest.mark.parametrize("target", ["events/index.json", "saved/workflow-output.json", "saved/split.json"])
@pytest.mark.parametrize("failure", ["upload", "acknowledgment", "readback"])
def test_completed_index_fault_keeps_event_pointer_without_replacing_index(tmp_path, monkeypatch, failure, target):
    from lab_arena import collection_judge as judge, collection_worker
    from lab_arena.service import LocalObjectStore
    from tests.lab_arena.collection_judge_test import PROMPT

    attempts = []

    class FailedCompletion(LocalObjectStore):
        def put(self, key, value):
            if key.endswith("/" + target):
                attempts.append(json.loads(value))
                if failure == "upload":
                    raise OSError("index unavailable")
            super().put(key, value)
            if key.endswith("/" + target) and failure == "acknowledgment":
                raise KeyboardInterrupt

        def get_bounded(self, key, limit):
            if key.endswith("/" + target) and failure == "readback":
                return b"corrupt"
            return super().get_bounded(key, limit)

    def finished(*args, record, save, **kwargs):
        record({"index": 0, "kind": "finish"})
        save("workflow-output", {"finish": "answered", "answer": "final"})
        return {}, {}

    monkeypatch.setattr(collection_worker, "play_workflow", finished)
    j = dict(job(), scenario_id="P7-s1", mode="pilot")
    policy = judge.BatchPolicy(j["batch_id"], "fixed", judge.digest(PROMPT), pilot=True)
    error = {"upload": OSError, "acknowledgment": KeyboardInterrupt, "readback": ValueError}[failure]
    split = {"partition": "train"} if target == "saved/split.json" else None
    with pytest.raises(error):
        collection_worker.process_job(
            job=j, assignment={"run_id": j["job_id"]}, policy=policy, prompt=PROMPT,
            intake=None, broker=None, objects=FailedCompletion(tmp_path), sources=(None, None), epoch=lambda: 1,
            split=split,
        )
    base = tmp_path / "collection" / j["batch_id"] / j["job_id"]
    ptr = json.loads((base / "saved/interruption.json").read_text())
    saved = json.loads((tmp_path / ptr["key"]).read_text())
    assert len(attempts) == 1
    if target.startswith("saved/"):
        from lab_arena.collection_workflow import read_artifact

        kind = "split" if split else "workflow-output"
        assert saved.pop("unindexed") == {kind: attempts[0]}
        original = read_artifact(LocalObjectStore(tmp_path), j["batch_id"], j["job_id"], kind, attempts[0], 8192)
        assert original == (split or {"finish": "answered", "answer": "final"})
        assert json.loads((base / "events/index.json").read_text())["status"] == "interrupted"
    else:
        assert attempts[0]["status"] == "completed"
    events = [] if split else [contracts.hash_bytes((base / "events/00000.json").read_bytes())]
    assert saved == {"cause": error.__name__, "job_id": j["job_id"], "events": events}
    if failure != "upload":
        assert json.loads((base / target).read_text()) == attempts[0]


@pytest.mark.parametrize("stop", [TimeoutError, KeyboardInterrupt, SystemExit])
def test_process_job_research_interruption_and_pre_judge_recovery_pointers(tmp_path, stop):
    from lab_arena import collection_judge as judge
    from lab_arena.collection_worker import process_job
    from lab_arena.service import LocalObjectStore
    from tests.lab_arena.collection_judge_test import PROMPT

    objects = LocalObjectStore(tmp_path)
    j = dict(job(), batch_id="research-recovery-batch", deepline_key_id="dl-1", mode="pilot")
    policy = judge.BatchPolicy(j["batch_id"], "fixed", judge.digest(PROMPT), pilot=True)
    assignment = {"run_id": j["job_id"]}

    def failing_research(_job, _broker):
        raise stop("worker timed out")

    with pytest.raises(stop, match="worker timed out"):
        process_job(
            job=j,
            assignment=assignment,
            policy=policy,
            prompt=PROMPT,
            intake=None,
            broker=SimpleNamespace(judge=lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("judge boom"))),
            objects=objects,
            sources=(None, None),
            epoch=lambda: 1,
            research=failing_research,
        )

    base = tmp_path / "collection" / j["batch_id"] / j["job_id"]
    err_ptr = json.loads((base / "saved" / "interruption.json").read_text())
    err_doc = json.loads((tmp_path / err_ptr["key"]).read_text())
    assert err_doc == {"cause": stop.__name__, "job_id": j["job_id"], "scenario_id": j["scenario_id"]}

    # Now succeed in `research(...)` and fail in `judge`, proving `saved/generator.json` preserves the trajectory.
    j2 = dict(j, job_id=str(uuid.uuid4()))

    def succeeding_research(cur_job, _broker):
        row = {
            "run": cur_job["job_id"],
            "teacher": cur_job["model"],
            "research_rows": [
                {
                    "run": cur_job["job_id"],
                    "teacher": cur_job["model"],
                    "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}],
                }
            ],
        }
        pkt = {
            "run_id": cur_job["job_id"],
            "scenario_id": cur_job["scenario_id"],
            "task": "{}",
            "steps": [{"step": 1, "action": "ok", "evidence": ""}],
            "final_output": "[]",
            "facts": "",
            "reference_answer": "",
            "grading_notes": "",
            "checks": {"answered": True, "shape": True, "privacy": True, "training_split": True},
        }
        return row, pkt

    assigned2 = judge.assign_judges(
        policy,
        [
            {
                "run_id": j2["job_id"],
                "generator": j2["model"],
                "harness": j2["harness_commit"],
                "miner": "5" + "A" * 47,
                "slot": 0,
                "cohort": 0,
            }
        ],
    )[j2["job_id"]]
    class FailingPostJudgeBroker:
        def judge(self, *_a, **_kw):
            raise RuntimeError("judge boom")

        @property
        def database(self):
            raise RuntimeError("post-judge db boom")

    with pytest.raises(RuntimeError, match="post-judge db boom"):
        process_job(
            job=j2,
            assignment=assigned2,
            policy=policy,
            prompt=PROMPT,
            intake=None,
            broker=FailingPostJudgeBroker(),
            objects=objects,
            sources=(None, None),
            epoch=lambda: 1,
            research=succeeding_research,
        )

    base2 = tmp_path / "collection" / j2["batch_id"] / j2["job_id"]
    gen_ptr = json.loads((base2 / "saved" / "generator.json").read_text())
    gen_doc = json.loads((tmp_path / gen_ptr["key"]).read_text())
    assert gen_doc["run"] == j2["job_id"]
    assert len(gen_doc["research_rows"]) == 1
