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
        lambda _j, x, companies: {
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


def test_frozen_native_labels_require_identical_evidence():
    c = {
        "icp": {},
        "labels": {
            contracts.document_hash(
                {
                    "company_name": "Exact",
                    "company_website": "a.com",
                    "intent": "funded",
                }
            ): {
                "company": "Exact",
                "class": "qualified",
                "source_evidence": ["independently verified source"],
            }
        },
    }
    checker = object.__new__(research.FrozenResearchCases)
    same = [{"company_name": "Exact", "company_website": "a.com", "intent": "funded"}]
    assert all(checker.grade(job(), c, same)["checks"].values())
    assert not checker.grade(job(), c, [dict(same[0], intent="hiring")])["checks"][
        "native_coverage"
    ]
    assert not checker.grade(job(), c, same + same)["checks"]["distinct_companies"]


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
    from lead_order_vault.standing_credit import plain_html_payload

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
    monkeypatch.setattr(worker, "receive", lambda stream: {"type": "research_start"})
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
