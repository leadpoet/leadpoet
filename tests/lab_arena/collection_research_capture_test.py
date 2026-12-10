import base64
import copy
import json
import socket
import time

import pytest

from lab_arena import contracts
from lab_arena.collection_research_capture import (
    REQUIRED_APPROVALS,
    ResearchGrant,
    ResearchObservations,
    ResearchWebEgress,
)
from lab_arena.service import LocalObjectStore
from lab_arena.web_egress import WebEgressError


def licensed(tmp_path):
    job = {
        "job_id": "test-job",
        "batch_id": "grant-test",
        "registration_id": "00000000-0000-4000-8000-000000000021",
        "miner_hotkey": "5" + "A" * 47,
        "owner_coldkey": "5" + "B" * 47,
        "terms_sha256": "sha256:" + "1" * 64,
        "scenario_id": "research-test",
        "model": "fixture/open",
        "task_scope": "licensed_research",
        "deepline_key_id": "delegated",
    }
    case = {"icp": {"company": "Synthetic example"}}
    doc = {
        **{
            k: v
            for k, v in job.items()
            if k not in {"job_id", "task_scope", "deepline_key_id"}
        },
        "schema": "collection.research-grant.v1",
        "icp_sha256": contracts.document_hash(case["icp"]),
        "approvals": dict.fromkeys(REQUIRED_APPROVALS, "sha256:" + "a" * 64),
        "hosts": ["example.com"],
        "expires_at": int(time.time()) + 60,
        "deepline_requests": [],
    }
    grant = ResearchGrant(doc, contracts.document_hash(doc))
    return grant, job, case, LocalObjectStore(tmp_path)


def test_rights_and_signed_funding_are_checked_before_private_io(tmp_path):
    grant, job, case, obj = licensed(tmp_path)
    for k, v in (
        ("task_scope", "synthetic_corrections"),
        ("registration_id", "other"),
        ("terms_sha256", "new"),
    ):
        with pytest.raises(ValueError, match="grant does not cover"):
            grant.bind(dict(job, **{k: v}), case, obj)
    with pytest.raises(ValueError, match="grant does not cover"):
        grant.bind(job, {"icp": {}}, obj)
    with pytest.raises(ValueError, match="unapproved"):
        grant.provider_request(
            "deepline.execute", {"tool": "send_email", "payload": {}}
        )
    with pytest.raises(ValueError, match="hosted search"):
        grant.provider_request(
            "openrouter.responses", {"tools": [{"type": "openrouter:web_search"}]}
        )
    assert not list(tmp_path.rglob("*.json"))
    grant.document["expires_at"] = 0
    with pytest.raises(ValueError, match="expired"):
        grant.bind(job, case, obj)


def test_full_observed_page_persisted_before_provider_or_worker_failure(tmp_path):
    grant, job, case, obj = licensed(tmp_path)
    archive = grant.bind(job, case, obj)
    text = "Late section with evidence.\n" * 1000
    digest = contracts.hash_bytes(text.encode())
    event = {
        "id": 0,
        "kind": "web_fetch",
        "observed_at": "2026-11-24T00:01:00Z",
        "after_action_sequence": 7,
        "depends_on": [],
        "data": {
            "url": "https://example.com/a",
            "final_url": "https://example.com/a",
            "retrieved_at": "2026-11-24T00:00:59Z",
            "status": 200,
            "content_type": "text/plain",
            "body": text,
            "body_sha256": digest,
            "body_bytes": len(text.encode()),
            "body_ref": None,
            "stored_body_bytes": None,
            "stored_body_sha256": None,
        },
        "privacy": {"redacted": False, "redactions": []},
    }
    buffer = ResearchObservations(archive.observation)
    assert buffer.append_agent_observation(event) == 0
    assert buffer.append_agent_observation({**event, "id": 1}) == 1
    # The generic buffer deduplicates equal payloads. Both durable documents
    # still prove exactly which body this request observed, even after a crash.
    refs = sorted(tmp_path.rglob("*.json"))
    assert len(refs) == 2
    for idx, f in enumerate(refs):
        d = json.loads(f.read_text())
        assert d["data"]["data"]["body"] == text and d["data"]["id"] == idx
        assert d["grant_sha256"] == grant.sha256 and d["job_id"] == job["job_id"]
        assert d["authority"] == "sandbox_http" and d["sequence"] == 7
    bad = copy.deepcopy(event)
    bad["id"] = 2
    bad["data"]["final_url"] = "https://elsewhere.com/a"
    with pytest.raises(ValueError, match="unlicensed"):
        buffer.append_agent_observation(bad)
    assert len(list(tmp_path.rglob("*.json"))) == 2
    assert "capture_incomplete" in buffer.failures


def test_research_egress_rejects_unlicensed_destinations_before_dns(tmp_path):
    calls = []
    guard = ResearchWebEgress(
        "/tmp/collection-unit-test.sock",
        allowed_hosts=["example.com"],
        expires_at=time.time() + 50,
        resolver=lambda *a, **kw: calls.append(a),
    )
    for host, port in (("evil.example.com", 443), ("example.com", 80)):
        with pytest.raises(WebEgressError, match="licensed"):
            guard._resolved_ip(host, port)
    assert calls == []


def test_research_egress_counts_only_licensed_connections():
    resolved = []

    def resolver(host, port, *args, **kwargs):
        resolved.append(host)
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", port))]

    guard = ResearchWebEgress(
        "/tmp/collection-unit-test.sock",
        allowed_hosts=["example.com"],
        expires_at=time.time() + 50,
        resolver=resolver,
    )
    with pytest.raises(WebEgressError, match="licensed"):
        guard._resolved_ip("www.sec.gov", 443)
    # A refused attempt opens no tunnel, so the run keeps a complete capture.
    assert guard.licensed_connection_count == 0 and resolved == []
    assert guard._resolved_ip("example.com", 443) == "93.184.216.34"
    assert guard.licensed_connection_count == 1 and resolved == ["example.com"]
    none_licensed = ResearchWebEgress(
        "/tmp/collection-unit-test.sock", allowed_hosts=[], expires_at=time.time() + 50, resolver=resolver,
    )
    with pytest.raises(WebEgressError, match="licensed"):
        none_licensed._resolved_ip("example.com", 443)
    assert none_licensed.licensed_connection_count == 0


def test_authorized_deepline_result_keeps_exact_search_data_on_partial_run(tmp_path):
    from types import SimpleNamespace
    from lab_arena import collection_research as research
    from unittest.mock import patch

    grant, job, case, objects = licensed(tmp_path)
    params = {"tool": "exa_search", "payload": {"query": "Fictional account"}}
    grant_doc = dict(
        grant.document, deepline_requests=[contracts.document_hash(params)]
    )
    grant = ResearchGrant(grant_doc, contracts.document_hash(grant_doc))
    journal = grant.bind(job, case, objects)
    result = {
        "status": "completed",
        "result": {
            "hits": [
                {"url": "https://example.com/proof", "text": "long excerpt " * 3000}
            ]
        },
    }
    calls = []

    def execute(identity, request, *, with_cost=False):
        calls.append(identity)
        assert request == params
        return (result, 2000) if with_cost else result

    broker = SimpleNamespace(job=job, catalog=object(), deepline=execute)
    frame = {
        "action_sequence": 7,
        "operation_id": "deepline.execute",
        "parameters": params,
        "timeout_ms": 5000,
    }
    # Catalog validation is exercised separately. This test covers the actual
    # gateway relay after it obtains validated request parameters.
    with patch.object(
        research.operations,
        "validate_operation_request",
        side_effect=lambda op, p, **kwargs: p,
    ):
        reply = research._public_call(frame, broker, {}, journal=journal)
        assert reply["call"]["actual_microusd"] == 2000
        with pytest.raises(ValueError, match="unapproved"):
            research._public_call(
                dict(
                    frame,
                    action_sequence=8,
                    parameters={**params, "payload": {"query": "changed"}},
                ),
                broker,
                {},
                journal=journal,
            )
    assert len(calls) == 1
    frames = [json.loads(f.read_text()) for f in sorted(tmp_path.rglob("*.json"))]
    assert [f["authority"] for f in frames] == ["gateway_request", "gateway_result"]
    assert frames[1]["data"]["response"] == result and frames[1]["sequence"] == 7
    assert frames[1]["data"]["request_id"] == "generate-research-7"
    assert frames[1]["data"]["actual_microusd"] == 2000


@pytest.mark.parametrize("zdr,accepted", [(True,True),(False,False),("true",False),(1,False)])
def test_licensed_firecrawl_request_can_require_zero_retention_only(tmp_path, zdr, accepted):
    grant, _, _, _ = licensed(tmp_path)
    request = {"tool": "firecrawl_scrape", "payload": {"url": "https://" + grant.document["hosts"][0] + "/filings",
               "onlyMainContent": True, "formats": ["markdown"], "zeroDataRetention": zdr}}
    doc = dict(grant.document, deepline_requests=[contracts.document_hash(request)])
    pinned = ResearchGrant(doc, contracts.document_hash(doc))
    if accepted:
        pinned.provider_request("deepline.execute", request)
    else:
        with pytest.raises(ValueError, match="unlicensed scrape"):
            pinned.provider_request("deepline.execute", request)


# Codex 0.154 lists each MCP server's tools as one namespace of client-run functions.
CODEX_MCP_NAMESPACE = {
    "type": "namespace", "name": "mcp__tyche", "description": "Tools in the mcp__tyche namespace.",
    "tools": [{"type": "function", "name": "tyche_inspect", "description": "Inspect saved evidence",
               "strict": False, "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}],
}


def test_codex_mcp_namespace_is_a_local_tool_but_hosted_tools_stay_outside_the_grant(tmp_path):
    grant, *_ = licensed(tmp_path)
    shell = {"type": "function", "name": "exec_command", "parameters": {"type": "object"}}
    grant.provider_request("openrouter.responses", {"tools": [shell, CODEX_MCP_NAMESPACE]})
    for tools in (
        [{"type": "openrouter:web_search"}],
        [dict(CODEX_MCP_NAMESPACE, tools=[{"type": "openrouter:web_search"}])],
        [dict(CODEX_MCP_NAMESPACE, tools=[{"type": "custom", "name": "exec"}])],
        [dict(CODEX_MCP_NAMESPACE, tools=[CODEX_MCP_NAMESPACE])],
        [dict(CODEX_MCP_NAMESPACE, tools=[])],
        [{"type": "namespace", "name": "mcp__tyche"}],
        [{"type": "web_search"}],
    ):
        with pytest.raises(ValueError, match="hosted search"):
            grant.provider_request("openrouter.responses", {"tools": tools})


def test_codex_turns_with_reasoning_controls_are_journaled_but_hidden_reasoning_is_refused(tmp_path):
    from types import SimpleNamespace
    from lab_arena import collection_research as research

    grant, job, case, objects = licensed(tmp_path)
    journal = grant.bind(job, case, objects)
    shell = {"type": "function", "name": "exec_command", "description": "Run a command",
             "strict": False, "parameters": {"type": "object", "properties": {"cmd": {"type": "string"}}}}
    # Request fields Codex 0.154 sends after the sandbox proxy drops stream, store and telemetry.
    first = {
        "model": job["model"], "instructions": "You are a research agent.",
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Research the company."}]}],
        "tools": [shell, CODEX_MCP_NAMESPACE], "tool_choice": "auto", "parallel_tool_calls": False,
        "reasoning": {"effort": "medium", "summary": "auto"}, "include": ["reasoning.encrypted_content"],
        "prompt_cache_key": "019b0f6c-7a1e-7d52-9a4e-3f1c2b8d4e10", "max_output_tokens": 32000,
    }
    reasoning = {"type": "reasoning", "id": "rs_1", "encrypted_content": None,
                 "summary": [{"type": "summary_text", "text": "Inspect the saved evidence first."}]}
    call = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "namespace": "mcp__tyche",
            "name": "tyche_inspect", "arguments": "{\"q\":\"filings\"}", "status": "completed"}
    reply = {"id": "resp_1", "object": "response", "status": "completed", "model": job["model"],
             "reasoning": {"effort": "medium", "summary": "auto"}, "output": [reasoning, call],
             "usage": {"input_tokens": 900, "output_tokens": 40, "output_tokens_details": {"reasoning_tokens": 30}}}
    second = dict(first, input=first["input"] + [
        {k: v for k, v in reasoning.items() if k != "id"}, {k: v for k, v in call.items() if k != "status"},
        {"type": "function_call_output", "call_id": "call_1", "output": [{"type": "input_text", "text": "Filed 10-K."}]},
    ])
    calls = []

    def model_call(request_id, params, *, api, with_cost=False):
        calls.append((request_id, api))
        return (reply, 1200) if with_cost else reply

    broker = SimpleNamespace(job=job, catalog=None, model_call=model_call)
    for sequence, request in enumerate((first, second)):
        frame = {"action_sequence": sequence, "operation_id": "openrouter.responses",
                 "parameters": request, "timeout_ms": 5000}
        assert research._public_call(frame, broker, {}, journal=journal)["call"]["actual_microusd"] == 1200
    frames = [json.loads(f.read_text()) for f in sorted(tmp_path.rglob("research-events/*.json"))]
    assert [f["authority"] for f in frames] == ["gateway_request", "gateway_result"] * 2
    assert frames[2]["data"]["admitted_parameters"]["reasoning"] == {"effort": "medium", "summary": "auto"}
    assert journal.complete and len(calls) == 2

    # Encrypted reasoning replayed by the client is still hidden evidence: refuse it before any paid call.
    hidden = dict(second, input=second["input"][:1] + [dict(reasoning, encrypted_content="gAAAAB" + "x" * 64)])
    with pytest.raises(ValueError, match="sensitive research evidence refused"):
        research._public_call({"action_sequence": 2, "operation_id": "openrouter.responses",
                               "parameters": hidden, "timeout_ms": 5000}, broker, {}, journal=journal)
    assert len(calls) == 2


def test_budget_refusal_before_dispatch_reaches_the_agent_instead_of_ending_the_job(tmp_path):
    # Live job 0028ddde ended when the ledger refused a call's maximum charge: the
    # exception left the research loop and the gateway runner stopped. Nothing was
    # charged, so the agent gets the runner's 402 budget refusal and can finish.
    from types import SimpleNamespace
    from lab_arena import collection_research as research
    from lab_arena.collection_broker import CollectionCallError, ReservationExceedsBudget

    grant, job, case, objects = licensed(tmp_path)
    journal = grant.bind(job, case, objects)
    request = {
        "model": job["model"], "instructions": "You are a research agent.",
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Research the company."}]}],
        "max_output_tokens": 32000,
    }
    # Round L: 159,981 of 200,000 used, and the next turn's hold (about 48,000) does not fit the job's budget.
    job = dict(job, budget_microusd=200000)
    failure = ReservationExceedsBudget("budget_exhausted", 48000)

    def model_call(request_id, params, *, api, with_cost=False):
        raise failure

    usage = {"settled_microusd": 159981, "reserved_or_uncertain_microusd": 0}
    broker = SimpleNamespace(job=job, catalog=None, model_call=model_call, usage=lambda: usage)
    trace = {}
    frame = {"action_sequence": 0, "operation_id": "openrouter.responses", "parameters": request, "timeout_ms": 5000}
    reply = research._public_call(frame, broker, trace, journal=journal)
    assert reply["status"] == 402
    assert json.loads(base64.b64decode(reply["body_b64"])) == {"error": {"code": "budget_exhausted"}}
    assert reply["call"] == {"operation_id": "openrouter.responses", "provider": "openrouter", "action_sequence": 0,
                             "status": 402, "outcome": "refused", "error_code": "budget_exhausted"}
    assert trace == {}
    frames = [json.loads(f.read_text()) for f in sorted(tmp_path.rglob("research-events/*.json"))]
    assert [f["authority"] for f in frames] == ["gateway_request", "gateway_refusal"]
    assert frames[1]["data"] == {"operation": "openrouter.responses", "request_id": "generate-research-0",
                                 "error": "budget_exhausted"}
    assert journal.complete

    # Any other call failure, including one after dispatch, still ends the job.
    failure = CollectionCallError("provider returned an uncertain charge")
    with pytest.raises(CollectionCallError):
        research._public_call(dict(frame, action_sequence=1), broker, trace, journal=journal)


@pytest.mark.parametrize("amount, usage", [
    (1000, {"settled_microusd": 159981, "reserved_or_uncertain_microusd": 0}),  # the job's budget had room
    (48000, None),  # the job's usage cannot be read
    (None, {"settled_microusd": 159981, "reserved_or_uncertain_microusd": 0}),  # the refused charge is unknown
])
def test_a_funding_refusal_is_not_the_runs_budget(tmp_path, amount, usage):
    # collection_reserve_call_v1 also returns budget_exhausted when the funding key's room or
    # daily cap cannot cover the charge. That is a funding refusal: the agent gets call_refused,
    # which stops its session without closing research for delivery.
    from types import SimpleNamespace
    from lab_arena import collection_research as research
    from lab_arena.collection_broker import ReservationExceedsBudget

    grant, job, case, objects = licensed(tmp_path)
    journal = grant.bind(job, case, objects)
    job = dict(job, budget_microusd=200000)

    def model_call(request_id, params, *, api, with_cost=False):
        raise ReservationExceedsBudget("budget_exhausted", amount)

    def read_usage():
        if usage is None:
            raise RuntimeError("usage unavailable")
        return usage

    broker = SimpleNamespace(job=job, catalog=None, model_call=model_call, usage=read_usage)
    request = {
        "model": job["model"], "instructions": "You are a research agent.",
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Research the company."}]}],
        "max_output_tokens": 32000,
    }
    frame = {"action_sequence": 0, "operation_id": "openrouter.responses", "parameters": request, "timeout_ms": 5000}
    reply = research._public_call(frame, broker, {}, journal=journal)
    assert reply["status"] == 402
    assert json.loads(base64.b64decode(reply["body_b64"])) == {"error": {"code": "call_refused"}}
    assert reply["call"]["error_code"] == "call_refused"
    frames = [json.loads(f.read_text()) for f in sorted(tmp_path.rglob("research-events/*.json"))]
    assert frames[-1]["authority"] == "gateway_refusal" and frames[-1]["data"]["error"] == "call_refused"


def test_codex_mcp_namespace_reaches_the_vault_as_plain_functions_and_returns_namespaced(tmp_path):
    # The standing vault admits only plain function tools on /api/v1/responses.
    # Send Codex's MCP namespace under the flat mcp__server__tool name, journal and
    # train on that wire request, and give Codex back the namespaced call it expects.
    from types import SimpleNamespace
    from urllib.parse import urlsplit
    from lab_arena import collection_research as research
    from lead_order_vault.vault import Vault, VaultError

    grant, job, case, objects = licensed(tmp_path)
    journal = grant.bind(job, case, objects)
    shell = {"type": "function", "name": "exec_command", "parameters": {"type": "object"}}
    first = {
        "model": job["model"], "instructions": "You are a research agent.",
        "input": [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Research the company."}]}],
        "tools": [shell, CODEX_MCP_NAMESPACE], "tool_choice": "auto", "parallel_tool_calls": False,
        "reasoning": {"effort": "medium", "summary": "auto"}, "max_output_tokens": 32000,
    }
    flat_call = {"type": "function_call", "id": "fc_1", "call_id": "call_1",
                 "name": "mcp__tyche__tyche_inspect", "arguments": "{\"q\":\"filings\"}", "status": "completed"}
    reply = {"id": "resp_1", "object": "response", "status": "completed", "model": job["model"], "output": [flat_call]}

    def vault_admits(params):
        # The broker's standing Responses body for a miner-funded research pool.
        body = dict(params, store=False, stream=False, provider={
            "only": ["fixture/route"], "zdr": True, "data_collection": "deny", "allow_fallbacks": False,
            "enforce_distillable_text": True, "max_price": {"prompt": 1, "completion": 1, "request": 0}})
        vault = SimpleNamespace(boot_id="boot", _standing_decision=lambda claim: {
            "authorized": True, "request_hash": claim["request_hash"], "boot": claim["boot"]})
        try:
            Vault._authorize_standing(
                vault, {"job": "test-job", "lease": "lease", "request": "generate-research-0"}, "POST",
                urlsplit("https://openrouter.ai/api/v1/responses"), json.dumps(body).encode(), "sealed",
                SimpleNamespace(provider="openrouter", miner_hotkey="hotkey"))
        except VaultError:
            return False
        return True

    assert not vault_admits(first)  # the production refusal: vault_standing_reservation_unavailable
    sent = []

    def model_call(request_id, params, *, api, with_cost=False):
        assert vault_admits(params)
        sent.append(params)
        return (reply, 900) if with_cost else reply

    broker = SimpleNamespace(job=job, catalog=None, model_call=model_call)
    trace = {}
    frame = {"action_sequence": 0, "operation_id": "openrouter.responses", "parameters": first, "timeout_ms": 5000}
    out = research._public_call(frame, broker, trace, journal=journal)
    returned = json.loads(base64.b64decode(out["body_b64"]))
    assert returned["output"] == [dict(flat_call, namespace="mcp__tyche", name="tyche_inspect")]
    assert [t["name"] for t in sent[0]["tools"]] == ["exec_command", "mcp__tyche__tyche_inspect"]
    assert sent[0]["tools"][1]["parameters"] == CODEX_MCP_NAMESPACE["tools"][0]["parameters"]

    # Codex replays its namespaced call; the next paid request carries the flat name again.
    call = {k: v for k, v in returned["output"][0].items() if k not in {"id", "status"}}
    second = dict(first, input=first["input"] + [
        call, {"type": "function_call_output", "call_id": "call_1", "output": "Filed 10-K."}])
    research._public_call(dict(frame, action_sequence=1, parameters=second), broker, trace, journal=journal)
    replayed = sent[1]["input"][1]
    assert replayed["name"] == "mcp__tyche__tyche_inspect" and "namespace" not in replayed

    frames = [json.loads(f.read_text()) for f in sorted(tmp_path.rglob("research-events/*.json"))]
    assert frames[0]["data"]["admitted_parameters"] == sent[0]
    assert frames[1]["data"]["response"] == reply  # the provider's wire reply, not the Codex copy
    row = research.decision_row(trace[0])
    assert [t["function"]["name"] for t in row["tools"]] == ["exec_command", "mcp__tyche__tyche_inspect"]
    assert row["messages"][-1]["tool_calls"][0]["function"]["name"] == "mcp__tyche__tyche_inspect"

    # A namespace that would collide with a plain tool, or hide a non-function tool, is refused unpaid.
    for tools in ([dict(shell, name="mcp__tyche__tyche_inspect"), CODEX_MCP_NAMESPACE],):
        with pytest.raises(ValueError, match="ambiguous research tool names"):
            research._public_call(dict(frame, action_sequence=2, parameters=dict(first, tools=tools)),
                                  broker, {}, journal=journal)
    assert len(sent) == 2
