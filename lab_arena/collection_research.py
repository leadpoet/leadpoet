"""Bounded private relay between the collection broker and the gVisor worker.

The trusted operator opens the two ends over authenticated SSH. The validator
sees the scenario and provider results. Only the gateway holds funding keys.
"""

from __future__ import annotations

import base64
from datetime import datetime, timedelta
import hashlib
import json
import re
import threading

from lab_arena import (
    collection_intake,
    contracts,
    deepline_catalog,
    lab_arena_checkpoint,
    operations,
    output,
    store,
)
from lab_arena.collection_broker import ReservationExceedsBudget
from lab_arena.collection_generation import visible_reply
from lab_arena.collection_journal import record_interruption
from lab_arena.collection_workflow import CHAMPION_REV, PUBLIC_COMPANY_AGENT_REV, store_artifact
from lab_arena.public_pages import plain_html_payload, verify_scraped_page

MAX_FRAME = 20 * 1024 * 1024
MAX_CALLS = 1000
MAX_TRACE_BYTES = 128 * 1024 * 1024
WIRE = "collection.research.v1"


def encode(value):
    return json.dumps(
        value,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode()


def send(stream, message):
    payload = encode(dict(message, wire=WIRE))
    if len(payload) > MAX_FRAME:
        raise ValueError("research frame exceeds limit")
    stream.write(payload + b"\n")
    stream.flush()


def receive(stream, *, allow_eof=False):
    line = stream.readline(MAX_FRAME + 2)
    if allow_eof and line == b"":
        return None  # The gateway closed the channel without another request.
    if len(line) > MAX_FRAME + 1 or not line.endswith(b"\n"):
        raise ValueError("missing or oversized research frame")
    value = json.loads(line)
    if type(value) is not dict or value.pop("wire", None) != WIRE:
        raise ValueError("invalid research protocol")
    return value


class PipeAPI:
    """Credential-free API surface used by the existing validator socket."""

    def __init__(self, reader, writer):
        self.reader, self.writer = reader, writer
        self.lock = threading.Lock()

    def _exchange(self, request, expected):
        with self.lock:
            send(self.writer, request)
            answer = receive(self.reader)
        if set(answer) != {"type", "document"} or answer["type"] != expected:
            raise ValueError("research broker refused request")
        return answer["document"]

    def observation(self, document):
        if (
            self._exchange(
                {"type": "http_observation", "row": document}, "observation_result"
            )
            is not True
        ):
            raise ValueError("research archive refused observation")

    def provider(self, run_id, lease_token, frame):
        return self._exchange({"type": "provider", "frame": frame}, "provider_result")

    def quota_usage(self, run_id, lease_token, *, include_sourcing_cost=False):
        value = self._exchange({"type": "quota"}, "quota_result")
        if include_sourcing_cost:
            return value
        return {
            "schema_version": lab_arena_checkpoint.QUOTA_SNAPSHOT_SCHEMA_VERSION,
            "providers": value["providers"],
        }


def _job_budget_refused(broker, amount):
    """Whether the job's own budget, not its funding key, refused this charge. Job usage is
    collection_reserve_call_v1's ledger sum (settled cost, else the held reservation) without
    judge calls, so judge spend can only turn a budget refusal into call_refused, never the
    reverse. An unreadable usage or amount counts as a funding refusal, never as the run's budget."""
    try:
        usage = broker.usage()
        used = usage["settled_microusd"] + usage["reserved_or_uncertain_microusd"]
        return type(amount) is int and used + amount > broker.job["budget_microusd"]
    except Exception:
        return False


def _usage(broker):
    j = broker.job
    usage = broker.usage()
    providers = {}
    for name, cap in contracts.DEEPLINE_BUDGET_ONLY_CALL_QUOTAS.items():
        usage_row = usage["providers"].get(name, {})
        used = usage_row.get("used", 0)
        # The count ceiling is advisory. Monetary admission always occurs first
        # at the gateway. Keep the shared v2 quota snapshot internally valid.
        limit = max(cap, used) if cap else 0
        providers[name] = dict(
            used=used,
            limit=limit,
            remaining=limit - used if limit else None,
            inflight=usage_row.get("inflight", 0),
        )
    return lab_arena_checkpoint.validate_quota_cost_snapshot(
        {
            "schema_version": lab_arena_checkpoint.QUOTA_COST_SNAPSHOT_SCHEMA_VERSION,
            "providers": providers,
            "sourcing_cost": {
                "successful_microusd": usage.get("successful_microusd", 0),
                "settled_microusd": usage["settled_microusd"],
                "reserved_or_uncertain_microusd": usage[
                    "reserved_or_uncertain_microusd"
                ],
                "success_unresolved_microusd": usage["reserved_or_uncertain_microusd"],
                "inflight_calls": usage["inflight_calls"],
                "success_unresolved_calls": usage["inflight_calls"],
                "admission_cap_microusd": j["budget_microusd"],
                "per_qualified_pair_cap_microusd": j["budget_microusd"],
            },
        }
    )


def _worker_reply(job_id, sequence, op, body, *, code=200, actual=None, error_code=None):
    provider = op.split(".", 1)[0]
    call = {
        "operation_id": op,
        "provider": provider,
        "action_sequence": sequence,
        "status": code,
        "outcome": "settled" if code == 200 else "refused",
    }
    if error_code is not None:
        call["error_code"] = error_code
    if actual is not None:
        call.update(
            actual_microusd=actual,
            funding_source="miner_key",
            call_identity=contracts.document_hash([job_id, sequence, op]),
        )
    return {
        "headers": {"content-type": "application/json"},
        "status": code,
        "body_b64": base64.b64encode(encode(body)).decode(),
        "call": call,
    }


def _catalog(snapshot, op, params):
    if op == "deepline.tools.get":
        return deepline_catalog.public_tool_definition(
            deepline_catalog.tool_entry(snapshot, params["tool"])
        )
    rows = [
        deepline_catalog.public_tool_definition(t, compact=True)
        for t in snapshot["tools"]
    ]
    if op == "deepline.tools.search":
        terms = set(re.findall(r"[a-z0-9]+", params.get("query", "").lower()))
        rows = sorted(
            rows,
            key=lambda t: -len(
                terms & set(re.findall(r"[a-z0-9]+", encode(t).decode().lower()))
            ),
        )
    start = params.get("offset", 0)
    return {"tools": rows[start : start + params.get("limit", 50)], "total": len(rows)}


def _public_call(frame, broker, trace, *, journal=None):
    if not isinstance(frame, dict) or set(frame) != {
        "operation_id",
        "parameters",
        "action_sequence",
        "timeout_ms",
    }:
        raise ValueError("malformed research provider frame")
    op, sequence = frame["operation_id"], frame["action_sequence"]
    if type(sequence) is not int or not 0 <= sequence < MAX_CALLS or sequence in trace:
        raise ValueError("duplicate or out-of-range research action")
    j = broker.job
    if op not in {
        "openrouter.responses",
        "openrouter.chat",
        "deepline.execute",
        *operations.CATALOG_OPERATIONS,
    }:
        return _worker_reply(
            j["job_id"], sequence, op, {"error": "provider_unavailable"}, code=403
        )
    params = operations.validate_operation_request(
        op,
        frame["parameters"],
        deepline_catalog=broker.catalog,
        public_company_html=bool(journal is not None and journal.grant.public_company),
        allow_full_thinking=True,
    )
    names = {}
    if op == "openrouter.responses":
        params, names = _flat_namespaces(params)
    request_id = f"generate-research-{sequence}"
    if journal is not None:
        journal.grant.provider_request(op, params)
        # These are the gateway-admitted parameters. Under that trusted key the
        # privacy check keeps request controls such as Codex's reasoning effort,
        # while hidden reasoning anywhere in the request is still refused.
        journal.append(
            "gateway_request", sequence, {"operation": op, "request_id": request_id, "admitted_parameters": params}
        )
    actual = None
    try:
        if op in operations.CATALOG_OPERATIONS:
            body = _catalog(broker.catalog, op, params)
        elif op == "deepline.execute":
            body, actual = broker.deepline(request_id, params, with_cost=True)
            if journal is not None and journal.grant.public_company:
                # The broker has already recorded the bill. Check before storing or forwarding page content.
                verify_scraped_page(params["payload"]["url"], body)
        else:
            if params.get("model") != j["model"]:
                raise ValueError("unassigned generator")
            body, actual = broker.model_call(request_id, params, api=op.split(".")[1], with_cost=True)
    except ReservationExceedsBudget as exc:
        # The ledger refused the call's maximum charge before any provider dispatch, so
        # nothing was charged. Only when the job's own budget cannot cover it does the agent
        # get the runner's budget refusal, so it can finish from saved evidence, as in
        # standing collection. A funding-key refusal (room or daily cap) is not the run's
        # budget: it gets call_refused, which stops the session without closing research.
        code = "budget_exhausted" if _job_budget_refused(broker, exc.amount) else "call_refused"
        if journal is not None:
            journal.append(
                "gateway_refusal",
                sequence,
                {"operation": op, "request_id": request_id, "error": code},
            )
        # Same body as the runner's own HTTP refusals (runner._http_error_body).
        return _worker_reply(
            j["job_id"], sequence, op, {"error": {"code": code}},
            code=402, error_code=code,
        )
    # Preserve every exact provider-visible turn privately. Never send model
    # identifiers, prices, evaluator prompts or credentials to the judge.
    if journal is not None:
        journal.append(
            "gateway_result",
            sequence,
            {"operation": op, "request_id": request_id, "response": body, "actual_microusd": actual},
        )
    trace[sequence] = {"op": op, "request": params, "response": body}
    return _worker_reply(j["job_id"], sequence, op, _namespaced_calls(body, names), actual=actual)


def _flat_namespaces(params):
    """Send Codex's MCP namespaces as plain functions under its flat mcp__server__tool names.

    The standing vault and OpenRouter accept only plain function tools. The journal,
    trace and training rows keep this exact wire request; Codex gets its namespaced
    calls back from _namespaced_calls.
    """
    names, tools = {}, []
    for tool in params.get("tools", []):
        if tool.get("type") != "namespace":
            tools.append(tool)
            continue
        for fn in tool["tools"]:
            if fn.get("type") != "function":
                raise ValueError("research namespace tools must be functions")
            flat = _tool_name(tool["name"], fn["name"])
            names[flat] = (tool["name"], fn["name"])
            tools.append(dict(fn, name=flat))
    if names:
        listed = [t.get("name") for t in tools if t.get("type") == "function"]
        if len(set(listed)) != len(listed):
            raise ValueError("ambiguous research tool names")
        params = dict(params, tools=tools)
    if isinstance(params.get("input"), list):
        params = dict(params, input=[
            dict({k: v for k, v in it.items() if k != "namespace"}, name=_tool_name(it["namespace"], it["name"]))
            if it.get("type") == "function_call" and it.get("namespace") is not None else it
            for it in params["input"]
        ])
    return params, names


def _namespaced_calls(reply, names):
    if not names or not isinstance(reply, dict) or not isinstance(reply.get("output"), list):
        return reply
    return dict(reply, output=[
        dict(it, namespace=names[it["name"]][0], name=names[it["name"]][1])
        if isinstance(it, dict) and it.get("type") == "function_call" and it.get("name") in names else it
        for it in reply["output"]
    ])


def _content(parts):
    if isinstance(parts, str):
        return parts
    if not isinstance(parts, list) or any(
        not isinstance(p, dict) or not isinstance(p.get("text"), str) for p in parts
    ):
        raise ValueError("unrepresentable research message")
    return "\n\n".join(p["text"] for p in parts)


def _tool_name(namespace, name):
    # Codex calls an MCP tool by namespace and local name; train on Codex's flat mcp__server__tool name.
    return name if namespace is None else namespace + "__" + name


def _response_messages(items):
    msgs = []
    for it in items:
        kind = it.get("type", "message")
        if kind == "function_call_output":
            msgs.append(
                {
                    "role": "tool",
                    "tool_call_id": it["call_id"],
                    "content": _content(it["output"]),
                }
            )
        elif kind == "message" and it.get("role") != "assistant":
            msgs.append(
                {
                    "role": "system" if it["role"] == "developer" else it["role"],
                    "content": _content(it["content"]),
                }
            )
        else:
            if not msgs or msgs[-1]["role"] != "assistant":
                msgs.append({"role": "assistant", "content": ""})
            turn = msgs[-1]
            if kind == "message" and it["role"] == "assistant":
                text = _content(it["content"])
                turn["content"] += ("\n\n" if turn["content"] else "") + text
            elif kind == "function_call":
                json.loads(it["arguments"])
                turn.setdefault("tool_calls", []).append(
                    {
                        "id": it["call_id"],
                        "type": "function",
                        "function": {"name": _tool_name(it.get("namespace"), it["name"]), "arguments": it["arguments"]},
                    }
                )
            elif kind == "reasoning":
                exposed = _content(it.get("content") or [])
                if exposed:
                    turn["reasoning_content"] = exposed
            else:
                raise ValueError("unsupported research action")
    return msgs


def decision_row(entry):
    """Keep one verified action under its original context, independent of sibling sessions."""
    req, resp = entry["request"], entry["response"]
    if entry["op"] == "openrouter.responses":
        if resp.get("status") != "completed":
            raise ValueError("research model turn incomplete")
        tools = []
        for t in req.get("tools", []):
            group = t["tools"] if t.get("type") == "namespace" else [t]
            namespace = t["name"] if t.get("type") == "namespace" else None
            for fn in group:
                if fn.get("type") != "function":
                    raise ValueError("unsupported tool shape for training")
                tools.append(
                    {
                        "type": "function",
                        "function": {
                            **{k: v for k, v in fn.items() if k != "type"},
                            "name": _tool_name(namespace, fn["name"]),
                        },
                    }
                )
        if len({t["function"]["name"] for t in tools}) != len(tools):
            raise ValueError("ambiguous research tool names")
        messages = _response_messages(req["input"])
        if req.get("instructions"):
            messages.insert(0, {"role": "system", "content": req["instructions"]})
        (target,) = _response_messages(resp["output"])
    else:
        (choice,) = resp["choices"]
        if choice.get("finish_reason") not in {"stop", "tool_calls"}:
            raise ValueError("research model turn incomplete")
        messages = list(req["messages"])
        tools = req.get("tools", [])
        target = visible_reply(choice["message"])
        alias = target.pop("reasoning", None)
        if alias and not target.get("reasoning_content"):
            target["reasoning_content"] = alias
    if target.get("role") != "assistant" or not (
        target.get("content") or target.get("tool_calls")
    ):
        raise ValueError("research action missing")
    last = len(messages)
    return {
        "messages": messages + [target],
        "tools": tools,
        "label_turns": [last],
        "no_loss_turns": [],
        "steps": [{"seq": 1, "message": last}],
    }


def _decisions(job, trace):
    """Training rows and judge steps for each verified generator decision."""
    rows = []
    steps = []
    for seq, entry in sorted(trace.items()):
        if not entry["op"].startswith("openrouter."):
            continue
        try:
            r = decision_row(entry)
        except (ValueError, KeyError, TypeError, IndexError):
            rows.append(None)
            steps.append(
                {
                    "step": len(rows),
                    "action": "Unsupported or incomplete provider turn.",
                    "evidence": "",
                }
            )
            continue
        target = r["messages"][-1]
        rows.append(
            dict(
                r,
                run=job["job_id"],
                source="locked_research",
                teacher=job["model"],
                task=job["scenario_id"],
                action_sequence=seq,
            )
        )
        action = encode(target.get("tool_calls") or target["content"]).decode()
        evidence = "\n".join(
            _content(m["content"])
            for m in r["messages"][:-1]
            if m["role"] == "tool"
        )
        steps.append(
            {
                "step": len(rows),
                "action": action[:8192],
                "evidence": evidence[-8192:],
                **(
                    {"reasoning": target["reasoning_content"][:8192]}
                    if target.get("reasoning_content")
                    else {}
                ),
            }
        )
    return rows, steps


class RemoteResearch:
    def __init__(self, open_channel, load_case, grade, *, grant, objects):
        self.open_channel, self.load_case, self.grade = open_channel, load_case, grade
        self.grant, self.objects = grant, objects

    def __call__(self, job, broker):
        case = self.load_case(job)
        if (
            job["harness_commit"] not in (CHAMPION_REV, PUBLIC_COMPANY_AGENT_REV)
            or (job["harness_commit"] == PUBLIC_COMPANY_AGENT_REV and not self.grant.public_company)
            or job["model"] not in collection_intake.MODELS
        ):
            raise ValueError(
                "research source or model differs from the frozen assignment"
            )
        journal = self.grant.bind(job, case, self.objects)
        trace = {}
        with record_interruption(lambda cause: journal.interrupt(cause=cause, trace=trace)):
            return self._execute_bound(job, case, broker, journal, trace)

    def _execute_bound(self, job, case, broker, journal, trace):
        journal.append(
            "gateway_input", None, {"icp": case["icp"], "case_ref": case["reference"]}
        )
        broker.catalog = case["deepline_catalog"]
        trace_bytes = 0
        public_input = {}
        if job["harness_commit"] == PUBLIC_COMPANY_AGENT_REV:
            public_input["public_company_requests"] = [
                {"tool": "firecrawl_scrape", "payload": plain_html_payload(url)}
                for url in dict.fromkeys(self.grant.document["public_urls"])
            ]
        with self.open_channel(job) as (reader, writer):
            send(
                writer,
                {
                    "type": "research_start",
                    **public_input,
                    "allowed_hosts": [] if self.grant.public_company else self.grant.document["hosts"],
                    "expires_at": self.grant.document["expires_at"],
                    **{
                        k: job[k]
                        for k in ("job_id", "scenario_id", "model", "harness_commit")
                    },
                    "icp": case["icp"],
                    "evaluation_date": case["evaluation_date"],
                    "deepline_catalog": broker.catalog,
                    "scorer_image_digest": case["reference"]["scorer_image_digest"],
                },
            )
            for _ in range(4 * MAX_CALLS):
                event = receive(reader)
                if event.get("type") == "quota":
                    send(writer, {"type": "quota_result", "document": _usage(broker)})
                elif (
                    set(event) == {"type", "row"}
                    and event["type"] == "http_observation"
                ):
                    journal.observation(event["row"])
                    send(writer, {"type": "observation_result", "document": True})
                elif event.get("type") == "provider":
                    frame = event.get("frame")
                    sequence = journal.provider_frame(frame, contracts.hash_bytes(encode(frame)))
                    try:
                        document = _public_call(
                            frame, broker, trace, journal=journal
                        )
                    except Exception as exc:
                        journal.append(
                            "gateway_failure",
                            sequence,
                            {"error_type": type(exc).__name__},
                        )
                        raise
                    trace_bytes += len(encode(event)) + len(document["body_b64"])
                    if trace_bytes > MAX_TRACE_BYTES:
                        raise ValueError("research trace size limit")
                    send(writer, {"type": "provider_result", "document": document})
                elif (
                    set(event)
                    == {
                        "type",
                        "job_id",
                        "companies",
                        "execution_completed",
                        "http_capture",
                    }
                    and type(event["execution_completed"]) is bool
                    and event["type"] == "research_result"
                    and event["job_id"] == job["job_id"]
                ):
                    capture = event["http_capture"]
                    if (
                        set(capture) != {"recorder_complete", "direct_connections"}
                        or type(capture["recorder_complete"]) != bool
                        or type(capture["direct_connections"]) != int
                        or capture["direct_connections"] < 0
                    ):
                        raise ValueError("invalid research capture report")
                    # A TLS tunnel does not authenticate the decrypted page or
                    # enumerate every request. Keep it for private audit only.
                    journal.complete &= (
                        capture["recorder_complete"]
                        and capture["direct_connections"] == 0
                    )
                    journal.append(
                        "worker_result",
                        None,
                        {"capture": capture, "companies": event["companies"]},
                    )
                    companies = output.validate_companies(
                        event["companies"],
                        schema_version=case["icp"]["output_schema_version"],
                    )
                    break
                else:
                    raise ValueError("research worker did not deliver a result")
            else:
                raise ValueError("research event limit")
            rows, steps = _decisions(job, trace)
            if not rows:
                raise ValueError("research has no verified generator decisions")
            # Grade the delivered companies on the same private channel. The
            # worker runs the frozen scorer; judge calls are platform funded.
            checked = self.grade(job, case, companies, (reader, writer))
        native_grade = checked.pop("native_grade", None)
        if native_grade is not None:
            # Link the stored grade artifacts from the lossless research journal.
            journal.append("native_grade", None, {"artifacts": [
                {"artifact": name, **link} for name, link in sorted(native_grade.items())]})
        if (
            checked["icp_sha256"] != contracts.document_hash(case["icp"])
            or checked["output_sha256"] != contracts.document_hash(companies)
            or not checked["checks"]
            or not all(type(v) is bool for v in checked["checks"].values())
        ):
            raise ValueError(
                "research judgment is not bound to the submitted artifacts"
            )
        from lab_arena import training_capture

        checked["checks"].update(
            answered=event["execution_completed"],
            shape=all(r is not None for r in rows),
            training_split=case.get("split") == "train",
            privacy=True,
            complete_authorized_research_capture=journal.complete,
        )
        packet = {
            "run_id": job["job_id"],
            "scenario_id": job["scenario_id"],
            "task": encode(case["icp"]).decode(),
            "steps": steps,
            "final_output": encode(companies).decode(),
            **{
                k: checked[k]
                for k in ("facts", "reference_answer", "grading_notes", "checks")
            },
        }
        wire, redactions = training_capture.sanitize_training_value(
            {
                "provider_calls": [
                    {
                        "operation_id": x["op"],
                        "request": {"outbound": {"body": x["request"]}},
                        "response": x["response"],
                    }
                    for _, x in sorted(trace.items())
                ]
            },
            aggregate_parts=True,
        )
        result = {
            "run": job["job_id"],
            "teacher": job["model"],
            "research_rows": rows,
            "research_evidence": {
                "schema": "collection.research-index.v1",
                "grant_sha256": self.grant.sha256,
                "event_hashes": journal.hashes,
                "complete": journal.complete,
            },
            "capture": wire,
            "native_review_required": not checked["checks"].get("native_coverage", True),
        }
        if native_grade is not None:
            result["native_grade"] = native_grade
        # Apply the same privacy boundary to the derived judge packet, including
        # native verifier evidence. Retain no raw secret in the operator store.
        clean_packet, packet_redactions = training_capture.sanitize_training_value(
            packet
        )
        if redactions or packet_redactions:
            # Never retain unfiltered sensitive/opaque fields in a derived copy.
            result["research_rows"] = []
            packet = {
                **clean_packet,
                "checks": {**checked["checks"], "privacy": False},
                "steps": [],
                "facts": "",
                "final_output": "",
                "reference_answer": "",
            }
        journal.finish("completed")
        return result, packet


def export_research_rows(row, assessment, mode):
    if (
        mode not in {"decisions", "reasoning", "hard_steps"}
        or row["run"] != assessment["run_id"]
    ):
        raise ValueError("invalid research export binding")
    if assessment["status"] not in {"accepted", "salvaged"}:
        return []
    keep = assessment["keep_steps"]
    if type(keep) is not int or not 1 <= keep <= len(row["research_rows"]):
        raise ValueError("invalid research export prefix")
    result = []
    for n, segment in enumerate(row["research_rows"][:keep], 1):
        messages = []
        for i, message in enumerate(segment["messages"]):
            m = dict(message)
            if (
                mode == "decisions"
                or mode == "hard_steps"
                and (
                    i != segment["label_turns"][0] or n not in assessment["hard_steps"]
                )
            ):
                m.pop("reasoning", None)
                m.pop("reasoning_content", None)
            messages.append(m)
        result.append(dict(segment, messages=messages))
    return result


def _utc_read_time(value):
    if not isinstance(value, str) or len(value) > 48:
        return False
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).utcoffset() == timedelta(0)
    except ValueError:
        return False


def original_example_hash(raw, original_observed_at):
    """Reconstruct the original full export hash without changing the current export."""
    if original_observed_at is None:
        return raw.get("example_hash")
    costs = raw.get("competition_cost_eligibility")
    if (not _utc_read_time(original_observed_at) or not isinstance(costs, dict)
            or not _utc_read_time(costs.get("observed_at"))):
        return None
    if costs["observed_at"] == original_observed_at:
        return raw.get("example_hash")
    # The exporter has already hashed the current record. Its native integrity and
    # eligibility are independently rechecked below. Only this RPC read time varies.
    original = {k: v for k, v in raw.items() if k != "example_hash"}
    original["competition_cost_eligibility"] = {**costs, "observed_at": original_observed_at}
    return contracts.document_hash(original)


class FrozenResearchCases:
    """Verified real ICP cases. Read private canonical source/label authorities once.

    Delivered companies are graded fresh by the case's frozen Arena scorer.
    Historical labels stay in the case for index selection only; they never
    supply a verdict for a delivered company.
    """

    def __init__(self, arena_store, objects, index, grade_broker=None):
        from lab_arena import training_reader

        self.fetch = lambda rid: training_reader.export_run(arena_store, objects, rid)
        self.objects = objects
        # Builds the platform-funded broker for one fresh grade (lease, configuration).
        self.grade_broker = grade_broker
        if (
            type(index) is not dict
            or not 1 <= len(index) <= 1024
            or any(not re.fullmatch(r"research-[A-Za-z0-9_-]{1,90}", k) for k in index)
        ):
            raise ValueError("invalid frozen research case index")
        for ref in index.values():
            if (
                type(ref) is not dict
                or set(ref) - {"cost_read_at"}
                != {
                    "run_id",
                    "example_hash",
                    "scorer_image_digest",
                    "scorer_policy_hash",
                    "split",
                }
                or ("cost_read_at" in ref and not _utc_read_time(ref["cost_read_at"]))
                or ref.get("split") != "train"
                or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,200}", ref["run_id"])
                or not all(
                    re.fullmatch(r"sha256:[0-9a-f]{64}", ref[k])
                    for k in (
                        "example_hash",
                        "scorer_image_digest",
                        "scorer_policy_hash",
                    )
                )
            ):
                raise ValueError("unbound research reference")
        self.index = json.loads(encode(index))

    def load(self, job):
        from lab_arena import training_dataset
        from lab_arena.collection_research_grading import grading_inputs

        ref = self.index[job["scenario_id"]]
        raw = self.fetch(ref["run_id"])
        rules = training_dataset.Rules(
            scorer_image_digest=ref["scorer_image_digest"],
            scorer_policy_hash=ref["scorer_policy_hash"],
        )
        if (
            raw.get("run_id") != ref["run_id"]
            or original_example_hash(raw, ref.get("cost_read_at")) != ref["example_hash"]
            or training_dataset.example_exclusion(raw, rules)
            or not raw.get("score_run_id")
        ):
            raise ValueError("frozen research scorer or artifact identity differs")
        icp, source = training_dataset.agent_icp(raw)
        if (
            source != "input_snapshot"
            or icp.get("output_schema_version") != "leadpoet.lab_arena.output.v6"
        ):
            raise ValueError("exact company-only research input is missing")
        catalog = (raw.get("configuration") or {}).get("deepline_catalog")
        if not isinstance(catalog, dict):
            raise ValueError("original research catalog unavailable")
        labels = {}
        for row in training_dataset.records_from_example(raw):
            if row.get("source_evidence_error") or training_dataset._evidence_gap(row):
                continue
            c = row["input"]["company"]
            if (
                row["input"].get("source_evidence")
                and row["meta"]["score_run_id"] == raw["score_run_id"]
            ):
                labels[contracts.document_hash(c)] = {
                    "company": c.get("company_name"),
                    "class": row["label"]["class"],
                    "source_evidence": row["input"]["source_evidence"],
                }
        return {
            "icp": icp,
            "split": ref["split"],
            "evaluation_date": raw["evaluation_date"],
            "labels": labels,
            "reference": ref,
            "scored_run_id": raw["score_run_id"],
            "deepline_catalog": deepline_catalog.validate_catalog(catalog),
            "grading": grading_inputs(raw, ref),
        }

    def grade(self, job, case, companies, channel):
        """Freshly grade the delivered companies with the case's frozen Arena scorer.

        A failed or unavailable grade leaves native coverage false, so the job
        finishes as unverified research. No historical label is consulted.
        """
        from lab_arena import collection_research_grading as grading

        if not companies:
            return grading.checked_from_classes(case, companies, [])
        if self.grade_broker is None:
            checked, record = grading.unverified(case, companies, "grader_unavailable"), {
                "grader": grading.GRADER, "error": "grader_unavailable"}
        else:
            save = (lambda kind, value: store_artifact(
                self.objects, job["batch_id"], job["job_id"], kind, value))
            checked, record = grading.run_grade(
                case, companies, channel, job_id=job["job_id"],
                broker_factory=self.grade_broker, save=save,
            )
        checked["native_grade"] = grading.persist_grade(
            self.objects, job["batch_id"], job["job_id"], record)
        return checked
