"""Rights-scoped, private research journal for the existing authenticated worker relay."""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
from uuid import UUID

from lab_arena import (
    contracts,
    deepline_catalog,
    training_capture,
    training_observations,
)
from lab_arena.web_egress import WebEgressError, WebEgressServer

SCOPE = "licensed_research"
REQUIRED_APPROVALS = {
    "delegated_funding",
    "provider_zero_retention",
    "source_reuse",
    "personal_data",
}
PASSIVE = {"firecrawl_scrape", "exa_search", "contextdev_post_web_search"}


def local_function_tools(tools):
    """Only client-run functions. Codex lists each MCP server's tools as one namespace of functions."""
    return isinstance(tools, list) and all(
        isinstance(t, dict) and (
            t.get("type") == "function"
            or (t.get("type") == "namespace" and isinstance(t.get("tools"), list) and t["tools"]
                and all(isinstance(c, dict) and c.get("type") == "function" for c in t["tools"]))
        )
        for t in tools
    )


def _host(url):
    deepline_catalog._public_url(url)
    return urlsplit(url).hostname


class ResearchWebEgress(WebEgressServer):
    """Keep the canonical DNS/SNI/public destination checks for each licensed HTTPS host."""

    def __init__(self, *args, allowed_hosts, expires_at, **kwargs):
        self._allowed_hosts = frozenset(allowed_hosts)
        self._expires_at = expires_at
        self._licensed_connections = 0
        super().__init__(*args, **kwargs)

    @property
    def licensed_connection_count(self):
        """Attempts that passed the licence check and could open a tunnel.

        A refused destination opens nothing and returns no page, so it is not a
        direct connection. The summary's accepted count includes such refusals.
        """
        with self._lock:
            return self._licensed_connections

    def _resolved_ip(self, host, port):
        if (
            host not in self._allowed_hosts
            or port != 443
            or time.time() >= self._expires_at
        ):
            raise WebEgressError("destination outside licensed research scope")
        with self._lock:
            self._licensed_connections += 1
        return super()._resolved_ip(host, port)


INDEPENDENT_PAYERS = "signed-provider-grants-v1"
PUBLIC_COMPANY_GRANT = "collection.public-company-research-grant.v1"


class ResearchGrant:
    def __init__(self, document, pinned_sha256):
        self.sha256 = contracts.document_hash(document)
        self.public_company = document.get("schema") == PUBLIC_COMPANY_GRANT
        if (
            self.sha256 != pinned_sha256
            or set(document) - ({"payer_selection", "public_urls"} if self.public_company else {"payer_selection"})
            != {
                "schema",
                "approvals",
                "batch_id",
                "registration_id",
                "miner_hotkey",
                "owner_coldkey",
                "terms_sha256",
                "scenario_id",
                "icp_sha256",
                "model",
                "expires_at",
                "hosts",
                "deepline_requests",
            }
            or document["schema"] not in ("collection.research-grant.v1", PUBLIC_COMPANY_GRANT)
        ):
            raise ValueError("research approval differs from deployment pin")
        self.independent = "payer_selection" in document
        if self.independent:
            if (document["payer_selection"] != INDEPENDENT_PAYERS or
                    any(document[k] is not None for k in ("registration_id", "miner_hotkey", "owner_coldkey"))):
                raise ValueError("independent case funding cannot pin individual payers")
        else:
            for field in ("owner_coldkey", "miner_hotkey"):
                contracts.require_hotkey(document[field], field)
            if str(UUID(document["registration_id"])) != document["registration_id"]:
                raise ValueError("invalid licensed research registration")
        if (
            not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", document["batch_id"])
            or not re.fullmatch(
                r"research-[A-Za-z0-9_-]{1,90}", document["scenario_id"]
            )
        ):
            raise ValueError("invalid licensed research identity")
        approvals = document["approvals"]
        expected_approvals = REQUIRED_APPROVALS - {"provider_zero_retention"} if self.public_company else REQUIRED_APPROVALS
        if (
            set(approvals) != expected_approvals
            or not all(contracts.SHA256_RE.fullmatch(v) for v in approvals.values())
            or not all(
                contracts.SHA256_RE.fullmatch(document[k])
                for k in ("terms_sha256", "icp_sha256")
            )
            or type(document["expires_at"]) is not int
        ):
            raise ValueError("missing delegated funding, retention or source approval")
        if (
            not isinstance(document["hosts"], list)
            or not 1 <= len(document["hosts"]) <= 256
        ):
            raise ValueError("invalid research host list")
        if any(
            not isinstance(h, str) or _host("https://" + h + "/") != h
            for h in document["hosts"]
        ):
            raise ValueError("invalid licensed research host")
        if (
            not isinstance(document["deepline_requests"], list)
            or len(document["deepline_requests"]) > 1000
            or not all(
                contracts.SHA256_RE.fullmatch(s) for s in document["deepline_requests"]
            )
        ):
            raise ValueError("invalid licensed provider request list")
        if self.public_company:
            urls = document.get("public_urls")
            from lab_arena.public_pages import plain_html_payload, public_html_page_url
            if (not self.independent or not isinstance(urls, list) or not 1 <= len(urls) <= 16
                    or any(not public_html_page_url(url) or _host(url) not in document["hosts"] for url in urls)):
                raise ValueError("public research requires exact approved corporate HTML sources")
            # The enclave compares normalized parameter hashes before paid dispatch.
            # Bind its allowlist to the very same URLs and request shape the miner signed.
            allowed = {contracts.document_hash({"tool":"firecrawl_scrape","payload":plain_html_payload(url)}) for url in urls}
            if set(document["deepline_requests"]) != allowed:
                raise ValueError("public scrape parameters differ from the frozen URLs")
        self.document = json.loads(contracts.canonical_json(document))

    @classmethod
    def deployed(cls):
        from scripts.collection_review import read_file

        path = os.environ.get("LAB_ARENA_COLLECTION_RESEARCH_GRANT_FILE")
        pin = os.environ.get("LAB_ARENA_COLLECTION_RESEARCH_GRANT_SHA256")
        if not path or not pin:
            raise ValueError("licensed research requires a deployment-approved grant")
        return cls(json.loads(read_file(Path(path), maximum=128 * 1024)), pin)

    def active(self):
        if time.time() >= self.document["expires_at"]:
            raise ValueError("research approval expired")

    def bind(self, job, case, objects):
        self.active()
        from lab_arena.collection_pool import LIVE_RESEARCH_POOL_SCOPE, LIVE_RESEARCH_GRANT_HASHES

        standing = job.get("task_scope") == LIVE_RESEARCH_POOL_SCOPE and (
            job.get("terms_sha256") in LIVE_RESEARCH_GRANT_HASHES
            and job.get("mode") == "live" and re.fullmatch(r"pool-[a-f0-9]{64}", job["batch_id"])
        )
        if (
            (job.get("task_scope") != SCOPE and not standing)
            or not job.get("deepline_key_id")
            or (self.independent and (not standing or not job.get("deepline_funder")))
            or (not self.independent and any(job.get(k) != self.document[k]
                for k in ("registration_id", "miner_hotkey", "owner_coldkey")))
            or any(
                job.get(k) != self.document[k]
                for k in (
                    "batch_id",
                    "terms_sha256",
                    "scenario_id",
                    "model",
                )
            )
            or contracts.document_hash(case["icp"]) != self.document["icp_sha256"]
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", job["batch_id"])
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", job["job_id"])
        ):
            raise ValueError(
                "research grant does not cover this funding owner and input"
            )
        return ResearchJournal(self, job, objects)

    def provider_request(self, op, params):
        self.active()
        if op == "deepline.execute":
            if self.public_company:
                from lab_arena.public_pages import plain_html_request
                payload = params.get("payload")
                if (params.get("tool") != "firecrawl_scrape" or not plain_html_request(payload)
                        or payload["url"] not in self.document["public_urls"]
                        or contracts.document_hash(params) not in self.document["deepline_requests"]):
                    raise ValueError("unapproved public corporate source")
                return
            if (
                params.get("tool") not in PASSIVE
                or contracts.document_hash(params)
                not in self.document["deepline_requests"]
            ):
                raise ValueError("unapproved research tool request")
            if params["tool"] == "firecrawl_scrape":
                payload = params["payload"]
                if (
                    set(payload) - {"url", "formats", "onlyMainContent", "zeroDataRetention"}
                    or ("zeroDataRetention" in payload and payload["zeroDataRetention"] is not True)
                    or _host(payload["url"]) not in self.document["hosts"]
                ):
                    raise ValueError("unlicensed scrape destination")
        if op.startswith("openrouter.") and not local_function_tools(params.get("tools", [])):
            raise ValueError("hosted search is outside this grant")


class ResearchJournal:
    def __init__(self, grant, job, objects):
        self.grant, self.job, self.objects = grant, job, objects
        self.hashes = []
        self.unindexed_frame = None
        self.unsaved_frame = None
        self.completion_attempted = False
        self.complete = True
        self.last_agent_id = -1
        self.bytes = 0

    def provider_frame(self, frame, frame_sha256):
        """Keep untrusted input distinct from admitted parameters and billable calls."""
        from lab_arena.collection_journal import WorkflowJournal

        self.grant.active()
        sequence = frame.get("action_sequence") if isinstance(frame, dict) else None
        if type(sequence) is not int:
            sequence = None
        # A rejected frame may have no action number or reuse one. The journal
        # position is unique. Keep the original out of the admitted trace budget.
        kind = f"research-frame-{len(self.hashes):05d}"
        # Use the canonical unadmitted frame shape. The sequence belongs to
        # the relay, and only a real integer can be restored without filtering.
        raw = frame
        if sequence is not None:
            raw = {k: v for k, v in frame.items() if k != "action_sequence"}
        # If privacy inspection itself raises, retain only the digest and the
        # reason. The error must still stop the request before admission.
        original, redactions = None, ["privacy_scan_failed"]
        try:
            clean, redactions = training_capture.sanitize_training_value(
                {"admitted_parameters": {"raw_frame": raw}, "timeout_ms": 0}
            )
            original = clean["admitted_parameters"]["raw_frame"]
            if sequence is not None:
                original["action_sequence"] = sequence
        finally:
            store = WorkflowJournal(self.objects, self.job["batch_id"], self.job["job_id"])
            # Keep the sanitized copy only until the object verifies. From then
            # until the event verifies, recovery can use its exact reference.
            self.unsaved_frame = {"frame": original, "frame_sha256": frame_sha256, "redactions": redactions}

            def verified(ref):
                self.unindexed_frame = ref
                self.unsaved_frame = None

            store.save(kind, self.unsaved_frame, on_verified=verified)
            self.append("gateway_frame", sequence, {"frame_ref": self.unindexed_frame})
            self.unindexed_frame = None
        return sequence

    def append(self, kind, sequence, data):
        self.grant.active()
        clean, redactions = training_capture.sanitize_training_value(data)
        if redactions:
            self.complete = False
            raise ValueError("sensitive research evidence refused")
        event = {
            "schema": "collection.research-observation.v1",
            "grant_sha256": self.grant.sha256,
            "batch_id": self.job["batch_id"],
            "job_id": self.job["job_id"],
            "scenario_id": self.job["scenario_id"],
            "authority": kind,
            "sequence": sequence,
            "index": len(self.hashes),
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "data": clean,
        }
        raw = contracts.canonical_json(event).encode()
        if self.bytes + len(raw) > 128 * 1024 * 1024 or len(self.hashes) >= 8192:
            raise ValueError("research journal capacity reached")
        key = f"collection/{self.job['batch_id']}/{self.job['job_id']}/research-events/{len(self.hashes):05d}.json"
        self.objects.put(key, raw)
        if self.objects.get_bounded(key, len(raw)) != raw:
            raise ValueError("research event upload did not verify")
        self.hashes.append(contracts.hash_bytes(raw))
        self.bytes += len(raw)

    def observation(self, row):
        row = training_observations.clean_agent_observation(row)
        if row["kind"] not in {
            "web_fetch",
            "web_fetch_binary",
            "http_response_metadata",
            "capture_failure",
        }:
            raise ValueError("unexpected research observation")
        if row["id"] <= self.last_agent_id or row["privacy"]["redacted"]:
            raise ValueError("redacted or duplicate research observation")
        data = row["data"]
        if row["kind"] == "capture_failure":
            self.complete = False
        else:
            urls = [data["url"]] + [
                data[k] for k in ("final_url", "redirect_url") if data.get(k)
            ]
            if any(_host(url) not in self.grant.document["hosts"] for url in urls):
                raise ValueError("unlicensed research source")
            if row["kind"] == "http_response_metadata" or not (
                data.get("capture") or {}
            ).get("complete"):
                self.complete = False
            if (
                row["kind"] in {"web_fetch", "web_fetch_binary"}
                and row["after_action_sequence"] is None
            ):
                self.complete = False
        self.append("sandbox_http", row["after_action_sequence"], row)
        self.last_agent_id = row["id"]

    def finish(self, status, *, cause=None):
        """Seal the research event index on normal completion or trapped interruption."""
        if status not in {"completed", "interrupted"}:
            raise ValueError("invalid research journal terminal status")
        doc = {
            "schema": "collection.research-index.v1",
            "status": status,
            "grant_sha256": self.grant.sha256,
            "event_hashes": list(self.hashes),
            "complete": bool(self.complete and status == "completed"),
            **({"cause": str(cause)} if cause else {}),
        }
        raw = contracts.canonical_json(doc).encode()
        key = f"collection/{self.job['batch_id']}/{self.job['job_id']}/research-events/index.json"
        self.completion_attempted = status == "completed"
        self.objects.put(key, raw)
        if self.objects.get_bounded(key, len(raw)) != raw:
            raise ValueError("research journal index upload did not verify")
        return doc

    def interrupt(self, *, cause, trace, raw_responses=None):
        """Try both independent recovery writes even when the index cannot be sealed."""
        self.complete = False
        try:
            # A lost acknowledgment does not prove the completed index is absent.
            if not self.completion_attempted:
                self.finish("interrupted", cause=cause)
        finally:
            self.save_interruption(cause=cause, trace=trace, raw_responses=raw_responses)

    def save_interruption(self, *, cause, trace=None, raw_responses=None):
        """Persist a deterministic private recovery pointer for interrupted research runs."""
        from lab_arena.collection_workflow import store_artifact

        calls = []
        redacted = False
        if trace:
            records = [
                {
                    "action_sequence": seq,
                    "operation_id": x["op"],
                    "request": {"outbound": {"body": x["request"]}},
                    "response": x["response"],
                }
                for seq, x in sorted(trace.items())
            ]
            try:
                wire, redactions = training_capture.sanitize_training_value(
                    {"provider_calls": records}, aggregate_parts=True
                )
            except training_capture.CaptureError:
                # The individual private originals are independent of this projection.
                redacted = True
            else:
                redacted = bool(redactions)
                if not redacted:
                    calls = wire["provider_calls"]
        payload = {
            "schema": "collection.research-interruption.v1",
            "batch_id": self.job["batch_id"],
            "job_id": self.job["job_id"],
            "scenario_id": self.job["scenario_id"],
            "model": self.job.get("model"),
            "grant_sha256": self.grant.sha256,
            "cause": str(cause),
            "event_hashes": list(self.hashes),
            "complete": False,
            "privacy_redacted": redacted,
            "provider_calls": calls,
        }
        if self.unindexed_frame is not None:
            # The private frame verified but its journal event did not.
            payload["unindexed_frame"] = self.unindexed_frame
        elif self.unsaved_frame is not None:
            payload["unsaved_frame"] = self.unsaved_frame
        if raw_responses is not None:
            # Hashes of raw provider replies kept in the private store, including refused ones.
            payload["raw_responses"] = raw_responses
        ref = store_artifact(
            self.objects,
            self.job["batch_id"],
            self.job["job_id"],
            "research-interruption",
            payload,
        )
        raw_ref = contracts.canonical_json(ref).encode()
        ptr_key = f"collection/{self.job['batch_id']}/{self.job['job_id']}/saved/research-interruption.json"
        self.objects.put(ptr_key, raw_ref)
        if self.objects.get_bounded(ptr_key, len(raw_ref)) != raw_ref:
            raise ValueError("research interruption recovery pointer failed readback")
        return ref


class ResearchObservations(training_observations.Buffer):
    """Relay the existing sanitized host-side observation at the point of capture."""

    def __init__(self, publish):
        super().__init__()
        self.publish = publish

    def append_agent_observation(self, value, secrets=()):
        result = super().append_agent_observation(value, secrets)
        if result is None or value["kind"] not in {
            "web_fetch",
            "web_fetch_binary",
            "http_response_metadata",
            "capture_failure",
        }:
            return result
        # Keep the previous body reachable even if the process stops before the
        # terminal result. The generic buffer interns identical bodies by id.
        row = self.agent_observations[result]
        if row["data"].get("body_ref") is not None:
            original = self.agent_observations[row["data"]["body_ref"]]
            field = "body" if row["kind"] == "web_fetch" else "body_b64"
            row = {
                **row,
                "data": {
                    **row["data"],
                    field: original["data"][field],
                    "body_ref": None,
                },
            }
        try:
            self.publish(row)
        except Exception:
            self.failures.add("capture_incomplete")
            raise
        return result
