"""Company evidence lookups: four fixed Deepline calls per public company domain, and no model.

A miner's signed Deepline grant pays for each call. The block grant names every exact
request a job may make. The vault admits only those requests, each bound to its own
scenario. Every request, response and settled cost is journalled privately. A verified
"no result" reply is a terminal answer; a provider error or an uncertain cost leaves the
job incomplete. Settled calls retain their receipts.
"""

from __future__ import annotations

import base64
from datetime import datetime, timezone
from functools import partial
import json
import os
from pathlib import Path
import re
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

from lab_arena import collection_judge as judge, collection_logging, contracts, deepline_catalog, operations, training_capture
from lab_arena.collection_broker import CollectionBroker, CollectionCallError, RawCaptureError, ReservationExceedsBudget
from lab_arena.collection_evidence_grant import (  # noqa: F401 (the plan and grant live in the vault-safe module)
    APPROVALS, DOMAIN_FIELD, EVIDENCE_LOOKUP_REV, GRANT_SCHEMA, MAX_HASHES, MAX_SLOTS, PLAN, PLAN_SHA256, SCENARIO,
    STEPS, TOOLS, EvidenceGrant, deployed_grant, plan_requests, public_domain, request_hash, scenario_for,
)
from lab_arena.collection_experiment import Experiment, finish_pool_job
from lab_arena.collection_intake import GENERATOR_ROUTES, MAX_MICROUSD
from lab_arena.collection_pool import LIVE_RESEARCH_POOL_SCOPE, POOL_PAYMENT_RULE, RESEARCH_BATCH_RATE, pool_target_microusd
from lab_arena.collection_journal import WorkflowJournal
from lab_arena.collection_prices import claim_at_current_price
from lab_arena.collection_research_capture import INDEPENDENT_PAYERS
from lab_arena.collection_trajectories import verified_grants
from lab_arena.collection_workflow import read_artifact, store_artifact

SCHEMA = "collection.company-evidence-pool.v1"
RESULT_SCHEMA = "collection.company-evidence-result.v1"
INDEX_SCHEMA = "collection.company-evidence-index.v1"
PACK_VERSION = "poet-evidence-pack-v1"
GUARD_REFUSAL = "missing verified collection funding"
# The only incomplete reason a failed job may carry (collection_intake._validate_quality).
# The evidence manifest records the specific reason privately.
UNPAID = {"training_status": "incomplete", "completion_reason": "research_evidence_unverified"}


def frozen_requests(domain, catalog):
    """The exact parameters the vault will hash, after the frozen catalog's own validation."""
    out = {}
    for step, request in plan_requests(domain).items():
        try:
            params = operations.validate_operation_request("deepline.execute", request, deepline_catalog=catalog)
        except operations.OperationRequestError as exc:
            raise ValueError(f"frozen catalog refuses the {step} request") from exc
        out[step] = {"tool": params["tool"], "payload": params["payload"]}
    return out



class EvidenceCases:
    """The frozen case index: scenario -> {domain, plan hash, frozen Deepline catalog}."""

    def __init__(self, index):
        self.index = {}
        for scenario, case, catalog in self._validated_cases(index):
            # Keep independently owned JSON in the case index, never the prepared view.
            self.index[scenario] = {**case, "deepline_catalog": deepline_catalog.validate_catalog(catalog)}

    @classmethod
    def validate_index(cls, index):
        """Run every worker check without retaining a worker's private catalog copies."""
        for _ in cls._validated_cases(index):
            pass

    @staticmethod
    def _validated_cases(index):
        if not isinstance(index, dict) or not 1 <= len(index) <= MAX_SLOTS:
            raise ValueError("invalid company evidence index")
        for scenario, case in index.items():
            if (not isinstance(case, dict) or set(case) != {"schema", "domain", "plan_sha256", "deepline_catalog"}
                    or case["schema"] != INDEX_SCHEMA or case["plan_sha256"] != PLAN_SHA256
                    or not isinstance(scenario, str) or scenario_for(case["domain"]) != scenario):
                raise ValueError("invalid company evidence case")
            catalog = deepline_catalog.prepare_catalog(case["deepline_catalog"])
            allowed = deepline_catalog.allowed_tool_ids(catalog)
            if any(t not in allowed for t in TOOLS.values()):
                raise ValueError("frozen catalog lacks an evidence lookup tool")
            frozen_requests(case["domain"], catalog)
            yield scenario, case, catalog

    def load(self, job):
        return self.index[job["scenario_id"]]


def _unwrap(body):
    for key in ("result", "data"):
        if isinstance(body, dict) and key in body:
            body = body[key]
    return body


def _part_status(step, body):
    """A settled bill doesn't prove a terminal result. Check provider envelopes, not billing status."""
    if not isinstance(body, dict) or not body:
        return "error"
    result = body.get("result", body)
    missing = False
    found = None
    for envelope in (body, body.get("result")):
        if not isinstance(envelope, dict):
            continue
        for level in (envelope, envelope.get("meta")):
            if not isinstance(level, dict):
                continue
            status, error = level.get("status"), level.get("error")
            if status in (404, "404", "no_result", "not_found"):
                missing = True
            elif "status" in level and status not in (200, "200", "completed"):
                return "error"
            if isinstance(error, dict) and error.get("type") == "not_found":
                missing = True
            elif error:
                return "error"
            if (level.get("errors") or level.get("isError") or level.get("success") is False
                    or level.get("message_type") in ("error", "failed")):
                return "error"
            if "resultFound" in level:
                if type(level["resultFound"]) is not bool or found is not None and found != level["resultFound"]:
                    return "error"
                found = level["resultFound"]

    payload = _unwrap(body)
    has_data = isinstance(result, dict) and "data" in result
    if missing:
        if found is True:
            return "error"
        if has_data or not isinstance(payload, dict):
            return "miss" if payload in (None, [], {}) else "error"
        # A bare 404 or not_found can omit data entirely.
        return "error" if any(k in payload for k in ("name", "website", "id")) else "miss"
    if step == "info" and has_data and payload is None:
        return "error" if found is True else "miss"
    if step != "info" and payload == []:
        return "miss"
    if found is False:
        return "error"
    if step == "info":
        valid = isinstance(payload, dict) and any(isinstance(payload.get(k), str) and payload[k].strip()
                                                  for k in ("name", "website", "id"))
    else:
        valid = isinstance(payload, list) and all(isinstance(row, dict) and row and not row.get("error")
                                                  and not row.get("errors") for row in payload)
    return "ok" if valid else "error"


def _privacy_refused(body):
    # The credential filter alone does not recognize names and contact details.
    _, redactions = training_capture.sanitize_training_value({"response": body})
    if redactions:
        return True
    pending = [body]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            if value.get("recruiter_data"):
                return True
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
    return False


def _records(body):
    body = _unwrap(body)
    return body if isinstance(body, list) else None


class EvidenceLookup:
    """Run one job's four fixed calls in order. It never calls a model."""

    def __init__(self, cases, *, grant, objects):
        self.cases, self.grant, self.objects = cases, grant, objects

    def __call__(self, job, broker):
        if job.get("harness_commit") != EVIDENCE_LOOKUP_REV:
            raise ValueError("evidence lookup source differs from the frozen assignment")
        case = self.cases.load(job)
        journal = self.grant.bind(job, case, self.objects)
        trace, raw = {}, {}
        recovery = WorkflowJournal(self.objects, job["batch_id"], job["job_id"])

        def keep_raw(request_id, http_status, data):
            # Every raw reply, refused and non-200 ones included, is stored privately before
            # any privacy check. The refusal later only gates training eligibility and export.
            step = request_id.removeprefix("evidence-")
            raw[step] = recovery.save("evidence-raw-" + step, {
                "request_id": request_id, "http_status": http_status, "body_b64": base64.b64encode(data).decode()})

        broker.raw_response_sink = keep_raw
        try:
            return self._execute(job, case, broker, journal, trace, raw)
        except Exception as exc:
            journal.complete = False
            journal.finish("interrupted", cause=type(exc).__name__)
            journal.save_interruption(cause=type(exc).__name__, trace=trace,
                                      raw_responses=[{"step": s, **ref} for s, ref in raw.items()])
            raise

    def _execute(self, job, case, broker, journal, trace, raw):
        slot = self.grant.slots[job["scenario_id"]]
        catalog = case["deepline_catalog"]
        requests = frozen_requests(case["domain"], catalog)
        catalog_match = (catalog["catalog_hash"] == self.grant.document["catalog_hash"]
                         and all(request_hash(requests[s]) == slot["request_hashes"][s] for s in STEPS))
        if not catalog_match:
            raise ValueError("frozen evidence requests differ from the approved grant")
        journal.append("gateway_input", None, {"scenario_id": job["scenario_id"], "domain": case["domain"],
                                               "plan_sha256": PLAN_SHA256, "catalog_hash": catalog["catalog_hash"]})
        broker.catalog = catalog
        parts, provenance, privacy = {}, {}, True
        for sequence, step in enumerate(STEPS):
            params, request_id = requests[step], f"evidence-{step}"
            digest = request_hash(params)

            def settle(status, error, result, actual=None, body=None):
                parts[step] = {"status": status, "error": error, "result": result}
                provenance[step] = {"cost_microusd": actual, "parameters_hash": digest,
                                    "response_sha256": None if body is None else contracts.document_hash(body),
                                    "raw_sha256": raw.get(step, {}).get("sha256")}
                if error:
                    journal.complete = False
                    journal.append("gateway_error", sequence, {"step": step, "request_id": request_id, "error": error,
                                                               "raw_sha256": provenance[step]["raw_sha256"]})

            journal.append("gateway_request", sequence, {"step": step, "operation": "deepline.execute",
                                                         "request_id": request_id, "admitted_parameters": params,
                                                         "parameters_hash": digest})
            try:
                body, actual = broker.deepline(request_id, params, with_cost=True)
            except RawCaptureError:
                settle("error", "raw_capture_failed", None)
                break
            except CollectionCallError as exc:
                # Non-200 replies (including a provider "no result" status), unverified bills
                # and refused reservations end the plan here. No further spend.
                settle("error", "budget_exhausted" if isinstance(exc, ReservationExceedsBudget) else "provider_unverified", None)
                break
            if type(actual) is not int or actual < 0:
                settle("error", "cost_unverified", None, body=body)
                break
            if _privacy_refused(body):
                privacy = False
                settle("error", "privacy_refused", None, actual, body)
                break
            trace[sequence] = {"op": "deepline.execute", "request": params, "response": body}
            journal.append("gateway_result", sequence, {"step": step, "request_id": request_id,
                                                        "response": body, "actual_microusd": actual})
            inner = _part_status(step, body)
            if inner == "error":
                settle("error", "provider_inner_status", None, actual, body)
                break
            settle(inner, None, body, actual, body)
            records = _records(body)
            limit = params["payload"].get("limit")
            if step != "info" and parts[step]["status"] == "ok" and records is not None and limit and len(records) >= limit:
                provenance[step]["truncated"] = True
        complete_plan = list(parts) == list(STEPS) and all(p["status"] in ("ok", "miss") for p in parts.values())
        checks = {
            "complete_plan": complete_plan,
            "receipts": complete_plan and all(type(p["cost_microusd"]) is int for p in provenance.values()),
            "privacy": privacy,
            "catalog_match": catalog_match,
        }
        index = journal.finish("completed")
        return {
            "schema": RESULT_SCHEMA,
            "run": job["job_id"],
            "scenario_id": job["scenario_id"],
            "domain": case["domain"],
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "grant_sha256": self.grant.sha256,
            "event_hashes": index["event_hashes"],
            "complete": index["complete"],
            "checks": checks,
            "parts": parts,
            "provenance": provenance,
        }


def accepted(evidence):
    """Require the complete fixed plan, including the original response links."""
    checks = evidence.get("checks")
    parts, proofs = evidence.get("parts"), evidence.get("provenance")
    events = evidence.get("event_hashes")
    if (evidence.get("schema") != RESULT_SCHEMA or evidence.get("complete") is not True
            or not isinstance(checks, dict)
            or set(checks) != {"complete_plan", "receipts", "privacy", "catalog_match"}
            or not all(value is True for value in checks.values())
            or not isinstance(events, list) or len(events) != 1 + 2 * len(STEPS)
            or not all(isinstance(h, str) and contracts.SHA256_RE.fullmatch(h) for h in events)
            or not all(isinstance(d, dict) and set(d) == set(STEPS) for d in (parts, proofs))):
        return False
    for step in STEPS:
        part, proof = parts[step], proofs[step]
        if not isinstance(part, dict) or not isinstance(proof, dict):
            return False
        body, cost, raw = part.get("result"), proof.get("cost_microusd"), proof.get("raw_sha256")
        if (part.get("status") not in ("ok", "miss") or part.get("error") is not None
                or type(cost) is not int or cost < 0 or not isinstance(raw, str) or not contracts.SHA256_RE.fullmatch(raw)
                or _part_status(step, body) != part["status"] or _privacy_refused(body)
                or contracts.document_hash(body) != proof.get("response_sha256")):
            return False
    return True


def settled_microusd(evidence):
    return sum(p["cost_microusd"] for p in evidence["provenance"].values())


def company_name(evidence):
    info = evidence["parts"].get("info") or {}
    name = _unwrap(info.get("result")) if info.get("status") == "ok" else None
    name = name.get("name") if isinstance(name, dict) else None
    return name if isinstance(name, str) and name.strip() else None


def load_evidence_pack(raw, prompt):
    fields = {"schema", "mode", "task_scope", "terms_sha256", "payment_rule", "payer_selection", "model",
              "scenario_ids", "budget_microusd", "research_index_sha256", "seed"}
    scenarios = raw.get("scenario_ids") if isinstance(raw, dict) else None
    if (
        not isinstance(raw, dict) or set(raw) != fields
        or raw["schema"] != SCHEMA or raw["mode"] != "live"
        or raw["task_scope"] != LIVE_RESEARCH_POOL_SCOPE
        or raw["terms_sha256"] not in RESEARCH_BATCH_RATE
        or raw["payment_rule"] != POOL_PAYMENT_RULE
        or raw["payer_selection"] != INDEPENDENT_PAYERS
        or raw["model"] not in GENERATOR_ROUTES
        or not isinstance(scenarios, list) or not 1 <= len(scenarios) <= MAX_SLOTS
        or len(set(scenarios)) != len(scenarios)
        or not all(isinstance(s, str) and SCENARIO.fullmatch(s) for s in scenarios)
        or type(raw["budget_microusd"]) is not int or not 1 <= raw["budget_microusd"] <= MAX_MICROUSD
        or not isinstance(raw["research_index_sha256"], str)
        or not re.fullmatch(r"[a-f0-9]{64}", raw["research_index_sha256"])
        or not isinstance(raw["seed"], str)
    ):
        raise ValueError("invalid company evidence pack")
    # The broker needs the complete approved route set, as research packs supply it; the claim
    # itself uses only the assigned model's route. No model is ever called.
    routes = {model: route.tag for model, route in GENERATOR_ROUTES.items()}
    routes.update({model: entry.route for model, entry in judge.QUALIFICATION_JUDGES.items()})
    settings = contracts.document_hash([raw, EVIDENCE_LOOKUP_REV, PLAN_SHA256])
    batch = "pool-" + settings.removeprefix("sha256:")
    policy = judge.BatchPolicy(batch, raw["seed"], judge.digest(prompt))
    arm = {"model": raw["model"], "budget_microusd": raw["budget_microusd"]}
    slots = tuple(({"scenario_id": s}, arm, 0) for s in scenarios)
    return Experiment(raw, settings, batch, routes, slots, policy)


def run_evidence_pack(spec, lookup, intake, database, objects, transport, prices, owner_lookup, epoch):
    grant = lookup.grant
    grant.active()
    doc = grant.document
    if (doc["batch_id"] != spec.batch_id or doc["terms_sha256"] != spec.raw["terms_sha256"]
            or doc["model"] != spec.raw["model"] or set(grant.slots) != set(spec.raw["scenario_ids"])):
        raise ValueError("deployed evidence grant differs from frozen pack")
    job, pricing = claim_at_current_price(partial(intake.claim_research_pool, spec, EVIDENCE_LOOKUP_REV), prices)
    if job is None:
        return 0
    rid, batch = job["job_id"], job["batch_id"]
    artifact = None
    try:
        if (job.get("model") != spec.raw["model"]
                or job.get("scenario_id") not in grant.slots
                or job.get("mode") != "live"
                or job.get("harness_commit") != EVIDENCE_LOOKUP_REV
                or job.get("reward_rate_bps") != RESEARCH_BATCH_RATE[spec.raw["terms_sha256"]]
                or not job.get("deepline_key_id")):
            raise ValueError("evidence lookup differs from governed assignment")
        authorization = verified_grants(database, batch, [job], mode="live", scope=LIVE_RESEARCH_POOL_SCOPE,
                                        digest=spec.raw["terms_sha256"], subset=True)
        tool_funder = authorization[rid].get("deepline_funder")
        if not tool_funder or tool_funder["consent"]["body"].get("source_profile") is not None:
            raise ValueError("evidence lookups need a signed Deepline research grant")
        for payer in (job, tool_funder):
            if owner_lookup(payer["miner_hotkey"]).coldkey != payer["owner_coldkey"]:
                raise ValueError("research payer owner changed")
        job = {**job, "task_scope": LIVE_RESEARCH_POOL_SCOPE, "terms_sha256": spec.raw["terms_sha256"],
               "deepline_funder": {k: tool_funder[k] for k in ("registration_id", "miner_hotkey", "owner_coldkey")}}
        evidence = lookup(job, CollectionBroker(intake, database, transport, job, pricing, routes=spec.routes, objects=objects))
        if (evidence["run"] != rid or evidence["scenario_id"] != job["scenario_id"]
                or evidence["domain"] != grant.slots[job["scenario_id"]]["domain"] or evidence["grant_sha256"] != grant.sha256):
            raise ValueError("evidence differs from governed assignment")
        save = partial(store_artifact, objects, batch, rid)
        ok = accepted(evidence)
        # The funding guard pays only settled, nonzero Deepline calls. A plan that settled at
        # zero in total is unpaid evidence; close it now rather than leave it leased.
        reason = ("evidence_lookup_incomplete" if not ok
                  else "zero_cost_plan" if settled_microusd(evidence) == 0 else None)
        ok = reason is None
        manifest = {
            "schema": "collection.company-evidence-manifest.v1",
            "training_status": "accepted" if ok else "incomplete",
            "incomplete_reason": reason,
            "job_id": rid,
            "batch_id": batch,
            "settings_sha256": spec.settings_hash,
            "license": save("license", doc),
            "evidence": save("evidence", evidence),
        }
        artifact = save("manifest", manifest)["sha256"]
        status = "accepted" if ok else "failed"
        quality = {"payment_rule": POOL_PAYMENT_RULE, "training_status": "accepted"} if ok else UNPAID
    except Exception:
        finish_pool_job(intake, database, job, "failed", {}, artifact, epoch)
        raise
    try:
        finish_pool_job(intake, database, job, status, quality, artifact, epoch)
    except (collection_logging.PromptStored, collection_logging.PromptCheckUnavailable):
        finish_pool_job(intake, database, job, "failed", {}, artifact, epoch)
        raise
    except Exception as exc:
        if status != "accepted" or GUARD_REFUSAL not in str(exc):
            raise
        # The funding guard refused acceptance: the job is unpaid, never left running.
        finish_pool_job(intake, database, job, "failed", UNPAID, artifact, epoch)
    return 1


def export_evidence_pack(spec, database, objects, output):
    """Write accepted jobs as poet-evidence-pack-v1 records. Raw replies and journal events stay private."""
    batch = spec.batch_id
    rows = database.rpc("collection_batch_jobs_v1", {"p_batch": batch})
    jobs = [j for j in rows if j.get("status") == "accepted"]
    if not jobs:
        raise ValueError("no accepted company evidence jobs")
    auth = verified_grants(database, batch, jobs, mode="live", scope=LIVE_RESEARCH_POOL_SCOPE,
                           digest=spec.raw["terms_sha256"], subset=True)
    records, provenance = [], []
    for job in sorted(jobs, key=lambda j: j["scenario_id"]):
        rid = job["job_id"]
        grant_auth = auth[rid]
        tool = grant_auth.get("deepline_funder")
        if (job["batch_id"] != batch or job["mode"] != "live" or job["model"] != spec.raw["model"]
                or job["scenario_id"] not in spec.raw["scenario_ids"]
                or job["harness_commit"] != EVIDENCE_LOOKUP_REV
                or job.get("reward_rate_bps") != RESEARCH_BATCH_RATE[spec.raw["terms_sha256"]]
                or not tool
                or job["price_microusd"] != pool_target_microusd(job, grant_auth["miner_cost_microusd"])):
            raise ValueError("evidence job differs from the frozen pack or its funded outcome")
        load = partial(read_artifact, objects, batch, rid)
        manifest = load("manifest", {"sha256": job["artifact_sha256"]}, 2 << 20)
        evidence = load("evidence", manifest["evidence"], 64 << 20)
        license_doc = load("license", manifest["license"], 1 << 20)
        grant = EvidenceGrant(license_doc, evidence["grant_sha256"])
        slot = grant.slots.get(job["scenario_id"])
        settled = settled_microusd(evidence) if accepted(evidence) else None
        if (manifest["job_id"] != rid or manifest["batch_id"] != batch
                or manifest["settings_sha256"] != spec.settings_hash
                or manifest["training_status"] != "accepted"
                or evidence["run"] != rid or evidence["scenario_id"] != job["scenario_id"]
                or not slot or slot["domain"] != evidence["domain"]
                or license_doc["terms_sha256"] != spec.raw["terms_sha256"] or license_doc["model"] != job["model"]
                or license_doc["batch_id"] != batch
                or not settled or settled != tool["settled_microusd"] or settled != grant_auth["miner_cost_microusd"]):
            raise ValueError("evidence manifest differs from funded outcome")
        for idx, digest in enumerate(evidence["event_hashes"]):
            data = objects.get_bounded(f"collection/{batch}/{rid}/research-events/{idx:05d}.json", 128 << 20)
            event = json.loads(data)
            if contracts.hash_bytes(data) != digest or (event["batch_id"], event["job_id"], event["index"]) != (batch, rid, idx):
                raise ValueError("evidence journal differs from frozen manifest")
        record = {"pack_version": PACK_VERSION, "domain": evidence["domain"], "company_name": company_name(evidence),
                  "fetched_at": evidence["fetched_at"]}
        for step in STEPS:
            part = evidence["parts"][step]
            proof = evidence["provenance"][step]
            raw = load("evidence-raw-" + step, {"sha256": proof["raw_sha256"]}, 4 << 20)
            if (proof["parameters_hash"] != slot["request_hashes"][step]
                    or raw["request_id"] != "evidence-" + step or raw["http_status"] != 200
                    or contracts.document_hash(json.loads(base64.b64decode(raw["body_b64"], validate=True)))
                    != proof["response_sha256"]):
                raise ValueError("original reply or request differs from evidence manifest")
            record[step] = {"status": part["status"], "error": part["error"], "result": part["result"]}
        record["provenance"] = {step: evidence["provenance"][step] for step in STEPS}
        records.append(record)
        provenance.append({"job_id": rid, "scenario_id": job["scenario_id"], "grant_sha256": evidence["grant_sha256"],
                           "source_manifest_sha256": job["artifact_sha256"], "event_hashes": evidence["event_hashes"],
                           "cost_microusd": settled, "price_microusd": job["price_microusd"]})
    metadata = {"batch_id": batch, "pack_version": PACK_VERSION, "records": len(records),
                "settings_sha256": spec.settings_hash, "terms_sha256": spec.raw["terms_sha256"],
                "plan_sha256": PLAN_SHA256}
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent) as td:
        stage = Path(td) / "evidence.zip"
        with ZipFile(stage, "x", compression=ZIP_DEFLATED) as z:
            z.writestr("metadata.json", contracts.canonical_json(metadata))
            z.writestr("records.jsonl", "".join(contracts.canonical_json(r) + "\n" for r in records))
            z.writestr("provenance.json", contracts.canonical_json(provenance))
        os.chmod(stage, 0o600)
        os.link(stage, output)
    return metadata
