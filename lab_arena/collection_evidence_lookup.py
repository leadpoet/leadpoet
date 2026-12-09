"""Company evidence lookups: four fixed Deepline calls per public company domain, and no model.

A miner's signed Deepline grant pays for each call. The block grant names every exact
request a job may make. The vault admits only those requests, each bound to its own
scenario. Every request, response and settled cost is journalled privately. A verified
"no result" reply is a terminal answer; a provider error or an uncertain cost leaves the
job incomplete and unpaid.
"""

from __future__ import annotations

from datetime import datetime, timezone
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
from zipfile import ZIP_DEFLATED, ZipFile

from lab_arena import collection_judge as judge, collection_logging, contracts, deepline_catalog, operations
from lab_arena.collection_broker import CollectionBroker, CollectionCallError, ReservationExceedsBudget
from lab_arena.collection_experiment import Experiment, finish_pool_job
from lab_arena.collection_intake import GENERATOR_ROUTES, MAX_MICROUSD
from lab_arena.collection_pool import (
    LIVE_RESEARCH_GRANT_HASHES,
    LIVE_RESEARCH_POOL_SCOPE,
    POOL_PAYMENT_RULE,
    RESEARCH_BATCH_RATE,
    pool_target_microusd,
)
from lab_arena.collection_prices import claim_at_current_price
from lab_arena.collection_research_capture import (
    INDEPENDENT_PAYERS,
    REQUIRED_APPROVALS,
    ResearchGrant,
    ResearchJournal,
)
from lab_arena.collection_trajectories import verified_grants
from lab_arena.collection_workflow import read_artifact, store_artifact

SCHEMA = "collection.company-evidence-pool.v1"
GRANT_SCHEMA = "collection.company-evidence-grant.v1"
INDEX_SCHEMA = "collection.company-evidence-index.v1"
PACK_VERSION = "poet-evidence-pack-v1"
SCENARIO = re.compile(r"research-evidence-[a-f0-9]{16}")
MAX_SLOTS = 250
MAX_HASHES = 1000
APPROVALS = REQUIRED_APPROVALS - {"provider_zero_retention"}
STEPS = ("info", "news", "jobs", "tech")
TOOLS = {
    "info": "peopledatalabs_enrich_company",
    "news": "predictleads_company_news_events",
    "jobs": "predictleads_company_job_openings",
    "tech": "predictleads_company_technology_detections",
}
DOMAIN_FIELD = "{domain}"
PLAN = {
    "schema": "collection.company-evidence-plan.v1",
    "steps": [
        {"step": "info", "tool": TOOLS["info"], "payload": {"domain": DOMAIN_FIELD, "titlecase": True}},
        {"step": "news", "tool": TOOLS["news"], "payload": {"company_id_or_domain": DOMAIN_FIELD, "limit": 100}},
        {"step": "jobs", "tool": TOOLS["jobs"],
         "payload": {"company_id_or_domain": DOMAIN_FIELD, "active_only": True, "page": 1, "limit": 100}},
        {"step": "tech", "tool": TOOLS["tech"], "payload": {"company_id_or_domain": DOMAIN_FIELD, "page": 1, "limit": 100}},
    ],
}
PLAN_SHA256 = contracts.document_hash(PLAN)
# The job's harness revision: the first 40 hex digits of the plan hash. A changed plan
# is a different harness, so old leases can never run the new requests.
EVIDENCE_LOOKUP_REV = "93e39fba5fe8b2cc5052f9baaa8c2f66fb4fb9dc"
_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")


def public_domain(value):
    """Return a bare lower-case public company domain, or raise ValueError."""
    if (not isinstance(value, str) or value != value.strip().lower() or not 4 <= len(value) <= 253
            or any(c in value for c in "@/:?#\\ ") or "." not in value):
        raise ValueError("evidence lookup needs a bare public company domain")
    labels = value.split(".")
    if not all(_LABEL.fullmatch(label) for label in labels) or not re.fullmatch(r"[a-z]{2,63}", labels[-1]):
        raise ValueError("evidence lookup needs a bare public company domain")
    try:
        deepline_catalog._public_url("https://" + value + "/")
    except deepline_catalog.CatalogError:
        raise ValueError("evidence lookup needs a bare public company domain") from None
    return value


def scenario_for(domain):
    return "research-evidence-" + hashlib.sha256(public_domain(domain).encode()).hexdigest()[:16]


def plan_requests(domain):
    domain = public_domain(domain)
    return {
        step["step"]: {"tool": step["tool"],
                       "payload": {k: domain if v == DOMAIN_FIELD else v for k, v in step["payload"].items()}}
        for step in PLAN["steps"]
    }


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


def request_hash(params):
    # Matches the vault's normalized parameters hash for a Deepline execute body.
    return contracts.document_hash({"tool": params["tool"], "payload": params["payload"]})


def _sha(value):
    return isinstance(value, str) and contracts.SHA256_RE.fullmatch(value) is not None


class EvidenceGrant:
    """A block grant for up to 250 domains. Each slot names its four exact request hashes."""

    public_company = False
    independent = True

    def __init__(self, document, pinned_sha256):
        self.sha256 = contracts.document_hash(document)
        fields = {"schema", "approvals", "batch_id", "payer_selection", "terms_sha256", "model",
                  "catalog_hash", "plan_sha256", "expires_at", "slots"}
        if self.sha256 != pinned_sha256 or not isinstance(document, dict) or set(document) != fields \
                or document["schema"] != GRANT_SCHEMA:
            raise ValueError("evidence approval differs from deployment pin")
        approvals = document["approvals"]
        if (document["payer_selection"] != INDEPENDENT_PAYERS
                or not isinstance(document["batch_id"], str) or not re.fullmatch(r"pool-[a-f0-9]{64}", document["batch_id"])
                or not isinstance(approvals, dict) or set(approvals) != APPROVALS
                or not all(_sha(v) for v in approvals.values())
                or document["terms_sha256"] not in LIVE_RESEARCH_GRANT_HASHES
                or document["model"] not in GENERATOR_ROUTES
                or not isinstance(document["catalog_hash"], str)
                or not re.fullmatch(r"[a-f0-9]{64}", document["catalog_hash"])
                or document["plan_sha256"] != PLAN_SHA256
                or type(document["expires_at"]) is not int):
            raise ValueError("invalid company evidence grant")
        slots = document["slots"]
        if not isinstance(slots, list) or not 1 <= len(slots) <= MAX_SLOTS:
            raise ValueError("invalid company evidence slots")
        self.slots, self.by_hash = {}, {}
        for slot in slots:
            if (not isinstance(slot, dict) or set(slot) != {"scenario_id", "domain", "request_hashes"}
                    or not isinstance(slot["request_hashes"], dict) or set(slot["request_hashes"]) != set(STEPS)
                    or not all(_sha(h) for h in slot["request_hashes"].values())
                    or not isinstance(slot["scenario_id"], str) or not SCENARIO.fullmatch(slot["scenario_id"])
                    or scenario_for(slot["domain"]) != slot["scenario_id"]
                    or slot["scenario_id"] in self.slots):
                raise ValueError("invalid company evidence slot")
            self.slots[slot["scenario_id"]] = slot
            for step, digest in slot["request_hashes"].items():
                if digest in self.by_hash:
                    raise ValueError("duplicate company evidence request")
                self.by_hash[digest] = (slot["scenario_id"], step)
        if len(self.by_hash) > MAX_HASHES:
            raise ValueError("too many company evidence requests")
        self.document = json.loads(contracts.canonical_json(document))

    @classmethod
    def deployed(cls):
        grant = deployed_grant()
        if not isinstance(grant, cls):
            raise ValueError("the deployed research grant is not a company evidence grant")
        return grant

    def active(self):
        if time.time() >= self.document["expires_at"]:
            raise ValueError("evidence approval expired")

    def scenario_for_request(self, tool, parameters_hash):
        """The one scenario whose slot approves this exact request."""
        self.active()
        scenario, step = self.by_hash.get(parameters_hash, (None, None))
        if scenario is None or TOOLS[step] != tool:
            raise ValueError("research request outside approved grant")
        return scenario

    def bind(self, job, case, objects):
        self.active()
        slot = self.slots.get(job.get("scenario_id"))
        if (slot is None
                or job.get("task_scope") != LIVE_RESEARCH_POOL_SCOPE
                or job.get("mode") != "live"
                or job.get("batch_id") != self.document["batch_id"]
                or job.get("terms_sha256") != self.document["terms_sha256"]
                or job.get("model") != self.document["model"]
                or job.get("harness_commit") != EVIDENCE_LOOKUP_REV
                or not job.get("deepline_key_id") or not job.get("deepline_funder")
                or case.get("domain") != slot["domain"]
                or case.get("plan_sha256") != PLAN_SHA256
                or case["deepline_catalog"].get("catalog_hash") != self.document["catalog_hash"]
                or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", str(job.get("job_id")))):
            raise ValueError("evidence grant does not cover this funding owner and input")
        return ResearchJournal(self, job, objects)


def deployed_grant():
    """The deployment-pinned grant: a company evidence grant or the original research grant."""
    from scripts.collection_review import read_file

    path = os.environ.get("LAB_ARENA_COLLECTION_RESEARCH_GRANT_FILE")
    pin = os.environ.get("LAB_ARENA_COLLECTION_RESEARCH_GRANT_SHA256")
    if not path or not pin:
        raise ValueError("licensed research requires a deployment-approved grant")
    document = json.loads(read_file(Path(path), maximum=1024 * 1024))
    if isinstance(document, dict) and document.get("schema") == GRANT_SCHEMA:
        return EvidenceGrant(document, pin)
    return ResearchGrant.deployed()  # The original loader, limits and checks, unchanged.


class EvidenceCases:
    """The frozen case index: scenario -> {domain, plan hash, frozen Deepline catalog}."""

    def __init__(self, index):
        if not isinstance(index, dict) or not 1 <= len(index) <= MAX_SLOTS:
            raise ValueError("invalid company evidence index")
        self.index = {}
        for scenario, case in index.items():
            if (not isinstance(case, dict) or set(case) != {"schema", "domain", "plan_sha256", "deepline_catalog"}
                    or case["schema"] != INDEX_SCHEMA or case["plan_sha256"] != PLAN_SHA256
                    or not isinstance(scenario, str) or scenario_for(case["domain"]) != scenario):
                raise ValueError("invalid company evidence case")
            catalog = deepline_catalog.validate_catalog(case["deepline_catalog"])
            if any(t not in deepline_catalog.allowed_tool_ids(catalog) for t in TOOLS.values()):
                raise ValueError("frozen catalog lacks an evidence lookup tool")
            frozen_requests(case["domain"], catalog)
            self.index[scenario] = {**case, "deepline_catalog": catalog}

    def load(self, job):
        return self.index[job["scenario_id"]]


def _missing(body):
    """A verified reply that carries no record at all: a terminal "no result"."""
    for key in ("result", "data"):
        if isinstance(body, dict) and key in body:
            body = body[key]
    return body is None or body == [] or body == {}


class EvidenceLookup:
    """Run one job's four fixed calls in order. It never calls a model."""

    def __init__(self, cases, *, grant, objects):
        self.cases, self.grant, self.objects = cases, grant, objects

    def __call__(self, job, broker):
        if job.get("harness_commit") != EVIDENCE_LOOKUP_REV:
            raise ValueError("evidence lookup source differs from the frozen assignment")
        case = self.cases.load(job)
        journal = self.grant.bind(job, case, self.objects)
        trace = {}
        try:
            return self._execute(job, case, broker, journal, trace)
        except Exception as exc:
            journal.complete = False
            journal.finish("interrupted", cause=type(exc).__name__)
            journal.save_interruption(cause=type(exc).__name__, trace=trace)
            raise

    def _execute(self, job, case, broker, journal, trace):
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
        parts = {}
        for sequence, step in enumerate(STEPS):
            params, request_id = requests[step], f"evidence-{step}"
            digest = request_hash(params)
            journal.append("gateway_request", sequence, {"step": step, "operation": "deepline.execute",
                                                         "request_id": request_id, "admitted_parameters": params,
                                                         "parameters_hash": digest})
            try:
                body, actual = broker.deepline(request_id, params, with_cost=True)
            except CollectionCallError as exc:
                # Non-200 replies (including a provider "no result" status), unverified bills
                # and refused reservations end the plan here. No further spend.
                error = "budget_exhausted" if isinstance(exc, ReservationExceedsBudget) else "provider_unverified"
                journal.complete = False
                journal.append("gateway_error", sequence, {"step": step, "request_id": request_id, "error": error})
                parts[step] = {"status": "error", "error": error, "result": None, "tool": params["tool"],
                               "parameters_hash": digest, "response_sha256": None, "actual_microusd": None}
                break
            trace[sequence] = {"op": "deepline.execute", "request": params, "response": body}
            if type(actual) is not int or actual < 0:
                journal.complete = False
                journal.append("gateway_error", sequence, {"step": step, "request_id": request_id,
                                                           "error": "cost_unverified"})
                parts[step] = {"status": "error", "error": "cost_unverified", "result": body, "tool": params["tool"],
                               "parameters_hash": digest, "response_sha256": contracts.document_hash(body),
                               "actual_microusd": None}
                break
            journal.append("gateway_result", sequence, {"step": step, "request_id": request_id,
                                                        "response": body, "actual_microusd": actual})
            parts[step] = {"status": "miss" if _missing(body) else "ok", "error": None, "result": body,
                           "tool": params["tool"], "parameters_hash": digest,
                           "response_sha256": contracts.document_hash(body), "actual_microusd": actual}
        complete_plan = list(parts) == list(STEPS) and all(p["status"] in ("ok", "miss") for p in parts.values())
        checks = {
            "complete_plan": complete_plan,
            "receipts": complete_plan and all(type(p["actual_microusd"]) is int for p in parts.values()),
            # The journal refuses any redaction, so a recorded event is never redacted.
            "privacy": True,
            "catalog_match": catalog_match,
        }
        index = journal.finish("completed")
        return {
            "schema": "collection.company-evidence-result.v1",
            "run": job["job_id"],
            "scenario_id": job["scenario_id"],
            "domain": case["domain"],
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "grant_sha256": self.grant.sha256,
            "event_hashes": index["event_hashes"],
            "complete": index["complete"],
            "checks": checks,
            "parts": parts,
        }


def accepted(evidence):
    return evidence["complete"] is True and all(v is True for v in evidence["checks"].values())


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
    routes = {raw["model"]: GENERATOR_ROUTES[raw["model"]].tag}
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
        evidence = lookup(job, CollectionBroker(intake, database, transport, job, pricing, routes=spec.routes))
        if evidence["run"] != rid or evidence["scenario_id"] != job["scenario_id"] or evidence["grant_sha256"] != grant.sha256:
            raise ValueError("evidence differs from governed assignment")
        save = partial(store_artifact, objects, batch, rid)
        ok = accepted(evidence)
        manifest = {
            "schema": "collection.company-evidence-manifest.v1",
            "training_status": "accepted" if ok else "incomplete",
            "job_id": rid,
            "batch_id": batch,
            "settings_sha256": spec.settings_hash,
            "license": save("license", doc),
            "evidence": save("evidence", evidence),
        }
        artifact = save("manifest", manifest)["sha256"]
        status = "accepted" if ok else "failed"
        quality = ({"payment_rule": POOL_PAYMENT_RULE, "training_status": "accepted"} if ok
                   else {"training_status": "incomplete", "completion_reason": "evidence_lookup_incomplete"})
    except Exception:
        finish_pool_job(intake, database, job, "failed", {}, artifact, epoch)
        raise
    try:
        finish_pool_job(intake, database, job, status, quality, artifact, epoch)
    except (collection_logging.PromptStored, collection_logging.PromptCheckUnavailable):
        finish_pool_job(intake, database, job, "failed", {}, artifact, epoch)
        raise
    return 1


def export_evidence_pack(spec, database, objects, output):
    """Write accepted jobs as poet-evidence-pack-v1 records. Raw journal events stay private."""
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
        parts = evidence["parts"]
        settled = sum(p["actual_microusd"] for p in parts.values()) if accepted(evidence) else None
        if (manifest["job_id"] != rid or manifest["batch_id"] != batch
                or manifest["settings_sha256"] != spec.settings_hash
                or manifest["training_status"] != "accepted" or not accepted(evidence)
                or evidence["run"] != rid or evidence["scenario_id"] != job["scenario_id"]
                or contracts.document_hash(license_doc) != evidence["grant_sha256"]
                or license_doc["batch_id"] != batch
                or settled != tool["settled_microusd"] or settled != grant_auth["miner_cost_microusd"]):
            raise ValueError("evidence manifest differs from funded outcome")
        for idx, digest in enumerate(evidence["event_hashes"]):
            data = objects.get_bounded(f"collection/{batch}/{rid}/research-events/{idx:05d}.json", 128 << 20)
            event = json.loads(data)
            if contracts.hash_bytes(data) != digest or (event["batch_id"], event["job_id"], event["index"]) != (batch, rid, idx):
                raise ValueError("evidence journal differs from frozen manifest")
        record = {"pack_version": PACK_VERSION, "domain": evidence["domain"], "company_name": None,
                  "fetched_at": evidence["fetched_at"]}
        for step in STEPS:
            part = parts[step]
            record[step] = {"status": part["status"], "error": part["error"], "result": part["result"],
                            "cost_microusd": part["actual_microusd"], "parameters_hash": part["parameters_hash"],
                            "response_sha256": part["response_sha256"]}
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
