"""The company evidence plan and its block grant.

The vault gate imports this module only when the deployed grant is a company evidence
grant. It has no broker, experiment, judge or operations imports.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import time

from lab_arena import contracts, deepline_catalog
from lab_arena.collection_pool import LIVE_RESEARCH_GRANT_HASHES, LIVE_RESEARCH_POOL_SCOPE
from lab_arena.collection_research_capture import INDEPENDENT_PAYERS, REQUIRED_APPROVALS, ResearchGrant, ResearchJournal

GRANT_SCHEMA = "collection.company-evidence-grant.v1"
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


def request_hash(params):
    # Equals the vault's normalized parameters hash for a Deepline execute body.
    return contracts.document_hash({"tool": params["tool"], "payload": params["payload"]})


def _sha(value):
    return isinstance(value, str) and contracts.SHA256_RE.fullmatch(value) is not None


class EvidenceGrant:
    """A block grant for up to 250 domains. Each slot names its four exact request hashes."""

    public_company = False
    independent = True

    def __init__(self, document, pinned_sha256):
        from lab_arena.collection_intake import GENERATOR_ROUTES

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
        document, pin = _deployed_document()
        return cls(document, pin)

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


def _deployed_document():
    from scripts.collection_review import read_file

    path = os.environ.get("LAB_ARENA_COLLECTION_RESEARCH_GRANT_FILE")
    pin = os.environ.get("LAB_ARENA_COLLECTION_RESEARCH_GRANT_SHA256")
    if not path or not pin:
        raise ValueError("licensed research requires a deployment-approved grant")
    return json.loads(read_file(Path(path), maximum=1024 * 1024)), pin


def deployed_grant():
    """The deployment-pinned grant: a company evidence grant or the original research grant."""
    document, pin = _deployed_document()
    if isinstance(document, dict) and document.get("schema") == GRANT_SCHEMA:
        return EvidenceGrant(document, pin)
    return ResearchGrant.deployed()  # The original loader, limits and checks, unchanged.
