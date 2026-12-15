"""Compile one company evidence lookup block: its case index, pack and block grant.

Input is a JSON list of bare public company domains (at most 250). Each domain gets the
four fixed Deepline requests of the evidence plan, validated by the frozen catalog and
hashed exactly as the vault hashes them. Nothing here calls a provider.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from lab_arena import collection_evidence_lookup as evidence, contracts, deepline_catalog, provider_costs
from lab_arena.collection_intake import GENERATOR_ROUTES
from lab_arena.collection_judge import digest
from lab_arena.collection_pool import (
    LIVE_RESEARCH_POOL_SCOPE,
    LIVE_RESEARCH_POOL_TERMS_BY_RATE,
    LIVE_RESEARCH_RATE_BPS,
    POOL_PAYMENT_RULE,
)
from lab_arena.collection_research_capture import INDEPENDENT_PAYERS
from scripts.collection_review import read_file
from scripts.prepare_collection_experiment import store_private_json

DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash-1017"
# One found company: 1 + 3 x 0.56 Deepline credits at $0.10 = $0.268 reserved at most.
DEFAULT_BUDGET_MICROUSD = 300_000


def checked_domains(domains):
    if not isinstance(domains, list) or not 1 <= len(domains) <= evidence.MAX_SLOTS:
        raise ValueError(f"supply a JSON list of 1 to {evidence.MAX_SLOTS} domains")
    out = [evidence.public_domain(d) for d in domains]
    if len(set(out)) != len(out):
        raise ValueError("duplicate company domain")
    return out


def reserved_microusd(requests, catalog):
    total = 0
    for params in requests.values():
        entry = deepline_catalog.tool_entry(catalog, params["tool"])
        price = (provider_costs.deepline_reservation_cost(params, catalog_entry=entry)
                 or provider_costs.deepline_reservation_cost(params))
        if price is None:
            raise ValueError(f"unpriced Deepline operation: {params['tool']}")
        total += price.microusd
    return total


def compile_evidence_block(*, domains, catalog, prompt, approvals, expires_at, output_dir,
                           model=DEFAULT_MODEL, budget_microusd=DEFAULT_BUDGET_MICROUSD, seed="company-evidence",
                           terms_sha256=None):
    domains = checked_domains(domains)
    prepared = deepline_catalog.prepare_catalog(catalog)
    catalog = deepline_catalog.validate_catalog(prepared)
    if model not in GENERATOR_ROUTES:
        raise ValueError(f"unsupported standing model: {model}")
    if type(expires_at) is not int or expires_at <= int(time.time()):
        raise ValueError("expires_at must be a future integer Unix timestamp")
    if not isinstance(approvals, dict) or set(approvals) != evidence.APPROVALS:
        raise ValueError("approvals must name exactly: " + ", ".join(sorted(evidence.APPROVALS)))
    terms = terms_sha256 or LIVE_RESEARCH_POOL_TERMS_BY_RATE[LIVE_RESEARCH_RATE_BPS][1]

    index, slots = {}, []
    for domain in domains:
        requests = evidence.frozen_requests(domain, prepared)
        if reserved_microusd(requests, prepared) > budget_microusd:
            raise ValueError("the plan's reserved cost exceeds the job budget")
        scenario = evidence.scenario_for(domain)
        index[scenario] = {"schema": evidence.INDEX_SCHEMA, "domain": domain,
                           "plan_sha256": evidence.PLAN_SHA256, "deepline_catalog": catalog}
        slots.append({"scenario_id": scenario, "domain": domain,
                      "request_hashes": {s: evidence.request_hash(requests[s]) for s in evidence.STEPS}})
    evidence.EvidenceCases(index)  # The worker validates the whole index the same way.
    pack = {
        "schema": evidence.SCHEMA,
        "mode": "live",
        "task_scope": LIVE_RESEARCH_POOL_SCOPE,
        "terms_sha256": terms,
        "payment_rule": POOL_PAYMENT_RULE,
        "payer_selection": INDEPENDENT_PAYERS,
        "model": model,
        "scenario_ids": [slot["scenario_id"] for slot in slots],
        "budget_microusd": budget_microusd,
        "research_index_sha256": digest(index),
        "seed": seed,
    }
    spec = evidence.load_evidence_pack(pack, prompt)
    grant_doc = {
        "schema": evidence.GRANT_SCHEMA,
        "approvals": approvals,
        "batch_id": spec.batch_id,
        "payer_selection": INDEPENDENT_PAYERS,
        "terms_sha256": terms,
        "model": model,
        "catalog_hash": catalog["catalog_hash"],
        "plan_sha256": evidence.PLAN_SHA256,
        "expires_at": expires_at,
        "slots": slots,
    }
    grant = evidence.EvidenceGrant(grant_doc, contracts.document_hash(grant_doc))
    store_private_json(output_dir / "index.json", index)
    store_private_json(output_dir / "packs" / f"{spec.batch_id}.json", pack)
    store_private_json(output_dir / "grants" / f"{spec.batch_id}.json", grant.document)
    return {"batch_id": spec.batch_id, "grant_sha256": grant.sha256, "research_index_sha256": pack["research_index_sha256"],
            "scenarios": len(slots), "harness_commit": evidence.EVIDENCE_LOOKUP_REV}


def cli(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domains", type=Path, required=True, help="JSON list of bare public company domains")
    p.add_argument("--catalog", type=Path, required=True, help="Frozen Deepline catalog snapshot")
    p.add_argument("--prompt", type=Path, required=True)
    p.add_argument("--approvals-file", type=Path, required=True)
    p.add_argument("--expires-at", type=int, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--budget-microusd", type=int, default=DEFAULT_BUDGET_MICROUSD)
    p.add_argument("--seed", default="company-evidence")
    args = p.parse_args(argv)
    result = compile_evidence_block(
        domains=json.loads(read_file(args.domains)),
        catalog=json.loads(read_file(args.catalog, maximum=32 << 20)),
        prompt=json.loads(read_file(args.prompt)),
        approvals=json.loads(read_file(args.approvals_file)),
        expires_at=args.expires_at, output_dir=args.output_dir, model=args.model,
        budget_microusd=args.budget_microusd, seed=args.seed,
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
