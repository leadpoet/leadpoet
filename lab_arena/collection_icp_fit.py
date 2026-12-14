"""Finite evaluation-only jobs on the existing governed sales-sandbox ledger."""
from functools import lru_cache, partial
from hashlib import sha256
import json
from time import monotonic_ns

from lead_order_vault import icp_fit as icp
from lab_arena import collection_judge as judge, ranked_campaign
from lab_arena.collection_broker import CollectionBroker
from lab_arena.collection_experiment import Experiment, finish_pool_job
from lab_arena.collection_prices import claim_at_current_price
from lab_arena.collection_pool import POOL_PAYMENT_RULE, POOL_TERMS_HASH, job_reward_rate
from lab_arena.collection_workflow import read_artifact, store_artifact

SOURCE = "f3c6b16503c38784c97c3c903fd92cdb0f9fc529"
FRONTIER_SCHEMA = "collection.synthetic-icp-fit-frontier.v1"
FRONTIER_ACTION_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "icp_action",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"action": {"type": "string", "enum": sorted(icp.CHOICES)}},
            "required": ["action"],
            "additionalProperties": False,
        },
    },
}
FRONTIER_ACTION_SCHEMA_SHA256 = icp.digest(FRONTIER_ACTION_SCHEMA)

FRONTIER_ROSTERS = {
    "frontier": (
        "paired-icp-actions-frontier-v1",
        ranked_campaign.ICP_FRONTIER_MODELS,
        ranked_campaign.ICP_FRONTIER_ROUTES,
        ranked_campaign.ICP_FRONTIER_CAP_MICROUSD,
    ),
    "open_qwen_kimi": (
        "paired-icp-actions-open-qwen-kimi-v1",
        ranked_campaign.ICP_OPEN_QWEN_KIMI_MODELS,
        ranked_campaign.ICP_OPEN_QWEN_KIMI_ROUTES,
        ranked_campaign.ICP_OPEN_CAP_MICROUSD,
    ),
    "small_flash": (
        "paired-icp-actions-small-flash-v1",
        ranked_campaign.ICP_SMALL_FLASH_MODELS,
        ranked_campaign.ICP_SMALL_FLASH_ROUTES,
        ranked_campaign.ICP_OPEN_CAP_MICROUSD,
    ),
    "mini_luna": (
        "paired-icp-actions-mini-luna-v1",
        ranked_campaign.ICP_MINI_LUNA_MODELS,
        ranked_campaign.ICP_MINI_LUNA_ROUTES,
        ranked_campaign.ICP_OPEN_CAP_MICROUSD,
    ),
}


def frontier_roster_config(roster="frontier"):
    if roster not in FRONTIER_ROSTERS:
        raise ValueError("unknown frontier ICP roster")
    return FRONTIER_ROSTERS[roster]


@lru_cache(maxsize=1)
def all_frontier_routes():
    merged = {}
    for _, _, routes, _ in FRONTIER_ROSTERS.values():
        merged.update(routes)
    return merged


def frontier_messages(case_id):
    state = icp.cases()[case_id][0]
    return [
        {"role": "system",
         "content": icp.INSTRUCTION + ' Return JSON {"action":"<choice>"} using ' + icp.encoded(icp.CHOICES).decode()},
        {"role": "user", "content": icp.encoded(state).decode()},
    ]


def frontier_request(model, case_id):
    if model not in all_frontier_routes() or case_id not in icp.cases():
        raise ValueError("unregistered frontier ICP model or case")
    return {
        "model": model,
        "messages": frontier_messages(case_id),
        "response_format": FRONTIER_ACTION_SCHEMA,
        "max_tokens": ranked_campaign.icp_frontier_max_tokens(model),
        "provider": ranked_campaign.provider_policy(model),
        "usage": {"include": True},
    }


@lru_cache(maxsize=1)
def frontier_initial_hashes():
    return {icp.digest(frontier_messages(cid)): cid for cid in icp.cases()}


@lru_cache(maxsize=1)
def frontier_request_hashes():
    return {(model, cid): icp.digest(frontier_request(model, cid))
            for cid in icp.cases() for model in all_frontier_routes()}


def frontier_manifest(roster="frontier"):
    pack_id, models, routes, cap = frontier_roster_config(roster)
    bank = icp.cases()
    return {
        "schema": FRONTIER_SCHEMA,
        "id": pack_id,
        "mode": "live",
        "cases": [{"scenario_id": cid} for cid in bank],
        "arms": [{"id": m.split("/", 1)[1], "model": m, "role": "evaluation", "repeats": 1,
                  "reasoning_effort": "default", "budget_microusd": cap}
                 for m in models],
        "revisions": {m: ranked_campaign.REVISIONS[m] for m in models},
        "routes": dict(routes),
        "action_schema_sha256": FRONTIER_ACTION_SCHEMA_SHA256,
        "protocol_sha256": icp.digest([[cid, bank[cid][1], [frontier_request_hashes()[m, cid] for m in models]]
                                        for cid in bank]),
        "payment_rule": POOL_PAYMENT_RULE,
        "terms_sha256": POOL_TERMS_HASH,
    }


@lru_cache(maxsize=8)
def frontier_batch_id(roster="frontier"):
    return "pool-" + icp.digest(frontier_manifest(roster))


def frontier_roster_for_batch(batch_id):
    for roster in FRONTIER_ROSTERS:
        if frontier_batch_id(roster) == batch_id:
            return roster
    raise ValueError("unregistered frontier ICP batch")


def frontier_choice(reply):
    picks = reply["choices"]
    if len(picks) != 1 or picks[0].get("finish_reason", "stop") != "stop":
        raise ValueError("incomplete frontier ICP decision")
    parsed = json.loads(picks[0]["message"]["content"])
    if not isinstance(parsed, dict) or set(parsed) != {"action"} or parsed["action"] not in icp.CHOICES:
        raise ValueError("invalid frontier ICP decision")
    return parsed["action"]


def load(raw):
    if raw.get("schema") == FRONTIER_SCHEMA:
        return load_frontier(raw)
    if icp.digest(raw) != icp.batch_id()[5:] or raw["terms_sha256"] != POOL_TERMS_HASH:
        raise ValueError("ICP pack differs from its frozen measurement")
    slots = tuple((case, arm, 1) for case in raw["cases"] for arm in raw["arms"])
    identity = icp.batch_id()[5:]
    policy = judge.BatchPolicy(icp.batch_id(), identity, raw["protocol_sha256"])
    return Experiment(raw, "sha256:" + identity, icp.batch_id(), dict(icp.ROUTES), slots, policy)


def load_frontier(raw):
    roster = next((name for name, cfg in FRONTIER_ROSTERS.items() if cfg[0] == raw.get("id")), None)
    if roster is None:
        raise ValueError("frontier ICP pack differs from its frozen measurement")
    _, _, routes, _ = frontier_roster_config(roster)
    batch = frontier_batch_id(roster)
    if raw != frontier_manifest(roster) or icp.digest(raw) != batch[5:] or raw["terms_sha256"] != POOL_TERMS_HASH:
        raise ValueError("frontier ICP pack differs from its frozen measurement")
    slots = tuple((case, arm, 1) for case in raw["cases"] for arm in raw["arms"])
    identity = batch[5:]
    policy = judge.BatchPolicy(batch, identity, raw["protocol_sha256"])
    return Experiment(raw, "sha256:" + identity, batch, dict(routes), slots, policy)


def assigned(spec, job):
    slot = job["slot"]
    if type(slot) is not int or not 0 <= slot < len(spec.slots):
        raise ValueError("unassigned ICP slot")
    case, arm, _ = spec.slots[slot]
    if spec.raw.get("schema") == FRONTIER_SCHEMA:
        _, _, _, cap = frontier_roster_config(frontier_roster_for_batch(spec.batch_id))
    else:
        cap = icp.CAP
    if (job["batch_id"], job["mode"], job["harness_commit"], job["scenario_id"], job["model"],
        job["budget_microusd"]) != (spec.batch_id, "live", SOURCE, case["scenario_id"], arm["model"], cap):
        raise ValueError("ICP lease differs from the frozen slot")


def run(spec, intake, database, objects, transport, pricing, owner_lookup, epoch, before_claim=None, on_settled=None):
    frontier = spec.raw.get("schema") == FRONTIER_SCHEMA
    if frontier:
        _, _, _, cap = frontier_roster_config(frontier_roster_for_batch(spec.batch_id))
    else:
        cap = icp.CAP
    job, prices = claim_at_current_price(partial(intake.claim_pool, spec, SOURCE), pricing, before_claim=before_claim)
    if not job:
        return 0
    try:
        assigned(spec, job)
        rate = job_reward_rate(job)
        if frontier and rate != 13000:
            raise ValueError("frontier ICP evaluation requires the signed 1.30x reward rate")
        if job["price_microusd"] != 0 or owner_lookup(job["miner_hotkey"]).coldkey != job["owner_coldkey"]:
            raise ValueError("unexpected ICP funding owner or quote")
        adapter = CollectionBroker(intake, database, transport, job, prices, routes=spec.routes, objects=objects)
        model, cid = job["model"], job["scenario_id"]
        saved = {}
        def record(request_id, req_hash, resp_hash, status, charge, generation_id, wire, response):
            if frontier:
                expected_req = "eval-0"
                if req_hash != frontier_request_hashes().get((model, cid)):
                    raise ValueError("unrecognized frontier ICP request")
            else:
                expected_req = "icp-" + cid
                icp.check_wire(model, cid, icp.DECISIONS if model == icp.JEV else icp.CHAT, wire)
            if (request_id != expected_req or req_hash != sha256(wire).hexdigest()
                    or resp_hash != sha256(response).hexdigest() or status != 200 or not generation_id
                    or type(charge) is not int or not 0 < charge <= cap or saved):
                raise ValueError("unverified original ICP exchange")
            # Reject malformed choices while the broker can still journal the exact reply.
            decoded = response.decode("utf-8")
            result = json.loads(decoded)
            action = frontier_choice(result) if frontier else icp.choice(model, result)
            saved.update(request_sha256=req_hash, response_sha256=resp_hash, cost_microusd=charge,
                         generation_id=generation_id, response=decoded, action=action)
        adapter.record_exchange = record
        start = monotonic_ns()
        result = adapter.icp_frontier_decision() if frontier else adapter.icp_decision()
        elapsed_ms = (monotonic_ns() - start) // 1_000_000
        usage = adapter.usage()
        if (not saved or json.loads(saved["response"]) != result or usage["settled_microusd"] != saved["cost_microusd"]
                or usage["inflight_calls"] or usage["reserved_or_uncertain_microusd"]
                or usage["providers"] != {"openrouter": {"used": 1, "inflight": 0}}):
            raise ValueError("ICP exchange differs from original settled calls")
        record_ref = store_artifact(objects, spec.batch_id, job["job_id"], "icp-decision",
            dict(saved, job_id=job["job_id"], batch_id=spec.batch_id, slot=job["slot"], case_id=cid,
                 model=model, elapsed_ms=elapsed_ms))
    except Exception:
        finish_pool_job(intake, database, job, "failed", {}, None, epoch)
        if on_settled:
            on_settled("failed")
        raise
    quality = {"training_status": "evaluation_only", "payment_rule": POOL_PAYMENT_RULE}
    from lab_arena import collection_logging
    try:
        finish_pool_job(intake, database, job, "accepted", quality, record_ref["sha256"], epoch)
    except (collection_logging.PromptStored, collection_logging.PromptCheckUnavailable):
        finish_pool_job(intake, database, job, "failed", {}, record_ref["sha256"], epoch)
        if on_settled:
            on_settled("failed")
        raise
    if on_settled:
        on_settled("accepted")
    return 1


def report(jobs, objects, *, frontier=False, roster=None):
    if roster is not None:
        frontier = True
    elif frontier:
        roster = "frontier"
    spec = load_frontier(frontier_manifest(roster)) if frontier else load(icp.manifest())
    hashes = frontier_request_hashes() if frontier else icp.request_hashes()
    routes = frontier_roster_config(roster)[2] if frontier else icp.ROUTES
    bank = icp.cases()
    observed, actions, billed, times, failed = set(), {}, {}, {}, {}
    for job in jobs:
        assigned(spec, job)
        m, cid = job["model"], job["scenario_id"]
        if (m, cid) in observed:
            raise ValueError("duplicate ICP assignment")
        observed.add((m, cid))
        if job["status"] != "accepted":
            if job["status"] in ("failed", "rejected"):
                failed[m] = failed.get(m, 0) + 1
            continue
        receipt = read_artifact(objects, spec.batch_id, job["job_id"], "icp-decision",
                                {"sha256": job["artifact_sha256"]}, 2_000_000)
        decoded = json.loads(receipt["response"])
        parsed_choice = frontier_choice(decoded) if frontier else icp.choice(m, decoded)
        if ((receipt["job_id"], receipt["batch_id"], receipt["slot"], receipt["model"], receipt["case_id"]) !=
                (job["job_id"], spec.batch_id, job["slot"], m, cid)
                or receipt["request_sha256"] != hashes[m, cid]
                or sha256(receipt["response"].encode()).hexdigest() != receipt["response_sha256"]
                or receipt["action"] != parsed_choice):
            raise ValueError("ICP result differs from its immutable evidence")
        actions[m, cid] = receipt["action"]
        billed[m] = billed.get(m, 0) + receipt["cost_microusd"]
        times.setdefault(m, []).append(receipt["elapsed_ms"])
    result = {}
    for m in routes:
        correct = {cid for cid in bank if actions.get((m, cid)) == bank[cid][1]}
        complete = sum((m, cid) in actions for cid in bank)
        pairs = {kind: {"assigned": 0, "both_correct": 0} for kind in icp.EDITS}
        for pos in range(1, len(bank) + 1, 2):
            a, b = f"ICP-s{pos}", f"ICP-s{pos+1}"
            row = pairs[bank[a][3]]
            row["assigned"] += 1
            row["both_correct"] += int(a in correct and b in correct)
        latency = sorted(times.get(m, []))
        false_submits = sum(action == "submit" and bank[cid][1] != "submit" for (model, cid), action in actions.items() if model == m)
        missed_submits = sum(action != "submit" and bank[cid][1] == "submit" for (model, cid), action in actions.items() if model == m)
        result[m] = {"assigned": len(bank), "verified": complete, "correct": len(correct),
                     "false_submits_on_verified": false_submits, "missed_submits_on_verified": missed_submits,
                     "failed": failed.get(m, 0), "unissued_or_running": len(bank)-complete-failed.get(m, 0),
                     "pairs": pairs, "verified_call_cost_microusd": billed.get(m, 0),
                     "total_microusd_per_correct": billed[m] / len(correct) if complete == len(bank) and correct else None,
                     "p95_completed_ms": latency[(95*len(latency)+99)//100-1] if latency else None}
    return {"batch": spec.batch_id, "evaluation_only": True, "models": result}
