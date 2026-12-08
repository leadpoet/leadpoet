"""Finite evaluation-only jobs on the existing governed sales-sandbox ledger."""
from collections import Counter
from functools import partial
from hashlib import sha256
import json
from time import monotonic_ns

from lead_order_vault import icp_fit as icp
from lab_arena import collection_judge as judge
from lab_arena.collection_broker import CollectionBroker
from lab_arena.collection_experiment import Experiment, finish_pool_job
from lab_arena.collection_prices import claim_at_current_price
from lab_arena.collection_pool import POOL_PAYMENT_RULE, POOL_TERMS_HASH, job_reward_rate
from lab_arena.collection_workflow import read_artifact, store_artifact

SOURCE = "f3c6b16503c38784c97c3c903fd92cdb0f9fc529"


def load(raw):
    if icp.digest(raw) != icp.batch_id()[5:] or raw["terms_sha256"] != POOL_TERMS_HASH:
        raise ValueError("ICP pack differs from its frozen measurement")
    slots = tuple((case, arm, 1) for case in raw["cases"] for arm in raw["arms"])
    identity = icp.batch_id()[5:]
    policy = judge.BatchPolicy(icp.batch_id(), identity, raw["protocol_sha256"])
    return Experiment(raw, "sha256:" + identity, icp.batch_id(), dict(icp.ROUTES), slots, policy)


def assigned(spec, job):
    slot = job["slot"]
    if type(slot) is not int or not 0 <= slot < len(spec.slots):
        raise ValueError("unassigned ICP slot")
    case, arm, _ = spec.slots[slot]
    if (job["batch_id"], job["mode"], job["harness_commit"], job["scenario_id"], job["model"],
        job["budget_microusd"]) != (spec.batch_id, "live", SOURCE, case["scenario_id"], arm["model"], icp.CAP):
        raise ValueError("ICP lease differs from the frozen slot")


def run(spec, intake, database, objects, transport, pricing, owner_lookup, epoch, before_claim=None, on_settled=None):
    job, prices = claim_at_current_price(partial(intake.claim_pool, spec, SOURCE), pricing, before_claim=before_claim)
    if not job:
        return 0
    try:
        assigned(spec, job)
        job_reward_rate(job)
        if job["price_microusd"] != 0 or owner_lookup(job["miner_hotkey"]).coldkey != job["owner_coldkey"]:
            raise ValueError("unexpected ICP funding owner or quote")
        adapter = CollectionBroker(intake, database, transport, job, prices, routes=spec.routes)
        model, cid = job["model"], job["scenario_id"]
        saved = {}
        def record(request_id, req_hash, resp_hash, status, charge, generation_id, wire, response):
            icp.check_wire(model, cid, icp.DECISIONS if model == icp.JEV else icp.CHAT, wire)
            if (request_id != "icp-" + cid or req_hash != sha256(wire).hexdigest()
                    or resp_hash != sha256(response).hexdigest() or status != 200 or not generation_id
                    or type(charge) is not int or not 0 < charge <= icp.CAP or saved):
                raise ValueError("unverified original ICP exchange")
            saved.update(request_sha256=req_hash, response_sha256=resp_hash, cost_microusd=charge,
                         generation_id=generation_id, response=response.decode("utf-8"))
        adapter.record_exchange = record
        start = monotonic_ns()
        result = adapter.icp_decision()
        elapsed_ms = (monotonic_ns() - start) // 1_000_000
        action = icp.choice(model, result)
        usage = adapter.usage()
        if (not saved or json.loads(saved["response"]) != result or usage["settled_microusd"] != saved["cost_microusd"]
                or usage["inflight_calls"] or usage["reserved_or_uncertain_microusd"]
                or usage["providers"] != {"openrouter": {"used": 1, "inflight": 0}}):
            raise ValueError("ICP exchange differs from original settled calls")
        record_ref = store_artifact(objects, spec.batch_id, job["job_id"], "icp-decision",
            dict(saved, job_id=job["job_id"], batch_id=spec.batch_id, slot=job["slot"], case_id=cid,
                 model=model, action=action, elapsed_ms=elapsed_ms))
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


def report(jobs, objects):
    spec = load(icp.manifest())
    bank = icp.cases()
    observed, actions, costs, times, failed = set(), {}, {}, {}, {}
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
        if ((receipt["job_id"], receipt["batch_id"], receipt["slot"], receipt["model"], receipt["case_id"]) !=
                (job["job_id"], spec.batch_id, job["slot"], m, cid)
                or receipt["request_sha256"] != icp.request_hashes()[m, cid]
                or sha256(receipt["response"].encode()).hexdigest() != receipt["response_sha256"]
                or receipt["action"] != icp.choice(m, json.loads(receipt["response"]))):
            raise ValueError("ICP result differs from its immutable evidence")
        actions[m, cid] = receipt["action"]
        costs[m, cid] = receipt["cost_microusd"]
        times.setdefault(m, []).append(receipt["elapsed_ms"])
    result = {}
    for m in icp.ROUTES:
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
        billed = sum(charge for (model, cid), charge in costs.items() if model == m)
        result[m] = {"assigned": len(bank), "verified": complete, "correct": len(correct),
                     "false_submits_on_verified": false_submits, "missed_submits_on_verified": missed_submits,
                     "failed": failed.get(m, 0), "unissued_or_running": len(bank)-complete-failed.get(m, 0),
                     "pairs": pairs, "verified_call_cost_microusd": billed,
                     "total_microusd_per_correct": billed / len(correct) if complete == len(bank) and correct else None,
                     "p95_completed_ms": latency[(95*len(latency)+99)//100-1] if latency else None}
    mini = {cid for model, cid in actions if model == icp.MINI}
    jev = {cid for model, cid in actions if model == icp.JEV}
    matched = mini & jev
    mini_correct = {cid for cid in matched if actions[icp.MINI, cid] == bank[cid][1]}
    jev_correct = {cid for cid in matched if actions[icp.JEV, cid] == bank[cid][1]}
    edit_sizes = Counter(bank[cid][2] for cid in matched)
    paired = {
        "coverage": {"both_verified": len(matched), "mini_only_verified": len(mini - jev),
                     "jev_only_verified": len(jev - mini), "neither_verified": len(bank) - len(mini | jev)},
        "exact_action": {"both_correct": len(mini_correct & jev_correct),
                         "mini_only_correct": len(mini_correct - jev_correct),
                         "jev_only_correct": len(jev_correct - mini_correct),
                         "neither_correct": len(matched - mini_correct - jev_correct)},
        "completed_edit_pairs": sum(count == 2 for count in edit_sizes.values()),
        "verified_cost_microusd": {model: sum(costs[model, cid] for cid in matched) for model in icp.ROUTES},
    }
    return {"batch": spec.batch_id, "evaluation_only": True, "models": result, "paired_with_jev": paired}
