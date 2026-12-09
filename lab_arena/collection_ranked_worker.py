"""Execute and replay a matched campaign on a single governed miner lease."""
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

from lab_arena import collection_ranked_campaign as native
from lab_arena import ranked_cases, ranked_campaign
from lab_arena.collection_ranked_spec import batch_id
from lab_arena.collection_broker import CollectionBroker
from lab_arena.collection_experiment import finish_pool_job
from lab_arena.collection_pool import POOL_PAYMENT_RULE, job_reward_rate
from lab_arena.collection_prices import claim_at_current_price
from lab_arena.collection_workflow import read_artifact, store_artifact


def installed_harness(inputs):
    if inputs is None:
        raise ValueError("ranked evaluation requires the pinned Poet fixture checkout")
    return native.load_harness(Path(inputs) / "ranked-prospecting" / ranked_cases.HARNESS_COMMIT
                               / "harness" / "campaign-fixtures")


def replay(fixture, model, exchanges, *, public_actions=False):
    remaining = iter(exchanges)
    seen = set()

    def original(body):
        record = next(remaining, None)
        if (record is None or record["id"] != f"eval-{len(seen)}"
                or record["request_sha256"] != ranked_campaign.digest(body)
                or record["response_sha256"] != sha256(record["response"].encode()).hexdigest()
                or not record["generation_id"] or record["generation_id"] in seen):
            raise ValueError("ranked replay differs from the original provider exchange")
        seen.add(record["generation_id"])
        return json.loads(record["response"])

    grade = native.run_case(fixture, model, original, public_actions=public_actions)
    if next(remaining, None) is not None or grade["counts"]["requests"] != len(exchanges):
        raise ValueError("ranked replay did not consume all original provider exchanges")
    return grade


def report_jobs(harness, jobs, objects, *, public_actions=False, bounded_actions=False, gate0=False, sol_sonnet=False, mini_canary=None):
    batch = batch_id(public_actions, bounded_actions=bounded_actions, gate0=gate0, sol_sonnet=sol_sonnet)
    bounded = bounded_actions or gate0 or sol_sonnet
    strict_schema = gate0 or sol_sonnet
    cases = ranked_cases.cases(bounded)
    models = (
        ranked_campaign.GATE0_MODELS
        if gate0
        else (ranked_campaign.RANKED_SOL_SONNET_MODELS if sol_sonnet else ranked_campaign.MODELS)
    )
    results = {model: {"assigned": 0, "finished_verified": 0, "lead_slots_graded": 0, "accepted_leads": 0,
                       "violations": 0, "settled_microusd_on_verified": 0, "outcomes": {}}
               for model in models}
    seen = set()
    accepted_by_slot = {}
    verified_submissions = set()
    max_slots = 2 if bounded_actions else 72
    for job in jobs:
        slot = job["slot"]
        if type(slot) is not int or not 0 <= slot < max_slots or slot in seen:
            raise ValueError("invalid or duplicated ranked job slot")
        seen.add(slot)
        case, model = cases[slot // 2], models[slot % 2]
        if (job["batch_id"], job["model"], job["scenario_id"]) != (batch, model, f"RP-s{case.ordinal}"):
            raise ValueError("ranked report job differs from native roster")
        row = results[model]
        row["assigned"] += 1
        status = job["status"]
        row["outcomes"][status] = row["outcomes"].get(status, 0) + 1
        if status != "accepted":
            continue
        artifact = read_artifact(objects, batch, job["job_id"], "ranked-evaluation",
                                 {"sha256": job["artifact_sha256"]}, 128 << 20)
        fixture = native.load_case(harness, case.market, case.seed, bounded_actions=bounded, strict_schema=strict_schema)
        grade = replay(fixture, model, artifact["exchanges"], public_actions=public_actions or bounded)
        if ((artifact["slot"], artifact["job_id"]) != (slot, job["job_id"])
                or any(grade[k] != artifact["grade"][k] for k in grade if k != "seconds")
                or sum(exchange["cost_microusd"] for exchange in artifact["exchanges"]) != artifact["settled_microusd"]):
            raise ValueError("ranked report differs from original exchanges or costs")
        row["finished_verified"] += 1
        row["lead_slots_graded"] += 20
        row["accepted_leads"] += grade["accepted"]
        row["violations"] += len(grade["violations"])
        row["settled_microusd_on_verified"] += artifact["settled_microusd"]
        accepted_by_slot[slot] = grade["accepted"]
        if grade.get("finish") == "submitted" and artifact["settled_microusd"] > 0:
            verified_submissions.add(slot)
    paired_slots = [slot for slot in range(0, 72, 2) if slot in accepted_by_slot and slot+1 in accepted_by_slot]
    paired = {model: sum(accepted_by_slot[slot+i] for slot in paired_slots)
              for i, model in enumerate(models)}
    if gate0:
        mini = paired[ranked_campaign.MINI] if paired_slots else None
    else:
        mini = None if bounded_actions else sum(ranked_cases.MINI_RANKED_ACCEPTED[slot // 2] for slot in paired_slots)
        if bounded_actions and paired_slots == [0]:
            mini = mini_canary
    scope_cases = 1 if bounded_actions else len(cases)
    for row in results.values():
        row["requested_lead_slots"] = scope_cases * 20
        row["total_microusd_per_accepted_lead"] = (
            row["settled_microusd_on_verified"] / row["accepted_leads"]
            if row["finished_verified"] == scope_cases and row["accepted_leads"] else None)
    return {"batch": batch, "use": "evaluation_only", "total_slots": scope_cases * 2, "models": results,
            **({"both_canary_submissions_and_bills_verified": {0, 1} <= verified_submissions}
               if bounded else {}),
            "matched_cases_verified": len(paired_slots), "accepted_leads_on_matched_cases": paired,
            "mini_accepted_on_matched_cases": mini,
            "accepted_lead_difference_vs_mini": {
                model: accepted - mini if paired_slots and mini is not None else None for model, accepted in paired.items()}}


def execute(spec, harness, intake, database, objects, transport, pricing, owner_lookup, epoch,
            before_claim=None, on_settled=None):
    job, prices = claim_at_current_price(partial(intake.claim_pool, spec, ranked_cases.HARNESS_COMMIT),
                                         pricing, before_claim=before_claim)
    if not job:
        return 0
    exchanges = []
    grade = None
    ref = None
    try:
        slot = job["slot"]
        if type(slot) is not int or not 0 <= slot < len(spec.slots):
            raise ValueError("invalid ranked evaluation slot")
        case, arm, _ = spec.slots[slot]
        model = arm["model"]
        if job_reward_rate(job) != spec.raw["reward_rate_bps"]:
            raise ValueError("ranked campaign requires the signed 1.30x reward rate")
        if ((job["batch_id"], job["model"], job["scenario_id"], job["mode"], job["harness_commit"],
             job["budget_microusd"], job["price_microusd"]) !=
            (spec.batch_id, model, case["scenario_id"], "live", ranked_cases.HARNESS_COMMIT,
             ranked_campaign.CAPS_MICROUSD[model], 0)
                or owner_lookup(job["miner_hotkey"]).coldkey != job["owner_coldkey"]):
            raise ValueError("ranked job differs from its original lease")
        bounded = spec.batch_id in (
            batch_id(bounded_actions=True),
            batch_id(gate0=True),
            batch_id(sol_sonnet=True),
        )
        strict_schema = spec.raw.get("action_schema_sha256") == ranked_cases.STRICT_ACTION_SCHEMA_SHA256
        fixture = native.load_case(harness, case["market"], case["seed"], bounded_actions=bounded, strict_schema=strict_schema)
        adapter = CollectionBroker(intake, database, transport, job, prices, routes=spec.routes)

        def capture(req, req_hash, resp_hash, status, cost, generation, wire, response):
            if (req != f"eval-{len(exchanges)}" or status != 200 or type(cost) is not int or cost < 0
                    or not generation or sha256(wire).hexdigest() != req_hash
                    or sha256(response).hexdigest() != resp_hash):
                raise ValueError("invalid original ranked exchange")
            exchanges.append({"id": req, "request_sha256": req_hash, "response_sha256": resp_hash,
                              "cost_microusd": cost, "generation_id": generation, "response": response.decode()})

        adapter.record_exchange = capture
        deadline = monotonic() + ranked_campaign.SECONDS_PER_EPISODE

        def generate(body):
            timeout = min(100, deadline - monotonic())
            if timeout < 1:
                raise TimeoutError("campaign time limit")
            return adapter.ranked_evaluation_call(len(exchanges), body, timeout)

        public_actions = bounded or spec.batch_id == batch_id(True)
        grade = native.run_case(fixture, model, generate, public_actions=public_actions)
        if grade["finish"] not in {"submitted", "step_limit", "invalid_actions", "output_limit"}:
            raise ValueError("ranked campaign ended with an operational failure")
        checked = replay(fixture, model, exchanges, public_actions=public_actions)
        if any(checked[key] != grade[key] for key in grade if key != "seconds"):
            raise ValueError("ranked campaign grade differs from replay")
        total = sum(row["cost_microusd"] for row in exchanges)
        usage = adapter.usage()
        if (not 0 < total <= job["budget_microusd"] or usage["settled_microusd"] != total
                or usage["reserved_or_uncertain_microusd"] or usage["inflight_calls"]
                or usage["providers"] != {"openrouter": {"used": len(exchanges), "inflight": 0}}):
            raise ValueError("ranked campaign has an incomplete miner bill")
        if slot < 2 and grade["finish"] != "submitted":
            raise ValueError("ranked canary did not produce a terminal submission")
        ref = store_artifact(objects, spec.batch_id, job["job_id"], "ranked-evaluation",
                             {"job_id": job["job_id"], "slot": slot, "grade": grade,
                              "exchanges": exchanges, "settled_microusd": total})
    except Exception:
        evidence = None
        try:
            if exchanges:
                evidence = store_artifact(objects, spec.batch_id, job["job_id"], "ranked-interruption",
                                          {"slot": job.get("slot"), "grade": grade, "exchanges": exchanges})
        finally:
            finish_pool_job(intake, database, job, "failed", {}, evidence["sha256"] if evidence else None, epoch)
            if on_settled:
                on_settled("failed")
        raise
    from lab_arena import collection_logging
    quality = {"training_status": "evaluation_only", "payment_rule": POOL_PAYMENT_RULE}
    try:
        finish_pool_job(intake, database, job, "accepted", quality, ref["sha256"], epoch)
    except (collection_logging.PromptStored, collection_logging.PromptCheckUnavailable):
        finish_pool_job(intake, database, job, "failed", {}, ref["sha256"], epoch)
        if on_settled:
            on_settled("failed")
        raise
    if on_settled:
        on_settled("accepted")
    return 1
