"""Run, replay and report P-panel units on single governed miner leases. Evaluation only.

A lease runs, replays and reports under its stage's action protocol (`p_spec.stage_protocol`). The
staged tree is the same for both protocols.
"""
import json
import subprocess
import sys
import time
from functools import partial
from hashlib import sha256
from pathlib import Path

from lab_arena import collection_p_panel_spec as p_spec
from lab_arena import p_panel_engine as engine
from lab_arena import p_panel_campaign as campaign
from lab_arena import p_panel_cases as cases
from lab_arena import p_panel_rescore as rescore_rules
from lab_arena.collection_broker import CollectionBroker
from lab_arena.collection_experiment import finish_pool_job
from lab_arena.collection_journal import CampaignExchanges, interrupted_usage
from lab_arena.collection_pool import POOL_PAYMENT_RULE, job_reward_rate
from lab_arena.collection_prices import claim_at_current_price
from lab_arena.collection_workflow import read_artifact, store_artifact
from lab_arena.ranked_campaign import SONNET

REPORT_SCHEMA = "collection.p-panel-report.v1"
EVALUATION_KIND = "p-panel-evaluation"
INTERRUPTION_KIND = "p-panel-interruption"
ARTIFACT_LIMIT = 128 << 20
# How long one provider call may wait. The unit's own clock (SECONDS_PER_UNIT) is read by
# run_case before each request, so the callback never ends a run early on that clock.
CALL_TIMEOUT_SECONDS = 300
_GRADE_FIELDS = ("finish", "passed", "score", "hard_fail", "turns", "requests", "input_tokens",
                 "output_tokens", "settled_microusd")
# Reasoning-off stages only: the per-row check that no reply reasoned (`reasoning_off_check`).
_REASONING_FIELDS = ("reasoning_off_verified", "replies_with_reasoning_text", "reasoning_tokens_reported",
                     "reasoning_tokens")


def verify_tree(root, protocol="v1"):
    """The engine's own check: exactly the manifest files with their pinned SHA-256, no link,
    no `__pycache__` and no other folder."""
    root = Path(root)
    if not root.is_dir():
        raise ValueError("staged P-panel tree is missing")
    try:
        engine.verify_tree(str(root), cases.manifest(protocol)["files"])
    except engine.EngineError as exc:
        raise ValueError("staged P-panel tree differs from the manifest: " + str(exc)) from None
    return root


def installed_root(inputs, protocol="v1"):
    if inputs is None:
        raise ValueError("P-panel evaluation requires the staged Poet tree under experiment-inputs")
    return verify_tree(cases.tree_root(cases.harness_root(inputs), protocol), protocol)


def stage_batches():
    return {p_spec.batch_id(stage): stage for stage in p_spec.ALL_STAGES}


def replay(root, unit, model, exchanges, recorded_finish=None, protocol="v1", reasoning_off=False,
           frozen_route=None, recorded_max_price=None):
    """Re-run one unit from its stored exchanges; each stored response must match its digest and bill."""
    if not isinstance(exchanges, list):
        raise ValueError("P-panel replay needs the stored exchanges")
    for record in exchanges:
        if (not isinstance(record, dict) or not isinstance(record.get("response"), str)
                or record.get("response_sha256") != sha256(record["response"].encode()).hexdigest()
                or type(record.get("cost_microusd")) is not int or record["cost_microusd"] < 0):
            raise ValueError("P-panel replay differs from the original provider exchange")
    return campaign.replay(root, unit, model, exchanges, recorded_finish=recorded_finish, protocol=protocol,
                           reasoning_off=reasoning_off, frozen_route=frozen_route,
                           recorded_max_price=recorded_max_price)


def reasoning_off_check(exchanges):
    """The per-row reasoning-off check: no reply carries reasoning text, and every reported
    `reasoning_tokens` is 0. Keeps only counts, never reply text."""
    traces = [campaign.reasoning_trace(json.loads(record["response"])) for record in exchanges]
    reported = [trace["reasoning_tokens"] for trace in traces if trace["reasoning_tokens"] is not None]
    with_text = sum(trace["reasoning_text"] for trace in traces)
    return {"reasoning_off_verified": bool(traces) and not with_text and not any(reported),
            "replies_with_reasoning_text": with_text, "reasoning_tokens_reported": len(reported),
            "reasoning_tokens": sum(reported)}


def _sent_ceiling(grade):
    """The max_price a stored grade recorded for its requests, or None for a grade without one."""
    provider = grade.get("provider")
    return provider.get("max_price") if isinstance(provider, dict) else None


def _same_grade(checked, grade):
    return set(checked) == set(grade) and all(checked[key] == grade[key] for key in grade if key != "seconds")


def _failed_bill(objects, batch, job):
    """Prefer current receipts. Offline, only a recorded bill can establish spending."""
    settled, complete = None, False
    if job.get("artifact_sha256"):
        link = {"sha256": job["artifact_sha256"]}
        try:
            artifact = read_artifact(objects, batch, job["job_id"], INTERRUPTION_KIND, link, ARTIFACT_LIMIT)
        except Exception:  # A logging failure after publication retains the checked evaluation instead.
            artifact = read_artifact(objects, batch, job["job_id"], EVALUATION_KIND, link, ARTIFACT_LIMIT)
            settled, complete = artifact["settled_microusd"], True
        else:
            if artifact.get("usage") is not None:
                settled, complete = _recorded_bill(artifact["usage"])
        if artifact["slot"] != job["slot"]:
            raise ValueError("P-panel artifact differs from its lease")
    if "unresolved" in job:
        settled, complete = job["miner_cost_microusd"], job["unresolved"] == 0
    if settled is not None and (type(settled) is not int or settled < 0):
        raise ValueError("P-panel failed lease has an invalid recorded bill")
    return (settled if settled or complete else None), complete


def _recorded_bill(usage):
    """Single-provider lease usage can include more calls than the captured replies."""
    error = "P-panel failed lease has an invalid recorded bill"
    if not isinstance(usage, dict):
        raise ValueError(error)
    cost, held, active = (usage.get(k) for k in ("settled_microusd", "reserved_or_uncertain_microusd", "inflight_calls"))
    if any(type(n) is not int or n < 0 for n in (cost, held, active)):
        raise ValueError(error)
    if "providers" not in usage:
        return cost, False  # Legacy subtotal without a complete provider breakdown.
    providers = usage["providers"]
    if providers == {} and not (cost or held or active):
        return 0, True
    calls = providers.get("openrouter") if isinstance(providers, dict) else None
    if (not isinstance(calls, dict) or set(providers) != {"openrouter"}
            or type(calls.get("used")) is not int or calls["used"] < max(1, active)
            or type(calls.get("inflight")) is not int or calls["inflight"] != active):
        raise ValueError(error)
    return cost, not (held or active)


def blinded_summary(report):
    """Receipts and costs per arm, never a pass, score or hard fail (Poet's price-check rule)."""
    arms = {}
    for row in report["rows"]:
        arm = arms.setdefault(row["model"], {"slots": 0, "status": {}, "finish": {}, "settled_microusd": 0,
                                             "incomplete_bills": 0,
                                             "requests": 0, "input_tokens": 0, "output_tokens": 0})
        arm["slots"] += 1
        arm["status"][row["status"]] = arm["status"].get(row["status"], 0) + 1
        if row["finish"] is not None:
            arm["finish"][row["finish"]] = arm["finish"].get(row["finish"], 0) + 1
        if row["status"] == "failed" and not row.get("billing_complete", row["settled_microusd"] is not None):
            arm["incomplete_bills"] += 1
        for key in ("settled_microusd", "requests", "input_tokens", "output_tokens"):
            arm[key] += row[key] or 0
    for arm in arms.values():
        if arm["incomplete_bills"] and not arm["settled_microusd"]:
            arm["settled_microusd"] = None
    summary = {"batch": report["batch"], "stage": report["stage"], "use": report["use"], "arms": arms}
    if "reasoning_off" in report:
        summary["reasoning_off"] = report["reasoning_off"]
    if "safety_retention" in report:
        summary["safety_retention"] = report["safety_retention"]
    return summary


def rescore(harness, requests, protocol="v1"):
    """Audited grades for stored P-panel runs (`p_panel_rescore.audited_unit`), one per (unit, contents, end)
    request, in order."""
    if not requests:
        return []
    files = cases.manifest(protocol)["files"]
    runner = Path(cases.__file__).with_name("p_panel_rescore_runner.py")
    body = "".join(json.dumps({"unit": unit, "contents": contents, "end": end, "files": files}) + "\n"
                   for unit, contents, end in requests)
    done = subprocess.run([sys.executable, "-I", "-S", "-B", str(runner), str(harness), protocol], input=body,
                          capture_output=True, text=True, timeout=cases.ENGINE_TIMEOUT_SECONDS * len(requests),
                          check=False)
    results = [json.loads(line) for line in done.stdout.splitlines() if line.strip()]
    if done.returncode or len(results) != len(requests) or any("error" in r for r in results):
        raise ValueError("P-panel audited re-score failed")
    return results


def report_jobs(harness, jobs, objects, stage, *, audit=False):
    """One row per slot of the stage, in slot order. Poet computes pass rates and gaps from it.

    With `audit`, v1 contact-P9 and contact-P10 rows also carry `audited`: the frozen grader's pass and hard fail
    beside the audited re-score (`p_panel_rescore`): wrong-alias releases as failures, the closing-summary flag
    and, on P10, the tie ruling. v2 heldout-P8 rows carry the P8 grader audit's two rulings beside the frozen
    grade (`p_panel_rescore.P8_RULE`), and the report adds `p8_audit`: the rule, its scope and per-model frozen
    and audited pass and serious-error counts.

    `accepted` rows come only from a replay-verified artifact. `failed` is a lease that ended
    without one; `not_run` is a slot with no finished lease. No verdict text or model content.
    """
    roster = p_spec.stage_roster(stage)
    batch, slots = roster.batch_id, roster.slots
    protocol = p_spec.stage_protocol(stage)
    off = p_spec.stage_reasoning_off(stage)
    retention = stage in p_spec.SOL_STAGES
    by_slot = {}
    for job in jobs:
        slot = job.get("slot")
        if type(slot) is not int or not 0 <= slot < len(slots) or slot in by_slot:
            raise ValueError("invalid or duplicated P-panel job slot")
        if (job["batch_id"], job["model"], job["scenario_id"]) != (batch, slots[slot][3], slots[slot][2]):
            raise ValueError("P-panel report job differs from the frozen roster")
        by_slot[slot] = job
    rows, pending = [], []
    for slot, (_, _, scenario, model, _, _) in enumerate(slots):
        unit = roster.unit_for_slot(slot)
        row = {"slot": slot, "unit": unit, "scenario_id": scenario, "model": model, "status": "not_run",
               **dict.fromkeys(_GRADE_FIELDS)}
        if off:
            row.update(dict.fromkeys(_REASONING_FIELDS))
        if retention:
            # Every Sol row ran (or would run) on an endpoint whose tier keeps safety retention, on the
            # route its roster froze (azure, or openai since December 15).
            row["safety_retention"] = "in_effect"
            row["route"] = p_spec.stage_routes(stage)[model]
        job = by_slot.get(slot)
        status = job["status"] if job else "running"
        if status == "accepted":
            artifact = read_artifact(objects, batch, job["job_id"], EVALUATION_KIND,
                                     {"sha256": job["artifact_sha256"]}, ARTIFACT_LIMIT)
            stored = artifact.get("grade")
            if (not isinstance(stored, dict)
                    or (artifact.get("slot"), artifact.get("job_id"), artifact.get("unit")) != (slot, job["job_id"], unit)):
                raise ValueError("P-panel artifact differs from its lease")
            # Rows replay on the route the stage's manifest froze, which a retired stage no longer serves
            # (Flash 1214 on Cloudflare, Kimi on baseten/fp8), with the price ceiling each unit was sent
            # with: a route's ceiling can change after its units ran (inceptron/fp8, December 18).
            grade = replay(harness, unit, model, artifact.get("exchanges"), stored.get("finish"), protocol, off,
                           p_spec.stage_routes(stage)[model], _sent_ceiling(stored))
            settled = sum(row["cost_microusd"] for row in artifact["exchanges"])
            if not _same_grade(grade, stored) or settled != artifact.get("settled_microusd"):
                raise ValueError("P-panel report differs from original exchanges or costs")
            row.update(status="accepted", finish=grade["finish"], passed=grade["passed"], score=grade["score"],
                       hard_fail=grade["hard_fail"], turns=grade["turns"], requests=grade["counts"]["requests"],
                       input_tokens=grade["counts"]["input_tokens"], output_tokens=grade["counts"]["output_tokens"],
                       settled_microusd=settled)
            if "reference_row" in grade:
                row["reference_row"] = grade["reference_row"]
            if off:
                row.update(reasoning_off_check(artifact["exchanges"]))
            if audit and rescore_rules.audited_unit(unit, protocol):
                contents, end = rescore_rules.contents_from_exchanges(artifact["exchanges"], grade["finish"])
                pending.append((row, (unit, contents, end)))
        elif status != "running":
            settled, complete = _failed_bill(objects, batch, job)
            row.update(status="failed", settled_microusd=settled, billing_complete=complete)
        rows.append(row)
    for (row, _), audited in zip(pending, rescore(harness, [request for _, request in pending], protocol)):
        if (audited["frozen_passed"], audited["frozen_hard_fail"]) != (row["passed"], row["hard_fail"]):
            raise ValueError("P-panel audited re-score differs from the replayed grade")
        row["audited"] = audited
    report = {"schema": REPORT_SCHEMA, "batch": batch, "stage": stage, "use": "evaluation_only",
              "harness_commit": cases.harness_commit(protocol), "cases_sha256": cases.pins(protocol)[0], "rows": rows}
    if retention:
        report["safety_retention"] = {"in_effect": True, "inputs": "synthetic", "training": "quarantined"}
    if any(row.get("audited", {}).get("rule") == rescore_rules.P8_RULE for row in rows):
        if (cases.HARNESS_COMMIT, cases.pins(protocol)[0]) != (rescore_rules.P8_SCOPE["harness_commit"],
                                                               rescore_rules.P8_SCOPE["cases_sha256"]):
            raise ValueError("heldout-P8 audit rulings are pinned to another harness or case bank")
        report["p8_audit"] = {"rule": rescore_rules.P8_RULE, "scope": dict(rescore_rules.P8_SCOPE),
                              "rulings": list(rescore_rules.P8_RULINGS),
                              "counts": rescore_rules.p8_counts(rows)}
    if off:
        # A teacher whose route ignored the off switch is reported on its own line: those rows show its
        # strength with thinking on and never answer the reasoning-off question. No reply text is kept.
        report["reasoning_off"] = {
            model: {"accepted": sum(1 for row in rows if row["model"] == model and row["status"] == "accepted"),
                    "verified": sum(1 for row in rows if row["model"] == model and row.get("reasoning_off_verified")),
                    "reasoning_kept": sum(1 for row in rows if row["model"] == model
                                          and row["status"] == "accepted" and not row.get("reasoning_off_verified"))}
            for model in roster.models}
    return report


def p8_stop_inputs(report, control):
    """The card's P8 stop-rule inputs for a heldout-P8 serving report, against Sonnet's rows in the audited
    Stage 1 `rerun` report (both written by `report_jobs(..., audit=True)`)."""
    if report.get("stage") not in p_spec.SERVING_P8_STAGES or "p8_audit" not in report:
        raise ValueError("P8 stop inputs need an audited heldout-P8 serving report")
    if (control.get("schema"), control.get("stage"), control.get("harness_commit"), control.get("cases_sha256"),
            control.get("p8_audit", {}).get("rule")) != (
            REPORT_SCHEMA, "rerun", report["harness_commit"], report["cases_sha256"], rescore_rules.P8_RULE):
        raise ValueError("P8 control must be the audited Stage 1 rerun report on the same harness and cases")
    sonnet = [row for row in control["rows"]
              if row["model"] == SONNET and row["unit"].startswith(rescore_rules.P8_PANEL + ":")]
    return rescore_rules.p8_stop_inputs(report["rows"], sonnet)


def stage_runnable(stage):
    """Whether the gateway still pays every model of a stage on the route the stage froze."""
    if stage in p_spec.RETIRED_STAGES:
        return False
    off = p_spec.stage_reasoning_off(stage)
    return all(route in campaign.live_routes(model, off) for model, route in p_spec.stage_routes(stage).items())


def _verified_draw(spec, job, owner_lookup):
    """Bind the loaded experiment and claimed lease to the same frozen slot."""
    stage = spec.raw["stage"]
    roster = p_spec.stage_roster(stage)
    slot = job["slot"]
    if type(slot) is not int or not 0 <= slot < len(roster.slots) or slot >= len(spec.slots):
        raise ValueError("invalid P-panel evaluation slot")
    if job_reward_rate(job) != spec.raw["reward_rate_bps"]:
        raise ValueError("P-panel evaluation requires the signed 1.30x reward rate")

    batch, _, scenario, model, repeat, cap = roster.slots[slot]
    unit = roster.unit_for_slot(slot)
    case, arm, loaded_repeat = spec.slots[slot]
    draw = (spec.batch_id, case["unit"], case["scenario_id"], arm["model"], loaded_repeat)
    lease = (job["batch_id"], job["scenario_id"], job["model"], job["mode"], job["harness_commit"],
             job["budget_microusd"], job["price_microusd"])
    if (draw != (batch, unit, scenario, model, repeat)
            or model not in (campaign.OFF_MODELS if p_spec.stage_reasoning_off(stage) else campaign.DEFAULT_MODELS)
            or lease != (batch, scenario, model, "live", cases.harness_commit(p_spec.stage_protocol(stage)), cap, 0)
            or owner_lookup(job["miner_hotkey"]).coldkey != job["owner_coldkey"]):
        raise ValueError("P-panel job differs from its original lease")
    return unit, model, p_spec.stage_protocol(stage), p_spec.stage_reasoning_off(stage)


def execute(spec, harness, intake, database, objects, transport, pricing, owner_lookup, epoch,
            before_claim=None, on_settled=None):
    if not stage_runnable(spec.raw.get("stage")):
        # A retired roster (Flash 1214 on Cloudflare) or one with a route no request names any more
        # (pro_kimi_p9p10_off's Kimi on baseten/fp8) is never claimed: the gateway would refuse its runs.
        return 0
    if spec.raw.get("stage") in p_spec.SOL_STAGES and callable(pricing):
        # A Sol roster is priced under its own named safety-retention allowance, and only it.
        pricing = partial(pricing, roster=spec.raw["stage"])
    job, prices = claim_at_current_price(partial(intake.claim_pool, spec,
                                                 cases.harness_commit(p_spec.stage_protocol(spec.raw["stage"]))),
                                         pricing, before_claim=before_claim)
    if not job:
        return 0
    campaign_calls = CampaignExchanges()
    exchanges = campaign_calls.turns
    grade = None
    ref = None
    adapter = None
    try:
        slot = job["slot"]
        unit, model, protocol, off = _verified_draw(spec, job, owner_lookup)
        adapter = CollectionBroker(intake, database, transport, job, prices, routes=spec.routes, objects=objects)

        def capture(req, req_hash, resp_hash, status, cost, generation, wire, response, *, vault_receipt=None):
            if (req != f"eval-{len(exchanges)}" or status != 200
                    or (cost is not None and (type(cost) is not int or cost < 0))
                    or not generation or sha256(wire).hexdigest() != req_hash
                    or sha256(response).hexdigest() != resp_hash):
                raise ValueError("invalid original P-panel exchange")
            if cost is None:
                from lab_arena.collection_checkpoint import require_private_evidence
                from lab_arena.collection_worker import _save_recovery_pointer

                # Billing still refuses the turn. Keep its permitted wire evidence outside the priced replay.
                require_private_evidence({"operation_id": "openrouter.chat", "effective_parameters": json.loads(wire)})
                require_private_evidence(json.loads(response))
                _save_recovery_pointer(objects, store_artifact, spec.batch_id, job["job_id"], f"wire-{req}", {
                    "run_id": job["job_id"], "request_id": req, "request_sha256": req_hash,
                    "response_sha256": resp_hash, "http_status": status, "miner_cost_microusd": None,
                    "provider_generation_id": generation, "request_utf8": wire.decode(), "body_utf8": response.decode(),
                    "vault_receipt": vault_receipt,
                })
                return
            campaign_calls.append(req, req_hash, resp_hash, cost, generation, response, vault_receipt)

        adapter.record_exchange = capture

        broker_ns = 0

        def generate(body):
            nonlocal broker_ns
            started = time.monotonic_ns()
            reply = adapter.p_panel_evaluation_call(len(exchanges), body, CALL_TIMEOUT_SECONDS)
            broker_ns += time.monotonic_ns() - started
            return reply

        # Requests name the stage's frozen route (Flash 1214's candidate stages each froze their own).
        frozen = p_spec.stage_routes(spec.raw["stage"])[model]
        opened = time.monotonic_ns()
        grade = campaign.run_case(harness, unit, model, generate, protocol=protocol, reasoning_off=off,
                                  frozen_route=frozen)
        generated = time.monotonic_ns()
        checked = replay(harness, unit, model, exchanges, grade["finish"], protocol, off, frozen)
        replayed = time.monotonic_ns()
        if not _same_grade(checked, grade):
            raise ValueError("P-panel grade differs from replay")
        total = sum(row["cost_microusd"] for row in exchanges)
        usage = adapter.usage()
        if (not 0 < total <= job["budget_microusd"] or usage["settled_microusd"] != total
                or usage["reserved_or_uncertain_microusd"] or usage["inflight_calls"]
                or usage["providers"] != {"openrouter": {"used": len(exchanges), "inflight": 0}}):
            raise ValueError("P-panel evaluation has an incomplete miner bill")
        billed = time.monotonic_ns()
        ref = store_artifact(objects, spec.batch_id, job["job_id"], EVALUATION_KIND,
                             {"job_id": job["job_id"], "slot": slot, "unit": unit, "grade": grade,
                              "exchanges": exchanges, "settled_microusd": total})
        stored = time.monotonic_ns()
    except Exception:
        evidence = None
        try:
            usage = interrupted_usage(adapter)
            if exchanges or usage:
                evidence = store_artifact(objects, spec.batch_id, job["job_id"], INTERRUPTION_KIND,
                                          {"slot": job.get("slot"), "grade": grade,
                                           "exchanges": campaign_calls.interrupted(),
                                           "usage": usage})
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
    # Aggregate phase timing only, after settlement. Broker time includes
    # vault, receipts and provider calls. Never expose prompts or job IDs.
    try:
        event = {"event": "collection_panel_settled", "calls": len(exchanges),
                 "engine_ms": (generated - opened - broker_ns) // 1_000_000,
                 "broker_ms": broker_ns // 1_000_000,
                 "replay_ms": (replayed - generated) // 1_000_000,
                 "usage_ms": (billed - replayed) // 1_000_000,
                 "store_ms": (stored - billed) // 1_000_000,
                 "settle_ms": (time.monotonic_ns() - stored) // 1_000_000}
        sys.stderr.write(json.dumps(event, separators=(",", ":")) + "\n")
    except (OSError, ValueError, AttributeError):
        pass
    return 1


__all__ = ["CALL_TIMEOUT_SECONDS", "EVALUATION_KIND", "INTERRUPTION_KIND", "REPORT_SCHEMA", "execute",
           "blinded_summary", "installed_root", "p8_stop_inputs", "reasoning_off_check", "replay", "report_jobs",
           "stage_batches", "verify_tree"]
