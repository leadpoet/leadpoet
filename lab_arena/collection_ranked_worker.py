"""Execute and replay a matched campaign on a single governed miner lease."""
from collections import Counter
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

from lab_arena import collection_ranked_campaign as native
from lab_arena import ranked_cases, ranked_campaign
from lab_arena.collection_ranked_spec import batch_id
from lab_arena.collection_broker import CollectionBroker
from lab_arena.collection_evaluation_costs import failed_summary
from lab_arena.collection_experiment import finish_pool_job
from lab_arena.collection_journal import CampaignExchanges, interrupted_usage
from lab_arena.collection_pool import POOL_PAYMENT_RULE, job_reward_rate
from lab_arena.collection_prices import claim_at_current_price
from lab_arena.collection_workflow import read_artifact, store_artifact


def installed_harness(inputs):
    if inputs is None:
        raise ValueError("ranked evaluation requires the pinned Poet fixture checkout")
    return native.load_harness(Path(inputs) / "ranked-prospecting" / ranked_cases.HARNESS_COMMIT
                               / "harness" / "campaign-fixtures")


def _episode_contract(seconds):
    if seconds == ranked_campaign.SECONDS_PER_EPISODE:
        return ranked_campaign

    class _ExtendedContract:
        SECONDS_PER_EPISODE = seconds

        def __getattr__(self, name):
            return getattr(ranked_campaign, name)

    return _ExtendedContract()


def _provider_route_overrides(routes):
    overrides = {
        model: route for model, route in (routes or {}).items()
        if ranked_campaign.ALL_ROUTES.get(model) != route
    }
    return overrides or None


def replay(fixture, model, exchanges, *, public_actions=False, checks=None, seconds_per_episode=None,
           provider_routes=None):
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

    extra = {"contract": _episode_contract(seconds_per_episode)} if (
        seconds_per_episode is not None and seconds_per_episode != ranked_campaign.SECONDS_PER_EPISODE
    ) else {}
    run_kwargs = {**extra, **({"checks": checks} if checks else {})}
    if provider_routes:
        run_kwargs["provider_routes"] = provider_routes
    grade = native.run_case(fixture, model, original, public_actions=public_actions, **run_kwargs)
    if next(remaining, None) is not None or grade["counts"]["requests"] != len(exchanges):
        raise ValueError("ranked replay did not consume all original provider exchanges")
    return grade


def _report_attempts(results, attempts):
    # The same model can run on both sides of a submit-checks comparison.
    for arm, jobs in attempts.items():
        outcomes = Counter(job["status"] for job in jobs)
        failures = [job for job in jobs if job["status"] in ("failed", "rejected")]
        results[arm].update(assigned=len(jobs), outcomes=dict(outcomes), **failed_summary(failures))


def report_jobs(harness, jobs, objects, *, public_actions=False, bounded_actions=False, gate0=False, sol_sonnet=False,
                open27b=False, qwen_sol=False, mini_qwen=False, kimi_flash=False, small_nemotron=False,
                mini_luna=False, mini_canary=None, small_nemotron_recovery=False,
                sonnet_kimi_recovery=False, cohort=None):
    from lab_arena.collection_ranked_spec import load, plan
    manifest, batch, _ = plan(
        public_actions=public_actions,
        bounded_actions=bounded_actions,
        gate0=gate0,
        sol_sonnet=sol_sonnet,
        open27b=open27b,
        qwen_sol=qwen_sol,
        mini_qwen=mini_qwen,
        kimi_flash=kimi_flash,
        small_nemotron=small_nemotron,
        mini_luna=mini_luna,
        small_nemotron_recovery=small_nemotron_recovery,
        sonnet_kimi_recovery=sonnet_kimi_recovery,
        cohort=cohort,
    )
    routes = _provider_route_overrides(load(manifest).routes)
    episode_seconds = manifest["settings"]["seconds_per_campaign"]
    sol_sonnet_mode = sol_sonnet
    kimi_flash_mode = kimi_flash
    small_nemotron_mode = small_nemotron or small_nemotron_recovery
    bounded = (bounded_actions or gate0 or sol_sonnet_mode or sonnet_kimi_recovery or open27b or qwen_sol or mini_qwen
               or kimi_flash_mode or small_nemotron_mode or mini_luna)
    strict_schema = (gate0 or sol_sonnet_mode or sonnet_kimi_recovery or open27b or qwen_sol or mini_qwen
                     or kimi_flash_mode or small_nemotron_mode or mini_luna)
    cases = ranked_cases.cases(bounded)
    models = (
        ranked_campaign.GATE0_MODELS
        if gate0
        else (
            (ranked_campaign.RANKED_SONNET_KIMI_RECOVERY_MODELS
             if sonnet_kimi_recovery else ranked_campaign.RANKED_SOL_SONNET_MODELS)
            if sol_sonnet_mode or sonnet_kimi_recovery
            else (
                ranked_campaign.RANKED_OPEN27B_MODELS
                if open27b
                else (
                    ranked_campaign.RANKED_QWEN_SOL_MODELS
                    if qwen_sol
                    else (
                        ranked_campaign.RANKED_MINI_QWEN_MODELS
                        if mini_qwen
                        else (
                            ranked_campaign.RANKED_KIMI_FLASH_MODELS
                            if kimi_flash_mode
                            else (
                                ranked_campaign.RANKED_SMALL_NEMOTRON_MODELS
                                if small_nemotron_mode
                                else (
                                    ranked_campaign.RANKED_MINI_LUNA_MODELS
                                    if mini_luna
                                    else ranked_campaign.MODELS
                                )
                            )
                        )
                    )
                )
            )
        )
    )
    results = {model: {"finished_verified": 0, "lead_slots_graded": 0, "accepted_leads": 0,
                       "violations": 0, "settled_microusd_on_verified": 0}
               for model in models}
    attempts = {model: [] for model in models}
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
        attempts[model].append(job)
        if job["status"] != "accepted":
            continue
        row = results[model]
        artifact = read_artifact(objects, batch, job["job_id"], "ranked-evaluation",
                                 {"sha256": job["artifact_sha256"]}, 128 << 20)
        fixture = native.load_case(harness, case.market, case.seed, bounded_actions=bounded, strict_schema=strict_schema)
        replay_kw = {"seconds_per_episode": episode_seconds} if episode_seconds != ranked_campaign.SECONDS_PER_EPISODE else {}
        if routes:
            replay_kw["provider_routes"] = routes
        grade = replay(
            fixture, model, artifact["exchanges"], public_actions=public_actions or bounded, **replay_kw,
        )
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
    _report_attempts(results, attempts)
    paired_slots = [slot for slot in range(0, 72, 2) if slot in accepted_by_slot and slot+1 in accepted_by_slot]
    paired = {model: sum(accepted_by_slot[slot+i] for slot in paired_slots)
              for i, model in enumerate(models)}
    if gate0 or mini_qwen or mini_luna:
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


def _handed_in(grade):
    """A list reached the campaign: the model's own submit, or the checks handing in the list they held back."""
    return grade["finish"] == "submitted" or bool(grade.get("checks", {}).get("closed"))


def report_submit_checks(harness, jobs, objects, *, qwen=False):
    """Read the submit-checks roster as pairs: slot 2n is the original loop, slot 2n+1 ran behind the checks."""
    from lab_arena import ranked_checks
    from lab_arena.collection_ranked_spec import plan
    manifest, batch, _ = plan(qwen_submit_checks=True) if qwen else plan(submit_checks=True)
    target_model = ranked_campaign.QWEN27B if qwen else ranked_campaign.MINI
    episode_seconds = manifest["settings"]["seconds_per_campaign"]
    cases = ranked_cases.cases(True)
    arms = ("control", "checks")
    results = {arm: {"finished_verified": 0, "lead_slots_graded": 0, "returned_leads": 0,
                     "accepted_leads": 0, "wrong_leads": 0, "violations": 0, "settled_microusd_on_verified": 0,
                     "finishes": {}, "campaigns_with_a_flagged_first_list": 0,
                     "flagged_in_first_list": {}, "sent_back": 0, "left_out": 0,
                     "ended_with_a_list_held_back": 0, "check_errors": 0}
               for arm in arms}
    attempts = {arm: [] for arm in arms}
    seen, ended, by_slot, verified_submissions = set(), set(), {}, set()
    for job in jobs:
        slot = job["slot"]
        if type(slot) is not int or not 0 <= slot < 72 or slot in seen:
            raise ValueError("invalid or duplicated ranked job slot")
        seen.add(slot)
        if job["status"] != "running":
            ended.add(slot)
        case, checked = cases[slot // 2], bool(slot % 2)
        if (job["batch_id"], job["model"], job["scenario_id"]) != (batch, target_model, f"RP-s{case.ordinal}"):
            raise ValueError("ranked report job differs from native roster")
        arm = arms[slot % 2]
        attempts[arm].append(job)
        if job["status"] != "accepted":
            continue
        row = results[arm]
        artifact = read_artifact(objects, batch, job["job_id"], "ranked-evaluation",
                                 {"sha256": job["artifact_sha256"]}, 128 << 20)
        fixture = native.load_case(harness, case.market, case.seed, bounded_actions=True, strict_schema=True)
        grade = replay(fixture, target_model, artifact["exchanges"], public_actions=True,
                       checks="block" if checked else None, seconds_per_episode=episode_seconds)
        if ((artifact["slot"], artifact["job_id"]) != (slot, job["job_id"])
                or any(grade[k] != artifact["grade"][k] for k in grade if k != "seconds")
                or sum(exchange["cost_microusd"] for exchange in artifact["exchanges"]) != artifact["settled_microusd"]):
            raise ValueError("ranked report differs from original exchanges or costs")
        # The original loop is replayed once more with the checks only counting, so both arms report what
        # their first list broke. That replay sends the same requests and changes nothing.
        counted = grade["checks"] if checked else replay(
            fixture, target_model, artifact["exchanges"], public_actions=True, checks="shadow",
            seconds_per_episode=episode_seconds)["checks"]
        returned = min(grade["submitted"], 20)
        outcome = {"accepted_leads": grade["accepted"], "wrong_leads": returned - grade["accepted"],
                   "violations": len(grade["violations"]), "settled_microusd": artifact["settled_microusd"]}
        row["finished_verified"] += 1
        row["lead_slots_graded"] += 20
        row["returned_leads"] += returned
        row["settled_microusd_on_verified"] += artifact["settled_microusd"]
        for key in ("accepted_leads", "wrong_leads", "violations"):
            row[key] += outcome[key]
        row["finishes"][grade["finish"]] = row["finishes"].get(grade["finish"], 0) + 1
        first = counted["attempts"][0]["rules"] if counted["attempts"] else {}
        row["campaigns_with_a_flagged_first_list"] += bool(first)
        for rule, count in first.items():
            row["flagged_in_first_list"][rule] = row["flagged_in_first_list"].get(rule, 0) + count
        row["sent_back"] += counted["sent_back"]
        row["left_out"] += counted["removed"]
        row["ended_with_a_list_held_back"] += counted["closed"]
        row["check_errors"] += counted["errors"]
        by_slot[slot] = outcome
        if _handed_in(grade) and artifact["settled_microusd"] > 0:
            verified_submissions.add(slot)
    _report_attempts(results, attempts)
    pairs = [slot for slot in range(0, 72, 2) if slot in by_slot and slot + 1 in by_slot]
    keys = ("accepted_leads", "wrong_leads", "violations", "settled_microusd")
    matched = {arm: {key: sum(by_slot[slot + i][key] for slot in pairs) for key in keys}
               for i, arm in enumerate(arms)}
    for totals in matched.values():
        totals["accepted_minus_wrong"] = totals["accepted_leads"] - totals["wrong_leads"]
    # The matched cases leave out a campaign that one arm did not finish. So that an arm cannot look better
    # by failing on its worst campaigns, the second difference keeps every campaign both arms have ended and
    # counts an arm that ended without a verified result as no leads.
    both_ended = [slot for slot in range(0, 72, 2) if {slot, slot + 1} <= ended]
    every = {arm: {key: sum(by_slot.get(slot + i, {}).get(key, 0) for slot in both_ended) for key in keys[:3]}
             for i, arm in enumerate(arms)}
    for totals in every.values():
        totals["accepted_minus_wrong"] = totals["accepted_leads"] - totals["wrong_leads"]
    return {"batch": batch, "use": "evaluation_only", "checks_policy": ranked_checks.POLICY, "total_slots": 72,
            "arms": results, "both_canary_submissions_and_bills_verified": {0, 1} <= verified_submissions,
            "matched_cases_verified": len(pairs), "on_matched_cases": matched,
            "checks_minus_control_on_matched_cases": (
                {key: matched["checks"][key] - matched["control"][key] for key in matched["checks"]}
                if pairs else None),
            "campaigns_ended_in_both_arms": len(both_ended),
            "ended_without_a_verified_result": {
                arm: [f"RP-s{slot // 2 + 1}" for slot in sorted(ended - set(by_slot)) if slot % 2 == i]
                for i, arm in enumerate(arms)},
            "checks_minus_control_counting_an_unverified_arm_as_no_leads": (
                {key: every["checks"][key] - every["control"][key] for key in every["checks"]}
                if both_ended else None),
            "per_matched_case": [{"scenario_id": f"RP-s{slot // 2 + 1}",
                                  "control": by_slot[slot], "checks": by_slot[slot + 1]} for slot in pairs]}


def execute(spec, harness, intake, database, objects, transport, pricing, owner_lookup, epoch,
            before_claim=None, on_settled=None):
    job, prices = claim_at_current_price(partial(intake.claim_pool, spec, ranked_cases.HARNESS_COMMIT),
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
            *(batch_id(sonnet_kimi_recovery=True, cohort=name)
              for name in ranked_campaign.RANKED_SONNET_KIMI_RECOVERY_ROUTES_BY_COHORT),
            batch_id(open27b=True),
            batch_id(qwen_sol=True),
            batch_id(mini_qwen=True),
            batch_id(kimi_flash=True),
            batch_id(small_nemotron=True),
            batch_id(mini_luna=True),
            batch_id(submit_checks=True),
            batch_id(qwen_submit_checks=True),
        ) or spec.raw.get("settings", {}).get("prompt_policy") == "bounded_actions_v3"
        checks = None
        if "checks" in arm:
            from lab_arena import ranked_checks
            if arm["checks"] != ranked_checks.POLICY:
                raise ValueError("unknown ranked checks policy")
            checks = "block"
        strict_schema = spec.raw.get("action_schema_sha256") == ranked_cases.STRICT_ACTION_SCHEMA_SHA256
        fixture = native.load_case(harness, case["market"], case["seed"], bounded_actions=bounded, strict_schema=strict_schema)
        adapter = CollectionBroker(intake, database, transport, job, prices, routes=spec.routes, objects=objects)

        def capture(req, req_hash, resp_hash, status, cost, generation, wire, response, *, vault_receipt=None):
            if (req != f"eval-{len(exchanges)}" or status != 200 or type(cost) is not int or cost < 0
                    or not generation or sha256(wire).hexdigest() != req_hash
                    or sha256(response).hexdigest() != resp_hash):
                raise ValueError("invalid original ranked exchange")
            campaign_calls.append(req, req_hash, resp_hash, cost, generation, response, vault_receipt)

        adapter.record_exchange = capture
        episode_seconds = spec.raw.get("settings", {}).get(
            "seconds_per_campaign", ranked_campaign.SECONDS_PER_EPISODE
        )
        deadline = monotonic() + episode_seconds
        extended_episode = episode_seconds > ranked_campaign.SECONDS_PER_EPISODE
        min_call_window = 45 if extended_episode else 1
        max_call_seconds = (
            (300 if model == ranked_campaign.QWEN27B else 240)
            if extended_episode
            else 100
        )

        def generate(body):
            remaining = deadline - monotonic()
            if remaining < min_call_window:
                raise TimeoutError("campaign time limit")
            return adapter.ranked_evaluation_call(len(exchanges), body, min(max_call_seconds, remaining))

        public_actions = bounded or spec.batch_id == batch_id(True)
        arm_rule = {"checks": checks} if checks else {}
        ext_run = {"contract": _episode_contract(episode_seconds)} if episode_seconds != ranked_campaign.SECONDS_PER_EPISODE else {}
        ext_replay = {"seconds_per_episode": episode_seconds} if episode_seconds != ranked_campaign.SECONDS_PER_EPISODE else {}
        route_overrides = _provider_route_overrides(spec.routes)
        native_kwargs = {**ext_run, **arm_rule}
        if route_overrides:
            native_kwargs["provider_routes"] = route_overrides
        grade = native.run_case(
            fixture, model, generate, public_actions=public_actions, **native_kwargs,
        )
        if grade["finish"] not in {"submitted", "step_limit", "invalid_actions", "output_limit"}:
            raise ValueError("ranked campaign ended with an operational failure")
        checked = replay(
            fixture, model, exchanges, public_actions=public_actions, provider_routes=route_overrides,
            **ext_replay, **arm_rule,
        )
        if any(checked[key] != grade[key] for key in grade if key != "seconds"):
            raise ValueError("ranked campaign grade differs from replay")
        total = sum(row["cost_microusd"] for row in exchanges)
        usage = adapter.usage()
        if (not 0 < total <= job["budget_microusd"] or usage["settled_microusd"] != total
                or usage["reserved_or_uncertain_microusd"] or usage["inflight_calls"]
                or usage["providers"] != {"openrouter": {"used": len(exchanges), "inflight": 0}}):
            raise ValueError("ranked campaign has an incomplete miner bill")
        cohort = spec.raw.get("settings", {}).get("cohort")
        require_canary_submit = cohort not in (
            "gate0_mini_sol_v5", "qwen_sol_v1",
            "mini_qwen_v1", "mini_qwen_v2", "mini_qwen_v3", "mini_qwen_v4", "mini_qwen_v5",
            "kimi_flash_v1", "kimi_flash_v2", "kimi_flash_v3",
            "small_nemotron_v1", "small_nemotron_v2", "small_nemotron_v3",
            "mini_luna_v1",
            # The control arm is the untuned Mini/Qwen that Gate 0 v5 / Mini+Qwen exempted after RP-s1 canaries.
            "mini_submit_checks_v2", "mini_submit_checks_v3", "qwen_submit_checks_v1",
        )
        if slot < 2 and require_canary_submit and not _handed_in(grade):
            raise ValueError("ranked canary did not produce a terminal submission")
        ref = store_artifact(objects, spec.batch_id, job["job_id"], "ranked-evaluation",
                             {"job_id": job["job_id"], "slot": slot, "grade": grade,
                              "exchanges": exchanges, "settled_microusd": total})
    except Exception:
        evidence = None
        try:
            usage = interrupted_usage(adapter)
            if exchanges or usage:
                evidence = store_artifact(objects, spec.batch_id, job["job_id"], "ranked-interruption",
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
    return 1
