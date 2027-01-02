"""Run one bounded cohort on the trusted collection host. All network calls are metered."""

from __future__ import annotations

import argparse
from bisect import bisect_right
from lab_arena.collection_controls import ControlPack, PACK_SCHEMA
import json
import os
import re
import sys
import time
from tempfile import NamedTemporaryFile
from typing import NamedTuple
from functools import lru_cache, partial
from contextlib import closing, contextmanager, nullcontext, redirect_stdout, ExitStack
from pathlib import Path
from uuid import UUID, uuid5

from lab_arena import chain, collection_judge as judge, runtime_version
from lab_arena.broker import HttpxProviderTransport
from lab_arena.collection_prices import claim_at_current_price, endpoint_prices, prices_for_assignment
from lab_arena.collection_broker import (
    CollectionBroker,
    REFERENCE_MODEL,
    REFERENCE_ROUTE,
    batch_versions,
)
from lab_arena.collection_intake import (
    GENERATOR_ROUTES, LEGACY_COMPARISON_TERMS_HASH, MODELS, SYNTHETIC_TRAINING_TERMS_HASH,
    PAID_TASK_FAMILIES, PAID_WORKFLOW_TERMS_HASH, VERIFIED_PRICE_SCHEMA, VERIFIED_TASK_PRICE_SCHEMA, CollectionIntake, live_finney_arena,
)
from lab_arena.collection_worker import P7_PAYMENT_RULE, process_job, verify_paid_job
from lab_arena.collection_workflow import (
    CHAMPION_REV,
    POET_REV,
    comparison_revisions,
    build_scenario,
    workflow_sources,
)
from lab_arena.credentials import CredentialManager
from lab_arena.owner_admission import resolve_finalized_owner
from lab_arena.service import S3ObjectStore
from lab_arena.store import ArenaStoreError, ArenaStoreUnavailable, PostgrestTransport, safe_store_error_metadata


def paid_family(rule):
    if rule not in PAID_TASK_FAMILIES:
        raise ValueError("unknown verified workflow payment rule")
    return PAID_TASK_FAMILIES[rule]


def load_batch(raw, prompt):
    from lab_arena.collection_claims import protocol_of
    protocol_of(raw)
    agent, builder = comparison_revisions(raw)
    if set(raw) - {
        "research_index_sha256",
        "split_manifest",
        "panel_qualification_sha256",
        "claim_protocol",
        "capture_version",
        "thresholds",
        "terms_sha256",
        "reference_successor",
        "route_witness_sha256",
        "pricing_pilot",
        "control_artifacts",
        "claim_pack_sha256",
        "payment_rule",
        "fixed_quotes_microusd",
    } != {
        "mode",
        "seed",
        "routes",
        "scenario_ids",
        "budgets_microusd",
        "control_slots",
        "drift_slots",
        "name",
    }:
        raise ValueError("invalid batch manifest")
    if raw["mode"] not in {"pilot", "live"} or not re.fullmatch(
        r"[a-zA-Z0-9_-]{1,40}", raw["name"]
    ):
        raise ValueError("invalid collection batch")
    scenarios = raw["scenario_ids"]
    paid = "payment_rule" in raw
    terms = PAID_WORKFLOW_TERMS_HASH if paid else SYNTHETIC_TRAINING_TERMS_HASH
    if "terms_sha256" in raw and raw["terms_sha256"] != terms:
        raise ValueError("unrecognized synthetic collection training terms")
    if "terms_sha256" in raw and any(isinstance(s, str) and s.startswith("research-") for s in scenarios):
        raise ValueError("synthetic funding terms cannot authorize research")
    if (
        type(scenarios) is not list
        or not 1 <= len(scenarios) <= 4096
        or any(
            not isinstance(s, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", s)
            for s in scenarios
        )
        or len(scenarios) != len(set(scenarios))
    ):
        raise ValueError("scenario pack must contain unique identifiers")
    if "capture_version" in raw and any(s.startswith("research-") for s in scenarios):
        raise ValueError("checkpoint comparison requires synthetic workflows")
    if any(s.startswith("research-") for s in scenarios) and not re.fullmatch(
        "[0-9a-f]{64}", raw.get("research_index_sha256", "")
    ):
        raise ValueError("research pack needs a frozen case index")
    models = set(raw["budgets_microusd"])
    if paid:
        from lab_arena.collection_generation import CAPTURE_V2
        family = paid_family(raw["payment_rule"])
        task = "P7" if family == "P" else family
        quotes = raw.get("fixed_quotes_microusd")
        if (
            raw["mode"] != "live"
            or not models or not models <= set(MODELS)
            or not isinstance(quotes, dict) or set(quotes) != models
            or any(type(v) is not int or not 0 < v <= 10**10 for v in quotes.values())
            or raw.get("terms_sha256") != terms or raw.get("capture_version") != CAPTURE_V2
            or not raw.get("split_manifest")
            or not all(re.fullmatch(task + r"-s[1-9][0-9]{0,7}", sid) for sid in scenarios)
            or raw["control_slots"] or raw["drift_slots"] or raw.get("control_artifacts")
            or any(k in raw for k in ("panel_qualification_sha256", "route_witness_sha256",
                                      "reference_successor", "pricing_pilot", "claim_pack_sha256",
                                      "research_index_sha256", "thresholds"))
        ):
            raise ValueError("invalid deterministic workflow payment offer")
    elif "fixed_quotes_microusd" in raw or models != set(MODELS):
        raise ValueError("every model needs a bounded positive budget")
    if any(
        type(n) is not int or not 0 < n <= 10**10
        for n in raw["budgets_microusd"].values()
    ):
        raise ValueError("every model needs a bounded positive budget")
    revisions = batch_versions(raw["routes"])
    qualification = set(judge.QUALIFICATION_JUDGES) <= revisions.keys()
    certificate = raw.get("panel_qualification_sha256")
    if qualification and raw["mode"] == "live" and not paid:
        if not re.fullmatch(r"[0-9a-f]{64}", str(certificate)) or "split_manifest" not in raw:
            raise ValueError("live open judges require independent qualification and a frozen split")
    elif certificate is not None:
        raise ValueError("unexpected qualification approval")

    if not all(
        re.fullmatch(r"[a-z0-9][a-z0-9._/-]{0,127}", v) for v in raw["routes"].values()
    ):
        raise ValueError("every generator and judge needs one pinned provider route")
    successor = raw.get("reference_successor")
    full_witness = raw.get("route_witness_sha256")
    if "pricing_pilot" in raw and (not full_witness or raw["mode"] != "live"):
        raise ValueError("pricing pilot requires a witnessed paid batch")
    if "route_witness_sha256" in raw:
        from lab_arena.collection_route_witness import WITNESS
        from lab_arena.collection_generation import CAPTURE_V2

        if (
            successor
            or full_witness != WITNESS
            or (raw["mode"] == "live" and (
                not re.fullmatch(r"rq-[0-9a-f]{64}", str(raw.get("pricing_pilot")))
                or not certificate or raw["control_slots"] or raw["drift_slots"]
                or raw.get("control_artifacts")
            ))
            or not qualification
            or raw.get("capture_version") != CAPTURE_V2
            or raw.get("terms_sha256") != SYNTHETIC_TRAINING_TERMS_HASH
            or not raw.get("split_manifest")
            or not all(s.startswith("P7-s") for s in scenarios)
        ):
            raise ValueError("invalid full witnessed reference cohort")

    if "reference_successor" in raw:
        from lab_arena.collection_generation import CAPTURE_V2

        if (
            not isinstance(successor, dict)
            or set(successor) != {"parent", "next_slot", "owner_witness_sha256"}
            or not isinstance(successor["parent"], str)
            or not re.fullmatch(r"[A-Za-z0-9_-]+-[a-f0-9]{24}", successor["parent"])
            or type(successor["next_slot"]) is not int
            or not 0 < successor["next_slot"] < len(MODELS) * len(scenarios)
            or MODELS[successor["next_slot"] % len(MODELS)] != REFERENCE_MODEL
            or not isinstance(successor["owner_witness_sha256"], str)
            or not re.fullmatch(
                r"sha256:[0-9a-f]{64}", successor["owner_witness_sha256"]
            )
            or raw["mode"] != "pilot"
            or raw.get("capture_version") != CAPTURE_V2
            or raw.get("terms_sha256") != SYNTHETIC_TRAINING_TERMS_HASH
            or not qualification
            or not raw.get("split_manifest")
            or raw["control_slots"]
            or raw["drift_slots"]
            or raw.get("control_artifacts")
        ):
            raise ValueError("invalid witnessed reference successor")
        parent_raw = {k: v for k, v in raw.items() if k != "reference_successor"}
        parent_raw["routes"] = dict(raw["routes"])
        parent_raw["routes"][REFERENCE_MODEL] = GENERATOR_ROUTES[REFERENCE_MODEL].tag
        if load_batch(parent_raw, prompt).batch_id != successor["parent"]:
            raise ValueError("successor changes earlier frozen batch settings")
    for model, route in GENERATOR_ROUTES.items():
        expected = (
            REFERENCE_ROUTE
            if (successor or full_witness) and model == REFERENCE_MODEL
            else route.tag
        )
        if paid and model in models and model == REFERENCE_MODEL and raw["routes"][model] == REFERENCE_ROUTE:
            continue
        if raw["routes"][model] != expected:
            raise ValueError("unverified generator route")
    bundle_hash = judge.digest(
        {
            "manifest": raw,
            "prompt": judge.digest(prompt),
            "champion": agent,
            "builder": builder,
            "model_revisions": revisions,
        }
    )
    thresholds = raw.get("thresholds", {})
    if not isinstance(thresholds, dict) or set(thresholds) - {
        "accept_sum",
        "salvage_min_steps",
        "agreement_percent",
    }:
        raise ValueError("unknown batch threshold")
    versions = {}
    if qualification:
        versions["fable_version"], versions["astra_version"] = judge.QUALIFICATION_JUDGES
    if paid:
        batch_id = "dv-" + bundle_hash
    elif successor:
        batch_id = "rs-" + bundle_hash
    elif full_witness:
        batch_id = ("lq-" if raw["mode"] == "live" else "rq-") + bundle_hash
    else:
        batch_id = raw["name"] + "-" + bundle_hash[:24]
    policy = judge.BatchPolicy(
        batch_id,
        raw["seed"],
        judge.digest(prompt),
        pilot=raw["mode"] == "pilot",
        **versions,
        **thresholds,
    )
    for slot in raw["drift_slots"]:
        if not isinstance(slot, str) or not re.fullmatch(r"0|[1-9][0-9]{0,4}", slot) or int(slot) >= len(MODELS) * len(scenarios):
            raise ValueError("drift slot outside batch")
        generator = MODELS[int(slot) % len(MODELS)]
        if len(judge.independent_roles(policy, generator)) != len(policy.roles):
            raise ValueError("drift slot requires both independent judges")
    judge.validate_prompt(policy, prompt)
    return policy


def assignment(job):
    return {
        "run_id": job["job_id"],
        "generator": job["model"],
        "harness": job["harness_commit"],
        "miner": job["miner_hotkey"],
        "slot": job["slot"],
        "cohort": job["slot"],
    }


def ready_launch_evidence(pending, objects, policy, approved):
    from lab_arena.collection_judge_review import registered_bundle

    agent, builder = comparison_revisions(approved)
    if (
        pending["batch_id"] != policy.batch_id
        or policy.pilot
        or pending["harness_commit"] != agent
        or approved["harness_commit"] != agent
        or approved["builder_commit"] != builder
        or approved["judge_prompt_sha256"] != policy.prompt_sha256
    ):
        raise ValueError("staged launch differs from calibrated live batch")
    job = pending["job_id"]
    evidence = registered_bundle(
        policy,
        [
            {
                "run_id": job,
                "generator": pending["model"],
                "harness": pending["harness_commit"],
                "miner": pending["miner_hotkey"],
            }
        ],
        jobs=[pending],
        objects=objects,
        planted={},
        drift={},
        expected_builder=builder,
        capture_version=approved.get("capture_version"),
    )
    checks = evidence["runs"][0]["packet"]["checks"]
    if not all(
        checks.get(k) is True
        for k in ("answered", "shape", "privacy", "training_split")
    ):
        raise ValueError("first live collection execution is incomplete")
    return evidence["runs"][0]


def complete_launch_verdict(assessment):
    return (
        bool(assessment["records"])
        and not assessment.get("verifier_unavailable")
        and all(not v["cannot_judge"] for v in assessment["records"])
    )


def finish_launch(database, pending, objects, policy, approved):
    from scripts.collection_batch import cutover_anchor

    if approved.get("schema") == VERIFIED_PRICE_SCHEMA:
        verify_paid_job(pending, objects, policy, approved)
    else:
        evidence = ready_launch_evidence(pending, objects, policy, approved)
        if not complete_launch_verdict(evidence["assessment"]):
            raise ValueError("first live collection job awaits owner verification")
    anchor = cutover_anchor(database, launch_job=pending)
    result = database.rpc(
        "collection_launch_finish_v1", {"p_job": pending["job_id"], "p_anchor": anchor}
    )
    if result.get("status") != "accepted":
        raise ValueError("collection launch acceptance unavailable")


class IncompleteOwnerReview(ValueError):
    """The bounded owner attempt returned no complete verified verdict."""


def rejudge_ready(
    database, objects, transport, raw, policy, prompt, judge_key, job_id, attempt_id,
    *, interrupted_request=None,
):
    """Retry only an unavailable owner verdict against the exact stored execution."""
    from lab_arena.collection_launch_review import LaunchReviewBroker, finish_review
    from lab_arena.collection_workflow import store_artifact
    from scripts.collection_batch import read_artifact

    if policy.pilot:
        from lab_arena import collection_judge_review as review
        from lab_arena.collection_quality import verify_split

        rows = database.rpc("collection_batch_jobs_v1", {"p_batch": policy.batch_id})
        pending = next((r for r in rows if r["job_id"] == job_id), None)
        if (
            not pending
            or pending["mode"] != "pilot"
            or pending["status"] != "accepted"
            or str(pending["slot"]) in raw.get("control_artifacts", {})
            or not raw.get("capture_version")
            or not raw.get("split_manifest")
        ):
            raise ValueError("expected one complete funded ordinary pilot job")
        _, builder = comparison_revisions(raw)
        bundle = review.registered_bundle(
            policy,
            [assignment(pending)],
            jobs=[pending],
            objects=objects,
            expected_builder=builder,
            capture_version=raw["capture_version"],
            planted={},
            drift={},
        )
        bundle["split_manifest_sha256"] = judge.digest(raw["split_manifest"])
        if raw.get("claim_protocol"):
            bundle["claim_protocol"] = raw["claim_protocol"]
        review._read_bundle(bundle)
        (evidence,) = bundle["runs"]
        packet = evidence["packet"]
        verify_split(packet["split"], raw["split_manifest"])
        if not all(packet["checks"].values()) or judge.claim_verdict(packet) not in (
            "passed",
            "not_applicable",
        ):
            if interrupted_request is not None:
                return False
            raise ValueError("pilot lacks complete native, privacy or factual checks")
        if pending.get("pilot_review_sha256"):
            return  # Already verified the only registered recovery above.
    else:
        schedule = database.rpc("collection_reward_schedule_v1", {})
        pending = schedule.get("pending") or {}
        if (
            not schedule.get("staged")
            or pending.get("status") != "ready"
            or pending.get("job_id") != job_id
        ):
            raise ValueError("requested staged job is not ready for owner adjudication")
        approved = schedule["pilot_evidence"]
        verify_live_panel(raw, policy, approved)
        evidence = ready_launch_evidence(pending, objects, policy, approved)
    previous = evidence["assessment"]
    if interrupted_request is not None:
        missing = previous.get("verifier_unavailable") or {}
        if (missing.get("reason") != "http_error" or missing.get("request_id") != interrupted_request
                or any(v["cannot_judge"] for v in previous["records"])):
            return False
    if not previous.get("verifier_unavailable") or any(
        v["cannot_judge"] for v in previous["records"]
    ):
        raise ValueError(
            "only an unavailable verifier on the original execution may be retried"
        )
    roles = {policy.version(r): r for r in policy.roles}
    missing_model = previous["verifier_unavailable"]["model"]
    primary = (
        previous["records"][0]["judge"] if previous["records"] else roles[missing_model]
    )
    prices = endpoint_prices(
        raw["routes"], models=[missing_model] if previous["records"] else roles
    )
    channel = LaunchReviewBroker(
        database,
        transport,
        dict(pending, batch_id=policy.batch_id),
        prices,
        routes=raw["routes"],
        objects=objects,
        judge_key=judge_key,
        attempt_id=attempt_id,
    )
    channel.panel_qualification = raw.get("panel_qualification_sha256")
    replacement = judge.judge_run(
        policy,
        {"run_id": job_id, "primary": primary, "overlap": previous["overlap"], "generator":pending["model"]},
        evidence["packet"],
        channel.judge,
        prompt=prompt,
        previous=previous,
    )
    if not complete_launch_verdict(replacement):
        raise IncompleteOwnerReview(
            "owner adjudication did not produce a complete verified record"
        )
    batch = policy.batch_id
    original = read_artifact(
        objects,
        batch,
        job_id,
        "manifest",
        {"sha256": evidence["manifest_sha256"]},
        1024 * 1024,
    )
    revised = dict(
        original,
        assessment=store_artifact(objects, batch, job_id, "judge-output", replacement),
        judge_recovery={
            "attempt_id": attempt_id,
            "prior_manifest_sha256": evidence["manifest_sha256"],
        },
    )
    link = store_artifact(objects, batch, job_id, "manifest", revised)
    quality = dict(
        judge.public_result(replacement)["judges"][0],
        training_status=replacement["status"],
    )
    finish_review(
        database,
        pending,
        attempt_id,
        link["sha256"],
        quality,
        channel.completed_requests,
    )
    if policy.pilot:
        return True
    current = database.rpc("collection_reward_schedule_v1", {}).get("pending") or {}
    if (
        current.get("job_id") != job_id
        or current.get("artifact_sha256") != link["sha256"]
    ):
        raise ValueError("revised launch evidence is not current")
    finish_launch(database, current, objects, policy, approved)


def recover_idle_judge(database, objects, transport, raw, policy, prompt, judge_key):
    """Use at most one owner retry on an idle pilot tick. Existing reservations fence restarts."""
    candidates = database.rpc("collection_interrupted_pilot_judges_v1", {"p_batch": policy.batch_id})
    if not candidates:
        return
    # Rotate so one unready packet or an exhausted budget cannot hold up other jobs.
    candidate = candidates[int(time.time() // 300) % len(candidates)]
    job, request = candidate["job"], candidate["request"]
    attempt = str(uuid5(UUID(job), "owner-pilot-outage:" + request))
    try:
        recovered = rejudge_ready(
            database, objects, transport, raw, policy, prompt, judge_key,
            job, attempt, interrupted_request=request,
        )
    except IncompleteOwnerReview:
        status = "pilot_judge_held"
    else:
        if not recovered:
            return
        status = "pilot_judge_recovered"
    print(json.dumps({"batch": policy.batch_id, "job": job, "status": status}), flush=True)


class ComparisonSplitHold(ValueError):
    """The pinned comparison pack cannot use a miner's funding."""


def pack_split(raw, builders, scenario_id):
    from lab_arena.collection_quality import admit_built_split

    if not raw.get("split_manifest"):
        raise ComparisonSplitHold("missing_split_manifest")
    try:
        task = build_scenario(builders, scenario_id)
        return admit_built_split(builders, task, None, raw["split_manifest"])
    except (ValueError, builders.guard.Refused) as exc:
        raise ComparisonSplitHold("scenario_not_in_training_partition") from exc


def report_split_hold(policy, exc):
    print(
        json.dumps(
            {"batch": policy.batch_id, "status": "comparison_held", "reason": str(exc)}
        ),
        flush=True,
    )
    return 0


def verify_live_panel(raw, policy, approved):
    schemas = (VERIFIED_PRICE_SCHEMA, VERIFIED_TASK_PRICE_SCHEMA)
    if "payment_rule" in raw or approved.get("schema") in schemas:
        family = paid_family(raw.get("payment_rule"))
        if (
            approved.get("schema") not in schemas
            or (approved["schema"] == VERIFIED_PRICE_SCHEMA and family != "P")
            or approved.get("payment_rule") != raw["payment_rule"]
            or approved.get("live_batch_id") != policy.batch_id
            or approved.get("terms_sha256") != raw["terms_sha256"]
            or approved.get("routes") != {m: raw["routes"][m] for m in raw["budgets_microusd"]}
            or approved.get("prices") != {family: raw["fixed_quotes_microusd"]}
            or approved.get("budgets") != {family: raw["budgets_microusd"]}
            or approved.get("capture_version") != raw["capture_version"]
            or approved.get("split_manifest_sha256") != judge.digest(raw["split_manifest"])
            or approved.get("judge_prompt_sha256") != policy.prompt_sha256
            or comparison_revisions(raw) != (approved.get("harness_commit"), approved.get("builder_commit"))
        ):
            raise ValueError("paid workflow differs from the fixed offer")
        return
    certificate = raw.get("panel_qualification_sha256")
    witness = raw.get("route_witness_sha256")
    priced_id = approved.get("batch_id", "")
    priced_witness = bool(re.fullmatch(r"rq-[0-9a-f]{64}", str(priced_id)))
    if (bool(witness) != priced_witness or witness != approved.get("route_witness_sha256")
            or (witness and raw.get("pricing_pilot") != priced_id)):
        raise ValueError("generator route differs from the qualified pricing pilot")
    if (
        comparison_revisions(raw) != comparison_revisions(approved)
        or certificate != approved.get("panel_qualification_sha256")
        or raw.get("claim_protocol", "collection.fresh-claims.v1")
        != approved.get("claim_protocol", "collection.fresh-claims.v1")
        or policy.qualification != bool(certificate)
        or (
            approved.get("split_manifest_sha256")
            and (
                "split_manifest" not in raw
                or judge.digest(raw["split_manifest"])
                != approved["split_manifest_sha256"]
            )
        )
    ):
        raise ValueError("live panel or split differs from approved pilot")
    return certificate


def run_cohort(
    *,
    raw,
    policy,
    prompt,
    intake,
    database,
    objects,
    transport,
    pricing,
    epoch,
    sources,
    owner_lookup,
    judge_key,
    max_jobs,
    research=None,
    controls=None,
    claim_pack=None,
    recover_idle_pilot=False,
    before_claim=None,
):
    if raw.get("route_witness_sha256"):
        from lab_arena.collection_route_witness import verified_witness

        verified_witness(raw, objects)
    agent, builder = comparison_revisions(raw)
    if raw.get("capture_version") and (
        getattr(sources[0], "source_revision", None),
        getattr(sources[1], "source_revision", None),
    ) != (agent, builder):
        raise ValueError("comparison worker loaded the wrong pinned sources")
    staged = False
    ceiling = dict(raw["budgets_microusd"])
    fees = dict.fromkeys(MODELS, 0)
    if not judge_key and not raw.get("payment_rule"):
        raise ValueError("private verifier credential unavailable")
    if not policy.pilot:
        schedule = (
            database.rpc("collection_offer_schedule_v1", {"p_offer": policy.batch_id})
            if raw.get("payment_rule")
            else database.rpc("collection_reward_schedule_v1", {})
        )
        if not schedule or epoch() < schedule["first_epoch"] - 1:
            raise ValueError("payout cutover not ready")
        verify_live_panel(raw, policy, schedule["pilot_evidence"])
        staged = schedule.get("staged", False)
        if staged and schedule.get("pending"):
            pending = schedule["pending"]
            if pending["status"] == "ready":
                finish_launch(database, pending, objects, policy, schedule["pilot_evidence"])
            return 0
        approved = schedule["pilot_evidence"]
        if raw.get("payment_rule"):
            family = paid_family(raw["payment_rule"])
        else:
            (family,) = {("research" if sid.startswith("research-") else sid[0]) for sid in raw["scenario_ids"]}
        if (
            approved["harness_commit"] != agent
            or approved["builder_commit"] != builder
            or approved["judge_prompt_sha256"] != policy.prompt_sha256
        ):
            raise ValueError("live arm differs from the measured pilot")
        fees = approved["prices"][family]
        if approved["budgets"][family] != ceiling:
            raise ValueError("live cap differs from pilot")
    splits = {}
    for sid in raw["scenario_ids"]:
        if sid.startswith("research-"):
            if research is None:
                raise ValueError("research runner and label evidence required")
        else:
            try:
                splits[sid] = pack_split(raw, sources[1], sid)
            except ComparisonSplitHold as exc:
                return report_split_hold(policy, exc)
    completed = 0
    for _ in range(max_jobs):
        claim = partial(
            intake.claim, policy.batch_id, raw["scenario_ids"], agent, fees, ceiling,
            terms_hash=raw.get("terms_sha256", LEGACY_COMPARISON_TERMS_HASH),
        )
        job, job_prices = claim_at_current_price(claim, pricing, before_claim=before_claim)
        if not job:
            if recover_idle_pilot and policy.pilot and raw.get("capture_version") and raw.get("split_manifest"):
                recover_idle_judge(database, objects, transport, raw, policy, prompt, judge_key)
            break
        try:
            if owner_lookup(job["miner_hotkey"]).coldkey != job["owner_coldkey"]:
                raise ValueError("collection funding owner changed")
            model_broker = CollectionBroker(
                intake,
                database,
                transport,
                job,
                job_prices,
                routes=raw["routes"],
                objects=objects,
                judge_key=judge_key,
            )
            model_broker.panel_qualification = raw.get("panel_qualification_sha256")
            model_broker.pricing_pilot = raw.get("pricing_pilot")
            a = assignment(job)
            manifest = process_job(
                job=job,
                assignment=a if raw.get("payment_rule") else judge.assign_judges(policy, [a])[a["run_id"]],
                policy=policy,
                prompt=prompt,
                intake=intake,
                broker=model_broker,
                objects=objects,
                sources=sources,
                epoch=epoch,
                research=research,
                control_packet=controls.bind(job) if controls else None,
                claim_pack=claim_pack,
                prepare_launch=staged,
                **({"payment_rule": raw["payment_rule"]} if "payment_rule" in raw else {}),
                capture_version=raw.get("capture_version"),
                split=splits.get(job["scenario_id"]),
                claim_protocol=raw.get("claim_protocol", "collection.fresh-claims.v1"),
            )
        except Exception as exc:
            # Never print raw model output, arguments, credentials or provider messages.
            # If a completion response was lost, the terminal row is immutable.
            try:
                intake.complete(
                    job["job_id"], job["lease_token"], "failed", {}, None, epoch()
                )
            except Exception as recovery:
                raise RuntimeError(
                    "collection completion requires readback"
                ) from recovery
            raise RuntimeError("collection job failed: " + type(exc).__name__) from None
        print(
            json.dumps(
                {
                    "job": manifest["job_id"],
                    "batch": policy.batch_id,
                    "status": "completed",
                }
            ),
            flush=True,
        )
        completed += 1
        if staged:
            pending = database.rpc("collection_reward_schedule_v1", {}).get("pending")
            if pending and pending["status"] == "ready":
                finish_launch(database, pending, objects, policy, approved)
            break
    return completed


def evidence_stores():
    return (
        PostgrestTransport(
            os.environ["LAB_ARENA_SUPABASE_URL"],
            service_key=os.environ["LAB_ARENA_SERVICE_KEY"],
        ),
        S3ObjectStore(
            os.environ["LAB_ARENA_BUCKET"],
            prefix=os.getenv("LAB_ARENA_OBJECT_PREFIX", ""),
        ),
    )


def stage_failed_pool_continuation(spec, job, *, database, objects, directory, inputs, prompt):
    """At most one outstanding continuation per ordinary program and one per scenario."""
    from lab_arena.collection_experiment import load_experiment, pool_program_id
    from lab_arena.collection_pool_source import funded_source
    from scripts.collection_review import read_file
    from scripts.prepare_collection_experiment import (
        lock_pool_directory,
        matches_continuation,
        store_private_json,
    )

    corrector = spec.raw["correction_model"]
    scenario = job["scenario_id"]
    seed = scenario.split("-s")[1]
    if job["batch_id"] != spec.batch_id or job["model"] == corrector:
        raise ValueError("invalid student or independent correction model")
    program = pool_program_id(spec.raw)
    # Serialize competing trusted workers' decisions on this existing directory.
    # Source bytes and manifests are hash-addressed; no new queue or mutable job state.
    with lock_pool_directory(directory):
        latest = None
        for path in directory.glob("pool-*.json"):
            raw = json.loads(read_file(path))
            if raw.get("auto_from_program") != program:
                # A manually staged correction can have a different pack ID and
                # source projection but still resume this same original paid case.
                if matches_continuation(
                    raw, inputs, scenario, spec.batch_id, {corrector}
                ):
                    return None
                continue
            case = raw["cases"][0]["scenario_id"]
            if case == scenario:
                return None
            other = int(case.split("-s")[1])
            if latest is None or other > latest[0]:
                latest = other,path.stem
        if latest:
            if latest[0] >= int(seed):
                return None
            previous = database.rpc("collection_batch_jobs_v1",{"p_batch":latest[1]})
            if not any(j["status"] in {"accepted","rejected","failed"} for j in previous):
                return None
        source = funded_source(
            database,
            objects,
            spec.batch_id,
            job["job_id"],
            prompt,
            classify_grounding=True,
        )
        if not (
            source["rejected_fatal"] or source["failure"].get("unrepaired_grounding")
        ):
            return None
        source_hash = "sha256:" + judge.digest(source)
        expert = next(a for a in spec.raw["arms"] if a["model"]==corrector)
        raw = {k:v for k,v in spec.raw.items() if k not in ("successor_seeds","correction_model","series_arm_order")}
        raw.update(id="continue-"+program[:24],auto_from_program=program,max_slots=1,
                   cases=[{"scenario_id":scenario,"source_sha256":source_hash}],
                   arms=[dict(expert,id="correction",role="continuation",repeats=1)],
                   routes={corrector:spec.routes[corrector]},budget_microusd=expert["budget_microusd"],
                   question="Can the expert recover from the observed failing action at the same state?")
        continuation=load_experiment(raw,prompt)
        store_private_json(inputs/(source_hash[7:]+".json"),source)
        store_private_json(directory/(continuation.batch_id+".json"),raw)
        print(json.dumps({"batch":continuation.batch_id,"source_job":job["job_id"],"status":"correction_staged"}),flush=True)
        return continuation.batch_id


def _freeze_pool_successor(parent, directory, prompt, leader):
    from lab_arena.collection_experiment import load_experiment, pool_program_id
    from scripts.collection_review import read_file
    from scripts.prepare_collection_experiment import (
        lock_pool_directory,
        store_private_json,
    )

    family, last = parent.raw["cases"][-1]["scenario_id"].split("-s")
    seed = int(last) + 1
    size = len(parent.raw["cases"])
    cases = [{"scenario_id": f"{family}-s{i}"} for i in range(seed, seed + size)]
    raw = dict(parent.raw, cases=cases)
    group = pool_program_id(parent.raw)
    if leader and leader[0] == raw["id"]:
        model = leader[1]
        arms = raw["arms"]
        if model not in {arm["model"] for arm in arms}:
            raise ValueError("successor leader must already be in the frozen program")
        if arms[0]["model"] != model:
            raw.setdefault("series_arm_order", [arm["id"] for arm in arms])
            raw["arms"] = sorted(arms, key=lambda arm: arm["model"] != model)
    successor = load_experiment(raw, prompt)
    with lock_pool_directory(directory):
        # Two operators can configure different leaders at the same pack boundary.
        # Reuse the already-frozen roster before publishing a second batch.
        for path in directory.glob("pool-*.json"):
            if path.stem == parent.batch_id:
                continue
            try:
                candidate = json.loads(read_file(path))
            except (OSError, ValueError):
                continue  # Reported by the poller's normal manifest validation.
            if (
                not isinstance(candidate, dict)
                or not candidate.get("successor_seeds")
                or candidate.get("cases") != cases
                or candidate.get("id") != raw["id"]
            ):
                continue
            existing = load_experiment(candidate, prompt)
            if existing.batch_id != path.stem:
                raise ValueError("successor filename differs from its frozen identity")
            if pool_program_id(candidate) == group:
                return existing
        store_private_json(directory / (successor.batch_id + ".json"), raw)
    return successor


def _defer_unavailable_preclaim(exc, lane):
    if lane is None or not isinstance(exc, ArenaStoreError):
        return False
    metadata = getattr(exc, "store_error", {})
    if not (isinstance(exc, ArenaStoreUnavailable)
            or metadata.get("http_status") in (502, 503, 504)
            or metadata.get("code") in ("55P03", "40P01", "57014", "PGRST003")):
        return False
    # All lanes share the store. Yield to the existing refill/timer rather than
    # scanning every remaining pack during the same unavailable read.
    print(json.dumps({"lane": lane, "status": "preclaim_store_unavailable", **metadata}),
          file=sys.stderr, flush=True)
    return True


def _reserve_preview(stack, path):
    """One local preflight per immutable offer. The native lease remains authoritative."""
    import fcntl

    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    stack.callback(os.close, fd)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


class _CorrectionCandidate(NamedTuple):
    """Private routing metadata. The full manifest must pass validation before a preview."""
    batch_id: str
    raw: dict


def _prioritize_gtm(groups, active, regression, *, evaluation_schemas=(), window=None):
    """Order the lane's rotated, selected groups. All native gates still apply."""
    benchmarks, primary, fallback, checks = [], [], [], []
    for group in groups:
        raw = active[group][1].raw
        program = raw.get("program") or {}
        if not program and raw.get("schema") in evaluation_schemas:
            benchmarks.append(group)
            continue
        family = program.get("sandbox") if program.get("collection") == "C1" else None
        if family in ("P9", "P10"):
            checks.append(group)
        elif family == "P7":
            fallback.append(group)
        else:
            primary.append(group)
    # A long series on one route must not consume the entire bounded
    # preflight window. Keep the rotated first choice and give each distinct
    # frozen provider a turn before revisiting the same route.
    if window and len(benchmarks) > 1:
        distinct, repeats, seen = [], [], set()
        for group in benchmarks:
            routes = tuple(sorted(set(getattr(active[group][1], "routes", {}).values())))
            (repeats if routes in seen else distinct).append(group)
            seen.add(routes)
        benchmarks = distinct + repeats
    first = checks + benchmarks if regression else benchmarks
    other = primary + fallback if regression else primary + fallback + checks
    if benchmarks and other and window and len(first) >= window:
        # A listed roster can still fail preflight. Keep one ordinary probe
        # reachable if every preceding evaluation refused without a lease.
        first.insert(window - 1, other.pop(0))
    return first + other


def poll_pool_experiments(prompt, directory, database, run, *, successor_leader=None, lane=None, fundable=None, selected=None, regression=None,
                          wave_rank=None):
    """Try a disjoint healthy program after a pre-lease refusal, never after an ambiguous claim."""
    from lab_arena import collection_email_rl, collection_gtm_workflows, collection_icp_fit, collection_p_panel_spec, collection_ranked_spec, collection_scorecard
    from lab_arena.collection_experiment import load_experiment, pool_program_id
    from lead_order_vault import icp_fit
    from scripts.collection_review import read_file
    from lab_arena.collection_programs import is_retired_program
    from lab_arena.collection_prices import CatalogError
    from lab_arena.collection_governor import HeldRoute
    from lab_arena.collection_chain_access import ChainHandshakeThrottled
    from lab_arena import collection_sales_recovery_index

    evaluation_schemas = (
        collection_ranked_spec.SCHEMA,
        icp_fit.SCHEMA,
        collection_icp_fit.FRONTIER_SCHEMA,
        collection_gtm_workflows.SCHEMA,
        collection_email_rl.SCHEMA,
        collection_scorecard.SCHEMA,
        "sales-1000-dev1",
        collection_sales_recovery_index.SCHEMA,
        collection_p_panel_spec.SCHEMA,
    )

    def unavailable(name, exc):
        reason = exc.code if isinstance(exc, CatalogError) else type(exc).__name__
        print(json.dumps({"batch": name, "status": "pool_unavailable", "reason": reason}),
              file=sys.stderr, flush=True)

    def verified_spec(raw, batch_id):
        spec = load_experiment(raw, prompt)
        if spec.batch_id != batch_id:
            raise ValueError("pool manifest differs from its frozen identity")
        return spec

    paths = None
    bounded_corrections = False
    loaded = {}
    unreadable = set()
    peer_specs = {}
    if selected and all(isinstance(batch, str) and re.fullmatch(r"pool-[0-9a-f]{64}", batch)
                        for batch in selected):
        named = [directory / (batch + ".json") for batch in sorted(selected)]
        # One missing or damaged offer must not send every lane through the full archive.
        for path in named:
            try:
                raw = json.loads(read_file(path))
                if not isinstance(raw, dict):
                    raise ValueError("expected a manifest object")
                # Only a verified series or auto-correction needs peers for supersession checks.
                if raw.get("successor_seeds") or raw.get("auto_from_program"):
                    peer_specs[path] = verified_spec(raw, path.stem)
                loaded[path] = raw
            except (OSError, ValueError, TypeError, KeyError) as exc:
                unavailable(path.stem, exc)
                unreadable.add(path)
        if not peer_specs:
            paths = loaded
            # A finite lane inspects at most 32 paths. Flat correction packs are
            # singleton groups, so unvisited packs need no slot expansion or replay.
            bounded_corrections = lane is not None and len(named) > 32
    if paths is None:
        paths = sorted(directory.glob("pool-*.json"))
    active = {}
    retired = False
    failures = bool(unreadable)
    for path in paths:
        if path in unreadable:
            continue
        try:
            raw = loaded[path] if path in loaded else json.loads(read_file(path))
            program = raw.get("program")
            if (bounded_corrections and isinstance(program, dict)
                    and program.get("collection") == "C4" and not is_retired_program(program)):
                active[path.stem] = (0, _CorrectionCandidate(path.stem, raw))
                continue
            spec = peer_specs[path] if path in peer_specs else verified_spec(raw, path.stem)
            if program and is_retired_program(program):
                retired = True
                continue
        except (OSError, ValueError, TypeError, KeyError) as exc:
            unavailable(path.stem, exc)
            failures = True
            continue
        # Old series members remain immutable for exports. Only the most recent
        # published seed range can receive additional assignments.
        group = (raw.get("auto_from_program") or "") + "-correction" if raw.get("auto_from_program") else (
            pool_program_id(raw) if raw.get("successor_seeds") else spec.batch_id
        )
        seed = int(raw["cases"][0]["scenario_id"].split("-s")[1])
        if group in active and seed == active[group][0]:
            # Hold a conflicting range without denying unrelated funded work.
            active[group] = (seed, None)
            unavailable(path.stem, ValueError("conflicting frozen packs"))
            failures = True
            continue
        if group not in active or seed > active[group][0]:
            active[group] = seed, spec
    if not active:
        if retired and not failures:
            return 0
        raise ValueError("active standing pool requires a valid operator experiment")
    cursor = directory / (
        ".last-pool-program" if not lane else f".last-pool-program-{lane}"
    )
    groups = sorted(k for k, (_, spec) in active.items() if spec is not None)
    if selected is not None:
        groups = [k for k in groups if active[k][1].batch_id in selected]
    # A finite database hint can change while other lanes scan. Bound the
    # number of distinct packs attempted on one copy and resume from the cursor.
    finite_window = 8 if lane is not None and selected is not None else None
    offset = lane % len(groups) if lane and groups else 0
    if wave_rank is not None and finite_window and 1 < len(groups) and _wave_width(groups):
        # Spread the first choice even when more than eight rosters are
        # eligible. The per-lane preflight budget stays at eight.
        offset = wave_rank % len(groups)
    elif cursor.exists():
        previous = read_file(cursor, maximum=128).decode()
        if finite_window is not None or previous in groups:
            # Funding hints can drop the last visited pack. Continue in sorted
            # order from its successor even when another lane has taken it.
            offset = bisect_right(groups, previous)
    groups = groups[offset:] + groups[:offset]
    if finite_window is not None and regression is not None:
        groups = _prioritize_gtm(groups, active, regression, evaluation_schemas=evaluation_schemas,
                                 window=finite_window)
    def remember(group):
        with NamedTemporaryFile(dir=directory, delete=False) as out:
            out.write(group.encode())
            out.flush()
            os.fsync(out.fileno())
        os.replace(out.name, cursor)

    probes = 0
    for index, group in enumerate(groups):
        # Busy manifests cost no database calls. Look past them, but bound
        # both the per-lane filesystem scan and the original eight RPC probes.
        if finite_window is not None and (probes >= finite_window or index >= 4 * finite_window):
            remember(groups[index - 1])
            break
        seed, spec = active[group]
        preview = ExitStack()
        attempted = False

        def on_claim():
            nonlocal attempted
            attempted = True
            # Never hold the advisory lock across paid work or provider waits.
            preview.close()
            remember(group)

        def dispatch(member):
            held = set()
            while True:
                try:
                    return run(member.raw, before_claim=on_claim)
                except HeldRoute as exc:
                    if exc.whole_pack and lane is not None:
                        # Both arms share this preflight. Trying its sibling cannot help.
                        unavailable(member.batch_id, exc.cause)
                        return 0
                    if lane is None or attempted or exc.model in held:
                        raise
                    unavailable(member.batch_id, exc.cause)
                    held.add(exc.model)
                    if len(held) >= len({arm["model"] for arm in member.raw["arms"]}):
                        return 0

        try:
            if isinstance(spec, _CorrectionCandidate):
                spec = verified_spec(spec.raw, spec.batch_id)
            if (
                fundable is not None
                and min(a["budget_microusd"] for a in spec.raw["arms"]) > fundable
            ):
                continue
            if finite_window is not None and len(groups) > finite_window:
                if not _reserve_preview(preview, directory / (spec.batch_id + ".json")):
                    continue
            probes += 1
            state = (
                "open"
                if lane is None
                else database.rpc(
                    "collection_pool_pack_state_v1",
                    {"p_batch": spec.batch_id, "p_slots": len(spec.slots)},
                )
            )
            if state == "running":
                continue
            if state == "open":
                if dispatch(spec):
                    return 1
                if attempted and lane is None:
                    return 0
                if lane is not None:
                    # Other concurrent lanes may just have acquired the preview.
                    # A qualified empty response confirms we hold no new lease.
                    continue
            elif state != "complete":
                raise ValueError("unknown governed pack status")
            if selected is not None or not spec.raw.get("successor_seeds"):
                continue
            if lane is None:
                jobs = database.rpc(
                    "collection_batch_jobs_v1", {"p_batch": spec.batch_id}
                )
                finished = {
                    j["slot"]
                    for j in jobs
                    if j["status"] in {"accepted", "rejected", "failed"}
                }
                if finished != set(range(len(spec.slots))):
                    continue
            successor = _freeze_pool_successor(
                spec, directory, prompt, successor_leader
            )
            if dispatch(successor):
                return 1
            if attempted and lane is None:
                return 0
        except LaneDraining:
            raise
        except Exception as exc:
            # The same chain is used for every program. Trying unrelated packs
            # cannot restore finality or ownership evidence during an RPC outage.
            if attempted and lane is not None and isinstance(exc, ArenaStoreUnavailable):
                detail = getattr(exc, "store_error", {})
                if exc.transaction_rolled_back and detail.get("resource") == "collection_governed_claim_v1":
                    # A different job can use this lane on the normal refill. No lease was issued.
                    print(json.dumps({"lane": lane, "status": "claim_rolled_back", **detail}),
                          file=sys.stderr, flush=True)
                    return 0
            if lane is not None and not attempted and isinstance(exc, ChainHandshakeThrottled):
                return 0
            if attempted or (lane is not None and isinstance(exc, chain.ArenaChainError)):
                raise
            if not failures and _defer_unavailable_preclaim(exc, lane):
                return 0
            unavailable(spec.batch_id, exc)
            failures = True
        finally:
            preview.close()
    else:
        if finite_window is not None and groups and not probes:
            remember(groups[0])
    if failures:
        raise ValueError("one or more standing programs could not be polled")
    return 0


def poll_paid_offers(baseline, prompt, directory, run):
    """Use one existing worker slot across the immutable manifests miners have signed."""
    from scripts.collection_review import read_file

    base_id = load_batch(baseline, prompt).batch_id
    if baseline.get("mode") != "live" or "payment_rule" not in baseline:
        raise ValueError("paid offer polling requires a verified live batch")
    paths = {p.stem: p for p in directory.glob("dv-*.json")}
    paths.setdefault(base_id, None)
    order = sorted(paths)
    cursor = directory / ".last-claimed-offer"
    if cursor.exists():
        previous = read_file(cursor, maximum=128).decode()
        if previous in paths:
            cut = order.index(previous) + 1
            order = order[cut:] + order[:cut]

    failures = []
    for offer_id in order:
        attempted = False

        def before_claim():
            nonlocal attempted
            # A lost claim response cannot authorize a second dispatch in this poll.
            attempted = True
            with NamedTemporaryFile(dir=directory, delete=False) as f:
                f.write(offer_id.encode())
                f.flush()
                os.fsync(f.fileno())
            os.replace(f.name, cursor)

        try:
            manifest = baseline if paths[offer_id] is None else json.loads(read_file(paths[offer_id]))
            if (
                manifest.get("mode") != "live" or "payment_rule" not in manifest
                or load_batch(manifest, prompt).batch_id != offer_id
            ):
                raise ValueError("paid manifest differs from its immutable offer ID")
            if run(manifest, before_claim=before_claim):
                return 1
            if attempted:
                break
        except Exception as exc:
            if attempted:
                raise
            failures.append(type(exc).__name__)
            print(json.dumps({"offer": offer_id, "status": "offer_unavailable", "reason": type(exc).__name__}),
                  file=sys.stderr, flush=True)
    if failures:
        raise ValueError("one or more paid offers could not be polled")
    return 0


def _worker_timer_active():
    import subprocess

    try:
        return (
            subprocess.run(
                [
                    "systemctl",
                    "is-active",
                    "--quiet",
                    "leadpoet-collection-pilot.timer",
                ],
                timeout=3,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


def poll_funded_burst(
    limit,
    poll,
    *,
    productive,
    monotonic=time.monotonic,
    timer_active=_worker_timer_active,
):
    """Reselect funding for each new job. Let an authorized run finish before draining."""
    deadline = monotonic() + 30 * 60 if productive else None
    completed = 0
    while completed < limit:
        if productive and completed:
            if monotonic() >= deadline or (completed % 8 == 0 and not timer_active()):
                break
        if not poll():
            break
        completed += 1
    return completed


class LaneDraining(Exception):
    pass


def _vault_gate(args):
    from scripts.prepare_collection_experiment import lock_pool_vault_request

    lane = getattr(args, "model_preview_lane", None)
    if lane is None or getattr(args, "worker_shard", None) is None:
        return None
    return partial(lock_pool_vault_request, args.offer_directory, lane)


def _selected_packs(database):
    return _pack_selection(database)[0]


def _pack_selection(database):
    """Return eligible previews and the number of distinct retired packs filtered out."""
    from lab_arena.collection_broker import REFERENCE_MODEL
    from lab_arena.collection_intake import STANDING_ROUTES, STANDING_SUCCESSOR_TAGS
    from lab_arena.ranked_campaign import EVALUATION_ROUTE_SETS

    # A standing endpoint may differ from a frozen evaluation route (e.g.
    # Mini FP4 versus Flex). Let the database use the exact batch history
    # in that case, just as it does for reference and successor routes.
    single_routes = {model: route.tag for model, route in STANDING_ROUTES.items()
                     if model != REFERENCE_MODEL and model not in STANDING_SUCCESSOR_TAGS
                     and all(arm.get(model, route.tag) == route.tag for arm in EVALUATION_ROUTE_SETS)}
    result = database.rpc("collection_routable_packs_v1", {"p_single_routes": single_routes})
    selected = _selected_pack_ids(result)
    return selected, None if selected is None else len(set(result) - selected)


@lru_cache(maxsize=1)
def _evaluation_waves():
    """Immutable batch IDs for this checkout. The database alone releases slots.

    Migration 865 gates by absolute slot // 20. Interleaved two-arm panels
    have ten slots per arm in each window. Unknown and mixed packs keep full width.
    """
    from lab_arena import collection_email_rl, collection_qualification, collection_scorecard
    from lab_arena import collection_p_panel_worker as panels
    from lab_arena.collection_base_skills import ROSTERS
    from lab_arena.collection_sales_index import BATCHES

    waves = {collection_scorecard.batch_id(): 1, collection_qualification.batch_id(): 1}
    # Each frozen skill or Sales batch uses one model. Its next twenty-slot
    # window is the most it can fill at once, even on a larger worker tier.
    waves.update(dict.fromkeys((r.batch_id() for r in ROSTERS), 1))
    waves.update(dict.fromkeys(BATCHES, 1))
    waves.update({collection_email_rl.batch_id(cell): 1 for cell in collection_email_rl.ROSTERS})
    for batch, stage in panels.stage_batches().items():
        waves[batch] = int(panels.stage_runnable(stage))
    return waves


def _wave_width(packs):
    if not packs:
        return None
    widths = _evaluation_waves()
    if any(batch not in widths for batch in packs):
        return None
    return 20 * sum(widths[batch] for batch in packs)


def _selected_pack_ids(result):
    if result is None:
        return None
    if not isinstance(result, list) or not all(
        isinstance(b, str) and re.fullmatch(r"pool-[0-9a-f]{64}", b) for b in result
    ):
        raise ValueError("invalid standing pack selection")
    # Keep historical rows for replay, but never fan a retired stage out to
    # hundreds of lanes. None still means unrestricted discovery.
    return {batch for batch in result if _evaluation_waves().get(batch) != 0}


def _startup_poll(directory, database, *, shared):
    """Share one lease sweep and selection per startup wave, never a paid claim."""
    from lab_arena.collection_chain_access import chain_cooling

    def read():
        try:
            funds = database.rpc("collection_worker_funding_v1", {})
            if type(funds) is not int or funds < 0:
                raise ValueError("invalid signed pool capacity")
            if not funds or chain_cooling(directory):
                return 0, set()
            @lru_cache(maxsize=1)
            def selected_packs():
                return _selected_packs(database)

            if not _fundable_program(directory, database, funds, selected_packs):
                return 0, set()
            selected = selected_packs()
        except ArenaStoreError as exc:
            if not _defer_unavailable_preclaim(exc, "startup"):
                raise
            return 0, set()
        return (0, set()) if selected == set() else (funds, selected)

    if not shared:
        return read()
    # Never reuse a refill in place of the startup RPC that expires old leases.
    return _shared_pool_hint(directory / ".shard-startup", read)


def _pool_poll(database):
    funds = database.rpc("collection_pool_fundable_v1", {})
    if type(funds) is not int or funds < 0:
        raise ValueError("invalid signed pool capacity")
    return funds, _selected_packs(database) if funds else set()


def _shared_pool_hint(folder, read, *, refill=False):
    """Coalesce the advisory read across the gateway's shard parents."""
    from scripts.collection_review import read_file
    from scripts.prepare_collection_experiment import lock_pool_directory

    path = folder / "selection.json"
    with ExitStack() as stack:
        try:
            stack.enter_context(lock_pool_directory(folder))
        except OSError:
            return read()
        try:
            age = time.time() - path.lstat().st_mtime
            if 0 <= age < 5:
                funds, packs = json.loads(read_file(path, maximum=4 << 20))
                if type(funds) is int and funds > 0 and packs is None:
                    return funds, None  # Unrestricted discovery, distinct from an empty selection.
                if type(funds) is int and funds >= 0 and isinstance(packs, list) and bool(funds) == bool(packs):
                    selected = _selected_pack_ids(packs)
                    if not refill or age < 1 or (selected and not _wave_width(selected)):
                        return (funds, selected) if selected else (0, set())
        except (OSError, ValueError, TypeError):
            pass
        funds, packs = read()
        try:
            with NamedTemporaryFile(dir=folder, delete=False) as tmp:
                stack.callback(Path(tmp.name).unlink, missing_ok=True)
                tmp.write(json.dumps([funds, None if packs is None else sorted(packs)], separators=(",", ":")).encode())
            os.replace(tmp.name, path)
        except OSError:
            pass  # An optional hint file cannot prevent a successful native read.
        return funds, packs


AUTO_REFILL_SECONDS = 60


def _auto_refill(directory, database, *, clock=time.time):
    """Let the database activate one owner-approved reserve window when supply is low.

    Visit once per minute across shards, or after ten seconds when a
    successful addition still falls short. A busy visit is skipped.
    The database owns the supply estimate, approvals and audit. The worker
    never chooses a draw or a receipt.
    """
    from scripts.prepare_collection_experiment import lock_pool_directory

    folder = directory / ".auto-refill"
    stamp = folder / "visited"

    def recent():
        try:
            return 0 <= clock() - stamp.lstat().st_mtime < AUTO_REFILL_SECONDS
        except FileNotFoundError:
            return False

    try:
        if recent():
            return None
        with lock_pool_directory(folder, timeout=0.01):
            if recent():
                return None
            now = clock()
            stamp.touch()
            os.utime(stamp, (now, now))  # The same clock decides the next visit.
            result = database.rpc("collection_auto_refill_v1", {})
            if (isinstance(result, dict) and result.get("status") == "refilled"
                    and all(type(result.get(k)) is int and result[k] >= 0 for k in ("ready", "added", "target"))
                    and result["added"] and result["ready"] + result["added"] < result["target"]):
                # Shorten only the next visit. The RPC rechecks approval and
                # current supply under its visit lock before any activation.
                stamp_time = clock() - AUTO_REFILL_SECONDS + 10
                os.utime(stamp, (stamp_time, stamp_time))
    except TimeoutError:
        return None  # Another shard is visiting.
    except (OSError, ArenaStoreError) as exc:
        print(json.dumps({"status": "auto_refill_unavailable", "reason": type(exc).__name__,
                          **safe_store_error_metadata(getattr(exc, "store_error", None))}),
              file=sys.stderr, flush=True)
        return None
    if isinstance(result, dict) and result.get("status") in ("refilled", "reserve_needed", "stalled"):
        print(json.dumps({"status": "auto_refill_" + result["status"],
                          **{k: result[k] for k in ("added", "ready", "target") if k in result}}),
              flush=True)
    return result


def _finite_refill_poll(database, *, clock=time.monotonic, directory=None, before=None):
    """Share finite routing hints, expiring empty and wave hints after one second on a sharded refill."""
    def read():
        try:
            funds, packs = _pool_poll(database)
        except ArenaStoreError as exc:
            if not _defer_unavailable_preclaim(exc, "coordinator"):
                raise
            return 0, set()
        # Return to normal discovery on the next tick when finite selection ends.
        return (funds, packs) if packs else (0, set())

    if directory is not None:
        # Only a finite evaluation between waves needs sub-five-second discovery.
        # All shard parents still share one read. Startup lease sweeps stay separate.
        shared = partial(_shared_pool_hint, directory / ".shard-refill", read, refill=True)
        if before is None:
            return shared

        def refill_then_read():
            # Outside the shared hint lock: a visit never delays other shards' hints.
            before()
            return shared()

        return refill_then_read

    expires = 0
    hint = None

    def poll():
        nonlocal expires, hint
        if hint is None or clock() >= expires:
            hint = read()
            expires = clock() + 5
        return hint

    return poll


def governed_tick(args, lane, deadline, *, first_poll=None):
    """One authenticated experiment in this process; no shared harness module globals."""
    args = argparse.Namespace(**{**vars(args), "model_preview_lane": lane})
    from lab_arena.collection_intake import register_signatures

    from lab_arena.collection_chain_access import awaiting_handshake

    shared = getattr(args, "shard_chain_reader", None)
    if shared is None and awaiting_handshake(args.offer_directory):
        return 0
    register_signatures()
    db, _ = evidence_stores()
    settled = []
    prompt = json.loads(args.prompt.read_bytes())

    tick_epoch = None
    check_capacity_at = 0.0

    def epoch_for_tick(client, cutover, database, lock):
        nonlocal tick_epoch, check_capacity_at
        now = time.monotonic()
        # A scan can last the entire burst. The database requires a recent
        # valuation even when the finalized epoch number has not changed.
        if tick_epoch is None or now >= check_capacity_at:
            from lab_arena.collection_governor import prepare_epoch
            tick_epoch = shared.prepare(database, lock) if shared else prepare_epoch(client, cutover, database, lock)
            check_capacity_at = now + 30
        return tick_epoch

    def run(raw, *, before_claim):
        # A moved checkout would run this claim on a mix of two commits. Check before the preview and
        # claim, outside the admission lock that every shard shares.
        if time.monotonic() >= deadline or not _worker_timer_active() or runtime_version.checkout_moved():
            raise LaneDraining()

        def mark_claim():
            if time.monotonic() >= deadline or not _worker_timer_active():
                raise LaneDraining()
            before_claim()

        return _run_options(
            args,
            argparse.ArgumentParser(),
            raw,
            before_claim=mark_claim,
            on_pool_settled=settled.append, epoch_for_tick=epoch_for_tick, history_database=db,
        )

    try:
        try:
            funds, selected = _pool_poll(db) if first_poll is None else first_poll
        except ArenaStoreError as exc:
            if _defer_unavailable_preclaim(exc, lane):
                return 0
            raise
        if selected == set():
            return 0
        return poll_pool_experiments(
            prompt,
            args.offer_directory,
            db,
            run,
            lane=lane,
            fundable=funds,
            selected=selected,
            regression=getattr(args, "regression_turn", None),
            wave_rank=getattr(args, "wave_rank", None),
            successor_leader=args.successor_first_model,
        )
    except LaneDraining:
        return 0
    except RuntimeError:
        # Only a finished failure acknowledged by its own immutable lease can
        # advance the lane. Neither an ambiguous claim nor uncertain completion
        # can trigger an immediate repeat of that operation.
        if settled == ["failed"]:
            return 1
        raise
    finally:
        db.close()


def _init_collection_process():
    # The SDK registers a regular atexit hook. A multiprocessing child closes its
    # log pipe earlier, so drain that child's listener before queue finalizers.
    import atexit
    from multiprocessing.util import Finalize

    def stop_sdk_listener():
        logs = sys.modules.get("bittensor.utils.btlogging")
        listener = getattr(getattr(logs, "logging", None), "_listener", None)
        if listener is not None and getattr(listener, "_thread", None) is not None:
            atexit.unregister(listener.stop)
            listener.stop()
    from lab_arena.collection_chain_access import close_lane_chain
    Finalize(None, close_lane_chain, exitpriority=25)
    Finalize(None, stop_sdk_listener, exitpriority=20)


def _fundable_program(directory, database, funds, selected_packs=None):
    """Scheduling hint only. The atomic DB preview and lease still authorize every charged call."""
    from scripts.collection_review import read_file
    if funds == 0:
        return False
    configured = False
    for path in sorted(directory.glob("pool-*.json")):
        try:
            raw = json.loads(read_file(path))
            if raw.get("program"):
                from lab_arena.collection_programs import is_retired_program
                if is_retired_program(raw["program"]):
                    configured = True
                    continue
            arms = raw["arms"]
            caps = [a["budget_microusd"] for a in arms]
            slots = len(raw["cases"]) * sum(a["repeats"] for a in arms)
            if not caps or not all(type(c) is int and c > 0 for c in caps) or not 1 <= slots <= 4096:
                continue
        except (ValueError, KeyError, OSError, TypeError):
            continue
        configured = True
        if min(caps) > funds:
            continue
        # A finite empty native selection cannot dispatch any work. Check it
        # once before querying historical pack states, after validating an
        # affordable manifest. None still permits unrestricted discovery.
        if selected_packs is not None and selected_packs() == set():
            return False
        state = database.rpc("collection_pool_pack_state_v1", {"p_batch": path.stem, "p_slots": slots})
        if state not in ("complete", "open", "running"):
            raise ValueError("invalid funded pack state")
        if state == "open" or (state == "complete" and raw.get("successor_seeds")):
            return True
    if not configured:
        raise ValueError("no standing program is configured")
    return False


def governed_lane_ids(tier, shard, *, preparing=False):
    """Partition local callers. PostgreSQL owns the limit on funded leases."""
    if type(tier) is not int or tier not in (4, 16, 40, 66, 128, 256, 512):
        raise ValueError("unapproved worker tier")
    if shard is None:
        if tier > 66:
            raise ValueError("higher worker tiers require separate shards")
        return range(tier)
    if type(shard) is not int or not 0 <= shard < 16:
        raise ValueError("invalid worker shard")
    first = 32 * shard
    stop = min(tier, first + 32)
    if preparing and tier >= 66 and first < stop:
        # The tail of a 66-wide tier has only two funded places. Leave room for
        # chain checks and completed-job capture while the allocator fills them.
        stop = max(stop, first + 8)
    return range(first, stop)


def _worker_process_context(shard):
    from multiprocessing import get_context

    if shard is None or sys.platform != "linux":
        return get_context("spawn")
    # A clean fork server shares read-only imports. It never inherits the
    # working gateway process's database, chain connections or provider clients.
    context = get_context("forkserver")
    context.set_forkserver_preload(["scripts.run_locked_collection", "async_substrate_interface", "boto3"])
    return context


def run_governed_lanes(
    args,
    lanes,
    *,
    executor=None,
    tick=governed_tick,
    first_poll=None,
    refill_poll=None,
    clock=time.monotonic,
    sleep=time.sleep,
    timer_active=_worker_timer_active,
    checkout_moved=runtime_version.checkout_moved,
):
    from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
    from lab_arena.collection_intake import register_signatures

    shard = getattr(args, "worker_shard", None)
    lane_ids = governed_lane_ids(lanes, shard, preparing=refill_poll is not None)
    if not lane_ids:
        return 0
    limits = dict.fromkeys(lane_ids, args.max_jobs)
    if lanes in (128, 256) and refill_poll is not None and args.max_jobs > 1:
        # Share one caller's burst budget. The spare can prepare during capture
        # or admission. The database still enforces the configured funded tier.
        # Keep its scheduler cursor outside the 512 funded cursor IDs.
        spare_limit = args.max_jobs // 2
        limits[lane_ids[-1]] -= spare_limit
        limits[512 + shard] = spare_limit
    args = argparse.Namespace(**{**vars(args), "max_jobs": 1, "funded_worker_lanes": lanes})
    deadline = clock() + 1800
    counts = dict.fromkeys(limits, 0)
    stopped = set()
    if not timer_active():
        return 0
    moved = False
    readers = nullcontext({})
    if executor is None and lanes >= 256 and shard is not None:
        from lab_arena.collection_shard_chain import shard_readers
        readers = shard_readers(limits, args.offer_directory)
    if executor is None:
        executor = ProcessPoolExecutor(
            max_workers=len(limits), mp_context=_worker_process_context(shard),
            initializer=_init_collection_process
        )
    # The parent sanitizes exceptions from spawned workers against the same RPC names.
    register_signatures()
    # Share only the parent's finite selection on the opening wave. The native
    # preview and atomic claim still select and authorize every actual payer.
    opening_tick = partial(tick, first_poll=first_poll) if first_poll is not None else tick
    with readers as endpoints, executor as workers:
        # Reserve at most one regression turn per 19 ordinary completions.
        # Charge on submission so parallel lanes cannot spend the same turn.
        ordinary = 0
        checking = set()
        # Back off idle previews only for an unchanged set of released waves.
        # Selection and progress are shard-local, admission remains global.
        current_packs = first_poll[1] if first_poll else None
        empty_waves = 0
        had_work = False

        def submit(fn, lane):
            nonlocal ordinary
            options = argparse.Namespace(**vars(args))
            if endpoints:
                options.shard_chain_reader = endpoints[lane]
            if watch_for_work and lanes >= 8 and current_packs and len(current_packs) <= lanes:
                # With more rosters than callers preserve the saved cursor.
                options.wave_rank = ranks[lane] + empty_waves
            options.regression_turn = ordinary >= 19
            if options.regression_turn:
                ordinary -= 19
                checking.add(lane)
            return workers.submit(fn, options, lane, deadline)

        watch_for_work = shard is not None and refill_poll is not None
        shard_count = (lanes + 31) // 32

        order = list(limits)
        if watch_for_work:
            # Interleave adjacent shards. The last shard has only eight
            # callers at tiers 40 and 66. Give its overflow to the others.
            offset = shard % len(lane_ids)
            order = order[offset:] + order[:offset]
            tail = len(governed_lane_ids(lanes, shard_count - 1, preparing=True))
            ranks = {lane: i * (shard_count - 1) + min(i, tail) + shard
                     for i, lane in enumerate(order)}

        def dispatch_width(hint):
            width = _wave_width(hint[1]) if watch_for_work and hint else None
            return sum(rank < width for rank in ranks.values()) if width else None

        width = dispatch_width(first_poll)
        running = {submit(opening_tick, lane): lane for lane in order[:width]}
        # A partial wave can leave a shard with no completion of its own.
        # Keep checking through a slow sibling's final settlement (about 50s
        # on Sol), then return to the ordinary idle cadence.
        last_wave = clock() if width else None
        while running or watch_for_work:
            interval = 30
            if last_wave is not None:
                age = clock() - last_wave
                if age < 15:
                    interval = 1
                elif age < 75:
                    interval = 3
            if running:
                timeout = None
                if watch_for_work and clock() < deadline:
                    busy = set(running.values())
                    if any(lane not in busy and lane not in stopped and counts[lane] < limits[lane]
                           for lane in limits):
                        # A sibling can still be executing the previous wave when
                        # an idle, unleased lane becomes fundable again.
                        # Even a full wave must be able to discover new mixed work.
                        # Check for independent releases during a full wave.
                        poll_after = 3 if width and len(running) >= width else interval
                        timeout = min(poll_after, max(0, deadline - clock()))
                done, _ = wait(running, timeout=timeout, return_when=FIRST_COMPLETED)
                progress = not done
            else:
                # The parent timer waits for *all* shards. An early-finishing
                # shard must be able to pick up new work during its sibling's burst.
                remaining = deadline - clock()
                if moved or remaining <= 0 or not timer_active() or all(
                    lane in stopped or counts[lane] >= limits[lane] for lane in limits
                ):
                    break
                sleep(min(interval, remaining))
                done = ()
                progress = True
            for future in done:
                lane = running.pop(future)
                try:
                    count = future.result()
                    if type(count) is not int or count not in (0, 1):
                        raise ValueError("invalid governed worker result")
                except Exception as exc:
                    print(
                        json.dumps(
                            {
                                "lane": lane,
                                "status": "lane_stopped",
                                "reason": type(exc).__name__,
                                **safe_store_error_metadata(getattr(exc, "store_error", None)),
                            }
                        ),
                        file=sys.stderr,
                        flush=True,
                    )
                    # An ambiguous claim may have started. Retire this turn
                    # without reissuing it. Only confirmed empty polls refund.
                    checking.discard(lane)
                    stopped.add(lane)
                    continue
                if lane in checking:
                    checking.remove(lane)
                    if not count:
                        ordinary += 19
                else:
                    ordinary += count
                counts[lane] += count
                progress |= bool(count)
                if count and width:
                    last_wave = clock()
                    had_work = True
                    empty_waves = 0
            if done and not running and width:
                if not stopped and not had_work:
                    empty_waves += 1
                had_work = False
            if progress and not moved and clock() < deadline and timer_active():
                busy = set(running.values())
                ready = [lane for lane in order
                         if lane not in busy and lane not in stopped and counts[lane] < limits[lane]]
                if ready and checkout_moved():
                    # A release moved the checkout under this run. New ticks would import some modules from
                    # the new commit on top of the old ones. Let running ticks finish; the shard loop restarts
                    # this run on one commit.
                    moved = True
                    print(json.dumps({"status": "runner_checkout_moved", "shard": shard}), flush=True)
                elif ready:
                    refill_tick = tick
                    if refill_poll is not None:
                        hint = refill_poll()
                        if not hint[0] or not hint[1]:
                            current_packs = None
                            empty_waves = 0
                            continue
                        if hint[1] != current_packs:
                            current_packs = hint[1]
                            empty_waves = 0
                            had_work = False
                        width = dispatch_width(hint)
                        if width:
                            if last_wave is None:
                                last_wave = clock()
                            # Back off only after all callers returned empty.
                            # A changed selection or one completion restores
                            # full width. Each lane keeps its usual fallback.
                            limit = max(1, width >> min(6, empty_waves))
                            ready = ready[:max(0, limit - len(running))]
                        else:
                            last_wave = None
                        if not ready:
                            continue
                        refill_tick = partial(tick, first_poll=hint)
                    if not done:
                        print(json.dumps({"status": "idle_shard_refill", "shard": args.worker_shard,
                                          "lanes": len(ready)}), flush=True)
                    for lane in ready:
                        running[submit(refill_tick, lane)] = lane
    if stopped:
        raise RuntimeError(
            "governed worker cycle had an unconfirmed operation; inspect its journal"
        )
    return sum(counts.values())


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--environment-file", type=Path, help="Protected Arena gateway environment"
    )
    p.add_argument("--batch", type=Path, required=True)
    p.add_argument("--offer-directory", type=Path,
                   help="Private directory of subsequent paid manifests named by their signed offer ID")
    p.add_argument("--prompt", type=Path, required=True)
    p.add_argument("--champion-repo", type=Path)
    p.add_argument("--poet-repo", type=Path)
    p.add_argument("--max-jobs", type=int, default=1)
    p.add_argument("--governed-workers", action="store_true",
                   help="Use the approved database worker tier, epoch budget and route backoff on paid work")
    p.add_argument("--worker-shard", type=int, choices=range(16),
                   default=os.environ.get("LEADPOET_COLLECTION_SHARD"),
                   help="Run this 32-lane slice of the global database tier")
    p.add_argument("--productive-burst", action="store_true",
                   help="Paid service only: admit up to 64 jobs per lane or 30 minutes of new work, and drain on timer stop")
    p.add_argument("--successor-first-model", nargs=2, metavar=("PROGRAM", "MODEL"),
                   help="Lead only future renewable packs of this program with an existing assigned model")
    p.add_argument("--research-case-index", type=Path)
    p.add_argument("--research-claim-wait-seconds", type=int, default=1800,
                   help="How long a licensed research run keeps retrying its one claim while epoch room is short")
    p.add_argument("--research-priority-offers", type=Path,
                   help="Standing offer directory whose claim-admission queues a waiting research claim may "
                        "briefly hold, so finishing standing jobs free its epoch room")
    p.add_argument(
        "--research-stdio",
        action="store_true",
        help="relay a single research assignment to the isolated validator worker",
    )
    p.add_argument("--claim-pack", type=Path)
    p.add_argument("--control-pack", type=Path)
    p.add_argument("--preflight", action="store_true")
    p.add_argument(
        "--rejudge-ready",
        type=UUID,
        nargs=2,
        metavar=("JOB_UUID", "ATTEMPT_UUID"),
        help="Retry unavailable owner judgments for one recorded first live job",
    )
    p.add_argument("--pilot-only", action="store_true", help="Accept only unpaid synthetic qualification jobs")
    p.add_argument("--experiment-inputs", type=Path, help="Protected hash-addressed student sources and split policy")
    p.add_argument("--next-correction", type=Path,
                   help="Optional staged correction pilot to try before the qualification pack")
    p.add_argument(
        "--next-reference",
        type=Path,
        help="Optional private binding from a settled pilot successor to one frozen complete reference",
    )
    args = p.parse_args(argv)
    if args.successor_first_model and (
        not args.offer_directory
        or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", args.successor_first_model[0])
        or args.successor_first_model[1] not in GENERATOR_ROUTES
    ):
        p.error(
            "successor-first-model requires offer-directory, an experiment id and an approved model"
        )
    if args.environment_file:
        from scripts.run_lab_arena_service import load_scoped_environment

        from lab_arena.collection_evidence_lookup import SCHEMA as EVIDENCE_SCHEMA

        evidence_batch = json.loads(args.batch.read_text()).get("schema") == EVIDENCE_SCHEMA
        if not args.preflight and (args.research_stdio or args.governed_workers or evidence_batch):
            load_scoped_environment(args.environment_file, vault_caller=True)
        else:
            load_scoped_environment(args.environment_file)
    if args.worker_shard is not None and not args.governed_workers:
        p.error("worker-shard requires governed-workers")
    if args.governed_workers and (not args.offer_directory or not args.productive_burst):
        p.error("governed-workers requires the existing paid service burst")
    if args.productive_burst and not args.offer_directory:
        p.error("productive-burst requires offer-directory")
    job_limit = 64 if args.productive_burst else (8 if args.offer_directory else 6)
    if not 1 <= args.max_jobs <= job_limit:
        p.error("invalid job limit for this worker")
    baseline = json.loads(args.batch.read_text())
    if args.offer_directory:
        if (args.preflight or args.pilot_only or args.next_reference or args.next_correction
                or args.research_stdio or args.rejudge_ready or not args.offer_directory.is_dir()):
            p.error("offer-directory requires the bounded paid comparison worker")
        prompt = json.loads(args.prompt.read_text())
        database, _ = evidence_stores()
        limit = args.max_jobs
        args.max_jobs = 1  # Re-select the program and live funds after every actual job.
        if database.rpc("collection_pool_active_v1", {}) is True:
            args.experiment_inputs = (
                args.experiment_inputs
                or args.offer_directory.parent / "experiment-inputs"
            )
            if args.governed_workers:
                tier = None
                if args.worker_shard is not None:
                    tier = database.rpc("collection_worker_lanes_v1", {})
                    if not governed_lane_ids(tier, args.worker_shard):
                        return 0
                args.max_jobs = limit
                from lab_arena.collection_chain_access import chain_cooling
                shard_directory = args.offer_directory if args.worker_shard is not None else None
                if shard_directory is not None:
                    _auto_refill(shard_directory, database)
                funds, selected = _startup_poll(
                    args.offer_directory, database, shared=shard_directory is not None
                )
                if funds and not chain_cooling(args.offer_directory):
                    if runtime_version.SOURCE_METADATA["validator_source_origin"] == "unknown":
                        # Without a loaded commit, a release that moves the checkout cannot stop new claims.
                        print(json.dumps({"status": "runner_checkout_unverified"}), file=sys.stderr, flush=True)
                    run_governed_lanes(
                        args, tier if tier is not None else database.rpc("collection_worker_lanes_v1", {}),
                        first_poll=(funds, selected) if selected else None,
                        refill_poll=_finite_refill_poll(
                            database, directory=shard_directory,
                            before=partial(_auto_refill, shard_directory, database) if shard_directory else None,
                        ) if selected else None,
                    )
                return 0
            def scan():
                settled = []
                handled = poll_pool_experiments(
                    prompt, args.offer_directory, database,
                    partial(_run_options, args, p, on_pool_settled=settled.append),
                    successor_leader=args.successor_first_model,
                )
                # A clipped, unpayable output is retained. Resume at the ordinary timer
                # rather than immediately funding more potentially unusable work.
                return handled and (not args.productive_burst or settled == ["accepted"])

            poll_funded_burst(limit, scan, productive=args.productive_burst)
        elif args.worker_shard in (None, 0):
            poll_paid_offers(
                baseline, prompt, args.offer_directory, partial(_run_options, args, p)
            )
        return 0
    if args.next_reference and (
        args.max_jobs != 1
        or not args.pilot_only
        or args.preflight
        or args.rejudge_ready
        or args.research_stdio
        or baseline.get("mode") != "pilot"
        or args.next_reference == args.batch
    ):
        p.error("reference progression requires the bounded one-job pilot worker")
    if args.next_correction:
        if (args.max_jobs != 1 or args.preflight or args.rejudge_ready
                or args.research_stdio or not args.experiment_inputs or args.next_correction == args.batch):
            p.error("correction-first polling requires one job and distinct private batch files")
        from lab_arena import collection_intake as funding
        from lab_arena.collection_experiment import SCHEMA
        from scripts.collection_review import read_file

        if args.next_correction.exists():
            base_mode = baseline.get("mode", "pilot")
            if base_mode == "live" and args.pilot_only:
                p.error("pilot-only polling cannot run live work")
            try:
                funding.correction_terms_hash(base_mode)
            except funding.IntakeError as exc:
                if exc.code != "collection_correction_terms_unavailable":
                    raise
            else:
                admission_attempted = False

                def before_claim():
                    nonlocal admission_attempted
                    admission_attempted = True

                try:
                    candidate = json.loads(read_file(args.next_correction))
                    if candidate.get("schema") != SCHEMA or candidate.get("mode") != base_mode:
                        raise ValueError("staged correction differs from the approved consent")
                    funding.require_correction_grant(base_mode, candidate.get("terms_sha256"))
                    if _run_options(args, p, candidate, before_claim=before_claim):
                        return 0
                except Exception as exc:
                    # A faulty optional pack must not starve the qualification queue.
                    # Once a claim is sent, its outcome may be ambiguous on disconnect.
                    if admission_attempted:
                        raise
                    print(json.dumps({"status": "correction_held", "reason": type(exc).__name__}),
                          file=sys.stderr, flush=True)
    if args.next_reference and args.next_reference.exists():
        from scripts.collection_reference_followup import reference_for_poll
        from lab_arena.store import ArenaStoreError
        from scripts.collection_review import read_file

        try:
            database, objects = evidence_stores()
            baseline = reference_for_poll(
                baseline,
                json.loads(read_file(args.prompt)),
                args.next_reference,
                database,
                objects,
            )
            from scripts.collection_qualification_followup import qualification_for_poll

            if baseline.get("route_witness_sha256"):
                baseline, controls = qualification_for_poll(
                    baseline,
                    json.loads(read_file(args.prompt)),
                    args.next_reference.parent,
                    database,
                    objects,
                )
                if controls is not None:
                    args.control_pack = controls
        except (ValueError, OSError, KeyError, TypeError, ArenaStoreError) as exc:
            print(
                json.dumps(
                    {"status": "reference_followup_held", "reason": type(exc).__name__}
                ),
                file=sys.stderr,
                flush=True,
            )
    _run_options(args, p, baseline)
    return 0


def _run_options(args, p, raw, *, before_claim=None, on_pool_settled=None, epoch_for_tick=None, history_database=None):
    """Return how many new jobs were executed, for bounded pilot polling."""
    prompt = json.loads(args.prompt.read_text())
    from lab_arena import collection_experiment as experiments
    from lab_arena import collection_research_pool
    from lab_arena import collection_evidence_lookup as evidence
    from lead_order_vault import icp_fit
    from lab_arena import collection_email_rl, collection_gtm_workflows, collection_icp_fit, collection_p_panel_spec, collection_ranked_spec, collection_scorecard
    from lab_arena import collection_sales_recovery_index
    ranked = raw.get("schema") == collection_ranked_spec.SCHEMA
    p_panel = raw.get("schema") == collection_p_panel_spec.SCHEMA
    gtm_eval = raw.get("schema") == collection_gtm_workflows.SCHEMA
    email_rl = raw.get("schema") == collection_email_rl.SCHEMA
    scorecard = raw.get("schema") == collection_scorecard.SCHEMA
    sales = raw.get("schema") == "sales-1000-dev1"
    sales_recovery = raw.get("schema") == collection_sales_recovery_index.SCHEMA
    measurement = (ranked or p_panel or gtm_eval or email_rl or scorecard or sales
                   or sales_recovery
                   or raw.get("schema") in (icp_fit.SCHEMA, collection_icp_fit.FRONTIER_SCHEMA))
    research_spec = None
    evidence_spec = None
    experiment = None
    recovery_context = None
    if raw.get("schema") == evidence.SCHEMA:
        # Company evidence lookups: four fixed Deepline calls in-process, no model and no relay.
        evidence_spec = evidence.load_evidence_pack(raw, prompt)
        if (args.offer_directory or args.pilot_only or args.rejudge_ready or args.claim_pack or args.control_pack
                or args.next_correction or args.research_stdio):
            p.error("company evidence lookups require their own bounded private worker")
        policy = evidence_spec.policy
        scenarios = list(raw["scenario_ids"])
    elif raw.get("schema") == collection_research_pool.SCHEMA:
        research_spec = collection_research_pool.load_research_pack(raw, prompt)
        if args.offer_directory or args.pilot_only or args.rejudge_ready or args.claim_pack or args.control_pack or args.next_correction:
            p.error("licensed research requires its own bounded private worker")
        policy = research_spec.policy
        scenarios = [raw["scenario_id"]]
    elif measurement or raw.get("schema") == experiments.SCHEMA:
        if args.research_stdio or args.rejudge_ready or args.claim_pack or args.control_pack or args.research_case_index:
            p.error("correction experiments require synthetic inputs only")
        experiment = experiments.load_experiment(raw, prompt)
        policy = experiment.policy
        scenarios = [c["scenario_id"] for c in raw["cases"]]
    else:
        policy = load_batch(raw, prompt)
        scenarios = raw["scenario_ids"]
    judge_key = os.getenv("LEADPOET_COLLECTION_JUDGE_KEY") or os.getenv(
        "LAB_ARENA_OPENROUTER_API_KEY"
    )
    if args.rejudge_ready:
        if (
            (args.pilot_only and not policy.pilot)
            or args.preflight
            or args.research_stdio
            or os.getenv("LAB_ARENA_COLLECTION_MODE")
            != ("pilot" if policy.pilot else "live")
            or not live_finney_arena()
            or not judge_key
        ):
            p.error(
                "owner adjudication requires the original Finney/71 mode, batch and owner credential"
            )
        database, objects = evidence_stores()
        job_id, attempt_id = map(str, args.rejudge_ready)
        with closing(HttpxProviderTransport()) as transport:
            rejudge_ready(
                database,
                objects,
                transport,
                raw,
                policy,
                prompt,
                judge_key,
                job_id,
                attempt_id,
            )
        print(json.dumps({"job": job_id, "status": "verified"}))
        return 0
    standing = bool(experiment and experiment.batch_id.startswith("pool-"))
    if not measurement and not evidence_spec and (not args.champion_repo or not args.poet_repo):
        p.error("running generators requires --champion-repo and --poet-repo")
    if args.pilot_only and (
        raw["mode"] != "pilot" or not policy.pilot or not policy.qualification
        or any(s.startswith("research-") for s in scenarios)
    ):
        p.error("the pilot worker requires a synthetic qualification batch")
    controls = None if experiment or research_spec or evidence_spec else ControlPack(
        raw,
        (
            json.loads(args.control_pack.read_text())
            if args.control_pack
            else {"schema": PACK_SCHEMA, "cases": {}}
        ),
    )
    claim_pack = None
    if args.claim_pack or "claim_pack_sha256" in raw:
        from lab_arena.collection_claims import verify_pack
        from scripts.collection_review import read_file

        if not args.claim_pack:
            p.error("frozen claim report pack is required")
        claim_pack = verify_pack(
            json.loads(read_file(args.claim_pack)),
            Path(os.environ["LAB_ARENA_COLLECTION_CLAIM_PUBLIC_KEY_FILE"]).read_bytes(),
            raw["claim_pack_sha256"],
        )
    research_index = None
    if any(s.startswith("research-") for s in scenarios):
        if not args.research_case_index:
            p.error("supply the committed research case index")
        research_index = json.loads(args.research_case_index.read_text())
        if judge.digest(research_index) != raw["research_index_sha256"] or not {
            s for s in scenarios if s.startswith("research-")
        } <= set(research_index):
            raise ValueError("research case index differs from frozen pack")
        if evidence_spec:
            if not args.preflight and args.max_jobs != 1:
                raise ValueError("company evidence lookups run one governed job per invocation")
        elif not args.preflight and (not args.research_stdio or args.max_jobs != 1):
            raise ValueError(
                "research requires one authenticated validator relay per invocation"
            )
    if ranked:
        from lab_arena import collection_ranked_worker, ranked_cases
        agent = builder = ranked_cases.HARNESS_COMMIT
        harness = collection_ranked_worker.installed_harness(args.experiment_inputs)
    elif p_panel:
        from lab_arena import collection_p_panel_worker, p_panel_cases
        protocol = collection_p_panel_spec.stage_protocol(experiment.raw["stage"])
        agent = builder = p_panel_cases.harness_commit(protocol)
        harness = collection_p_panel_worker.installed_root(args.experiment_inputs, protocol)
    elif gtm_eval:
        agent = builder = collection_gtm_workflows.SOURCE
    elif email_rl:
        agent = builder = collection_email_rl.SOURCE
    elif sales:
        from lab_arena import collection_sales_workflows, collection_sales_worker
        study = collection_sales_workflows.installed(
            args.experiment_inputs, collection_sales_workflows.arm_of([experiment.batch_id])
        )
        agent = builder = study.offer(raw).raw["source"]
    elif sales_recovery:
        from lab_arena import collection_sales_recovery_runtime, collection_sales_workflows
        if not args.experiment_inputs:
            p.error("held Sales recovery requires the protected experiment input root")
        recovery_context = collection_sales_recovery_runtime.load_held_recovery(
            args.experiment_inputs / "sales-recovery32",
            reviewed_plan_sha256=collection_sales_recovery_index.REVIEWED_PLAN_SHA256,
        )
        history_recovery = experiment.batch_id in collection_sales_recovery_index.HISTORY_BATCHES
        recovery_context.offer(experiment, history_bound_continuation=history_recovery)
        study = recovery_context.study
        agent = builder = collection_sales_workflows.CORRECTION_SOURCE
    elif scorecard:
        agent = builder = collection_scorecard.roster_for(experiment.batch_id).SOURCE
    elif measurement:
        from lab_arena import collection_icp_fit
        agent = builder = collection_icp_fit.SOURCE
    elif research_spec:
        agent, builder = collection_research_pool.research_agent_revision(raw), POET_REV
    elif evidence_spec:
        agent = builder = evidence.EVIDENCE_LOOKUP_REV
    else:
        agent, builder = experiments.source_revisions(raw) if experiment else comparison_revisions(raw)
    source_args = (
        {"corrections": True, "builder_revision": builder}
        if experiment or "capture_version" in raw
        else {}
    )
    if experiment or (research_spec and "agent_revision" in raw):
        source_args["agent_revision"] = agent
    with ExitStack() as workflow:
        def load_workflow():
            pinned = workflow.enter_context(workflow_sources(args.champion_repo, args.poet_repo, **source_args))
            inputs = experiments.read_inputs(experiment, args.experiment_inputs, pinned, prompt=prompt) if experiment else None
            return pinned, inputs

        prepare_workflow = None
        if measurement or evidence_spec:
            sources = experiment_inputs = None
        elif history_database is not None and standing and args.governed_workers and args.max_jobs == 1 and not args.preflight:
            sources, experiment_inputs, prepare_workflow = experiments.candidate_workflow(experiment, history_database, load_workflow)
        else:
            sources, experiment_inputs = load_workflow()
        try:
            for sid in ([] if experiment else scenarios):
                if not sid.startswith("research-"):
                    pack_split(raw, sources[1], sid)
        except ComparisonSplitHold as exc:
            if args.preflight:
                raise
            return report_split_hold(policy, exc)
        if args.preflight:
            print(
                json.dumps(
                    {
                        "batch": policy.batch_id,
                        "models": (
                            len({a["model"] for a in raw["arms"]})
                            if experiment
                            else 1 if research_spec or evidence_spec else len(raw["budgets_microusd"])
                        ),
                        "scenarios": len(scenarios),
                        "champion": agent,
                        "builder": builder,
                    }
                )
            )
            return 0
        mode = os.environ.get("LAB_ARENA_COLLECTION_MODE", "off")
        if (
            mode != raw["mode"]
            or not live_finney_arena()
        ):
            raise ValueError("collection environment/scope mismatch")
        db, objects = evidence_stores()
        cm = CredentialManager(kms_key_id=os.environ["LAB_ARENA_CREDENTIAL_KMS_KEY_ID"])
        config = chain.ArenaChainConfig(
            os.environ["LAB_ARENA_CHAIN_ENDPOINT"], 71, "finney", 30
        )
        governed = standing and getattr(args, "governed_workers", False)
        with ExitStack() as stack:
            if governed:
                from lab_arena.collection_chain_access import lane_chain
                stack.callback(db.close)
                shared = getattr(args, "shard_chain_reader", None)
                client = None if shared else stack.enter_context(lane_chain(config, args.offer_directory))
            else:
                shared = None
                client = stack.enter_context(closing(chain.ArenaChain(config, chain.connect_substrate(config))))
            cutover = chain.load_arena_cutover()
            current_epoch = shared.epoch if shared else partial(chain.current_settlement_epoch, client, cutover)
            resolve_owner = shared.owner if shared else partial(resolve_finalized_owner, client)
            from lab_arena import collection_weight_gate
            weight_gate = collection_weight_gate.from_environment(
                shared.weight_age if shared else collection_weight_gate.chain_reader(client))
            research = None
            protocol_out = sys.stdout.buffer
            if research_index is not None and evidence_spec:
                research = evidence.EvidenceLookup(evidence.EvidenceCases(research_index),
                                                   grant=evidence.EvidenceGrant.deployed(), objects=objects)
            elif research_index is not None:
                from lab_arena.collection_research import (
                    FrozenResearchCases,
                    RemoteResearch,
                )
                from lab_arena.store import ArenaStore

                from lab_arena.collection_research_grading import platform_broker_factory

                # Fresh native grades run on platform keys, resolved at grade time.
                cases = FrozenResearchCases(ArenaStore(db), objects, research_index,
                                            grade_broker=platform_broker_factory())

                @contextmanager
                def open_channel(job):
                    yield sys.stdin.buffer, protocol_out

                from lab_arena.collection_research_capture import ResearchGrant
                research = RemoteResearch(open_channel, cases.load, cases.grade, grant=ResearchGrant.deployed(), objects=objects)
            if not governed:
                chain.current_settlement_epoch(client, cutover)
            transport = stack.enter_context(closing(HttpxProviderTransport()))
            if args.research_stdio:
                stack.enter_context(redirect_stdout(sys.stderr))
            if evidence_spec:
                from lab_arena import collection_vault
                from lab_arena.collection_governor import GovernedIntake, prepare_epoch
                from scripts.prepare_collection_experiment import lock_pool_admission
                if not collection_vault.enabled():
                    p.error("company evidence lookups require the active attested vault")
                epoch = lambda: chain.current_settlement_epoch(client, cutover)
                lock = partial(lock_pool_admission, args.batch.parent.resolve())
                epoch_id = prepare_epoch(client, cutover, db, lock)
                intake = GovernedIntake(db, cm, epoch_id, evidence_spec.routes, epoch, admission_lock=lock,
                                        vault_gate=_vault_gate(args), research_registration=None,
                                        independent_research=True, weight_gate=weight_gate)
                completed = evidence.run_evidence_pack(
                    evidence_spec, research, intake, db, objects, transport, intake.prices,
                    lambda hk: resolve_finalized_owner(client, hk), epoch)
            elif research_spec:
                from lab_arena import collection_vault
                from lab_arena.collection_governor import GovernedIntake, prepare_epoch
                from scripts.prepare_collection_experiment import lock_pool_admission
                if not collection_vault.enabled():
                    p.error("licensed research requires the active attested vault")
                epoch = lambda: chain.current_settlement_epoch(client, cutover)
                lock = partial(lock_pool_admission, (args.offer_directory or args.batch.parent).resolve())
                epoch_id = prepare_epoch(client, cutover, db, lock)
                intake = GovernedIntake(db, cm, epoch_id, research_spec.routes, epoch, admission_lock=lock, vault_gate=_vault_gate(args),
                                        research_registration=raw["registration_id"],
                                        independent_research="payer_selection" in raw,
                                        required_research_tariff=raw.get("required_research_tariff"),
                                        weight_gate=weight_gate)
                refreshed = [time.monotonic()]

                def refresh_capacity():
                    # The claim needs a capacity row validated within 5 minutes and the current epoch.
                    # A failed refresh leaves the old epoch, which the claim refuses; the wait goes on.
                    if time.monotonic() - refreshed[0] >= 60:
                        refreshed[0] = time.monotonic()
                        try:
                            intake.epoch = prepare_epoch(client, cutover, db, lock)
                        except Exception as exc:
                            print(json.dumps({"event": "research_capacity_refresh_failed",
                                              "error": type(exc).__name__}), file=sys.stderr, flush=True)

                hold = room = None
                if args.research_priority_offers is not None:
                    from scripts.prepare_collection_experiment import hold_standing_admission, standing_admission_queues
                    standing_offers = args.research_priority_offers.resolve()
                    if standing_offers == (args.offer_directory or args.batch.parent).resolve():
                        p.error("--research-priority-offers must be the standing offer directory, "
                                "not this research run's own")
                    try:
                        standing_admission_queues(standing_offers)
                    except OSError as exc:
                        p.error(f"--research-priority-offers has no usable standing claim queues ({type(exc).__name__})")
                    room = lambda: collection_research_pool.research_room(db, intake.epoch)

                    @contextmanager
                    def hold():
                        # Pause new standing claims only while this one claim waits for room.
                        started = time.monotonic()
                        with hold_standing_admission(standing_offers) as queues:
                            print(json.dumps({"event": "research_claim_hold", "queues": queues}),
                                  file=sys.stderr, flush=True)
                            try:
                                yield
                            finally:
                                print(json.dumps({"event": "research_claim_hold_released",
                                                  "seconds": round(time.monotonic() - started, 1)}),
                                      file=sys.stderr, flush=True)

                completed = collection_research_pool.run_research_pack(
                    research_spec, research, intake, db, objects, transport, intake.prices,
                    lambda hk: resolve_finalized_owner(client, hk), epoch,
                    wait_seconds=max(0, min(args.research_claim_wait_seconds, 3600)), refresh=refresh_capacity,
                    hold=hold, room=room)
            elif experiment:
                if not standing and not judge_key:
                    raise ValueError("private claim-reader credential unavailable")
                intake = CollectionIntake(db, cm, mode)
                price = (lambda model: endpoint_prices(experiment.routes,models=[model])) if standing else prices_for_assignment(experiment.routes,policy)
                if standing and getattr(args, "governed_workers", False):
                    from lab_arena.collection_governor import GovernedIntake, prepare_epoch
                    from scripts.prepare_collection_experiment import lock_pool_admission, lock_pool_preview
                    offers = args.offer_directory.resolve()
                    lock = partial(lock_pool_admission, offers)
                    shard = getattr(args, "worker_shard", None)
                    # Check finality under the shard's queue immediately before the
                    # native claim. The database retains its single funded writer.
                    lease_lock = partial(lock_pool_admission, offers, shard=shard,
                                         lanes=getattr(args, "funded_worker_lanes", 0))
                    preview = (
                        partial(lock_pool_preview, offers, shard, lane=getattr(args, "model_preview_lane", None),
                                lanes=getattr(args, "funded_worker_lanes", 0))
                        if shard is not None else None
                    )
                    epoch_id = (epoch_for_tick or prepare_epoch)(client, cutover, db, lock)
                    intake = GovernedIntake(db,cm,epoch_id,experiment.routes,
                        partial(current_epoch, batch_storage=True),
                        admission_lock=lease_lock, preview_lock=preview, vault_gate=_vault_gate(args),
                        before_claim=before_claim, weight_gate=weight_gate)
                    before_claim = None  # Rechecked inside admission after any wait.
                    from lab_arena.collection_sampling import synthetic_policy
                    intake.synthetic_audit = synthetic_policy(offers, experiment)
                    price = intake.prices
                if measurement:
                    from lab_arena import collection_vault
                    if not governed or not collection_vault.enabled() or args.max_jobs != 1:
                        raise ValueError("evaluation jobs require a governed attested single-slot worker")
                    if sales:
                        return collection_sales_worker.execute(experiment, study, intake, db, objects, transport,
                                                               price, resolve_owner, current_epoch, before_claim,
                                                               on_pool_settled)
                    if sales_recovery:
                        from lab_arena import collection_sales_worker
                        return collection_sales_worker.execute_recovery(
                            experiment,
                            study,
                            recovery_context.plan,
                            intake,
                            db,
                            objects,
                            transport,
                            price,
                            resolve_owner,
                            current_epoch,
                            reviewed_plan_sha256=collection_sales_recovery_index.REVIEWED_PLAN_SHA256,
                            parent_context_lookup=recovery_context.parent_context,
                            history_bound_continuation=history_recovery,
                            history_parent_context_lookup=recovery_context.history_parent_context,
                            recovery_link_lookup=recovery_context.admitted_link,
                            before_claim=partial(recovery_context.verify_client, collection_vault.client()),
                            on_settled=on_pool_settled,
                        )
                    if ranked:
                        return collection_ranked_worker.execute(experiment, harness, intake, db, objects, transport,
                                                               price, resolve_owner, current_epoch, before_claim,
                                                               on_pool_settled)
                    if p_panel:
                        return collection_p_panel_worker.execute(experiment, harness, intake, db, objects,
                                                                 transport, price, resolve_owner, current_epoch,
                                                                 before_claim, on_pool_settled)
                    if gtm_eval:
                        return collection_gtm_workflows.run(experiment, intake, db, objects, transport, price,
                                                            resolve_owner, current_epoch, before_claim,
                                                            on_pool_settled)
                    if email_rl:
                        return collection_email_rl.run(experiment, args.experiment_inputs, intake, db, objects,
                                                       transport, price, resolve_owner, current_epoch, before_claim,
                                                       on_pool_settled)
                    if scorecard:
                        return collection_scorecard.run(experiment, args.experiment_inputs, intake, db, objects,
                                                        transport, price, resolve_owner, current_epoch, before_claim,
                                                        on_pool_settled)
                    return collection_icp_fit.run(experiment, intake, db, objects, transport, price,
                                                  resolve_owner, current_epoch, before_claim, on_pool_settled)
                completed = experiments.run_experiment(
                    spec=experiment, sources=sources, inputs=experiment_inputs,
                    intake=intake, database=db, objects=objects, transport=transport, pricing=price,
                    owner_lookup=resolve_owner, judge_key=judge_key,
                    max_jobs=args.max_jobs, epoch=current_epoch,
                    before_claim=before_claim, prepare_workflow=prepare_workflow, prompt=prompt, on_pool_settled=on_pool_settled,
                    on_pool_failure=(partial(stage_failed_pool_continuation, database=db, objects=objects,
                                             directory=args.offer_directory, inputs=args.experiment_inputs, prompt=prompt)
                                     if standing and args.offer_directory else None),
                )
            else:
                completed = run_cohort(
                    raw=raw,
                    policy=policy,
                    prompt=prompt,
                    intake=CollectionIntake(db, cm, mode),
                    database=db,
                    objects=objects,
                    transport=transport,
                    pricing=(
                        (lambda model: endpoint_prices(raw["routes"], models=[model]))
                        if "payment_rule" in raw else prices_for_assignment(raw["routes"], policy)
                    ),
                    epoch=lambda: chain.current_settlement_epoch(client, cutover),
                    sources=sources,
                    owner_lookup=lambda hk: resolve_finalized_owner(client, hk),
                    judge_key=judge_key,
                    max_jobs=args.max_jobs,
                    research=research,
                    controls=controls,
                    claim_pack=claim_pack,
                    recover_idle_pilot=args.pilot_only and args.max_jobs == 1,
                    before_claim=before_claim,
                )
            if completed == 0 and not args.research_stdio:
                print(json.dumps({"batch": policy.batch_id, "status": "idle"}), flush=True)
            if args.research_stdio and completed == 0:
                from lab_arena.collection_research import send

                send(protocol_out, {"type": "idle"})
    return completed


if __name__ == "__main__":
    raise SystemExit(main())
