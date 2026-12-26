"""Shape immutable collection evidence into private audit or reviewed correction datasets."""

from __future__ import annotations

import base64
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
import math
import os
import re
from pathlib import Path
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import load_pem_public_key

from lab_arena.collection_training_eligibility import (
    CITATION_RULE, citation_desk, reasoning_extraction_exclusion, row_training_exclusion,
    strip_reasoning, student_side_flip, training_exclusion,
)
from lab_arena import collection_judge as judge
from lab_arena import collection_judge_review as review
from lab_arena.collection_experiment import (
    NAME,
    SCHEMA,
    SHA,
    _hash,
    load_experiment,
    source_revisions,
)
from lab_arena.collection_quality import require_release_partition, verify_split
from lab_arena.collection_workflow import store_artifact
from lab_arena.collection_journal import WorkflowJournal
from lab_arena import collection_trajectories as trajectories
from lab_arena.collection_broker import batch_versions
from lab_arena.collection_pool import POOL_SCOPE, POOL_PAYMENT_RULE, POOL_TERMS_HASH, job_reward_rate

CORRECTIONS = "collection.correction-pairs.v1"
AUDIT = "collection.experiment-private-audit.v1"
FEEDBACK = "collection.poet-evaluation.v1"
LIMIT = 128 * 1024 * 1024


def _rejected_with_node_reasoning(student, *, extra_revisions=()):
    """Enrich only the exported target; never change the executed checkpoint."""
    from lab_arena.collection_checkpoint import SCHEMA as NODE_SOURCE, require_node_transcript
    from lab_arena.collection_programs import is_approved_student_checkpoint

    rejected = student["rejected"]
    revision = student.get("student_model_revision")
    if student.get("schema") != NODE_SOURCE or revision is None:
        return rejected
    if not is_approved_student_checkpoint(
        student["student_model"], revision, extra_revisions=extra_revisions
    ):
        raise ValueError("correction reasoning has an unapproved student identity")
    original = student["original"]
    meta = json.loads(original["meta.json"])
    literal = [json.loads(line) for line in original["transcript.jsonl"].splitlines() if line.strip()]
    require_node_transcript(literal)
    assistant = [m for m in literal if m.get("role") == "assistant"]
    branch = student["branch_turn"]
    turns = student["student_history"]["turns"]
    if (judge.digest(original) != student["source_sha256"]
            or meta.get("local") is not True or meta.get("model") != student["student_model"]
            or len(assistant) != len(turns) or type(branch) is not int
            or not 0 <= branch < len(assistant)
            or turns[branch]["message"] != len(student["checkpoint"]["messages"])):
        raise ValueError("correction reasoning differs from its original student turn")
    message = assistant[branch]
    visible = {"role": "assistant", "content": message.get("content") or ""}
    if message.get("tool_calls"):
        visible["tool_calls"] = [{"id": c["id"], "type": "function", "function": {
            "name": c["function"]["name"], "arguments": c["function"]["arguments"]}}
            for c in message["tool_calls"]]
    if visible != rejected:
        raise ValueError("correction reasoning belongs to a different student action")
    enriched = {**rejected, **{key: deepcopy(message[key])
        for key in ("reasoning", "reasoning_content", "reasoning_details") if message.get(key)}}
    if not enriched.get("reasoning") and not enriched.get("reasoning_content"):
        exposed = re.match(r"^\s*<think>(.*?)</think>", message.get("raw_content") or "", re.DOTALL)
        if exposed:
            enriched["reasoning"] = exposed[1]
    return enriched


def verified_panel(
    database,
    objects,
    target,
    policy,
    raw,
    prompt,
    receipt,
    approval,
    reviewer_key,
    approver_key,
):
    from scripts.collection_batch import source_bundle

    bundle = source_bundle(raw, prompt, database, objects)
    signed = review.verify_qualification(
        bundle, receipt, reviewer_key, approval, approver_key
    )
    if signed.get("claim_protocol", "collection.fresh-claims.v1") != target.get(
        "claim_protocol", "collection.fresh-claims.v1"
    ):
        raise ValueError("claim reader protocol differs from qualified panel")
    if signed["prompt_sha256"] != policy.prompt_sha256:
        raise ValueError("experiment and qualified panel use different policies")
    if not policy.pilot and not signed.get("allow_live"):
        raise ValueError("panel approval does not authorize live collection")
    if not policy.qualification or {
        policy.version(role) for role in policy.roles
    } != set(signed["judges"]):
        raise ValueError("generator batch uses an unqualified judge panel")
    training_classes = {sid.split("-")[0] for sid in raw["scenario_ids"]}
    target_cases = target.get("scenario_ids") or [
        c["scenario_id"] for c in target["cases"]
    ]
    if any(sid.split("-")[0] not in training_classes for sid in target_cases):
        raise ValueError("judges were not qualified for this task class")
    return signed


def _pair(row, packet, student, *, native=None, extra_revisions=(), student_reasoning=None):
    """Only the separately verified expert's action is a positive target.

    The student side is only ever rejected or context, with its reasoning text stripped.
    """
    link = row.get("correction")
    required_code = {
        "answered",
        "shape",
        "code_grade",
        "no_hard_failure",
        "privacy",
        "training_split",
    }
    if (
        not link
        or not required_code <= set(packet["checks"])
        or not all(v is True for v in packet["checks"].values())
        or (packet.get("projection_error") and native is None)
    ):
        return None
    if native is not None:
        if not native["complete_verified"] or not native["task_pass"]:
            return None
    elif judge.claim_verdict(packet) not in {"passed", "not_applicable"}:
        return None
    checks = link.get("correction_step_checks", {})
    required = {
        "same_pre_state",
        "different_action",
        "student_action_fatal",
        "expert_step_recoverable",
    }
    from lab_arena.collection_pool_source import SCHEMA as FUNDED_STUDENT
    funded_mistake = native is not None and student.get("schema") == FUNDED_STUDENT
    # A wrong, revisable memo is still a genuine negative when its exact failed
    # paid source was independently reconstructed and its expert branch passed.
    from lab_arena.collection_sales_evidence import signed_memo_repair
    repair = None
    if (native is not None and not funded_mistake and checks.get("same_pre_state") is True
            and checks.get("different_action") is True):
        repair = signed_memo_repair(student, row, packet)
    needed = required - {"student_action_fatal"} if funded_mistake else required
    if repair:
        # The historical reference-completion test applies to irreversible actions.
        # Here the observed incorrect write persisted, and the first expert action has verifiable evidence of repair.
        needed = {"same_pre_state", "different_action"}
    if set(checks) != required or not all(checks[k] is True for k in needed):
        return None
    if (
        link["student_model"] != student["student_model"]
        or link["source_sha256"] != student["source_sha256"]
        or link["rejected_fatal"] != student["rejected_fatal"]
        or (not funded_mistake and not repair and link["rejected_fatal"] is not True)
        or link["rejected"] != student["rejected"]
        or link["checkpoint_sha256"] != judge.digest(student["checkpoint"])
    ):
        raise ValueError("correction does not bind original student checkpoint")
    at = link["prefix_messages"]
    msgs = row["messages"]
    if (
        type(at) is not int
        or not 0 <= at < len(msgs)
        or msgs[at]["role"] != "assistant"
    ):
        raise ValueError("correction target has no matching prefix")
    if (funded_mistake or repair) and (
        msgs[:at] != student["checkpoint"]["messages"]
        or row["teacher"] == student["student_model"]
        or checks["student_action_fatal"] is not student["rejected_fatal"]
    ):
        raise ValueError("expert branch differs from its verified source")
    grounding_error = funded_mistake and student.get("failure", {}).get(
        "unrepaired_grounding"
    )
    if (
        (grounding_error or repair)
        and (native.get("first_failed_decision") or {}).get("turn")
        == link["branch_turn"]
    ):
        # The expert may later recover without its original action being fit to teach.
        return None
    if msgs[at] == link["rejected"]:
        return None
    # The archive retains private world state and grade details. Models may train
    # only on information visible to the runner before acting.
    pair = {
        "context": [strip_reasoning(m) for m in msgs[:at]],
        "tools": row["tools"],
        # The node check still binds the exported action to its original student turn.
        "rejected": strip_reasoning(_rejected_with_node_reasoning(
            student, extra_revisions=extra_revisions
        )),
        "chosen": msgs[at],
        "step_checks": checks,
        **({"failure_kind": "unrepaired_grounding"} if grounding_error or repair else {}),
        **({"grounding_evidence": repair} if repair else {}),
        "branch_turn": link["branch_turn"],
        "checkpoint_sha256": link["checkpoint_sha256"],
        "student_model": link["student_model"],
        **({"student_model_revision": student["student_model_revision"]}
           if student.get("student_model_revision") in extra_revisions else {}),
        "expert_model": row["teacher"],
        "target_is_final_turn": at == len(msgs) - 1,
        "final_turn_retained": packet["checks"]["answered"] is True
        and msgs[-1]["role"] == "assistant",
        "expert_final_outcome": {
            "final_turn": msgs[-1],
            "checks": packet["checks"],
            "claim_verdict": judge.claim_verdict(packet),
        },
        "student_reasoning": dict(
            {"requested_effort": None, "reasoning_tokens": None}, **(student_reasoning or {}), stripped=True
        ),
    }
    # A tie or a student-written target would make the student's action the chosen side.
    return None if student_side_flip(pair) else pair


def _student_reasoning(objects, student):
    from lab_arena.collection_pool_source import SCHEMA as FUNDED_STUDENT, funded_source_reasoning

    return funded_source_reasoning(objects, student) if student.get("schema") == FUNDED_STUDENT else None


def _pair_exclusion(job, calls, *, pricing_measurement=False):
    """A correction pair leaves as training only from a zero-reasoning open-model run.

    Only the correction tariff's unpublished measurement counts reasoning-on pairs.
    """
    if pricing_measurement:
        return None
    return reasoning_extraction_exclusion(
        {"model": job["model"], "tokens": trajectories._tokens(calls, job["generator_calls"])}
    )


def _verify_student(spec, database, objects, prompt, student, proof, checked_parent):
    from lab_arena.collection_pool_source import SCHEMA as FUNDED_STUDENT, verify_funded_source
    from lab_arena.collection_experiment import verify_provenance

    if student.get("schema") == FUNDED_STUDENT:
        if (spec.raw.get("payment_rule") != POOL_PAYMENT_RULE or prompt is None
                or "provenance_sha256" in spec.raw or proof is not None):
            raise ValueError("unexpected internal student source")
        verify_funded_source(database, objects, student, prompt, replay_cache=checked_parent)
        # Funding and native replay attest execution even for a diagnostic source.
        # Check the source's own pinned program before its branch supplies a target.
        if student["scenario_id"].startswith(("P9-s", "P10-s")):
            from lab_arena.collection_workflow import read_artifact

            origin = student["origin"]
            original = read_artifact(objects, origin["batch_id"], origin["job_id"], "manifest",
                                     {"sha256": origin["artifact_sha256"]}, 1 << 20)
            program = original["experiment"].get("program")
            # This source came from a natively verified failure, even if the new expert passes.
            if citation_desk(program):
                return CITATION_RULE
            return training_exclusion(program, original["scenario_id"])
    else:
        if proof is None or "provenance_sha256" not in spec.raw:
            raise ValueError("missing producer attestation")
        verify_provenance(spec, proof, {_hash(student): student}, objects=objects)


_FAILURE_CAUSE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,79}")


def _failure_fields(interruption):
    """Why a funded run stopped, from its hash-bound interruption record.

    The worker stores only the exception class name, never provider or model text.
    """
    fields = {}
    cause = interruption.get("cause")
    if isinstance(cause, str) and _FAILURE_CAUSE.fullmatch(cause):
        fields["failure_cause"] = cause
    if type(interruption.get("generator_finished")) is bool:
        fields["generator_finished"] = interruption["generator_finished"]
    return fields


def _refusal_after_prefix(marker, rid, interruption, last_event, delivered):
    """A withheld HTTP error is outside the model-visible, verified journal prefix."""
    return (
        delivered > 0
        and isinstance(marker, dict)
        and set(marker) == {"stage", "run_id", "request_id", "http_status", "request_sha256",
                            "response_sha256", "provider_generation_id", "miner_cost_microusd"}
        and marker["stage"] == "unverified-provider-response"
        and marker["run_id"] == rid
        and marker["request_id"] == f"generate-{delivered + 1}"
        and type(marker["http_status"]) is int and 400 <= marker["http_status"] < 600
        and all(isinstance(marker[k], str) and re.fullmatch("[0-9a-f]{64}", marker[k])
                for k in ("request_sha256", "response_sha256"))
        and isinstance(interruption, dict) and interruption.get("job_id") == rid
        and interruption.get("generator_finished") is False
        and interruption.get("cause") == last_event.get("error_type")
        and last_event.get("kind") == "interrupted"
        and last_event.get("error_type") in (
            "CollectionCallError", "OpenRouterBudgetRefusal", "OpenRouterPolicyRefusal")
    )


def write_dataset(
    spec, database, objects, dest, *, qualification=None, full_trajectories=False,
    corrections_only=False, only_jobs=None, publish=True, prompt=None, _prior_source_free_row=None,
    pricing_measurement=False,
):
    if spec.raw.get("use") == "evaluation_only" or spec.raw.get("training") == "quarantined":
        raise ValueError("evaluation-only results cannot be exported as a training dataset")
    from scripts.collection_batch import read_artifact
    from lab_arena.collection_intake import (
        require_correction_grant,
        register_signatures,
    )

    register_signatures()

    batch = spec.batch_id
    pooled = spec.raw.get("payment_rule") == POOL_PAYMENT_RULE
    if pooled and (not re.fullmatch(r"pool-[0-9a-f]{64}", batch) or spec.raw["mode"] != "live"
                   or spec.raw["terms_sha256"] != POOL_TERMS_HASH):
        raise ValueError("invalid standing training grant or batch")
    trained = qualification is not None or (pooled and (full_trajectories or corrections_only))
    if pricing_measurement and (qualification is None or pooled or full_trajectories):
        # The correction tariff counts reviewed pilot pairs in a temporary zip; never a training export.
        raise ValueError("a pricing measurement is a qualified pilot pair count")
    if only_jobs is not None and not (pooled and full_trajectories):
        raise ValueError("incremental experiment export requires a native paid batch")
    if _prior_source_free_row is not None and (not pooled or not full_trajectories or only_jobs is None or publish):
        raise ValueError("prior teacher rows are restricted to a private incremental export")
    if full_trajectories and not trained:
        raise ValueError("trajectory release requires independent qualification")
    export = (
        trajectories.SCHEMA
        if full_trajectories
        else (CORRECTIONS if trained else AUDIT)
    )
    if trained:
        require_release_partition(spec.raw)
    if trained and not pooled:
        require_correction_grant(spec.raw["mode"], spec.raw["terms_sha256"])
        # Qualification documents are reconstructed from authenticated DB + original immutable evidence.
        receipt = verified_panel(
            database, objects, spec.raw, spec.policy, **qualification
        )
    costs_rpc = (
        "collection_experiment_costs_v1"
        if spec.raw["mode"] == "live"
        else "collection_pilot_costs_v1"
    )
    if pooled and trained:
        costs_rpc = "collection_batch_jobs_v1"
    rows = database.rpc(costs_rpc, {"p_batch": batch})
    if not isinstance(rows, list) or len(rows) > 2 * len(spec.slots) or not rows:
        raise ValueError("missing registered experiment runs")
    if only_jobs is not None:
        rows = [row for row in rows if row["job_id"] in only_jobs]
        if not only_jobs or len(rows) != len(only_jobs) or {r["job_id"] for r in rows} != set(only_jobs):
            raise ValueError("snapshot jobs differ from registered experiment")
    if full_trajectories or (pooled and trained):
        from lab_arena.collection_intake import CORRECTION_SCOPE

        grants = trajectories.verified_grants(
            database, batch, rows, mode=spec.raw["mode"],
            scope=POOL_SCOPE if pooled else CORRECTION_SCOPE, digest=spec.raw["terms_sha256"],
            allow_pending=True, subset=only_jobs is not None,
        )
        if pooled:
            rows = [{**j, **{k: grants[j["job_id"]][k] for k in (
                "unresolved", "generator_calls", "miner_cost_microusd"
            )}} for j in rows]
    pending = []
    execution_pending = False
    split = None
    checked_parent = {}
    stats = Counter()
    class_costs = {}
    training_rows = sha256()
    source_ids = []
    if dest.exists():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "dataset.zip"
        with ZipFile(stage, "x", compression=ZIP_DEFLATED) as z:
            full = trajectories.TrajectoryArchive(z) if full_trajectories else None
            for job in sorted(rows, key=lambda j: (j["slot"], j["attempt"])):
                i = job["slot"]
                if type(i) is not int or not 0 <= i < len(spec.slots):
                    raise ValueError("unregistered experiment slot")
                case, arm, repeat = spec.slots[i]
                rid = job["job_id"]
                if (
                    job["batch_id"] != batch
                    or job["model"] != arm["model"]
                    or job["scenario_id"] != case["scenario_id"]
                    or job["harness_commit"] != source_revisions(spec.raw)[0]
                ):
                    raise ValueError("job differs from frozen experiment")
                # A terminal interruption can release a verified prefix while its last
                # reservation is unknown. It cannot qualify for a reward or a positive pair.
                partial_bill = bool(
                    pooled and full_trajectories and job["status"] == "failed" and job["unresolved"]
                )
                # Account for every selected attempt, including siblings that cannot
                # yet release a row. Keep the release and pricing gates independent.
                stats["miner_cost_microusd"] += job["miner_cost_microusd"]
                stats["unknown_miner_bills"] += job["unresolved"]
                terminal = job["status"] in {"accepted", "rejected", "failed"}
                execution_pending |= not terminal
                if trained and (not terminal or (job["unresolved"] and not partial_bill)):
                    pending.append({"run_id": rid, "slot": i,
                                    "reason": "billing_pending" if job["unresolved"] else "execution_pending"})
                    continue
                stats["attempts"] += 1
                source_ids.append([rid, job.get("artifact_sha256")])
                if not trained:
                    z.writestr(f"{rid}/job.json", judge._json(job))
                from lab_arena.collection_experiment import slot_metadata
                program = spec.raw.get("program")
                # A C1 base slot may carry its reasoning-lane record or, if it ran before the
                # lane, the frozen arm's. The draw's own receipt (manifest, interruption or
                # prior row) picks one; with none, the current record applies.
                slot_metas = slot_metadata(spec, i)

                def use_meta(recorded=None):
                    nonlocal meta, export_meta
                    meta = recorded if recorded in slot_metas else slot_metas[0]
                    # Frozen run metadata predates the optional comparison field.
                    # Enrich only the projection from the verified per-arm policy.
                    export_meta = meta
                    if "budget_retry_tokens" in arm and program and program["collection"] != "C4":
                        export_meta = {**meta, "budget_retry_tokens": arm["budget_retry_tokens"]}
                    return meta, export_meta

                meta, export_meta = None, None
                use_meta()
                exclusion = training_exclusion(program, case["scenario_id"])
                if arm["role"] == "continuation" and citation_desk(program):
                    exclusion = CITATION_RULE
                # The snapshot reader verified the old archive and its exact ledger
                # member. Source-free student and expert draws have no independently
                # changing parent state or correction pair.
                if (_prior_source_free_row is not None and job["status"] == "accepted"
                        and arm["role"] in ("expert", "student") and not case.get("source_sha256")):
                    # Only student jobs can be sampled. Rebuild them from the
                    # authenticated manifest even if a legacy reader omitted the marker.
                    prior = None if arm["role"] == "student" else _prior_source_free_row(rid)
                    if prior is not None:
                        if not any(prior["experiment"] in use_meta(m) for m in slot_metas):
                            use_meta()
                        if (prior["run_id"] != rid or prior["scenario_id"] != job["scenario_id"]
                                or prior["manifest_sha256"] != job["artifact_sha256"]
                                or prior["settings_sha256"] != spec.settings_hash
                                or prior["experiment"] not in (meta, export_meta) or prior.get("capture_hold")
                                or prior["partial"] or not prior["verified_complete"]):
                            raise ValueError("prior native trajectory differs from its verified assignment")
                        if split is None:
                            split = read_artifact(objects, batch, rid, "split", {"sha256": spec.raw["split_sha256"]}, LIMIT)
                        verify_split(prior["split"], split)
                        stats["finished_runs"] += 1
                        stats["code_passed"] += all(prior["checks"].values())
                        full.write(dict(prior, experiment=export_meta))
                        continue

                native = None
                coverage = {}
                def project(generator, packet, calls, stamp, student, **kwargs):
                    agent, builder = source_revisions(spec.raw)
                    projected = trajectories.trajectory_row(
                        job=job,
                        generator=generator,
                        packet=packet,
                        calls=calls,
                        settings_sha256=spec.settings_hash,
                        harness=agent,
                        builder=builder,
                        revision=batch_versions(spec.routes)[job["model"]],
                        route=spec.routes[job["model"]],
                        split=stamp,
                        terms_sha256=grants[rid]["consent"]["body"]["terms_sha256"] if pooled else spec.raw["terms_sha256"],
                        experiment=export_meta,
                        source=student,
                        **kwargs,
                    )
                    if pooled:
                        rate = job_reward_rate(job)
                        if rate != 12500:
                            projected["reward_rate_bps"] = rate
                        if native is not None and not projected.get("capture_hold"):
                            trajectories.apply_native_labels(projected, native, job["price_microusd"])
                        else:
                            projected.update(verification_method=POOL_PAYMENT_RULE, verified_complete=False,
                                             verified_task_pass=None, payment_eligible=False, earned_target_microusd=0)
                    if "program" in meta:
                        projected["manifest_sha256"] = job.get("artifact_sha256")
                    if "sampled_privacy" in coverage:
                        projected["sampled_privacy"] = coverage["sampled_privacy"]
                    reason = exclusion or row_training_exclusion(projected)
                    if reason:
                        projected["training_exclusion"] = reason
                    # TrajectoryArchive.write marks reasoning-on and anthropic/* rows separately.
                    if reason or meta.get("program", {}).get("use") == "pass_rate_only" or (pooled and projected["partial"]):
                        projected["no_loss_turns"] = list(projected["label_turns"])
                    if partial_bill:
                        projected.update(
                            billing_status="pending",
                            unresolved_miner_calls=job["unresolved"],
                            settled_miner_cost_microusd=job["miner_cost_microusd"],
                            miner_cost_microusd=None,
                        )
                    return projected

                failure = None
                last_event = {}
                event_hashes = []
                if job.get("artifact_sha256") and job["status"] != "failed":
                    if pooled and trained:
                        from lab_arena.collection_experiment import pool_verified_result

                        manifest, native = pool_verified_result(objects, job, spec)
                        if (native["eligible"] != (job["status"] == "accepted")
                                or native["cost_microusd"] != job["miner_cost_microusd"]
                                or native["calls"] != job["generator_calls"]):
                            raise ValueError("native verification differs from funded experiment")
                    else:
                        manifest = read_artifact(objects, batch, rid, "manifest",
                                                 {"sha256": job["artifact_sha256"]}, LIMIT)
                    coverage = manifest
                    event_hashes = manifest["events"]
                    use_meta(manifest.get("experiment"))
                else:
                    ref = objects.get_optional_bounded(
                        f"collection/{batch}/{rid}/interruption.json", 8192
                    )
                    if ref:
                        failure = read_artifact(
                            objects, batch, rid, "interruption", json.loads(ref), LIMIT
                        )
                        if (
                            job.get("artifact_sha256")
                            and _hash(failure) != job["artifact_sha256"]
                        ):
                            raise ValueError(
                                "failed attempt receipt differs from stored interruption"
                            )
                        coverage = failure
                        event_hashes = failure["events"]
                        use_meta(failure.get("experiment"))
                        if not trained:
                            z.writestr(f"{rid}/interruption.json", judge._json(failure))
                if "sampled_privacy" in coverage:
                    exclusion = "sampled_privacy"
                # A hard stop may leave a verified prefix, but no terminal event index.
                incomplete = not job.get("artifact_sha256") and not event_hashes
                journal = WorkflowJournal(objects, batch, rid)
                replies = []
                paid_prefix_calls = 0
                partial_event_stream = full is not None and job["status"] == "failed"

                # Native replay already checked the full journal and bound each generator
                # event to its original wire reply. Do not re-download the entire event stream.
                if native is None:
                    def observe_event(idx, event):
                        nonlocal last_event, paid_prefix_calls
                        if full_trajectories:
                            observed_event = last_event = json.loads(event)
                            if observed_event["kind"] == "reply":
                                if pooled and job["status"] == "failed":
                                    from lab_arena.collection_generation import visible_reply
                                    from lab_arena.collection_worker import _paid_reply

                                    message = visible_reply(observed_event["message"])
                                    _, cost, _ = _paid_reply(objects, job, len(replies) + 1, observed_event, message)
                                    paid_prefix_calls += int(cost > 0)
                                replies.append({k: observed_event.get(k) for k in ("kind", "receipt", "model", "usage")})
                        if not trained:
                            z.writestr(f"{rid}/events/{idx:05d}.json", event)

                    if not partial_event_stream:
                        for idx, (event, _) in enumerate(
                            journal.read(None if incomplete else event_hashes)
                        ):
                            observe_event(idx, event)
                if job["status"] == "failed" or not job.get("artifact_sha256"):
                    if job["status"] not in {"failed", "running"}:
                        raise ValueError("completed experiment missing archive")
                    stats["partial_or_failed"] += 1
                    if full is not None:

                        def saved(kind):
                            pointer = objects.get_optional_bounded(
                                f"collection/{batch}/{rid}/saved/{kind}.json", 8192
                            )
                            return (
                                read_artifact(
                                    objects,
                                    batch,
                                    rid,
                                    kind,
                                    json.loads(pointer),
                                    LIMIT,
                                )
                                if pointer
                                else None
                            )

                        split_doc = saved("split")
                        if split_doc is not None:
                            if _hash(split_doc) != spec.raw["split_sha256"]:
                                raise ValueError(
                                    "partial source uses a different split"
                                )
                            split = split_doc
                        stamp = saved("split-stamp")
                        if partial_event_stream:
                            generator, calls, hold = trajectories.partial_generator(
                                objects,
                                job,
                                None if incomplete else event_hashes,
                                on_event=observe_event,
                            )
                        else:
                            generator, calls, hold = trajectories.partial_generator(
                                objects, job, None if incomplete else event_hashes
                            )
                        student = (
                            saved("student-source")
                            if case.get("source_sha256")
                            else None
                        )
                        if case.get("source_sha256"):
                            if (
                                student is None
                                or _hash(student) != case["source_sha256"]
                            ):
                                hold = "missing_verified_student"
                            else:
                                proof = saved("producer-attestation")
                                if proof is None and "provenance_sha256" in spec.raw:
                                    hold = "missing_producer_attestation"
                                else:
                                    exclusion = _verify_student(spec, database, objects, prompt, student, proof, checked_parent) or exclusion
                        if stamp is None or split_doc is None:
                            hold = "missing_verified_split"
                        else:
                            verify_split(stamp, split_doc)
                        marker = saved("quarantine")
                        withheld = None
                        if marker is not None:
                            # Each delivered reply above has already passed _paid_reply. A recovered
                            # but undelivered response cannot establish this boundary.
                            if (pooled and trained and job["status"] == "failed" and not hold
                                    and generator is not None and event_hashes
                                    and len(calls) == len(replies) and paid_prefix_calls == job["generator_calls"]
                                    and failure.get("experiment") == meta
                                    and _refusal_after_prefix(marker, rid, failure, last_event, len(replies))
                                    and objects.get_optional_bounded(
                                        f"collection/{batch}/{rid}/saved/provider-{len(calls) + 1:04d}.json", 8192
                                    ) is None
                                    and objects.get_optional_bounded(
                                        f"collection/{batch}/{rid}/saved/wire-{marker['request_id']}.json", 8192
                                    ) is None):
                                withheld = {k: marker[k] for k in ("request_id", "http_status")}
                            else:
                                hold = "quarantine"
                        projected = project(None if hold else generator, None, calls, stamp, student,
                                            partial=True, hold=hold)
                        if withheld is not None:
                            projected["withheld_provider_response"] = withheld
                        if failure is not None:
                            projected.update(_failure_fields(failure))
                        full.write(projected)
                    if not trained:
                        for kind in (
                            "student-source",
                            "settings",
                            "generator",
                            "generation-receipts",
                            "pre-claim-input",
                            "judge-input",
                        ):
                            link = objects.get_optional_bounded(
                                f"collection/{batch}/{rid}/saved/{kind}.json", 8192
                            )
                            if link:
                                doc = read_artifact(
                                    objects, batch, rid, kind, json.loads(link), LIMIT
                                )
                                z.writestr(f"{rid}/{kind}.json", judge._json(doc))
                    continue

                def read(kind, ref):
                    return read_artifact(objects, batch, rid, kind, ref, LIMIT)

                if (
                    manifest["schema"] != SCHEMA
                    or manifest["job_id"] != rid
                    or manifest["batch_id"] != batch
                    or manifest["model"] != job["model"]
                    or manifest["scenario_id"] != job["scenario_id"]
                    or (manifest["harness_commit"], manifest["builder_commit"])
                    != source_revisions(spec.raw)
                    or manifest["experiment"] != meta
                ):
                    raise ValueError("experiment manifest identity mismatch")
                row = read("generator", manifest["generator"])
                packet = read("judge-input", manifest["packet"])
                student = None
                if "source_sha256" in case:
                    student = read("student-source", manifest["student_source"])
                elif (
                    manifest.get("student_source")
                    or manifest.get("producer_attestation")
                    or row.get("correction")
                ):
                    raise ValueError("source-free case contains a student correction")
                split = read("split", manifest["split"])
                calls = read("generation-receipts", manifest["calls"])
                if full_trajectories:
                    usage_events = row["evidence"]["events"] if native is not None else replies
                    calls = trajectories.experiment_calls(calls, usage_events)
                settings = read("settings", manifest["settings"])
                if (
                    row["run"] != rid
                    or row["teacher"] != job["model"]
                    or packet["run_id"] != rid
                    or packet["scenario_id"] != case["scenario_id"]
                    or (student is not None and _hash(student) != case["source_sha256"])
                    or _hash(split) != spec.raw["split_sha256"]
                    or settings != spec.raw
                ):
                    raise ValueError("experiment evidence differs from assignment")
                producer_proof = None
                if trained and student is not None:
                    ref = manifest.get("producer_attestation")
                    producer_proof = read("producer-attestation", ref) if ref else None
                    exclusion = _verify_student(spec, database, objects, prompt, student, producer_proof, checked_parent) or exclusion
                observed = {}
                protocol = spec.raw.get("claim_protocol", "collection.fresh-claims.v1")
                proofs = packet.get("fresh_claim_proof", {})
                keyed_release = trained and protocol == "collection.fresh-claims.v2"
                if keyed_release:
                    from lab_arena.collection_claims import verify_keyed_unit
                    reader = packet.get("claim_reader", {})
                    sources = {judge.digest(u):u for u in reader.get("units", [])}
                    results = {r["unit_sha256"]:r["record"] for r in reader.get("results", [])}
                    if not results.keys() <= proofs.keys() <= sources.keys():
                        raise ValueError("claim results have no original funded votes")
                for unit, proof in proofs.items():
                    if proof["schema"] != protocol:
                        raise ValueError("claim reader protocol differs from frozen experiment")
                    if keyed_release and unit in results:
                        verify_keyed_unit(sources[unit], proof, results[unit])
                    for order, labels in enumerate(proof["votes"]):
                        request_id = proof["request_ids"][order]
                        observed[request_id] = (
                            unit,
                            order,
                            proof["reader"],
                            proof["rubric_sha256"],
                            proof["sentence_ids"][order] if protocol == "collection.fresh-claims.v2" else None,
                            labels,
                        )
                seen = set()
                for ref in manifest["claim_votes"]:
                    # The run-owned path and exact content digest commit the original vote.
                    match = re.fullmatch(
                        r".*/claim-vote-(collection-[0-9a-f]{64}-1)-[0-9a-f]{64}\.json",
                        ref["key"],
                    )
                    if not match:
                        raise ValueError("invalid claim vote reference")
                    request_id = match[1]
                    vote = read("claim-vote-" + request_id, ref)
                    if (
                        vote["request_id"] != request_id
                        or vote["run_id"] != rid
                        or vote["batch_id"] != batch
                        or request_id in seen
                        or observed.get(request_id)
                        != (
                            vote["unit_sha256"],
                            vote["vote_index"],
                            vote["model"],
                            vote["rubric_sha256"],
                            vote.get("sentence_ids"),
                            vote["labels"],
                        )
                    ):
                        raise ValueError("claim vote identity mismatch")
                    seen.add(request_id)
                    if not trained:
                        z.writestr(f"{rid}/votes/{request_id}.json", judge._json(vote))
                if seen != set(observed):
                    raise ValueError("claim vote count differs from source")
                stamp = manifest["split_stamp"]
                # Early recovered manifests bound the original stamp by its
                # content-addressed reference. Apply the same partition checks.
                if pooled and isinstance(stamp, dict) and set(stamp) == {"key", "sha256"}:
                    stamp = read("split-stamp", stamp)
                verify_split(stamp, split)
                origin = {k: stamp[k] for k in ("template_id", "rule_pool", "tool_variant")}
                packet_split = stamp if pooled else origin
                if row.get("split") != origin or packet.get("split") != packet_split:
                    raise ValueError(
                        "recorded split differs from verified student source"
                    )
                if not trained:
                    for n, v in {
                        "manifest": manifest,
                        "generator": row,
                        "packet": packet,
                        "source": student,
                        "receipts": calls,
                    }.items():
                        z.writestr(f"{rid}/{n}.json", judge._json(v))
                if (
                    job["status"] == "accepted"
                    and not job["unresolved"]
                    and job["generator_calls"] > 0
                    and job["miner_cost_microusd"] > 0
                ):
                    key = (
                        arm["role"],
                        case["scenario_id"].split("-s")[0],
                        job["model"],
                    )
                    group = class_costs.setdefault(key, [0, 0])
                    group[0] += 1
                    group[1] += job["miner_cost_microusd"]
                stats["finished_runs"] += 1
                stats["code_passed"] += all(packet["checks"].values())
                pair = None
                if (
                    trained
                    and job["status"] == "accepted"
                    and arm["role"] == "continuation"
                    and student is not None
                ):
                    pair = _pair(
                        row,
                        packet,
                        student,
                        native=native,
                        student_reasoning=_student_reasoning(objects, student),
                        extra_revisions=(
                            producer_proof.get("student_revisions") or ()
                            if isinstance(producer_proof, dict)
                            else ()
                        ),
                    )
                    if pair and pair["final_turn_retained"]:
                        pair.update(
                            run_id=rid,
                            scenario_id=case["scenario_id"],
                            arm=arm["id"],
                            settings_sha256=spec.settings_hash,
                            source_sha256=case["source_sha256"],
                            split=stamp,
                        )
                    else:
                        pair = None
                if full is not None:
                    hold = None
                    if (
                        packet["checks"].get("privacy") is not True
                        or packet["checks"].get("training_split") is not True
                    ):
                        hold = "privacy_or_split_not_cleared"
                    if native is None:
                        journal.transcript_hashes(manifest["events"], model=job["model"], generator=row)
                    full.write(
                        project(
                            None if hold else row,
                            None if hold else packet,
                            calls,
                            stamp,
                            student,
                            hold=hold,
                        ),
                        pair,
                    )
                elif pair is not None and not exclusion and _pair_exclusion(
                    job, calls, pricing_measurement=pricing_measurement
                ):
                    # Kept in the archive and marked excluded; never a training row.
                    z.writestr(f"diagnostics/pairs/{rid}.jsonl", judge._json(pair) + "\n")
                    stats["diagnostic_correction_pairs"] += 1
                elif pair is not None and not exclusion:
                    # Only the tariff's unpublished temporary measurement counts reasoning-on pairs.
                    data = (judge._json(pair) + "\n").encode()
                    z.writestr(f"pairs/{rid}.jsonl", data)
                    training_rows.update(data)
                    stats["rows"] += 1
                    stats["endings_kept"] += int(pair["final_turn_retained"])
                    stats["targets_including_final_turn"] += int(
                        pair["target_is_final_turn"]
                    )
            if full is not None:
                stats.update(full.stats)
                stats["rows"] = stats["trajectory_rows"]
                stats["endings_kept"] = stats["final_turns_present"]
            if trained and not stats["rows"]:
                if pending and not source_ids:
                    raise ValueError("no settled experiment runs available to export")
                raise ValueError("no verified correction pairs")
            metadata = {
                "schema": export,
                "batch_id": batch,
                "settings_sha256": spec.settings_hash,
                "experiment": spec.raw["id"],
                "runs": source_ids,
                "split_sha256": spec.raw["split_sha256"],
                **dict(stats),
                "rows": stats["rows"],
                "endings_kept": stats["endings_kept"],
                "pending_runs": pending,
                "unassigned_slot_count": len(spec.slots) - len({j["slot"] for j in rows}) if only_jobs is None else None,
                "cost_per_kept_row_microusd": (
                    stats["miner_cost_microusd"] / stats["rows"]
                    if stats["rows"]
                    else None
                ),
            }
            if execution_pending or stats["unknown_miner_bills"]:
                metadata.update(
                    settled_miner_cost_microusd=stats["miner_cost_microusd"],
                    miner_cost_microusd=None,
                    cost_per_kept_row_microusd=None,
                )
            if not pooled:
                metadata["price_observations"] = [
                    {
                        "role": role,
                        "task_class": family,
                        "model": model,
                        "measured_runs": n,
                        "miner_cost_microusd": cost,
                        "proposed_fixed_microusd": (5 * cost + 4 * n - 1) // (4 * n),
                    }
                    for (role, family, model), (n, cost) in sorted(class_costs.items())
                ]
            if trained:
                metadata.update(
                    dataset_sha256="sha256:" + training_rows.hexdigest(),
                    **({"verification_method": POOL_PAYMENT_RULE} if pooled else
                       {"qualification_sha256": _hash(receipt)}),
                )
            if full is not None:
                if split is None:
                    raise ValueError("missing release split")
                metadata.update(full.finish())
            z.writestr("metadata.json", judge._json(metadata))
        os.chmod(stage, 0o600)
        if trained and publish:
            store_artifact(objects, batch, "export", "split", split)
            store_artifact(objects, batch, "export", "release", metadata)
        os.link(stage, dest)
    return metadata


def record_feedback(metadata, result, objects, public_key_pem):
    """An identified Poet evaluator signs paired same-server held-out outcomes."""
    if metadata["schema"] not in {
        CORRECTIONS,
        trajectories.SCHEMA,
    } or not SHA.fullmatch(metadata["dataset_sha256"]):
        raise ValueError("expected released correction dataset")
    from scripts.collection_batch import read_artifact

    saved = read_artifact(
        objects,
        metadata["batch_id"],
        "export",
        "release",
        {"sha256": _hash(metadata)},
        LIMIT,
    )
    if saved != metadata:
        raise ValueError("unregistered training export")
    body = {k: v for k, v in result.items() if k != "signature"}
    if set(body) != {
        "schema",
        "dataset_sha256",
        "run_id",
        "base_revision",
        "tuned_revision",
        "own_runs_revision",
        "server_sha256",
        "heldout_sha256",
        "split_sha256",
        "poet_revision",
        "tasks",
    }:
        raise ValueError("incomplete training evaluation")
    key = load_pem_public_key(public_key_pem)
    if not isinstance(key, Ed25519PublicKey):
        raise ValueError("expected pinned Poet evaluator key")
    key.verify(
        base64.b64decode(result["signature"], validate=True), judge._json(body).encode()
    )
    if (
        body["schema"] != FEEDBACK
        or body["dataset_sha256"] != metadata["dataset_sha256"]
        or not NAME.fullmatch(body["run_id"])
        or not all(
            SHA.fullmatch(body[k])
            for k in ("server_sha256", "heldout_sha256", "split_sha256")
        )
        or body["split_sha256"] != metadata["split_sha256"]
        or not all(
            isinstance(body[k], str) and body[k].strip() and len(body[k]) <= 256
            for k in (
                "base_revision",
                "tuned_revision",
                "own_runs_revision",
                "poet_revision",
            )
        )
        or len(
            {body["base_revision"], body["tuned_revision"], body["own_runs_revision"]}
        )
        != 3
    ):
        raise ValueError(
            "evaluation does not identify the dataset or paired model runs"
        )
    split = read_artifact(
        objects,
        metadata["batch_id"],
        "export",
        "split",
        {"sha256": metadata["split_sha256"]},
        LIMIT,
    )
    allowed = {
        k: {"sha256:" + sha256(v.encode()).hexdigest() for v in values}
        for k, values in split["heldout"].items()
    }
    samples = body["tasks"]
    if not isinstance(samples, list) or not 1 <= len(samples) <= 100000:
        raise ValueError("empty or oversized paired evaluation")
    if any(
        set(x) != {"id_sha256", "base", "tuned", "own_runs", "partition_sha256"}
        or not isinstance(x["partition_sha256"], dict)
        or set(x["partition_sha256"]) != set(allowed)
        or any(x["partition_sha256"][k] not in ids for k, ids in allowed.items())
        or not SHA.fullmatch(x["id_sha256"])
        or any(type(x[k]) is not bool for k in ("base", "tuned", "own_runs"))
        for x in samples
    ):
        raise ValueError("invalid paired task outcomes")
    if len({x["id_sha256"] for x in samples}) != len(samples):
        raise ValueError("repeated heldout task")
    # Paired differences lie in [-1,1]. A conservative two-sided Hoeffding
    # interval is distribution free for independent held-out task draws.
    radius = math.sqrt(2 * math.log(40) / len(samples))
    comparisons = {}
    for baseline in ("base", "own_runs"):
        lift = sum(int(x["tuned"]) - int(x[baseline]) for x in samples) / len(samples)
        comparisons[baseline] = {
            "lift": lift,
            "lower_95": max(-1, lift - radius),
            "upper_95": min(1, lift + radius),
        }
    value = {
        "evaluation": result,
        "paired_tasks": len(samples),
        "comparisons": comparisons,
    }
    return store_artifact(
        objects, metadata["batch_id"], body["run_id"], "training-feedback", value
    )
