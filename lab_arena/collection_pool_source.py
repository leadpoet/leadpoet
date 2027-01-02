"""Recover an observed student error from a signed, completed standing experiment."""

from __future__ import annotations

import json
from uuid import UUID

from lab_arena import collection_judge as judge
from lab_arena.collection_journal import WorkflowJournal
from lab_arena.collection_pool import POOL_SCOPE, POOL_TERMS_HASH
from lab_arena.collection_workflow import read_artifact

SCHEMA = "collection.funded-student.v1"


class NoCorrectionState(ValueError):
    """A verified failure for which the original record has no observable branching action."""


def funded_source(
    database, objects, batch_id, run_id, prompt, *, classify_grounding=False, expected_registry=None, replay_cache=None
):
    """Reconstruct the source from original provider replies, ledger funding and per-turn state."""
    from lab_arena.collection_experiment import load_experiment, pool_verified_result
    from lab_arena.collection_trajectories import verified_grants
    import re

    if (
        not re.fullmatch(r"pool-[0-9a-f]{64}", str(batch_id))
        or str(UUID(run_id)) != run_id
    ):
        raise ValueError("invalid standing source job")
    jobs = database.rpc("collection_batch_jobs_v1", {"p_batch": batch_id})
    matches = [j for j in jobs if j["job_id"] == run_id]
    if len(matches) != 1 or matches[0]["status"] != "accepted":
        raise ValueError("expected an originally verified and settled source run")
    job = dict(matches[0], batch_id=batch_id)
    grants = verified_grants(
        database,
        batch_id,
        [job],
        mode="live",
        scope=POOL_SCOPE,
        digest=POOL_TERMS_HASH,
        subset=True,
    )
    if replay_cache is not None:
        # Export siblings can share the exact source. Re-read the authenticated
        # parent ledger and privacy pointer on every visit before reusing its replay.
        if objects.get_optional_bounded(f"collection/{batch_id}/{run_id}/saved/quarantine.json", 8192) is not None:
            raise ValueError("funded checkpoint is quarantined")
        key = judge.digest([job, grants[run_id], prompt, classify_grounding, expected_registry])
        if key in replay_cache:
            return replay_cache[key]
    manifest = read_artifact(
        objects,
        batch_id,
        run_id,
        "manifest",
        {"sha256": job["artifact_sha256"]},
        1 << 20,
    )
    spec = load_experiment(
        read_artifact(
            objects, batch_id, run_id, "settings", manifest["settings"], 2 << 20
        ),
        prompt,
    )
    if expected_registry is not None and spec.raw.get("program", {}).get("registry_sha256") != expected_registry:
        raise ValueError("funded checkpoint belongs to a different registered world")
    _, evidence = pool_verified_result(objects, job, spec)
    if (
        "sampled_privacy" in manifest
        or not evidence["complete_verified"]
        or evidence["task_pass"]
        or grants[run_id]["miner_cost_microusd"] != evidence["cost_microusd"]
        or grants[run_id]["generator_calls"] != evidence["calls"]
        or manifest["experiment"]["role"] not in {"expert","student"}
        or manifest["experiment"].get("program", {}).get("use") == "pass_rate_only"
    ):
        raise ValueError(
            "a correction requires a complete original funded task failure"
        )
    row = read_artifact(
        objects, batch_id, run_id, "generator", manifest["generator"], 128 << 20
    )
    family = job["scenario_id"].split("-s")[0]
    labels = {}
    program = manifest["experiment"].get("program")
    from lab_arena.collection_programs import program_entry
    kind = program_entry(program)["grader"] if program else {"P7":"posting","P8":"qualification","P9":"outreach","P10":"outreach"}.get(family)
    if kind == "qualification":
        from lab_arena.collection_sales_evidence import _history

        packet = read_artifact(
            objects, batch_id, run_id, "judge-input", manifest["packet"], 128 << 20
        )
        _, failure = _history(
            objects, job, manifest, row, packet, classify_grounding=classify_grounding
        )
        if failure is None:
            raise NoCorrectionState("no recoverable observed evidence mistake")
        checkpoint, rejected, turn, reason = (
            failure[k] for k in ("checkpoint", "rejected", "turn", "reason")
        )
        fatal = reason == "incomplete_or_incorrect_final_decision"
        if "unrepaired_grounding" in failure:
            labels["unrepaired_grounding"] = failure["unrepaired_grounding"]
    else:
        checkpoint, rejected, turn, reason = _locked_mistake(
            objects, job, manifest, row, kind
        )
        fatal = True
    origin = {k: job[k] for k in ("batch_id", "job_id", "artifact_sha256")}
    result = {
        "schema": SCHEMA,
        "origin": origin,
        "scenario_id": job["scenario_id"],
        "student_model": job["model"],
        "source_sha256": judge.digest(origin),
        "branch_turn": turn,
        "checkpoint": checkpoint,
        "checkpoint_sha256": judge.digest(checkpoint),
        "rejected": rejected,
        "rejected_fatal": fatal,
        "failure": {"reason": reason, "turn": turn, **labels},
        "split": row["split"],
    }
    if replay_cache is not None:
        replay_cache.clear()
        replay_cache[key] = result
    return result


def verify_funded_source(database, objects, student, prompt, *, expected_registry=None, replay_cache=None):
    origin = student["origin"]
    original = funded_source(
        database,
        objects,
        origin["batch_id"],
        origin["job_id"],
        prompt,
        classify_grounding="unrepaired_grounding" in student["failure"],
        expected_registry=expected_registry, replay_cache=replay_cache,
    )
    if original != student:
        raise ValueError("funded checkpoint differs from its original paid run")


def _locked_mistake(objects, job, manifest, row, kind):
    if kind not in {"posting","outreach","native","chain","frontier_v5"}:
        raise ValueError("unknown irreversible decision schema")
    evidence = row["evidence"]
    grade = evidence["grade"]
    state_key = "posting" if kind == "posting" else "plan"
    # With a correct posting but a wrong final answer, the irreversible mistake
    # is the final reply. Never mislabel the student's correct write as rejected.
    wrong_commit = (
        not all(grade["credits"].get(k) == 1 for k in ("sealed", "charter"))
        if kind == "posting"
        else grade["score"] != 1 or bool(grade.get("hard_fail"))
    )
    visible = row["messages"]
    assistant = [i for i, m in enumerate(visible) if m["role"] == "assistant"]
    before = None
    for data, _ in WorkflowJournal(objects, job["batch_id"], job["job_id"]).read(
        manifest["events"]
    ):
        event = json.loads(data)
        event_kind = event["kind"]
        if event_kind not in ("before", "finish"):
            continue
        if before is not None:
            wrong_write = bool(
                wrong_commit
                and before["state"].get(state_key) is None
                and event["state"].get(state_key) is not None
            )
            if kind == "chain":
                prior, current = before["state"], event["state"]
                wrong_write = any(
                    stage not in prior["checkpoints"] and stage in current["checkpoints"]
                    and grade["credits"][f"stage{stage}_checkpoint"] != 1
                    for stage in ("1", "2", "3")
                ) or (prior["submitted"] is None and current["submitted"] is not None
                      and grade["credits"]["final_plan"] != 1)
            elif kind == "frontier_v5":
                prior, current = before["state"], event["state"]
                wrong_write = (
                    prior.get("handoff") is None
                    and current.get("handoff") is not None
                    and grade["credits"].get("stage2_compaction") != 1
                ) or (
                    prior.get("submitted") is None
                    and current.get("submitted") is not None
                    and (
                        any(v != 1 for k, v in grade["credits"].items() if k != "receipt")
                        or bool(grade.get("hard_fail"))
                    )
                )
            if wrong_write or event_kind == "finish":
                turn = before["turn"]
                cut = assistant[turn]
                cp = {
                    "messages": visible[:cut],
                    "tools": row["tools"],
                    **{k: before[k] for k in ("state", "files", "log")},
                }
                return (
                    cp,
                    visible[cut],
                    turn,
                    (
                        "incorrect_irreversible_plan"
                        if wrong_write
                        else "incorrect_terminal_decision"
                    ),
                )
        before = event
    raise NoCorrectionState("no observed failed student step")


def funded_source_reasoning(objects, student):
    """The funded student's requested effort and reported reasoning tokens, from its own receipts.

    Unknown values stay None: an exporter must never read a missing count as zero.
    """
    origin = student.get("origin") or {}
    try:
        key = (origin["batch_id"], origin["job_id"], origin["artifact_sha256"])
    except (KeyError, TypeError):
        return {"requested_effort": None, "reasoning_tokens": None}
    # Artifacts are content-addressed, so sibling pairs of one funded source share a read.
    return dict(_source_reasoning(objects, *key))


_SOURCE_REASONING = {}


def _source_reasoning(objects, batch, run, artifact):
    # Keyed by the content-addressed source only, so no object store is kept alive.
    key = (batch, run, artifact)
    if key not in _SOURCE_REASONING:
        if len(_SOURCE_REASONING) >= 4096:
            _SOURCE_REASONING.clear()
        _SOURCE_REASONING[key] = tuple(_read_source_reasoning(objects, batch, run, artifact).items())
    return _SOURCE_REASONING[key]


def _read_source_reasoning(objects, batch, run, artifact):
    from lab_arena.collection_trajectories import _tokens

    result = {"requested_effort": None, "reasoning_tokens": None}
    try:
        manifest = read_artifact(objects, batch, run, "manifest", {"sha256": artifact}, 1 << 20)
        # An arm without a frozen effort is not inferred: unknown stays None.
        result["requested_effort"] = manifest["experiment"].get("reasoning_effort")
        calls = read_artifact(objects, batch, run, "generation-receipts", manifest["calls"], 128 << 20)
        # The whole source run's total, so a reasoning turn anywhere before the mistake shows.
        result["reasoning_tokens"] = _tokens(calls, 0)["reasoning_tokens"]
    except (KeyError, TypeError, ValueError, AttributeError):
        pass
    return result
