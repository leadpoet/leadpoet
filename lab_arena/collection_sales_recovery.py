"""Offline preparation for one linked Sales 1000 recovery per failed assignment.

This module builds a held native-registration shape and reconstructs the next
workflow request from its signed original history. It has no transport, release,
or dispatch capability.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
import re

from lab_arena import ranked_campaign as ranked
from lab_arena.collection_pool import POOL_PAYMENT_RULE, POOL_TERMS_HASH
from lab_arena import collection_sales_workflows as sales
from lead_order_vault import trust
from lead_order_vault.envelope import RECEIPT_SCHEMA


SCHEMA = "sales-1000-recovery32-v1"
NATIVE_RECOVERY_LINK_TABLE = "collection_evaluation_recovery_links"
NATIVE_RECOVERY_LINK_FIELDS = (
    "batch_id",
    "slot",
    "recovery_assignment_id",
    "parent_batch_id",
    "parent_slot",
    "parent_job_id",
    "parent_assignment_id",
    "parent_attempt",
    "parent_source_digest",
    "parent_request_hash",
    "first_recovery_turn",
    "workflow_depth",
    "per_turn_provider_caps_microusd",
)
INVENTORY_SHA256 = "d554fb516ec0d6bd8e38d6ac77e7fdb85ce7d16ff7bc125cc256743f4088338a"
HOLD_ROWS_SHA256 = "1141192c7f48b98e99d7be2fb180dffa6ee5da967c43d44b47fedef081636f6a"
MAX_ASSIGNMENTS = 32
MAX_NEW_CALLS = 53
EXPECTED_PRIOR_ASSIGNMENTS = 5
EXPECTED_PRIOR_TURNS = 7
PRIOR_MODEL = "anthropic/claude-haiku-5.5"
MODEL_COUNTS = {
    "thinkingmachines/inkling-2-mini": 6,
    "anthropic/claude-haiku-5.5": 10,
    "mistralai/mistral-5-nano": 16,
}
FAILURE_STATUS = {
    "thinkingmachines/inkling-2-mini": 429,
    "anthropic/claude-haiku-5.5": 429,
    "mistralai/mistral-5-nano": 404,
}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _hex(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _ordered(value):
    if type(value) is dict:
        return {
            key: _ordered(value[key])
            for key in sorted(value, key=lambda item: (len(item.encode()), item.encode()))
        }
    if type(value) is list:
        return [_ordered(item) for item in value]
    return value


def _receipt_digest(receipt):
    raw = json.dumps(_ordered(receipt), ensure_ascii=False).encode("utf-8")
    return sha256(raw).hexdigest()


def _link_id(inventory_sha256, hold_rows_sha256, parent_batch, parent_slot, assignment):
    material = {
        "schema": SCHEMA,
        "inventory_sha256": inventory_sha256,
        "hold_rows_sha256": hold_rows_sha256,
        "parent_batch": parent_batch,
        "parent_slot": parent_slot,
        "parent_assignment": assignment,
    }
    return "sales-recovery-" + ranked.digest(material)


def _row_fields(row):
    return {
        "assignment",
        "first_recovery_turn",
        "held",
        "model",
        "opening",
        "original_job",
        "parent_batch",
        "parent_slot",
        "prior_turns",
        "provider_caps",
        "request_hash",
        "source_digest",
    }


def _validated_row(study, row, inventory_sha256):
    _require(type(row) is dict and set(row) == _row_fields(row), "invalid recovery row fields")
    assignment = row["assignment"]
    _require(_hex(assignment), "invalid parent assignment")
    _require(assignment in study._positions, "unknown parent assignment")
    model, index = study._positions[assignment]
    parent = study._slots[assignment]
    _require(
        row["parent_batch"] == parent["batch_id"]
        and type(row["parent_slot"]) is int
        and row["parent_slot"] == parent["slot"]
        and row["model"] == model == parent["model"],
        "recovery does not link to the frozen parent slot",
    )
    _require(type(row["original_job"]) is str and bool(row["original_job"]), "missing original job")
    _require(type(row["held"]) is bool and row["held"], "recovery row is not held")
    _require(type(row["opening"]) is bool, "invalid opening marker")
    prior = row["prior_turns"]
    _require(
        type(prior) is int
        and type(row["first_recovery_turn"]) is int
        and row["first_recovery_turn"] == prior,
        "invalid recovery turn",
    )
    case = study._cases[index]
    _require(case["wave"] == 2, "recovery is outside corrected wave two")
    depth = len(case["turns"])
    _require(0 <= prior < depth, "recovery has no untouched turn")
    arm = study._arms[model]
    caps = arm["per_turn_provider_microusd"][prior:depth]
    _require(
        type(row["provider_caps"]) is list
        and row["provider_caps"] == caps
        and all(type(cap) is int and cap > 0 for cap in caps),
        "recovery cap differs from the frozen parent turn caps",
    )
    _require(_hex(row["request_hash"]) and _hex(row["source_digest"]), "invalid source binding")
    return {
        "parent_assignment": assignment,
        "parent_batch": row["parent_batch"],
        "parent_slot": row["parent_slot"],
        "parent_job": row["original_job"],
        "model": model,
        "revision": arm["revision"],
        "route": arm["policy"]["only"][0],
        "prior_turns": prior,
        "depth": depth,
        "request_hash": row["request_hash"],
        "source_digest": row["source_digest"],
        "provider_caps": caps,
        "opening": row["opening"],
        "parent_inventory_sha256": inventory_sha256,
        "hold_rows_sha256": HOLD_ROWS_SHA256,
        "recovery_assignment": _link_id(
            inventory_sha256, HOLD_ROWS_SHA256, row["parent_batch"], row["parent_slot"], assignment
        ),
    }


def prepare_plan(
    study,
    held_inventory,
    *,
    verified_inventory_sha256,
    prior_recoveries=(),
    history_bound_continuation=False,
):
    """Validate the reviewed 32-row hold and build a still-held linked plan.

    `prior_recoveries` is the live native inventory of recovery parents that are
    already selected, pending, started, or settled. Their source assignments are
    skipped. The caller must obtain it under the existing operator's read path.
    """
    _require(verified_inventory_sha256 == INVENTORY_SHA256, "wrong parent inventory")
    _require(type(history_bound_continuation) is bool, "invalid continuation capability")
    _require(
        type(held_inventory) is dict
        and set(held_inventory) == {"status", "submission_allowed", "rows"}
        and held_inventory["status"] == "held"
        and held_inventory["submission_allowed"] is False,
        "recovery inventory is not the reviewed held record",
    )
    rows = held_inventory["rows"]
    _require(type(rows) is list and len(rows) == MAX_ASSIGNMENTS, "recovery census differs")
    _require(ranked.digest(rows) == HOLD_ROWS_SHA256, "recovery hold rows differ from signed inventory")
    _require(type(prior_recoveries) in (list, tuple, set), "invalid prior recovery inventory")
    prior_recoveries = list(prior_recoveries)
    _require(
        all(_hex(value) for value in prior_recoveries)
        and len(prior_recoveries) == len(set(prior_recoveries)),
        "ambiguous prior recovery inventory",
    )

    validated = [_validated_row(study, row, verified_inventory_sha256) for row in rows]
    assignments = [row["parent_assignment"] for row in validated]
    _require(len(assignments) == len(set(assignments)), "duplicate recovery parent")
    _require(set(prior_recoveries) <= set(assignments), "prior recovery is outside this census")
    _require(len({row["parent_job"] for row in validated}) == len(validated), "duplicate original job")
    _require(
        len({(row["parent_batch"], row["parent_slot"]) for row in validated}) == len(validated),
        "duplicate original slot",
    )
    _require(Counter(row["model"] for row in validated) == Counter(MODEL_COUNTS), "recovery model census differs")
    _require(sum(len(row["provider_caps"]) for row in validated) == MAX_NEW_CALLS, "recovery call census differs")
    prior_rows = [row for row in validated if row["prior_turns"]]
    _require(
        len(prior_rows) == EXPECTED_PRIOR_ASSIGNMENTS
        and sum(row["prior_turns"] for row in prior_rows) == EXPECTED_PRIOR_TURNS
        and all(row["model"] == PRIOR_MODEL for row in prior_rows),
        "signed prior-history census differs",
    )
    _require(
        Counter(row["model"] for row in validated if row["opening"])
        == Counter({model: 2 for model in MODEL_COUNTS}),
        "recovery opening census differs",
    )

    skipped = []
    held = []
    withheld = []
    for row in validated:
        if row["parent_assignment"] in prior_recoveries:
            skipped.append({"parent_assignment": row["parent_assignment"], "reason": "already reserved or attempted"})
            continue
        if row["prior_turns"] and not history_bound_continuation:
            withheld.append({"parent_assignment": row["parent_assignment"], "reason": "history-bound continuation unavailable"})
            continue
        row["held"] = True
        row["request_id"] = f"eval-{row['prior_turns']}"
        held.append(row)

    manifests_by_group = defaultdict(list)
    for row in validated:
        # Bind slots before subtracting attempts, so restarting cannot re-key a sibling.
        if row["prior_turns"] and not history_bound_continuation:
            continue
        group = (row["model"], row["depth"], row["prior_turns"])
        manifests_by_group[group].append(row)
    manifests = []
    for (model, depth, prior), members in sorted(manifests_by_group.items()):
        arm = study._arms[model]
        caps = arm["per_turn_provider_microusd"][prior:depth]
        members = sorted(members, key=lambda item: (not item["opening"], item["parent_batch"], item["parent_slot"]))
        manifest = {
            "schema": SCHEMA,
            "id": f"sales1000-recovery32-{model.split('/')[1]}-d{depth}-t{prior}",
            "status": "held",
            "submission_allowed": False,
            "parent_inventory_sha256": verified_inventory_sha256,
            "hold_rows_sha256": HOLD_ROWS_SHA256,
            "mode": "live",
            "reward_rate_bps": 13000,
            "source": sales.CORRECTION_SOURCE,
            "templates_sha256": sales.CORRECTED[0],
            "design_sha256": sales.CORRECTED[1],
            "arms": [dict(id=model.split("/")[1], model=model, role="evaluation", repeats=1,
                          max_tokens=8192, budget_microusd=sum(caps))],
            "revisions": {model: arm["revision"]},
            "routes": {model: arm["policy"]["only"][0]},
            "payment_rule": POOL_PAYMENT_RULE,
            "terms_sha256": POOL_TERMS_HASH,
            "model": model,
            "revision": arm["revision"],
            "route": arm["policy"]["only"][0],
            "wave": 2,
            "depth": depth,
            "first_turn": prior,
            "max_tokens": 8192,
            "repeats": 1,
            "per_turn_provider_microusd": caps,
            "budget_microusd_per_assignment": sum(caps),
            "cases": [
                {
                    "scenario_id": f"SalesRecovery32d{depth}t{prior}-s{slot+1}",
                    "opening": row["opening"],
                    "assignment": row["recovery_assignment"],
                    "parent_assignment": row["parent_assignment"],
                    "parent_batch": row["parent_batch"],
                    "parent_slot": row["parent_slot"],
                    "parent_job": row["parent_job"],
                    "source_digest": row["source_digest"],
                    "request_hash": row["request_hash"],
                }
                for slot, row in enumerate(members)
            ],
        }
        manifest["protocol_sha256"] = ranked.digest(manifest["cases"])
        batch = "pool-" + ranked.digest(manifest)
        for slot, row in enumerate(members):
            row["recovery_batch_id"] = batch
            row["recovery_slot"] = slot
        manifests.append(manifest)

    planned_calls = sum(len(row["provider_caps"]) for row in held)
    _require(len(held) + len(withheld) + len(skipped) == MAX_ASSIGNMENTS, "recovery census lost a row")
    return {
        "schema": SCHEMA,
        "status": "held",
        "submission_allowed": False,
        "parent_inventory_sha256": verified_inventory_sha256,
        "hold_rows_sha256": HOLD_ROWS_SHA256,
        "max_assignments": MAX_ASSIGNMENTS,
        "max_new_calls": MAX_NEW_CALLS,
        "planned_assignments": len(held),
        "planned_new_calls": planned_calls,
        "history_bound_continuation": bool(history_bound_continuation),
        "native_integration": {
            "status": "held",
            "submission_allowed": False,
            "blocker": (
                "Existing native evaluation guards do not admit these recovery models or bind a child job to its parent."
            ),
            "required_link_table": NATIVE_RECOVERY_LINK_TABLE,
            "required_link_fields": list(NATIVE_RECOVERY_LINK_FIELDS),
            "unique_parent_key": ["parent_assignment_id"],
        },
        "rows": held,
        "withheld": withheld,
        "skipped": skipped,
        "manifests": manifests,
    }


def _verify_signed_event(identity, event, source, *, expected_status, job, model, index, arm):
    _require(type(event) is dict, "missing signed exchange")
    request_id = f"eval-{index}"
    _require(
        event.get("id") == request_id
        and event.get("request_sha256") == source[6]
        and event.get("generation_id") == source[8]
        and source[9] is True,
        "source event differs from signed exchange",
    )
    receipt = event.get("vault_receipt")
    _require(type(receipt) is dict and _receipt_digest(receipt) == source[10], "receipt differs from source inventory")
    doc = trust.verify_signed(identity, receipt)
    _require(
        doc["schema"] == RECEIPT_SCHEMA
        and doc["provider"] == "openrouter"
        and doc["method"] == "POST"
        and doc["outcome"] == "response"
        and doc["response_status"] == expected_status == source[7]
        and doc["standing_job"] == job["job_id"] == source[3]
        and doc["miner_hotkey"] == job["miner_hotkey"]
        and doc["standing_request"] == event["id"] == source[5]
        and doc["request_sha256"] == event["request_sha256"]
        and doc["response_sha256"] == event["response_sha256"]
        and doc["generation_id"] == event["generation_id"],
        "signed sales history differs from parent inventory",
    )
    if expected_status == 200:
        charge = event.get("cost_microusd")
        _require(type(charge) is int and 0 < charge <= arm["per_turn_provider_microusd"][index], "invalid settled prior turn")
        _require(type(event.get("response")) is str, "missing prior response")
        _require(sha256(event["response"].encode("utf-8")).hexdigest() == event["response_sha256"], "prior response hash differs")
    else:
        _require(expected_status in (404, 429), "unsupported recovery failure")
        _require(event.get("cost_microusd") is None, "failed recovery source has a settled charge")
    return doc


def _check_plan_row(row):
    _require(
        row.get("parent_inventory_sha256") == INVENTORY_SHA256
        and row.get("hold_rows_sha256") == HOLD_ROWS_SHA256
        and row.get("recovery_assignment")
        == _link_id(
            INVENTORY_SHA256,
            HOLD_ROWS_SHA256,
            row.get("parent_batch"),
            row.get("parent_slot"),
            row.get("parent_assignment"),
        )
        and type(row.get("recovery_batch_id")) is str
        and re.fullmatch(r"pool-[a-f0-9]{64}", row["recovery_batch_id"]) is not None,
        "recovery plan link differs from the pinned inventory",
    )


def build_recovery_request(
    study,
    plan_row,
    *,
    original_job,
    source_events,
    successful_exchanges,
    failed_exchange,
    identity,
    history_bound_continuation,
):
    """Rebuild exactly the failed turn from signed parent history, without sending it.

    `successful_exchanges` are verified original turns. Their assistant messages
    are embedded in the next request; they are never returned as separate work.
    """
    _require(plan_row.get("held") is True, "recovery assignment is not held")
    _check_plan_row(plan_row)
    _require(
        plan_row["parent_assignment"] in study._positions
        and plan_row["parent_job"] == original_job.get("job_id"),
        "recovery parent changed",
    )
    prior = plan_row["prior_turns"]
    _require(type(successful_exchanges) is list and len(successful_exchanges) == prior, "signed history is incomplete")
    _require(prior == 0 or history_bound_continuation is True, "history-bound continuation unavailable")
    _require(type(source_events) is list and len(source_events) == prior + 1, "parent source history is incomplete")
    _require(ranked.digest(source_events) == plan_row["source_digest"], "parent source inventory differs")
    model = plan_row["model"]
    _require(model in FAILURE_STATUS, "unregistered recovery model")
    _require(original_job["job_id"] == plan_row["parent_job"], "wrong original job")
    study.check_slot(plan_row["parent_assignment"], original_job)
    arm = study._arms[model]

    for index, exchange in enumerate(successful_exchanges):
        source = source_events[index]
        _require(
            type(source) is list
            and len(source) >= 11
            and source[:5]
            == [plan_row["parent_batch"], plan_row["parent_slot"], model, plan_row["parent_job"], 1]
            and source[7] == 200,
            "invalid successful source turn",
        )
        _verify_signed_event(identity, exchange, source, expected_status=200, job=original_job, model=model, index=index, arm=arm)

    source = source_events[-1]
    index = prior
    expected_status = FAILURE_STATUS[model]
    _require(
        type(source) is list
        and len(source) >= 11
        and source[:5]
        == [plan_row["parent_batch"], plan_row["parent_slot"], model, plan_row["parent_job"], 1]
        and source[7] == expected_status
        and source[6] == plan_row["request_hash"],
        "failed source turn differs",
    )
    _verify_signed_event(
        identity, failed_exchange, source, expected_status=expected_status, job=original_job, model=model, index=index, arm=arm
    )

    body = study.next_body(
        plan_row["parent_assignment"],
        wave=2,
        job=original_job,
        exchanges=successful_exchanges,
        identity=identity,
    )
    _require(body is not None and ranked.digest(body) == plan_row["request_hash"], "reconstructed recovery request differs")
    return {
        "recovery_assignment": plan_row["recovery_assignment"],
        "batch_id": plan_row["recovery_batch_id"],
        "parent_assignment": plan_row["parent_assignment"],
        "request_id": f"eval-{prior}",
        "body": body,
    }


def build_next_recovery_request(
    study,
    plan_row,
    *,
    original_job,
    source_events,
    successful_exchanges,
    failed_exchange,
    recovery_job,
    recovery_exchanges,
    identity,
    history_bound_continuation,
):
    """Validate linked recovery replies and prepare only the next unseen turn.

    The first recovery request is the original failed turn rebuilt by
    :func:`build_recovery_request`. Later turns continue from verified recovery
    replies under the distinct child job. No prior turn is returned as work.
    """
    first = build_recovery_request(
        study,
        plan_row,
        original_job=original_job,
        source_events=source_events,
        successful_exchanges=successful_exchanges,
        failed_exchange=failed_exchange,
        identity=identity,
        history_bound_continuation=history_bound_continuation,
    )
    _require(type(recovery_exchanges) is list, "invalid recovery exchange history")
    if not recovery_exchanges:
        return first
    _require(
        type(recovery_job) is dict
        and type(recovery_job.get("job_id")) is str
        and bool(recovery_job["job_id"])
        and recovery_job["job_id"] != plan_row["parent_job"]
        and type(recovery_job.get("miner_hotkey")) is str
        and bool(recovery_job["miner_hotkey"])
        and recovery_job.get("batch_id") == plan_row["recovery_batch_id"]
        and recovery_job.get("assignment_id") == plan_row["recovery_assignment"]
        and recovery_job.get("parent_job_id") == plan_row["parent_job"]
        and recovery_job.get("parent_assignment_id") == plan_row["parent_assignment"]
        and recovery_job.get("model") == plan_row["model"]
        and type(recovery_job.get("attempt")) is int
        and recovery_job.get("attempt") == 1,
        "native recovery job is not linked to its exact parent",
    )
    prior = plan_row["prior_turns"]
    depth = plan_row["depth"]
    _require(len(recovery_exchanges) <= depth - prior, "extra recovery turn")
    model, case_index = study._positions[plan_row["parent_assignment"]]
    case = study._cases[case_index]
    arm = study._arms[model]
    body = first["body"]
    parent_generations = [source[8] for source in source_events if source[8] is not None]
    _require(
        all(type(generation) is str and bool(generation) for generation in parent_generations)
        and len(parent_generations) == len(set(parent_generations)),
        "duplicate or invalid parent generation",
    )
    generation_ids = set(parent_generations)

    # Validate every child generation before evaluating a checkpoint or terminal
    # event. Otherwise a failed checkpoint could hide a duplicate receipt in a
    # later exchange, and terminal handling could return before seeing it.
    for event in recovery_exchanges:
        _require(type(event) is dict, "invalid recovery exchange")
        generation = event.get("generation_id")
        _require(type(generation) is str and bool(generation), "missing recovery generation")
        _require(generation not in generation_ids, "duplicate recovery generation")
        generation_ids.add(generation)

    for offset, event in enumerate(recovery_exchanges):
        index = prior + offset
        content = sales._prior(arm, body, event, index, identity, recovery_job)
        if content is None or not sales._continues(case["turns"][index], content):
            _require(
                offset + 1 == len(recovery_exchanges),
                "exchange after failed recovery checkpoint",
            )
            return {
                "state": "stopped",
                "reason": "recovery turn did not pass the frozen mechanical checkpoint",
                "recovery_assignment": plan_row["recovery_assignment"],
            }
        if index + 1 == depth:
            _require(
                offset + 1 == len(recovery_exchanges),
                "exchange after terminal recovery turn",
            )
            return {
                "state": "finished",
                "final_checkpoint_passed": True,
                "recovery_assignment": plan_row["recovery_assignment"],
            }
        messages = list(body["messages"])
        messages.append({"role": "assistant", "content": content})
        next_index = index + 1
        next_turn = case["turns"][next_index]
        messages.append({"role": "user", "content": next_turn["user"]})
        body = sales._body(arm, messages, next_turn, next_index)

    return {
        "state": "held",
        "submission_allowed": False,
        "recovery_assignment": plan_row["recovery_assignment"],
        "batch_id": plan_row["recovery_batch_id"],
        "parent_assignment": plan_row["parent_assignment"],
        "request_id": f"eval-{prior + len(recovery_exchanges)}",
        "body": body,
    }
