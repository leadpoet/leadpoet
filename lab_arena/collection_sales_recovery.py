"""Offline preparation for one linked Sales 1000 recovery per failed assignment.

This module builds a held native-registration shape and reconstructs the next
workflow request from its signed original history. It has no transport, release,
or dispatch capability.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
from hashlib import sha256
import json
import re
from uuid import UUID

from lab_arena import ranked_campaign as ranked
from lab_arena.collection_pool import POOL_PAYMENT_RULE, POOL_TERMS_HASH
from lab_arena import collection_sales_workflows as sales
from lead_order_vault import trust
from lead_order_vault.envelope import RECEIPT_SCHEMA


SCHEMA = "sales-1000-recovery32-v1"
PLAN_SCHEMA = "sales-1000-recovery-plan-v1"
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
        "parent_attempt": parent["attempt"],
        "model": model,
        "revision": arm["revision"],
        "route": arm["policy"]["only"][0],
        "prior_turns": prior,
        "depth": depth,
        "request_hash": row["request_hash"],
        "source_digest": row["source_digest"],
        "provider_caps": caps,
        "budget_microusd_per_assignment": sum(caps),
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
    plan = {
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
                "Await reviewed native registration, one-time parent links, staged openings, release checks, and runner integration."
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
    plan["plan_sha256"] = _plan_digest(plan)
    return plan


def _plan_digest(plan):
    material = {key: value for key, value in plan.items() if key != "plan_sha256"}
    return ranked.digest({"schema": PLAN_SCHEMA, "plan": material})


def _check_plan(plan, reviewed_plan_sha256):
    _require(type(plan) is dict and plan.get("schema") == SCHEMA, "invalid recovery plan")
    _require(
        type(plan.get("plan_sha256")) is str
        and _hex(plan["plan_sha256"])
        and plan["plan_sha256"] == _plan_digest(plan)
        and reviewed_plan_sha256 == plan["plan_sha256"],
        "recovery plan review hash differs",
    )
    _require(
        plan.get("status") == "held"
        and plan.get("submission_allowed") is False
        and plan.get("parent_inventory_sha256") == INVENTORY_SHA256
        and plan.get("hold_rows_sha256") == HOLD_ROWS_SHA256,
        "recovery plan is not the reviewed held inventory",
    )


def _plan_rows(plan):
    rows = plan.get("rows")
    _require(type(rows) is list, "invalid recovery plan rows")
    by_assignment = {row.get("recovery_assignment"): row for row in rows}
    _require(
        len(by_assignment) == len(rows)
        and all(
            type(key) is str and re.fullmatch(r"sales-recovery-[0-9a-f]{64}", key) is not None
            for key in by_assignment
        ),
        "ambiguous recovery plan rows",
    )
    return by_assignment


def opening_slots(plan, *, reviewed_plan_sha256):
    """Map frozen first-turn batch IDs to their marked canary slots."""
    _check_plan(plan, reviewed_plan_sha256)
    result = {}
    for manifest in plan.get("manifests", []):
        if manifest.get("first_turn") != 0:
            continue
        bid = "pool-" + ranked.digest(manifest)
        slots = tuple(
            slot for slot, case in enumerate(manifest.get("cases", [])) if case.get("opening") is True
        )
        if slots:
            _require(bid not in result, "duplicate recovery opening batch")
            result[bid] = slots
    _require(
        sum(len(slots) for slots in result.values()) == 6,
        "recovery opening slot census differs",
    )
    return result


def held_offers(plan, *, reviewed_plan_sha256):
    """Return held native offers for zero-history parents only.

    The reviewed hash is checked again when a worker rebuilds a request. The
    five history-bound parents remain absent until a separately supported
    continuation path is reviewed.
    """
    from lab_arena.collection_scorecard import load_for

    _check_plan(plan, reviewed_plan_sha256)
    rows = _plan_rows(plan)
    skipped_rows = plan.get("skipped")
    _require(type(skipped_rows) is list, "invalid prior recovery inventory")
    skipped = {item.get("parent_assignment"): item for item in skipped_rows}
    _require(
        len(skipped) == len(skipped_rows)
        and all(item.get("reason") == "already reserved or attempted" for item in skipped.values()),
        "ambiguous prior recovery inventory",
    )
    offers = []
    seen = set()
    skipped_seen = set()
    for manifest in plan.get("manifests", []):
        _require(
            type(manifest) is dict
            and manifest.get("schema") == SCHEMA
            and manifest.get("status") == "held"
            and manifest.get("submission_allowed") is False
            and manifest.get("parent_inventory_sha256") == INVENTORY_SHA256
            and manifest.get("hold_rows_sha256") == HOLD_ROWS_SHA256
            and type(manifest.get("first_turn")) is int,
            "recovery offer is not a held first-turn manifest",
        )
        if manifest["first_turn"] != 0:
            continue
        bid = "pool-" + ranked.digest(manifest)
        for slot, case in enumerate(manifest.get("cases", [])):
            assignment = case.get("assignment")
            parent_assignment = case.get("parent_assignment")
            if assignment not in rows:
                _require(parent_assignment in skipped, "recovery offer names an unplanned child")
                _require(
                    assignment == _link_id(
                        INVENTORY_SHA256,
                        HOLD_ROWS_SHA256,
                        case.get("parent_batch"),
                        case.get("parent_slot"),
                        parent_assignment,
                    )
                    and type(case.get("parent_batch")) is str
                    and re.fullmatch(r"pool-[0-9a-f]{64}", case["parent_batch"]) is not None
                    and type(case.get("parent_slot")) is int
                    and type(case.get("parent_job")) is str
                    and bool(case["parent_job"])
                    and _hex(case.get("request_hash"))
                    and _hex(case.get("source_digest"))
                    and type(case.get("opening")) is bool,
                    "skipped recovery slot differs from pinned inventory",
                )
                _require(parent_assignment not in skipped_seen, "duplicate skipped recovery slot")
                skipped_seen.add(parent_assignment)
                continue
            row = rows[assignment]
            _check_plan_row(row)
            _require(
                row["prior_turns"] == 0
                and row["held"] is True
                and row["recovery_batch_id"] == bid
                and row["recovery_slot"] == slot,
                "recovery offer differs from its reviewed row",
            )
            _require(
                parent_assignment == row["parent_assignment"]
                and case["parent_batch"] == row["parent_batch"]
                and case["parent_slot"] == row["parent_slot"]
                and case["parent_job"] == row["parent_job"]
                and case["request_hash"] == row["request_hash"]
                and case["source_digest"] == row["source_digest"]
                and case["opening"] is row["opening"],
                "recovery offer parent binding differs",
            )
            _require(row["parent_assignment"] not in seen, "duplicate recovery parent offer")
            seen.add(row["parent_assignment"])
        offers.append(load_for(manifest, manifest, bid))
    offered = {row["parent_assignment"] for row in rows.values() if row["prior_turns"] == 0}
    _require(seen == offered, "held recovery offers do not cover the first-turn census")
    opening_models = Counter()
    slot_map = opening_slots(plan, reviewed_plan_sha256=reviewed_plan_sha256)
    for manifest in plan["manifests"]:
        bid = "pool-" + ranked.digest(manifest)
        if bid in slot_map:
            opening_models[manifest["model"]] += len(slot_map[bid])
    _require(
        opening_models == Counter({model: 2 for model in MODEL_COUNTS})
        and sum(map(len, slot_map.values())) == 6,
        "recovery opening release census differs",
    )
    return offers


def held_history_offers(plan, *, reviewed_plan_sha256):
    """Return the separately reviewed held offers for the five prior-history rows.

    This path is intentionally opt-in and does not affect ``held_offers`` or its
    27 first-turn rows. The plan hash binds the history continuation flag,
    batches, slots, parent hashes, routes, caps, and prior-turn counts.
    """
    from lab_arena.collection_scorecard import load_for
    from lab_arena import collection_sales_recovery_index as index

    _check_plan(plan, reviewed_plan_sha256)
    _require(plan.get("history_bound_continuation") is True,
             "history-bound continuation was not included in the reviewed plan")
    rows = _plan_rows(plan)
    history_rows = {
        key: row for key, row in rows.items()
        if type(row.get("prior_turns")) is int and row["prior_turns"] > 0
    }
    _require(
        len(history_rows) == EXPECTED_PRIOR_ASSIGNMENTS
        and sum(row["prior_turns"] for row in history_rows.values()) == EXPECTED_PRIOR_TURNS
        and all(row["model"] == PRIOR_MODEL and row.get("held") is True for row in history_rows.values())
        and not plan.get("withheld"),
        "history-bound recovery census differs from the reviewed five-parent inventory",
    )

    offers = []
    seen = set()
    for manifest in plan.get("manifests", []):
        _require(
            type(manifest) is dict
            and manifest.get("schema") == SCHEMA
            and manifest.get("status") == "held"
            and manifest.get("submission_allowed") is False
            and manifest.get("parent_inventory_sha256") == INVENTORY_SHA256
            and manifest.get("hold_rows_sha256") == HOLD_ROWS_SHA256
            and type(manifest.get("first_turn")) is int,
            "history recovery offer is not a held manifest",
        )
        if manifest["first_turn"] <= 0:
            continue
        bid = "pool-" + ranked.digest(manifest)
        cases = manifest.get("cases")
        _require(type(cases) is list and cases, "history recovery manifest has no cases")
        for slot, case in enumerate(cases):
            assignment = case.get("assignment") if type(case) is dict else None
            row = rows.get(assignment)
            _require(row is not None, "history recovery offer names an unplanned child")
            _check_plan_row(row)
            _require(
                row["prior_turns"] == manifest["first_turn"]
                and row["held"] is True
                and row["recovery_batch_id"] == bid
                and row["recovery_slot"] == slot
                and case.get("parent_assignment") == row["parent_assignment"]
                and case.get("parent_batch") == row["parent_batch"]
                and case.get("parent_slot") == row["parent_slot"]
                and case.get("parent_job") == row["parent_job"]
                and case.get("request_hash") == row["request_hash"]
                and case.get("source_digest") == row["source_digest"]
                and case.get("opening") is row["opening"],
                "history recovery slot differs from its pinned parent",
            )
            _require(row["parent_assignment"] not in seen, "duplicate history recovery parent")
            seen.add(row["parent_assignment"])
        offers.append(load_for(manifest, manifest, bid))

    _require(
        seen == {row["parent_assignment"] for row in history_rows.values()}
        and {offer.batch_id: len(offer.slots) for offer in offers} == index.HISTORY_BATCHES
        and sum(len(offer.slots) for offer in offers) == EXPECTED_PRIOR_ASSIGNMENTS,
        "history recovery offers do not cover the exact five-parent census",
    )
    return offers


def native_links(plan, *, reviewed_plan_sha256):
    """Build links for the prepared census; history-bound links remain non-executable."""
    _check_plan(plan, reviewed_plan_sha256)
    links = []
    for row in plan["rows"]:
        _check_plan_row(row)
        links.append({
            "batch_id": row["recovery_batch_id"],
            "slot": row["recovery_slot"],
            "recovery_assignment_id": row["recovery_assignment"],
            "parent_batch_id": row["parent_batch"],
            "parent_slot": row["parent_slot"],
            "parent_job_id": row["parent_job"],
            "parent_assignment_id": row["parent_assignment"],
            "parent_attempt": row["parent_attempt"],
            "parent_source_digest": row["source_digest"],
            "parent_request_hash": row["request_hash"],
            "first_recovery_turn": row["prior_turns"],
            "workflow_depth": row["depth"],
            "per_turn_provider_caps_microusd": list(row["provider_caps"]),
        })
    _require(len(links) == len(plan["rows"]), "native recovery link census differs")
    _require(len({row["parent_assignment_id"] for row in links}) == len(links), "duplicate recovery parent link")
    return links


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
    liability = doc.get("inference_liability")
    _require(
        # The original vault signs the complete request digest. Newer receipts
        # may also contain a liability record, which must agree when present.
        "inference_liability" not in doc or (type(liability) is dict and liability.get("provider_route") == arm["policy"]["only"][0]),
        "signed parent receipt route differs",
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


def _matches_recovery_scenario(manifest, row, job):
    """Compare the native claim with the exact signed turn and registered case."""
    slot = row["recovery_slot"]
    return (
        type(slot) is int and 0 <= slot < len(manifest["cases"])
        and manifest["first_turn"] == row["prior_turns"]
        and manifest["cases"][slot]["assignment"] == row["recovery_assignment"]
        and job.get("scenario_id") == manifest["cases"][slot]["scenario_id"]
        == f"SalesRecovery32d{row['depth']}t{row['prior_turns']}-s{slot + 1}"
    )


_REPLACEMENT_PROOF_FIELDS = frozenset({
    "batch_id", "slot", "attempt", "scenario_id", "prior_job_id", "prior_attempt",
    "prior_status", "prior_finished_at", "prior_artifact_sha256", "no_send_verified",
    "prior_call_count", "prior_dispatch_count", "prior_receipt_count", "amendment_sha256",
})


def _check_replacement_claim(
    row, job, *, history_bound_continuation, new_claim=False
):
    """Accept attempt 2 only with the immutable native zero-send proof."""
    from lab_arena import collection_sales_recovery_index as recovery_index

    attempt = job.get("attempt") if type(job) is dict else None
    _require(type(attempt) is int, "native recovery attempt must be an integer")
    _require(
        type(job.get("slot")) is int and job["slot"] == row.get("recovery_slot"),
        "native recovery slot must be an exact integer",
    )
    key = (row.get("recovery_batch_id"), row.get("recovery_slot"))
    proof = job.get("sales_recovery_replacement") if type(job) is dict else None
    if attempt == 1:
        _require(
            not new_claim or key not in recovery_index.HISTORY_REPLACEMENT_ATTEMPT2_SLOTS,
            "attempt 1 is closed for the reviewed no-send replacement slots",
        )
        _require(proof is None, "unexpected native recovery replacement proof")
        return
    _require(
        type(attempt) is int
        and attempt == 2
        and key in recovery_index.HISTORY_REPLACEMENT_ATTEMPT2_SLOTS
        and history_bound_continuation is True
        and row.get("prior_turns", 0) > 0,
        "attempt 2 is outside the reviewed no-send replacement slots",
    )
    _require(
        type(proof) is dict and set(proof) == _REPLACEMENT_PROOF_FIELDS,
        "native no-send replacement proof is missing or changed",
    )
    expected_scenario = f"SalesRecovery32d{row['depth']}t{row['prior_turns']}-s{row['recovery_slot'] + 1}"
    prior_job_id = proof.get("prior_job_id")
    current_job_id = job.get("job_id")
    try:
        prior_uuid = str(UUID(prior_job_id)) if type(prior_job_id) is str else None
        current_uuid = str(UUID(current_job_id)) if type(current_job_id) is str else None
    except (ValueError, AttributeError):
        prior_uuid = current_uuid = None
    finished_at = proof.get("prior_finished_at")
    try:
        parsed_finished = datetime.fromisoformat(finished_at.replace("Z", "+00:00")) if type(finished_at) is str else None
    except ValueError:
        parsed_finished = None
    _require(
        proof.get("batch_id") == row["recovery_batch_id"]
        and type(proof.get("slot")) is int and proof["slot"] == row["recovery_slot"]
        and type(proof.get("attempt")) is int and proof["attempt"] == 2
        and proof.get("scenario_id") == expected_scenario == job.get("scenario_id")
        and type(proof.get("prior_attempt")) is int and proof["prior_attempt"] == 1
        and proof.get("prior_status") == "failed"
        and prior_uuid is not None and current_uuid is not None
        and str(prior_job_id) == prior_uuid and str(current_job_id) == current_uuid
        and prior_uuid not in {current_uuid, row.get("parent_job")}
        and parsed_finished is not None and parsed_finished.tzinfo is not None
        and parsed_finished.utcoffset() is not None
        and proof.get("prior_artifact_sha256") is None
        and proof.get("no_send_verified") is True
        and proof.get("amendment_sha256") == recovery_index.REPLACEMENT_AMENDMENT_SHA256
        and type(proof.get("prior_call_count")) is int and proof["prior_call_count"] == 0
        and type(proof.get("prior_dispatch_count")) is int and proof["prior_dispatch_count"] == 0
        and type(proof.get("prior_receipt_count")) is int and proof["prior_receipt_count"] == 0,
        "native no-send replacement proof differs from the exact failed attempt",
    )


def _check_child_claim(
    plan, row, spec, job, link, *, reviewed_plan_sha256, history_bound_continuation=False
):
    _check_plan(plan, reviewed_plan_sha256)
    _check_plan_row(row)
    _require(
        _plan_rows(plan).get(row.get("recovery_assignment")) == row,
        "recovery row is not the exact reviewed plan entry",
    )
    _require(
        type(history_bound_continuation) is bool
        and (row["prior_turns"] == 0 or (
            history_bound_continuation is True
            and plan.get("history_bound_continuation") is True
            and row["prior_turns"] > 0
        )),
        "history-bound recovery is still held",
    )
    _require(
        type(spec.raw) is dict
        and spec.raw.get("schema") == SCHEMA
        and spec.raw.get("status") == "held"
        and spec.raw.get("submission_allowed") is False
        and spec.batch_id == row["recovery_batch_id"]
        and spec.routes == {row["model"]: row["route"]},
        "native recovery offer differs from the held plan",
    )
    manifest = next(
        (item for item in plan["manifests"] if "pool-" + ranked.digest(item) == spec.batch_id),
        None,
    )
    _require(manifest is not None and spec.raw == manifest, "native recovery manifest changed")
    _require(
        type(job) is dict
        and job.get("mode") == "live"
        and job.get("batch_id") == spec.batch_id == row["recovery_batch_id"]
        and type(job.get("slot")) is int
        and job["slot"] == row["recovery_slot"]
        and _matches_recovery_scenario(manifest, row, job)
        and job.get("model") == row["model"]
        and job.get("harness_commit") == sales.CORRECTION_SOURCE
        and type(job.get("attempt")) is int
        and job["attempt"] in (1, 2)
        and type(job.get("budget_microusd")) is int
        and job["budget_microusd"] == row["budget_microusd_per_assignment"]
        and job.get("reward_rate_bps") == 13000
        and type(job.get("job_id")) is str
        and bool(job["job_id"])
        and type(job.get("lease_token")) is str
        and bool(job["lease_token"])
        and type(job.get("miner_hotkey")) is str
        and bool(job["miner_hotkey"]),
        "native recovery claim is not a fresh one-time child lease",
    )
    _check_replacement_claim(
        row,
        job,
        history_bound_continuation=history_bound_continuation,
        new_claim=True,
    )
    _require(type(link) is dict, "native parent recovery link is missing")
    expected_link = {
        "batch_id": row["recovery_batch_id"],
        "slot": row["recovery_slot"],
        "recovery_assignment_id": row["recovery_assignment"],
        "parent_batch_id": row["parent_batch"],
        "parent_slot": row["parent_slot"],
        "parent_job_id": row["parent_job"],
        "parent_assignment_id": row["parent_assignment"],
        "parent_attempt": row["parent_attempt"],
        "parent_source_digest": row["source_digest"],
        "parent_request_hash": row["request_hash"],
        "first_recovery_turn": row["prior_turns"],
        "workflow_depth": row["depth"],
        "per_turn_provider_caps_microusd": row["provider_caps"],
    }
    _require(
        set(link) == set(expected_link)
        and all(type(link.get(key)) is type(value) and link.get(key) == value for key, value in expected_link.items()),
        "native recovery link differs from its exact failed parent",
    )


def _verify_route(identity, event, route):
    _require(type(event) is dict and type(event.get("vault_receipt")) is dict, "missing signed recovery receipt")
    doc = trust.verify_signed(identity, event["vault_receipt"])
    liability = doc.get("inference_liability")
    _require(
        # The original vault signs the complete request digest. Newer receipts
        # may also contain a liability record, which must agree when present.
        "inference_liability" not in doc or (type(liability) is dict and liability.get("provider_route") == route),
        "signed recovery receipt route differs",
    )


def next_body(
    study,
    plan,
    plan_row,
    *,
    reviewed_plan_sha256,
    spec,
    job,
    link,
    parent_context,
    recovery_exchanges,
    identity,
    history_bound_continuation=False,
):
    """Rebuild the next unseen child turn from a pinned parent failure and child journal."""
    _check_child_claim(
        plan,
        plan_row,
        spec,
        job,
        link,
        reviewed_plan_sha256=reviewed_plan_sha256,
        history_bound_continuation=history_bound_continuation,
    )
    _require(
        type(parent_context) is dict
        and set(parent_context) == {
            "original_job", "source_events", "successful_exchanges", "failed_exchange"
        },
        "private parent failure context is incomplete",
    )
    _require(type(recovery_exchanges) is list, "invalid child recovery journal")
    result = build_next_recovery_request(
        study,
        plan_row,
        original_job=parent_context["original_job"],
        source_events=parent_context["source_events"],
        successful_exchanges=parent_context["successful_exchanges"],
        failed_exchange=parent_context["failed_exchange"],
        recovery_job={
            "job_id": job["job_id"],
            "miner_hotkey": job["miner_hotkey"],
            "batch_id": job["batch_id"],
            "slot": job["slot"],
            "scenario_id": job["scenario_id"],
            "assignment_id": plan_row["recovery_assignment"],
            "parent_job_id": link["parent_job_id"],
            "parent_assignment_id": link["parent_assignment_id"],
            "model": job["model"],
            "attempt": job["attempt"],
            "sales_recovery_replacement": job.get("sales_recovery_replacement"),
        },
        recovery_exchanges=recovery_exchanges,
        identity=identity,
        history_bound_continuation=history_bound_continuation,
    )
    for event in recovery_exchanges:
        _verify_route(identity, event, plan_row["route"])
    if "body" in result:
        if not recovery_exchanges:
            _require(
                ranked.digest(result["body"]) == plan_row["request_hash"],
                "child recovery request differs from its pinned parent failure",
            )
        else:
            _require(
                result["request_id"] == f"eval-{plan_row['prior_turns'] + len(recovery_exchanges)}",
                "child recovery request sequence differs",
            )
    return result


def settled_next(
    study,
    plan,
    plan_row,
    *,
    reviewed_plan_sha256,
    spec,
    job,
    link,
    parent_context,
    recovery_exchanges,
    identity,
    usage,
    history_bound_continuation=False,
):
    """Require a fully settled child journal before preparing its next request."""
    _require(type(usage) is dict, "missing native recovery usage")
    total = sum(event.get("cost_microusd", -1) for event in recovery_exchanges)
    expected = {"openrouter": {"used": len(recovery_exchanges), "inflight": 0}} if recovery_exchanges else {}
    _require(
        type(usage.get("settled_microusd")) is int
        and usage["settled_microusd"] == total
        and 0 <= total <= job.get("budget_microusd", -1)
        and usage.get("reserved_or_uncertain_microusd") == usage.get("inflight_calls") == 0
        and usage.get("providers") == expected,
        "native recovery usage differs from its signed child journal",
    )
    return next_body(
        study,
        plan,
        plan_row,
        reviewed_plan_sha256=reviewed_plan_sha256,
        spec=spec,
        job=job,
        link=link,
        parent_context=parent_context,
        recovery_exchanges=recovery_exchanges,
        identity=identity,
        history_bound_continuation=history_bound_continuation,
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
    _require(
        body.get("provider") == ranked.provider_policy(model)
        and body["provider"]["only"] == [plan_row["route"]]
        and body["provider"].get("allow_fallbacks") is False,
        "signed parent request route differs",
    )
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
        and recovery_job.get("slot") == plan_row["recovery_slot"]
        and recovery_job.get("scenario_id")
        == f"SalesRecovery32d{plan_row['depth']}t{plan_row['prior_turns']}-s{plan_row['recovery_slot'] + 1}",
        "native recovery job is not linked to its exact parent",
    )
    _check_replacement_claim(
        plan_row, recovery_job, history_bound_continuation=history_bound_continuation
    )
    if not recovery_exchanges:
        return first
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
