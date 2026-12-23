"""Focused offline checks for linked Sales 1000 recovery preparation."""

from hashlib import sha256
from uuid import uuid4

import pytest

from lab_arena import collection_sales_recovery as recovery, ranked_campaign as ranked
from lab_arena import collection_sales_recovery_index as recovery_index
from lead_order_vault.envelope import RECEIPT_SCHEMA


class _Study:
    def __init__(self):
        self._positions = {}
        self._slots = {}
        self._cases = []
        self._arms = {}
        self.bodies = {}
        self.next_calls = []
        self._system = "Fixture sales system."
        models = list(recovery.MODEL_COUNTS)
        prior_by_model = {
            models[0]: [0] * 6,
            models[1]: [0, 0, 2, 2, 1, 1, 1, 0, 0, 0],
            models[2]: [0] * 16,
        }
        for model_index, model in enumerate(models):
            self._arms[model] = {
                "model": model,
                "revision": ranked.REVISIONS[model],
                "policy": ranked.provider_policy(model),
                "per_turn_provider_microusd": [100 + model_index * 10 + turn for turn in range(5)],
            }
        index = 0
        for model_index, model in enumerate(models):
            for slot, prior in enumerate(prior_by_model[model]):
                assignment = f"{index + 1:064x}"
                parent_batch = "pool-" + f"{model_index + 1:064x}"
                # Distribute exactly 21 extra eligible turns, matching the reviewed 53-call cap.
                depth = prior + 1 + (1 if index < 21 else 0)
                self._positions[assignment] = (model, index)
                turn = {
                    "schema": {
                        "type": "object",
                        "properties": {"ok": {"type": "boolean"}},
                        "required": ["ok"],
                        "additionalProperties": False,
                    },
                    "checks": {"ok": {"mode": "exact", "expected": ranked.digest(True)}},
                }
                self._cases.append(
                    {"wave": 2, "turns": [dict(turn, user=f"turn {turn_index}") for turn_index in range(depth)]}
                )
                self._slots[assignment] = {
                    "batch_id": parent_batch,
                    "slot": slot,
                    "model": model,
                    "attempt": 1,
                }
                self.bodies[assignment] = {
                    "provider": ranked.provider_policy(model),
                    "model": model,
                    "messages": [
                        {"role": "system", "content": "fixture"},
                        {"role": "user", "content": f"case {index}"},
                    ],
                    "max_tokens": 8192,
                }
                index += 1

    def check_slot(self, assignment, job):
        expected = self._slots[assignment]
        if any(job.get(key) != value for key, value in expected.items()) or job.get("reward_rate_bps") != 13000:
            raise ValueError("sales lease mismatch")

    def next_body(self, assignment, *, wave, job, exchanges, identity):
        self.check_slot(assignment, job)
        if wave != 2:
            raise ValueError("sales wave mismatch")
        self.next_calls.append((assignment, len(exchanges), identity))
        return self.bodies[assignment]


def _held_inventory(study):
    rows = []
    openings = {model: 0 for model in recovery.MODEL_COUNTS}
    for assignment, (model, index) in study._positions.items():
        parent = study._slots[assignment]
        prior = len(study._cases[index]["turns"]) - (1 + (1 if index < 21 else 0))
        opening = prior == 0 and openings[model] < 2
        if opening:
            openings[model] += 1
        arm = study._arms[model]
        depth = len(study._cases[index]["turns"])
        rows.append(
            {
                "assignment": assignment,
                "first_recovery_turn": prior,
                "held": True,
                "model": model,
                "opening": opening,
                "original_job": f"job-{index}",
                "parent_batch": parent["batch_id"],
                "parent_slot": parent["slot"],
                "prior_turns": prior,
                "provider_caps": arm["per_turn_provider_microusd"][prior:depth],
                "request_hash": sha256(f"request-{assignment}".encode()).hexdigest(),
                "source_digest": sha256(f"source-{assignment}".encode()).hexdigest(),
            }
        )
    return {"status": "held", "submission_allowed": False, "rows": rows}


def _job(plan_row, study):
    return dict(
        study._slots[plan_row["parent_assignment"]],
        job_id=plan_row["parent_job"],
        miner_hotkey="test-hotkey",
        reward_rate_bps=13000,
    )


def _signed_event(plan_row, study, *, status, index, response="", charge=None, token="receipt"):
    body = study.bodies[plan_row["parent_assignment"]]
    body_hash = ranked.digest(body)
    response_hash = sha256(response.encode("utf-8")).hexdigest()
    generation = f"generation-{index}"
    receipt = {"token": token}
    event = {
        "id": f"eval-{index}",
        "request_sha256": body_hash,
        "response_sha256": response_hash,
        "generation_id": generation,
        "vault_receipt": receipt,
        "cost_microusd": charge,
    }
    if status == 200:
        event["response"] = response
    doc = {
        "schema": RECEIPT_SCHEMA,
        "provider": "openrouter",
        "method": "POST",
        "outcome": "response",
        "response_status": status,
        "standing_job": plan_row["parent_job"],
        "miner_hotkey": "test-hotkey",
        "standing_request": event["id"],
        "request_sha256": body_hash,
        "response_sha256": response_hash,
        "generation_id": generation,
        "inference_liability": {
            "max_charge_microusd": 1000,
            "provider_route": recovery.sales.ranked.provider_policy(plan_row["model"])["only"][0],
        },
    }
    source = [
        plan_row["parent_batch"],
        plan_row["parent_slot"],
        plan_row["model"],
        plan_row["parent_job"],
        1,
        event["id"],
        body_hash,
        status,
        generation,
        True,
        recovery._receipt_digest(receipt),
    ]
    return event, source, doc


def _request_fixture(monkeypatch, plan_row, study, *, prior=0):
    body = study.bodies[plan_row["parent_assignment"]]
    plan_row["request_hash"] = ranked.digest(body)
    successful, source_rows, docs = [], [], {}
    for index in range(prior):
        event, source, doc = _signed_event(
            plan_row,
            study,
            status=200,
            index=index,
            response='{"ok":true}',
            charge=1,
            token=f"success-{index}",
        )
        successful.append(event)
        source_rows.append(source)
        docs[f"success-{index}"] = doc
    failed, source, doc = _signed_event(
        plan_row,
        study,
        status=recovery.FAILURE_STATUS[plan_row["model"]],
        index=prior,
        token="failure",
    )
    source_rows.append(source)
    docs["failure"] = doc
    plan_row["source_digest"] = ranked.digest(source_rows)
    monkeypatch.setattr(recovery.trust, "verify_signed", lambda identity, receipt: docs[receipt["token"]])
    return _job(plan_row, study), source_rows, successful, failed


def _rebind_plan(plan, row):
    old_batch = row["recovery_batch_id"]
    for manifest in plan["manifests"]:
        if "pool-" + ranked.digest(manifest) != old_batch:
            continue
        for case in manifest["cases"]:
            if case["assignment"] == row["recovery_assignment"]:
                case["request_hash"] = row["request_hash"]
                case["source_digest"] = row["source_digest"]
        manifest["protocol_sha256"] = ranked.digest(manifest["cases"])
        new_batch = "pool-" + ranked.digest(manifest)
        for sibling in plan["rows"]:
            if sibling["recovery_batch_id"] == old_batch:
                sibling["recovery_batch_id"] = new_batch
        break
    else:
        raise AssertionError("recovery manifest not found")
    plan["plan_sha256"] = recovery._plan_digest(plan)


def _child_job(row, spec):
    case = spec.slots[row["recovery_slot"]][0]
    return {
        "job_id": "recovery-job-live",
        "lease_token": "opaque-fixture-lease",
        "batch_id": spec.batch_id,
        "mode": "live",
        "slot": row["recovery_slot"],
        "scenario_id": case["scenario_id"],
        "model": row["model"],
        "attempt": 1,
        "budget_microusd": row["budget_microusd_per_assignment"],
        "harness_commit": recovery.sales.CORRECTION_SOURCE,
        "miner_hotkey": "recovery-hotkey",
        "owner_coldkey": "recovery-coldkey",
        "reward_rate_bps": 13000,
    }


def _recovery_job(row, job_id, *, attempt=1, proof=None):
    return {
        "job_id": job_id,
        "miner_hotkey": "recovery-hotkey",
        "batch_id": row["recovery_batch_id"],
        "slot": row["recovery_slot"],
        "scenario_id": f"SalesRecovery32d{row['depth']}t{row['prior_turns']}-s{row['recovery_slot'] + 1}",
        "assignment_id": row["recovery_assignment"],
        "parent_job_id": row["parent_job"],
        "parent_assignment_id": row["parent_assignment"],
        "model": row["model"],
        "attempt": attempt,
        "sales_recovery_replacement": proof,
    }


def _recovery_success(monkeypatch, plan_row, body, job, index, *, generation_id=None, content='{"ok":true}'):
    token = f"recovery-{index}"
    generation = generation_id or f"generation-recovery-{index}"
    raw = ranked.wire_bytes(
        {
            "id": generation,
            "model": plan_row["model"],
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
        }
    ).decode("utf-8")
    receipt = {"token": token}
    body_hash = ranked.digest(body)
    response_hash = sha256(raw.encode("utf-8")).hexdigest()
    event = {
        "id": f"eval-{index}",
        "request_sha256": body_hash,
        "response_sha256": response_hash,
        "generation_id": generation,
        "response": raw,
        "cost_microusd": 1,
        "vault_receipt": receipt,
    }
    doc = {
        "schema": RECEIPT_SCHEMA,
        "provider": "openrouter",
        "method": "POST",
        "outcome": "response",
        "response_status": 200,
        "standing_job": job["job_id"],
        "miner_hotkey": job["miner_hotkey"],
        "standing_request": event["id"],
        "request_sha256": body_hash,
        "response_sha256": response_hash,
        "generation_id": generation,
        "inference_liability": {
            "max_charge_microusd": 1000,
            "provider_route": recovery.sales.ranked.provider_policy(plan_row["model"])["only"][0],
        },
    }
    doc.update(recovery.sales.vault._evaluation_response_binding(body["messages"], raw.encode("utf-8")))
    old_verify = recovery.trust.verify_signed

    def verify(identity, signed):
        if signed == receipt:
            return doc
        return old_verify(identity, signed)

    monkeypatch.setattr(recovery.trust, "verify_signed", verify)
    return event


def test_prepare_plan_is_deterministic_held_and_withholds_unavailable_history(monkeypatch):
    study = _Study()
    hold = _held_inventory(study)
    monkeypatch.setattr(recovery, "HOLD_ROWS_SHA256", ranked.digest(hold["rows"]))
    plan = recovery.prepare_plan(study, hold, verified_inventory_sha256=recovery.INVENTORY_SHA256)

    assert plan["status"] == "held"
    assert plan["submission_allowed"] is False
    assert plan["planned_assignments"] == 27
    assert plan["planned_new_calls"] < recovery.MAX_NEW_CALLS
    assert plan["native_integration"]["status"] == "held"
    assert plan["native_integration"]["submission_allowed"] is False
    assert plan["native_integration"]["unique_parent_key"] == ["parent_assignment_id"]
    assert set(plan["native_integration"]["required_link_fields"]) >= {
        "batch_id",
        "slot",
        "parent_job_id",
        "parent_assignment_id",
        "parent_source_digest",
        "parent_request_hash",
        "first_recovery_turn",
        "workflow_depth",
        "per_turn_provider_caps_microusd",
    }
    assert len(plan["withheld"]) == 5
    assert all(row["reason"] == "history-bound continuation unavailable" for row in plan["withheld"])
    assert sum(len(manifest["cases"]) for manifest in plan["manifests"]) == 27
    assert all(manifest["submission_allowed"] is False for manifest in plan["manifests"])

    full = recovery.prepare_plan(
        study,
        hold,
        verified_inventory_sha256=recovery.INVENTORY_SHA256,
        history_bound_continuation=True,
    )
    assert full["planned_assignments"] == 32
    assert full["planned_new_calls"] == 53
    assert len({row["recovery_assignment"] for row in full["rows"]}) == 32
    assert full == recovery.prepare_plan(
        study,
        hold,
        verified_inventory_sha256=recovery.INVENTORY_SHA256,
        history_bound_continuation=True,
    )


def test_prepare_plan_skips_existing_parent_and_rejects_bad_bindings(monkeypatch):
    study = _Study()
    hold = _held_inventory(study)
    monkeypatch.setattr(recovery, "HOLD_ROWS_SHA256", ranked.digest(hold["rows"]))
    parent = hold["rows"][0]["assignment"]
    plan = recovery.prepare_plan(
        study,
        hold,
        verified_inventory_sha256=recovery.INVENTORY_SHA256,
        prior_recoveries=[parent],
        history_bound_continuation=True,
    )
    assert plan["planned_assignments"] == 31
    assert plan["skipped"] == [{"parent_assignment": parent, "reason": "already reserved or attempted"}]

    with pytest.raises(ValueError, match="wrong parent inventory"):
        recovery.prepare_plan(study, hold, verified_inventory_sha256="0" * 64)
    altered = {**hold, "rows": [dict(row) for row in hold["rows"]]}
    altered["rows"][0]["parent_slot"] += 1
    with pytest.raises(ValueError, match="hold rows differ"):
        recovery.prepare_plan(study, altered, verified_inventory_sha256=recovery.INVENTORY_SHA256)
    monkeypatch.setattr(recovery, "HOLD_ROWS_SHA256", ranked.digest(altered["rows"]))
    with pytest.raises(ValueError, match="frozen parent slot"):
        recovery.prepare_plan(study, altered, verified_inventory_sha256=recovery.INVENTORY_SHA256)
    monkeypatch.setattr(recovery, "HOLD_ROWS_SHA256", ranked.digest(hold["rows"]))
    with pytest.raises(ValueError, match="ambiguous prior recovery"):
        recovery.prepare_plan(
            study,
            hold,
            verified_inventory_sha256=recovery.INVENTORY_SHA256,
            prior_recoveries=[parent, parent],
        )

    opening_plan = recovery.prepare_plan(study, hold, verified_inventory_sha256=recovery.INVENTORY_SHA256)
    opening_parent = next(row["parent_assignment"] for row in opening_plan["rows"] if row["opening"])
    tail = recovery.prepare_plan(
        study,
        hold,
        verified_inventory_sha256=recovery.INVENTORY_SHA256,
        prior_recoveries=[opening_parent],
    )
    assert tail["manifests"] == opening_plan["manifests"]
    offers = recovery.held_offers(tail, reviewed_plan_sha256=tail["plan_sha256"])
    assert sum(len(spec.slots) for spec in offers) == 27  # Frozen IDs retain the prior slot.
    assert len(recovery.native_links(tail, reviewed_plan_sha256=tail["plan_sha256"])) == 26


def test_build_request_uses_one_signed_failed_turn_and_never_replays_success(monkeypatch):
    study = _Study()
    hold = _held_inventory(study)
    monkeypatch.setattr(recovery, "HOLD_ROWS_SHA256", ranked.digest(hold["rows"]))
    plan = recovery.prepare_plan(
        study,
        hold,
        verified_inventory_sha256=recovery.INVENTORY_SHA256,
        history_bound_continuation=True,
    )
    row = next(item for item in plan["rows"] if item["prior_turns"] == 0)
    job, source, successful, failed = _request_fixture(monkeypatch, row, study)
    request = recovery.build_recovery_request(
        study,
        row,
        original_job=job,
        source_events=source,
        successful_exchanges=successful,
        failed_exchange=failed,
        identity={"fixture": True},
        history_bound_continuation=True,
    )
    assert request["recovery_assignment"] == row["recovery_assignment"]
    assert request["parent_assignment"] == row["parent_assignment"]
    assert request["request_id"] == "eval-0"
    assert len(study.next_calls) == 1


def test_build_request_requires_supported_verified_history(monkeypatch):
    study = _Study()
    hold = _held_inventory(study)
    monkeypatch.setattr(recovery, "HOLD_ROWS_SHA256", ranked.digest(hold["rows"]))
    plan = recovery.prepare_plan(
        study,
        hold,
        verified_inventory_sha256=recovery.INVENTORY_SHA256,
        history_bound_continuation=True,
    )
    row = next(item for item in plan["rows"] if item["prior_turns"] == 1)
    job, source, successful, failed = _request_fixture(monkeypatch, row, study, prior=1)
    with pytest.raises(ValueError, match="history-bound continuation unavailable"):
        recovery.build_recovery_request(
            study,
            row,
            original_job=job,
            source_events=source,
            successful_exchanges=successful,
            failed_exchange=failed,
            identity={"fixture": True},
            history_bound_continuation=False,
        )
    request = recovery.build_recovery_request(
        study,
        row,
        original_job=job,
        source_events=source,
        successful_exchanges=successful,
        failed_exchange=failed,
        identity={"fixture": True},
        history_bound_continuation=True,
    )
    assert request["request_id"] == "eval-1"
    assert [count for _, count, _ in study.next_calls] == [1]

    altered = list(source)
    altered[-1] = list(altered[-1])
    altered[-1][7] = 200
    row["source_digest"] = ranked.digest(altered)
    with pytest.raises(ValueError, match="failed source turn differs"):
        recovery.build_recovery_request(
            study,
            row,
            original_job=job,
            source_events=altered,
            successful_exchanges=successful,
            failed_exchange=failed,
            identity={"fixture": True},
            history_bound_continuation=True,
        )


def test_followup_continues_only_from_signed_child_reply(monkeypatch):
    study = _Study()
    hold = _held_inventory(study)
    monkeypatch.setattr(recovery, "HOLD_ROWS_SHA256", ranked.digest(hold["rows"]))
    plan = recovery.prepare_plan(
        study,
        hold,
        verified_inventory_sha256=recovery.INVENTORY_SHA256,
        history_bound_continuation=True,
    )
    row = next(item for item in plan["rows"] if item["prior_turns"] == 1 and item["depth"] > 2)
    original_job, source, successful, failed = _request_fixture(monkeypatch, row, study, prior=1)
    recovery_job = _recovery_job(row, "recovery-job-1")
    first = recovery.build_recovery_request(
        study,
        row,
        original_job=original_job,
        source_events=source,
        successful_exchanges=successful,
        failed_exchange=failed,
        identity={"fixture": True},
        history_bound_continuation=True,
    )
    child_reply = _recovery_success(monkeypatch, row, first["body"], recovery_job, row["prior_turns"])
    next_request = recovery.build_next_recovery_request(
        study,
        row,
        original_job=original_job,
        source_events=source,
        successful_exchanges=successful,
        failed_exchange=failed,
        recovery_job=recovery_job,
        recovery_exchanges=[child_reply],
        identity={"fixture": True},
        history_bound_continuation=True,
    )
    assert next_request["state"] == "held"
    assert next_request["submission_allowed"] is False
    assert next_request["request_id"] == f"eval-{row['prior_turns'] + 1}"
    assert next_request["body"]["messages"][-2] == {"role": "assistant", "content": '{"ok":true}'}
    assert len(study.next_calls) == 2  # Both are offline reconstructions; neither sends a turn.


def test_followup_attempt_two_requires_native_no_send_proof_and_keeps_parent_turn_id(monkeypatch):
    study = _Study()
    hold = _held_inventory(study)
    monkeypatch.setattr(recovery, "HOLD_ROWS_SHA256", ranked.digest(hold["rows"]))
    plan = recovery.prepare_plan(
        study,
        hold,
        verified_inventory_sha256=recovery.INVENTORY_SHA256,
        history_bound_continuation=True,
    )
    row = next(item for item in plan["rows"] if item["prior_turns"] == 1 and item["depth"] > 2)
    original_job, source, successful, failed = _request_fixture(monkeypatch, row, study, prior=1)
    monkeypatch.setattr(
        recovery_index,
        "HISTORY_REPLACEMENT_ATTEMPT2_SLOTS",
        frozenset({(row["recovery_batch_id"], row["recovery_slot"])}),
    )
    scenario = f"SalesRecovery32d{row['depth']}t{row['prior_turns']}-s{row['recovery_slot'] + 1}"
    proof = {
        "batch_id": row["recovery_batch_id"],
        "slot": row["recovery_slot"],
        "attempt": 2,
        "scenario_id": scenario,
        "prior_job_id": str(uuid4()),
        "prior_attempt": 1,
        "prior_status": "failed",
        "prior_finished_at": "2026-12-23T12:00:00+00:00",
        "prior_artifact_sha256": None,
        "no_send_verified": True,
        "prior_call_count": 0,
        "prior_dispatch_count": 0,
        "prior_receipt_count": 0,
        "amendment_sha256": recovery_index.REPLACEMENT_AMENDMENT_SHA256,
    }
    job = _recovery_job(row, str(uuid4()), attempt=2, proof=proof)
    result = recovery.build_next_recovery_request(
        study,
        row,
        original_job=original_job,
        source_events=source,
        successful_exchanges=successful,
        failed_exchange=failed,
        recovery_job=job,
        recovery_exchanges=[],
        identity={"fixture": True},
        history_bound_continuation=True,
    )
    assert result["request_id"] == f"eval-{row['prior_turns']}"
    assert ranked.digest(result["body"]) == row["request_hash"]

    job["sales_recovery_replacement"]["prior_call_count"] = 1
    with pytest.raises(ValueError, match="native no-send replacement proof"):
        recovery.build_next_recovery_request(
            study,
            row,
            original_job=original_job,
            source_events=source,
            successful_exchanges=successful,
            failed_exchange=failed,
            recovery_job=job,
            recovery_exchanges=[],
            identity={"fixture": True},
            history_bound_continuation=True,
        )


def test_followup_rejects_duplicate_generation_before_failed_checkpoint(monkeypatch):
    study = _Study()
    hold = _held_inventory(study)
    monkeypatch.setattr(recovery, "HOLD_ROWS_SHA256", ranked.digest(hold["rows"]))
    plan = recovery.prepare_plan(
        study,
        hold,
        verified_inventory_sha256=recovery.INVENTORY_SHA256,
        history_bound_continuation=True,
    )
    row = next(item for item in plan["rows"] if item["prior_turns"] == 1 and item["depth"] > 2)
    original_job, source, successful, failed = _request_fixture(monkeypatch, row, study, prior=1)
    recovery_job = _recovery_job(row, "recovery-job-duplicate")
    first = recovery.build_recovery_request(
        study,
        row,
        original_job=original_job,
        source_events=source,
        successful_exchanges=successful,
        failed_exchange=failed,
        identity={"fixture": True},
        history_bound_continuation=True,
    )
    duplicate_failed_checkpoint = _recovery_success(
        monkeypatch,
        row,
        first["body"],
        recovery_job,
        row["prior_turns"],
        generation_id=source[0][8],
        content='{"ok":false}',
    )

    with pytest.raises(ValueError, match="duplicate recovery generation"):
        recovery.build_next_recovery_request(
            study,
            row,
            original_job=original_job,
            source_events=source,
            successful_exchanges=successful,
            failed_exchange=failed,
            recovery_job=recovery_job,
            recovery_exchanges=[duplicate_failed_checkpoint],
            identity={"fixture": True},
            history_bound_continuation=True,
        )


def test_followup_accepts_exact_terminal_recovery_exchange(monkeypatch):
    study = _Study()
    hold = _held_inventory(study)
    monkeypatch.setattr(recovery, "HOLD_ROWS_SHA256", ranked.digest(hold["rows"]))
    plan = recovery.prepare_plan(
        study,
        hold,
        verified_inventory_sha256=recovery.INVENTORY_SHA256,
        history_bound_continuation=True,
    )
    row = next(item for item in plan["rows"] if item["prior_turns"] == 0 and item["depth"] == 1)
    original_job, source, successful, failed = _request_fixture(monkeypatch, row, study)
    recovery_job = _recovery_job(row, "recovery-job-terminal-success")
    first = recovery.build_recovery_request(
        study,
        row,
        original_job=original_job,
        source_events=source,
        successful_exchanges=successful,
        failed_exchange=failed,
        identity={"fixture": True},
        history_bound_continuation=True,
    )
    terminal = _recovery_success(monkeypatch, row, first["body"], recovery_job, 0)

    result = recovery.build_next_recovery_request(
        study,
        row,
        original_job=original_job,
        source_events=source,
        successful_exchanges=successful,
        failed_exchange=failed,
        recovery_job=recovery_job,
        recovery_exchanges=[terminal],
        identity={"fixture": True},
        history_bound_continuation=True,
    )
    assert result["state"] == "finished"
    assert result["final_checkpoint_passed"] is True


def test_followup_rejects_exchange_after_failed_checkpoint_and_after_terminal(monkeypatch):
    study = _Study()
    hold = _held_inventory(study)
    monkeypatch.setattr(recovery, "HOLD_ROWS_SHA256", ranked.digest(hold["rows"]))
    plan = recovery.prepare_plan(
        study,
        hold,
        verified_inventory_sha256=recovery.INVENTORY_SHA256,
        history_bound_continuation=True,
    )
    row = next(item for item in plan["rows"] if item["prior_turns"] == 1 and item["depth"] > 2)
    original_job, source, successful, failed = _request_fixture(monkeypatch, row, study, prior=1)
    recovery_job = _recovery_job(row, "recovery-job-extra")
    first = recovery.build_recovery_request(
        study,
        row,
        original_job=original_job,
        source_events=source,
        successful_exchanges=successful,
        failed_exchange=failed,
        identity={"fixture": True},
        history_bound_continuation=True,
    )
    failed_checkpoint = _recovery_success(
        monkeypatch,
        row,
        first["body"],
        recovery_job,
        row["prior_turns"],
        content='{"ok":false}',
    )

    with pytest.raises(ValueError, match="exchange after failed recovery checkpoint"):
        recovery.build_next_recovery_request(
            study,
            row,
            original_job=original_job,
            source_events=source,
            successful_exchanges=successful,
            failed_exchange=failed,
            recovery_job=recovery_job,
            recovery_exchanges=[failed_checkpoint, {"generation_id": "later-generation"}],
            identity={"fixture": True},
            history_bound_continuation=True,
        )

    opening = next(item for item in plan["rows"] if item["prior_turns"] == 0 and item["depth"] == 2)
    parent_job, parent_source, parent_successful, parent_failed = _request_fixture(monkeypatch, opening, study)
    opening_job = _recovery_job(opening, "recovery-job-terminal")
    with pytest.raises(ValueError, match="extra recovery turn"):
        recovery.build_next_recovery_request(
            study,
            opening,
            original_job=parent_job,
            source_events=parent_source,
            successful_exchanges=parent_successful,
            failed_exchange=parent_failed,
            recovery_job=opening_job,
            recovery_exchanges=[
                {"generation_id": "terminal-generation"},
                {"generation_id": "unreachable-generation"},
                {"generation_id": "extra-generation"},
            ],
            identity={"fixture": True},
            history_bound_continuation=True,
        )


def test_native_ids_do_not_move_when_an_opening_is_already_issued(monkeypatch):
    from lab_arena.collection_scorecard import load_for

    study = _Study()
    hold = _held_inventory(study)
    monkeypatch.setattr(recovery, "HOLD_ROWS_SHA256", ranked.digest(hold["rows"]))
    options = dict(verified_inventory_sha256=recovery.INVENTORY_SHA256, history_bound_continuation=True)
    full = recovery.prepare_plan(study, hold, **options)
    old = next(r["parent_assignment"] for r in full["rows"] if r["opening"])
    tail = recovery.prepare_plan(study, hold, prior_recoveries=[old], **options)
    assert tail["manifests"] == full["manifests"]
    assert tail["rows"] == [r for r in full["rows"] if r["parent_assignment"] != old]
    offers = {"pool-" + ranked.digest(m): m for m in full["manifests"]}
    for row in full["rows"]:
        bid = row["recovery_batch_id"]
        raw = offers[bid]
        spec = load_for(raw, raw, bid)
        case, arm, repeat = spec.slots[row["recovery_slot"]]
        assert case["assignment"] == row["recovery_assignment"]
        assert repeat == 1 and arm["budget_microusd"] == sum(row["provider_caps"])


def test_native_offers_and_links_exclude_history_bound_parents(monkeypatch):
    study = _Study()
    hold = _held_inventory(study)
    monkeypatch.setattr(recovery, "HOLD_ROWS_SHA256", ranked.digest(hold["rows"]))
    plan = recovery.prepare_plan(study, hold, verified_inventory_sha256=recovery.INVENTORY_SHA256)

    offers = recovery.held_offers(plan, reviewed_plan_sha256=plan["plan_sha256"])
    canaries = recovery.opening_slots(plan, reviewed_plan_sha256=plan["plan_sha256"])
    links = recovery.native_links(plan, reviewed_plan_sha256=plan["plan_sha256"])
    assert sum(len(spec.slots) for spec in offers) == 27
    assert len(links) == 27
    assert all(spec.raw["status"] == "held" and not spec.raw["submission_allowed"] for spec in offers)
    assert all(spec.raw["first_turn"] == 0 for spec in offers)
    assert sum(
        case["opening"] is True for spec in offers for case in spec.raw["cases"]
    ) == 6
    assert sum(len(slots) for slots in canaries.values()) == 6
    assert len({link["parent_assignment_id"] for link in links}) == 27
    assert all(link["parent_attempt"] == 1 for link in links)
    assert {link["first_recovery_turn"] for link in links} == {0}
    assert {item["parent_assignment"] for item in plan["withheld"]} == {
        row["assignment"] for row in _held_inventory(study)["rows"] if row["prior_turns"] > 0
    }
    with pytest.raises(ValueError, match="review hash differs"):
        recovery.held_offers(plan, reviewed_plan_sha256="0" * 64)

    full = recovery.prepare_plan(
        study,
        hold,
        verified_inventory_sha256=recovery.INVENTORY_SHA256,
        history_bound_continuation=True,
    )
    full_offers = recovery.held_offers(full, reviewed_plan_sha256=full["plan_sha256"])
    assert sum(len(spec.slots) for spec in full_offers) == 27
    full_links = recovery.native_links(full, reviewed_plan_sha256=full["plan_sha256"])
    assert len(full_links) == 32
    assert sum(link["first_recovery_turn"] == 0 for link in full_links) == 27
    assert sum(link["first_recovery_turn"] > 0 for link in full_links) == 5


def test_settled_recovery_next_binds_plan_parent_child_and_route(monkeypatch):
    study = _Study()
    hold = _held_inventory(study)
    monkeypatch.setattr(recovery, "HOLD_ROWS_SHA256", ranked.digest(hold["rows"]))
    plan = recovery.prepare_plan(study, hold, verified_inventory_sha256=recovery.INVENTORY_SHA256)
    row = next(item for item in plan["rows"] if item["prior_turns"] == 0 and item["depth"] == 2)
    original_job, source, successful, failed = _request_fixture(monkeypatch, row, study)
    _rebind_plan(plan, row)
    reviewed_hash = plan["plan_sha256"]
    offers = recovery.held_offers(plan, reviewed_plan_sha256=reviewed_hash)
    spec = next(item for item in offers if item.batch_id == row["recovery_batch_id"])
    link = next(item for item in recovery.native_links(plan, reviewed_plan_sha256=reviewed_hash)
                if item["parent_assignment_id"] == row["parent_assignment"])
    child_job = _child_job(row, spec)
    context = {
        "original_job": original_job,
        "source_events": source,
        "successful_exchanges": successful,
        "failed_exchange": failed,
    }
    empty_usage = {"settled_microusd": 0, "reserved_or_uncertain_microusd": 0,
                   "inflight_calls": 0, "providers": {}}
    first = recovery.settled_next(
        study,
        plan,
        row,
        reviewed_plan_sha256=reviewed_hash,
        spec=spec,
        job=child_job,
        link=link,
        parent_context=context,
        recovery_exchanges=[],
        identity={"fixture": True},
        usage=empty_usage,
    )
    assert first["request_id"] == "eval-0"
    assert ranked.digest(first["body"]) == row["request_hash"]

    child_reply = _recovery_success(monkeypatch, row, first["body"], child_job, 0)
    usage = {"settled_microusd": 1, "reserved_or_uncertain_microusd": 0,
             "inflight_calls": 0, "providers": {"openrouter": {"used": 1, "inflight": 0}}}
    next_step = recovery.settled_next(
        study,
        plan,
        row,
        reviewed_plan_sha256=reviewed_hash,
        spec=spec,
        job=child_job,
        link=link,
        parent_context=context,
        recovery_exchanges=[child_reply],
        identity={"fixture": True},
        usage=usage,
    )
    assert next_step["request_id"] == "eval-1"
    assert next_step["body"]["messages"][-2]["role"] == "assistant"

    verified = recovery.trust.verify_signed

    def wrong_route(identity, receipt):
        doc = verified(identity, receipt)
        if receipt.get("token") == "recovery-0":
            doc = {**doc, "inference_liability": {"max_charge_microusd": 1000, "provider_route": "wrong/zdr"}}
        return doc

    monkeypatch.setattr(recovery.trust, "verify_signed", wrong_route)
    with pytest.raises(ValueError, match="signed recovery receipt route differs"):
        recovery.next_body(
            study,
            plan,
            row,
            reviewed_plan_sha256=reviewed_hash,
            spec=spec,
            job=child_job,
            link=link,
            parent_context=context,
            recovery_exchanges=[child_reply],
            identity={"fixture": True},
        )

    wrong_link = {**link, "parent_request_hash": "0" * 64}
    with pytest.raises(ValueError, match="exact failed parent"):
        recovery.next_body(
            study,
            plan,
            row,
            reviewed_plan_sha256=reviewed_hash,
            spec=spec,
            job=child_job,
            link=wrong_link,
            parent_context=context,
            recovery_exchanges=[],
            identity={"fixture": True},
        )


def test_worker_collects_one_linked_child_chain_without_replaying_parent_turns(monkeypatch):
    from types import SimpleNamespace
    from lab_arena import collection_sales_worker as worker

    study = _Study()
    hold = _held_inventory(study)
    monkeypatch.setattr(recovery, "HOLD_ROWS_SHA256", ranked.digest(hold["rows"]))
    plan = recovery.prepare_plan(study, hold, verified_inventory_sha256=recovery.INVENTORY_SHA256)
    row = next(item for item in plan["rows"] if item["prior_turns"] == 0 and item["depth"] == 2)
    original_job, source, successful, failed = _request_fixture(monkeypatch, row, study)
    _rebind_plan(plan, row)
    reviewed_hash = plan["plan_sha256"]
    offers = recovery.held_offers(plan, reviewed_plan_sha256=reviewed_hash)
    spec = next(item for item in offers if item.batch_id == row["recovery_batch_id"])
    child_job = _child_job(row, spec)
    link = next(item for item in recovery.native_links(plan, reviewed_plan_sha256=reviewed_hash)
                if item["parent_assignment_id"] == row["parent_assignment"])
    parent_context = {
        "original_job": original_job,
        "source_events": source,
        "successful_exchanges": successful,
        "failed_exchange": failed,
    }
    docs = {}
    parent_docs = {
        failed["vault_receipt"]["token"]: {
            "schema": RECEIPT_SCHEMA,
            "provider": "openrouter",
            "method": "POST",
            "outcome": "response",
            "response_status": recovery.FAILURE_STATUS[row["model"]],
            "standing_job": original_job["job_id"],
            "miner_hotkey": original_job["miner_hotkey"],
            "standing_request": failed["id"],
            "request_sha256": failed["request_sha256"],
            "response_sha256": failed["response_sha256"],
            "generation_id": failed["generation_id"],
            "inference_liability": {
                "max_charge_microusd": 1000,
                "provider_route": row["route"],
            },
        }
    }

    class _Saved:
        def __init__(self, *args):
            pass

        def save(self, *args, **kwargs):
            return {"sha256": "a" * 64}

    class _Adapter:
        def __init__(self):
            self.job = child_job
            self.routes = spec.routes
            self.versions = {row["model"]: row["revision"]}
            self.objects = object()
            self.pricing = {"models": {}}
            self.record_exchange = None
            self.count = 0

        def usage(self):
            return {
                "settled_microusd": self.count,
                "reserved_or_uncertain_microusd": 0,
                "inflight_calls": 0,
                "providers": ({"openrouter": {"used": self.count, "inflight": 0}} if self.count else {}),
            }

        def _call(self, request_id, provider, url, wire, reserve, *, model, timeout):
            body = recovery.sales._parse(wire.decode("utf-8"))
            generation = f"child-generation-{self.count}"
            reply = {
                "id": generation,
                "model": model,
                "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": '{"ok":true}'}}],
            }
            raw = ranked.wire_bytes(reply)
            receipt = {"token": f"child-{self.count}"}
            event_doc = {
                "schema": RECEIPT_SCHEMA,
                "provider": "openrouter",
                "method": "POST",
                "outcome": "response",
                "response_status": 200,
                "standing_job": child_job["job_id"],
                "miner_hotkey": child_job["miner_hotkey"],
                "standing_request": request_id,
                "request_sha256": sha256(wire).hexdigest(),
                "response_sha256": sha256(raw).hexdigest(),
                "generation_id": generation,
                "inference_liability": {
                    "max_charge_microusd": reserve,
                    "provider_route": row["route"],
                },
                **recovery.sales.vault._evaluation_response_binding(body["messages"], raw),
            }
            docs[receipt["token"]] = event_doc
            if self.record_exchange:
                self.record_exchange(
                    request_id,
                    sha256(wire).hexdigest(),
                    sha256(raw).hexdigest(),
                    200,
                    1,
                    generation,
                    wire,
                    raw,
                    vault_receipt=receipt,
                )
            self.count += 1
            return reply

    def verify(identity, receipt):
        if receipt and receipt.get("token") in docs:
            return docs[receipt["token"]]
        if receipt and receipt.get("token") in parent_docs:
            return parent_docs[receipt["token"]]
        raise ValueError("unknown test receipt")

    monkeypatch.setattr(recovery.trust, "verify_signed", verify)
    monkeypatch.setattr(worker, "WorkflowJournal", _Saved)
    monkeypatch.setattr(worker.broker, "max_openrouter_cost_microusd", lambda *args, **kwargs: 1)
    result = worker.collect_recovery(
        spec,
        study,
        plan,
        _Adapter(),
        lambda _: SimpleNamespace(coldkey=child_job["owner_coldkey"]),
        lambda: {"fixture": True},
        reviewed_plan_sha256=reviewed_hash,
        parent_context_lookup=lambda _: parent_context,
        recovery_link_lookup=lambda _: link,
    )
    assert result["state"] == "finished"
    assert len(result["exchanges"]) == 2
    assert [event["id"] for event in result["exchanges"]] == ["eval-0", "eval-1"]
    assert [event["generation_id"] for event in result["exchanges"]] == [
        "child-generation-0", "child-generation-1"
    ]
