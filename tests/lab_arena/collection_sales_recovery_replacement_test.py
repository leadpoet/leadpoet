from __future__ import annotations

import copy

import pytest

from lab_arena import collection_sales_recovery as recovery
from lab_arena import collection_sales_recovery_index as index


TARGETS = index.HISTORY_REPLACEMENT_ATTEMPT2_SLOTS
FIFTH = next(iter(index.HISTORY_ATTEMPT1_ONLY_SLOTS))


def _row(batch, slot):
    depth, prior = {
        ("pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54", 0): (2, 1),
        ("pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54", 1): (2, 1),
        ("pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54", 2): (2, 1),
        ("pool-1d1de44dd079e6397bfc8904dd1bb338ff9fb4fe73692e0f0b4498e92ee6042b", 0): (4, 1),
        ("pool-b68b33c35acf5ef4be1849ae9b34232b380c36e82e9ae3ebcae0cb6748d96210", 0): (4, 3),
    }[(batch, slot)]
    return {
        "recovery_batch_id": batch,
        "recovery_slot": slot,
        "recovery_assignment": "sales-recovery-" + f"{slot + 1:064x}",
        "parent_batch": "pool-" + "d" * 64,
        "parent_slot": slot,
        "parent_job": "00000000-0000-0000-0000-000000000003",
        "parent_assignment": f"{slot + 1:064x}",
        "parent_attempt": 1,
        "source_digest": "e" * 64,
        "request_hash": "f" * 64,
        "prior_turns": prior,
        "depth": depth,
        "model": recovery.PRIOR_MODEL,
    }


def _replacement(row, *, count=0):
    return {
        "batch_id": row["recovery_batch_id"],
        "slot": row["recovery_slot"],
        "attempt": 2,
        "scenario_id": f"SalesRecovery32d{row['depth']}t{row['prior_turns']}-s{row['recovery_slot'] + 1}",
        "prior_job_id": "00000000-0000-0000-0000-000000000001",
        "prior_attempt": 1,
        "prior_status": "failed",
        "prior_finished_at": "2026-12-23T12:00:00+00:00",
        "prior_artifact_sha256": None,
        "no_send_verified": True,
        "prior_call_count": count,
        "prior_dispatch_count": 0,
        "prior_receipt_count": 0,
        "amendment_sha256": index.REPLACEMENT_AMENDMENT_SHA256,
    }


def _job(row, attempt, proof=None):
    return {
        "job_id": "00000000-0000-0000-0000-000000000002",
        "batch_id": row["recovery_batch_id"],
        "slot": row["recovery_slot"],
        "scenario_id": f"SalesRecovery32d{row['depth']}t{row['prior_turns']}-s{row['recovery_slot'] + 1}",
        "attempt": attempt,
        "sales_recovery_replacement": proof,
    }


@pytest.mark.parametrize("batch,slot", sorted(TARGETS))
def test_only_exact_four_slots_accept_attempt_two_with_zero_send_proof(batch, slot):
    row = _row(batch, slot)
    recovery._check_replacement_claim(
        row, _job(row, 2, _replacement(row)), history_bound_continuation=True, new_claim=True
    )


@pytest.mark.parametrize("batch,slot", sorted(TARGETS))
def test_new_claim_rejects_attempt_one_but_offline_history_read_allows_it(batch, slot):
    row = _row(batch, slot)
    job = _job(row, 1)
    with pytest.raises(ValueError, match="attempt 1 is closed"):
        recovery._check_replacement_claim(row, job, history_bound_continuation=True, new_claim=True)
    recovery._check_replacement_claim(row, job, history_bound_continuation=True, new_claim=False)


def test_fifth_history_slot_stays_attempt_one_only():
    row = _row(*FIFTH)
    recovery._check_replacement_claim(row, _job(row, 1), history_bound_continuation=True, new_claim=True)
    with pytest.raises(ValueError, match="outside the reviewed no-send replacement slots"):
        recovery._check_replacement_claim(
            row, _job(row, 2, _replacement(row)), history_bound_continuation=True, new_claim=True
        )


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p.pop("prior_job_id"),
        lambda p: p.update(extra="unreviewed"),
        lambda p: p.update(batch_id="pool-" + "0" * 64),
        lambda p: p.update(slot=True),
        lambda p: p.update(attempt=True),
        lambda p: p.update(scenario_id="wrong"),
        lambda p: p.update(prior_job_id="not-a-uuid"),
        lambda p: p.update(prior_job_id="00000000-0000-0000-0000-000000000003"),
        lambda p: p.update(prior_status="running"),
        lambda p: p.update(prior_finished_at="not-a-time"),
        lambda p: p.update(prior_artifact_sha256="a" * 64),
        lambda p: p.update(no_send_verified=False),
        lambda p: p.update(amendment_sha256="0" * 64),
        lambda p: p.update(prior_call_count=1),
        lambda p: p.update(prior_dispatch_count=1),
        lambda p: p.update(prior_receipt_count=1),
    ],
)
def test_attempt_two_fails_closed_for_changed_no_send_proof(mutate):
    batch, slot = sorted(TARGETS)[0]
    row = _row(batch, slot)
    proof = _replacement(row)
    mutate(proof)
    with pytest.raises(ValueError, match="native no-send replacement proof"):
        recovery._check_replacement_claim(
            row, _job(row, 2, proof), history_bound_continuation=True, new_claim=True
        )


def test_missing_proof_or_boolean_attempt_fails_closed():
    batch, slot = sorted(TARGETS)[0]
    row = _row(batch, slot)
    with pytest.raises(ValueError, match="native no-send replacement proof"):
        recovery._check_replacement_claim(
            row, _job(row, 2), history_bound_continuation=True, new_claim=True
        )
    with pytest.raises(ValueError, match="attempt must be an integer"):
        recovery._check_replacement_claim(
            row, _job(row, True), history_bound_continuation=True, new_claim=True
        )

    batch, slot = next(item for item in sorted(TARGETS) if item[1] == 1)
    row = _row(batch, slot)
    job = _job(row, 1)
    job["slot"] = True
    with pytest.raises(ValueError, match="slot must be an exact integer"):
        recovery._check_replacement_claim(row, job, history_bound_continuation=True, new_claim=True)
