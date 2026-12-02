"""A terminal native task failure and an agent that never answers have different funding statements."""

import pytest
from psycopg2.extras import Json

from lab_arena import collection_experiment as experiment
from lab_arena.collection_intake import IntakeError, _validate_quality
from tests.lab_arena.collection_pool_worker_test import pool_fixture, pool_raw, scripts_for, simulation
from tests.lab_arena.collection_provider_credit_pg_test import proof, register
from tests.lab_arena.collection_single_cap_claim_pg_test import acquire, current, db, pool
from tests.lab_arena.collection_standing_pool_pg_test import digest


def test_step_limit_and_terminal_task_failure_keep_distinct_payment_reasons(pool_fixture):
    env = pool_fixture
    raw = pool_raw("P9", repeats=2)
    raw["arms"][0]["max_steps"] = 32
    env.assignment_rate = 15000
    complete, terminal_failure = scripts_for(env, "P9")
    spec = simulation(env, raw, [[complete[0]] * 32, terminal_failure])
    exhausted, graded = env.jobs

    assert exhausted["status"] == "rejected"
    assert exhausted["quality"] == {"training_status": "incomplete", "completion_reason": "step_limit"}
    assert exhausted["price_microusd"] == 0 and env.run_costs[exhausted["job_id"]] == 32
    assert graded["status"] == "accepted"
    assert graded["quality"]["training_status"] == "code_rejected"
    assert graded["price_microusd"] == 15 * env.run_costs[graded["job_id"]]

    # Replay the retained original artifacts under both statement versions.
    for historical in (False, True):
        job = dict(exhausted, quality={"training_status": "code_rejected"}) if historical else exhausted
        _, proof = experiment.pool_verified_result(env.objects, job, spec)
        assert proof["complete_verified"] is False and proof["earned_target_microusd"] == 0


def test_only_bounded_reasons_can_be_written_for_unverified_work():
    reason = {"training_status": "incomplete", "completion_reason": "step_limit"}
    _validate_quality(reason, status="rejected")
    _validate_quality(dict(reason, completion_reason="research_evidence_unverified"), status="failed")
    for status, value in (
        ("accepted", reason),
        ("failed", reason),
        ("rejected", dict(reason, completion_reason="provider supplied prose")),
        ("rejected", dict(reason, completion_reason=[])),
        ("rejected", dict(reason, payment_rule="verified_actual_cost_v1")),
        ("rejected", {"training_status": "incomplete"}),
    ):
        with pytest.raises(IntakeError):
            _validate_quality(value, status=status)


def test_settled_calls_statement_and_epoch_follow_verified_completion(current):
    p = current
    grant = register(p, 1, 1, 100_000, proof("verified", 100_000))
    for finish, status, quality in (
        ("exhausted", "rejected", {"training_status": "incomplete", "completion_reason": "step_limit"}),
        ("graded", "accepted", {"training_status": "code_rejected", "payment_rule": "verified_actual_cost_v1"}),
    ):
        token = "sha256:" + digest(finish)
        job = acquire(p, finish, token=token, cost=4000)
        request = "generate-1"
        assert p.reserve(job, token, request, 3800) == "reserved"
        assert p.record(job, token, request, 3739, "gen-" + finish)["status"] == "recorded"
        assert p.rpc("finish", job["job_id"], token, status, Json(quality),
                     "sha256:" + digest("manifest"), 201)["status"] == status
        statement = p.rpc("statement", grant[1], "live")
        saved = next(row for row in statement["jobs"] if row["job_id"] == job["job_id"])
        assert (saved["quality"], saved["price_microusd"]) == (quality, 5609 if status == "accepted" else 0)
    assert p.rpc("reward_quotes", 202)["quotes_microusd"] == {grant[1]: 5609}

