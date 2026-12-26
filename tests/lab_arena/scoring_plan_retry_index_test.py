"""Regression tests for attempts used when a stage closes after a worker failure."""

from lab_arena import scoring


def _failed(submission, attempt, cause, stage=1):
    return dict(stage=stage, submission_id=submission, icp_position=0,
                attempt=attempt, status="failed", terminal_cause=cause)


def _plan(runs):
    return scoring.build_scoring_plan(round_id="arena-2026-09-02", stage=1, runs=runs)


def test_retry_fallback_preserves_confirmed_cause_order_and_assignment_scope():
    runs = [
        _failed("b", 2, "worker_lost"),
        _failed("a", 3, "provider_error"),
        _failed("a", 2, "invalid_output"),
        _failed("a", 2, "model_timeout"),
        _failed("a", 1, "model_error"),
        _failed("b", 1, "lease_expired"),
    ]
    plan = _plan(runs)
    assert plan["zero_rows"] == [{"submission_id": "a", "icp_position": 0, "cause": "invalid_output"}]
    assert plan["incomplete_rows"] == [{"submission_id": "b", "icp_position": 0, "cause": "worker_lost"}]


def test_many_failed_assignments_use_a_bounded_number_of_attempt_scans():
    class Attempts(list):
        scans = 0

        def __iter__(self):
            self.scans += 1
            return super().__iter__()

    runs = Attempts(_failed(f"miner-{i}", attempt, cause)
                    for i in range(100)
                    for attempt, cause in [(1, "worker_lost"), (2, "provider_error")])
    plan = _plan(runs)
    assert len(plan["incomplete_rows"]) == 100
    assert runs.scans <= 2
