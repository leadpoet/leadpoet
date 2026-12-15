"""Read failed evaluation costs from the same receipts used by the experiment exporter."""
from lab_arena.collection_intake import register_signatures


def evaluation_jobs(database, batch):
    """Keep the frozen jobs and read current charges only for already terminal failures."""
    register_signatures()
    params = {"p_batch": batch}
    jobs = database.rpc("collection_batch_jobs_v1", params)
    failed = [job for job in jobs if job["status"] in ("failed", "rejected")]
    if not failed:
        return jobs

    # New claims or completions between the reads do not belong to this report.
    rows = database.rpc("collection_experiment_costs_v1", params)
    by_job = {row["job_id"]: row for row in rows}
    if len(by_job) != len(rows):
        raise ValueError("duplicate evaluation cost")
    for job in failed:
        row = by_job.get(job["job_id"])
        if (row is None or job["batch_id"] != batch
                or any(row[k] != job[k] for k in ("batch_id", "slot", "attempt", "model", "scenario_id",
                                                   "harness_commit", "status", "artifact_sha256", "budget_microusd",
                                                   "miner_hotkey"))):
            raise ValueError("evaluation cost differs from failed job")
        cost, pending = row["miner_cost_microusd"], row["unresolved"]
        if type(cost) is not int or cost < 0 or type(pending) is not int or pending < 0:
            raise ValueError("invalid evaluation cost")
        job["miner_cost_microusd"] = cost
        job["unresolved"] = pending
    return jobs


def failed_summary(failures):
    """A settled subtotal can coexist with other calls awaiting their final receipts."""
    incomplete = sum(job.get("unresolved") != 0 for job in failures)
    settled = sum(job.get("miner_cost_microusd", 0) for job in failures)
    return {"failed": len(failures), "failed_billing_incomplete": incomplete,
            "failed_settled_microusd": None if incomplete and not settled else settled}
