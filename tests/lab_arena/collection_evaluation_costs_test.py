"""Check the operator's actual report output with late and missing evaluation receipts."""
import json
from types import SimpleNamespace

import pytest

from lab_arena import collection_email_rl as email, collection_gtm_workflows as gtm
from lab_arena import collection_p_panel_spec as panel, collection_p_panel_worker as worker
from lab_arena import p_panel_cases, ranked_campaign
from scripts import collection_email_rl, collection_gtm_workflows, collection_p_panel, run_locked_collection


def failed(spec, source, budget, slot=0):
    case, arm, _ = spec.slots[slot]
    return dict(job_id=f"job-{slot}", batch_id=spec.batch_id, mode="live", status="failed",
                scenario_id=case["scenario_id"], slot=slot, attempt=1, model=arm["model"],
                budget_microusd=budget, harness_commit=source, miner_hotkey="miner", artifact_sha256=None)


def install(monkeypatch, job, bills):
    def rpc(name, args):
        assert args == {"p_batch": job["batch_id"]}
        if name == "collection_batch_jobs_v1":
            return [job.copy()]
        assert name == "collection_experiment_costs_v1"
        return bills

    monkeypatch.setattr(run_locked_collection, "evidence_stores", lambda: (SimpleNamespace(rpc=rpc), None))


def test_workflow_report_separates_failed_spend_from_verified_grades(monkeypatch, capsys):
    job = failed(gtm.load(gtm.manifest()), gtm.SOURCE, ranked_campaign.GTM_WORKFLOW_CAP_MICROUSD)
    bill = dict(job, miner_cost_microusd=0, unresolved=1)
    install(monkeypatch, job, [bill])
    for cost, pending in [(0, 1), (23, 0), (0, 0)]:
        bill.update(miner_cost_microusd=cost, unresolved=pending)
        assert collection_gtm_workflows.cli(["report", "--blind-drafts"]) == 0
        result = json.loads(capsys.readouterr().out)
        arm = result["models"][job["model"]]
        assert arm["failed"] == 1 and arm["verified"] == arm["passed"] == arm["verified_call_cost_microusd"] == 0
        assert arm["failed_settled_microusd"] == (None if pending else cost)
        assert arm["failed_billing_incomplete"] == pending
        assert arm["total_microusd_per_passed"] is None and result["blind_draft_pairs"] == []


def test_price_check_keeps_unresolved_distinct_from_free(monkeypatch, capsys, tmp_path):
    spec = panel.load(panel.plan("price_check")[0])
    model = spec.slots[0][1]["model"]
    job = failed(spec, p_panel_cases.HARNESS_COMMIT, panel.slot_cap("price_check", 0, model))
    bill = dict(job, miner_cost_microusd=0, unresolved=1)
    install(monkeypatch, job, [bill])
    monkeypatch.setattr(worker, "installed_root", lambda *_: tmp_path)
    for cost, pending in [(0, 1), (14, 1), (38, 0), (0, 0)]:
        path = tmp_path / f"panel-{cost}-{pending}.json"
        bill.update(miner_cost_microusd=cost, unresolved=pending)
        assert collection_p_panel.cli(["report", "--stage", "price_check", "--experiment-inputs", str(tmp_path),
                                       "--out", str(path)]) == 0
        arm = json.loads(capsys.readouterr().out)["arms"][model]
        row = json.loads(path.read_text())["rows"][0]
        assert row["status"] == "failed" and row["score"] is row["passed"] is None
        assert arm["settled_microusd"] == row["settled_microusd"] == (None if pending and not cost else cost)
        assert arm["incomplete_bills"] == pending
        assert not {"score", "passed", "hard_fail", "verdict"} & arm.keys()


def test_email_attempt_uses_receipt_reconciled_after_lease_closed(monkeypatch, tmp_path):
    spec = email.load(email.manifest("kimi"))
    job = failed(spec, email.SOURCE, email.CAP_MICROUSD)
    bill = dict(job, miner_cost_microusd=0, unresolved=1)
    install(monkeypatch, job, [bill])
    for cost, pending in [(0, 1), (12, 0)]:
        path = tmp_path / f"attempts-{pending}.jsonl"
        bill.update(miner_cost_microusd=cost, unresolved=pending)
        assert collection_email_rl.cli(["attempts", "--roster", "kimi", "--out", str(path)]) == 0
        row = json.loads(path.read_text())
        assert row["status"] == "failed" and row["training_ok"] is False
        assert row["billing_complete"] is (not pending)
        assert row.get("microusd") == (None if pending else cost)
        assert "response" not in row and "draft" not in row


@pytest.mark.parametrize("change", ["duplicate", "missing", "model", "slot", "artifact", "amount", "pending"])
def test_cost_must_belong_to_the_reported_attempt(monkeypatch, change):
    job = failed(gtm.load(gtm.manifest()), gtm.SOURCE, ranked_campaign.GTM_WORKFLOW_CAP_MICROUSD)
    bill = dict(job, miner_cost_microusd=12, unresolved=0)
    bills = [bill]
    if change == "duplicate":
        bills.append(bill)
    elif change == "missing":
        bills.clear()
    else:
        bill.update({"model": {"model": "different"}, "slot": {"slot": 1}, "artifact": {"artifact_sha256": "other"},
                     "amount": {"miner_cost_microusd": True}, "pending": {"unresolved": -1}}[change])
    install(monkeypatch, job, bills)
    with pytest.raises(ValueError, match="evaluation cost"):
        collection_gtm_workflows.cli(["report"])


def test_price_check_never_counts_quoted_exchanges_as_settlement(tmp_path):
    from lab_arena.collection_workflow import store_artifact
    from lab_arena.service import LocalObjectStore

    spec = panel.load(panel.plan("price_check")[0])
    model = spec.slots[0][1]["model"]
    job = failed(spec, p_panel_cases.HARNESS_COMMIT, panel.slot_cap("price_check", 0, model))
    objects = LocalObjectStore(tmp_path)
    ref = store_artifact(objects, spec.batch_id, job["job_id"], worker.INTERRUPTION_KIND,
                         {"slot": 0, "grade": None, "usage": None, "exchanges": [{"cost_microusd": 14}]})
    job["artifact_sha256"] = ref["sha256"]
    row = worker.report_jobs(tmp_path, [job], objects, "price_check")["rows"][0]
    assert row["settled_microusd"] is None and row["billing_complete"] is False
    job.update(miner_cost_microusd=9, unresolved=0)
    row = worker.report_jobs(tmp_path, [job], objects, "price_check")["rows"][0]
    assert row["settled_microusd"] == 9 and row["billing_complete"] is True
    assert row["status"] == "failed" and row["score"] is None


@pytest.mark.parametrize("providers", [
    {"deepline": {"used": 1, "inflight": 0}},
    {"openrouter": {"used": True, "inflight": 0}},
    {"openrouter": {"used": 1, "inflight": 1}},
])
def test_offline_price_check_rejects_contradictory_provider_usage(tmp_path, providers):
    from lab_arena.collection_workflow import store_artifact
    from lab_arena.service import LocalObjectStore

    objects = LocalObjectStore(tmp_path)
    usage = {"settled_microusd": 9, "inflight_calls": 0, "reserved_or_uncertain_microusd": 0, "providers": providers}
    ref = store_artifact(objects, "batch", "job", worker.INTERRUPTION_KIND, {"slot": 0, "usage": usage})
    job = {"slot": 0, "artifact_sha256": ref["sha256"], "job_id": "job"}
    with pytest.raises(ValueError, match="invalid recorded bill"):
        worker._failed_bill(objects, "batch", job)


@pytest.mark.parametrize("roster", ["open27b", "submit_checks", "qwen_submit_checks"])
def test_ranked_report_keeps_failed_spend_with_its_own_arm(roster, monkeypatch, capsys, tmp_path):
    from lab_arena import collection_ranked_spec as ranked, collection_ranked_worker, ranked_cases
    from scripts import collection_ranked_prospecting

    spec = ranked.load(ranked.plan(**{roster: True})[0])
    arm = spec.slots[1][1]
    job = failed(spec, ranked_cases.HARNESS_COMMIT, arm["budget_microusd"], slot=1)
    bill = dict(job, miner_cost_microusd=0, unresolved=1)
    install(monkeypatch, job, [bill])
    monkeypatch.setattr(collection_ranked_worker, "installed_harness", lambda _: None)
    for cost, pending in [(0, 1), (13, 1), (21, 0)]:
        bill.update(miner_cost_microusd=cost, unresolved=pending)
        assert collection_ranked_prospecting.cli([
            "report", "--experiment-inputs", str(tmp_path), "--" + roster.replace("_", "-")
        ]) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["matched_cases_verified"] == 0
        assert report["both_canary_submissions_and_bills_verified"] is False
        rows = report["models"] if roster == "open27b" else report["arms"]
        row = rows[arm.get("arm", arm["model"])]
        assert row["outcomes"] == {"failed": 1} and row["failed"] == 1
        assert row["failed_settled_microusd"] == (cost or None)
        assert row["failed_billing_incomplete"] == pending
        assert row["settled_microusd_on_verified"] == row["finished_verified"] == row["lead_slots_graded"] == 0
        assert sum(r["failed"] for r in rows.values()) == 1
        assert sum(r["failed_settled_microusd"] or 0 for r in rows.values()) == cost
