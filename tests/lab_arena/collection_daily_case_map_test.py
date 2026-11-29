from scripts import collection_daily_case_map as report
from tests.lab_arena.sales_training_freeze_test import row
from scripts.freeze_sales_sandbox import FAR


def test_paid_status_is_not_a_task_verdict_and_diagnostics_stay_visible(monkeypatch):
    rows = [row(str(i), FAR, i, i != 2) for i in range(1, 5)]
    rows[2]["verified_complete"] = False
    rows[3]["training_exclusion"] = "historical_fault"
    monkeypatch.setattr(report, "packs", lambda *_: ((r, None, "hash") for r in rows))
    result = report.released_counts(None, "hash")
    k = ("P9", "base", "C1", rows[0]["scenario_id"], FAR)
    assert result[k] == {"pass": 1, "fail": 1, "incomplete": 1, "excluded": 1}


def test_unreleased_work_uses_frozen_snapshot_membership(tmp_path, monkeypatch):
    from collections import Counter, defaultdict
    import json

    batch = "pool-" + "b" * 64
    case = "P9-s10000001"
    groups = {
        "members": {"paid": {}, "reserved": {}, "held": {}},
        "released": ["paid"],
        "held": {"held": "quarantine"},
    }
    monkeypatch.setattr(
        report, "read_export_index", lambda *_: {"offers": {batch: {case: groups}}}
    )
    key = ("P9", "base", "C1", case, FAR)
    monkeypatch.setattr(
        report,
        "released_counts",
        lambda *_: defaultdict(Counter, {key: Counter({"fail": 1})}),
    )
    offers = tmp_path / "offers"
    offers.mkdir()
    path = offers / (batch + ".json")
    path.write_text(json.dumps({"program": {"collection": "C1", "variant": "base"}}))
    path.chmod(0o600)

    class DB:
        def rpc(self, name, args):
            assert name == "collection_batch_jobs_v1" and args == {"p_batch": batch}
            return [
                dict(job_id=j, scenario_id=case, batch_id=batch, model=FAR)
                for j in ("reserved", "held", "added-later")
            ]

    out = report.report(tmp_path, tmp_path, DB(), "original")
    assert out["registered"] == 3 and out["released"] == 1
    assert out["totals"] == {"fail": 1, "held": 1, "pending_export": 1}
