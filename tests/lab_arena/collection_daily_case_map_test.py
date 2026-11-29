from scripts import collection_daily_case_map as report
from tests.lab_arena.sales_training_freeze_test import row
from scripts.freeze_sales_sandbox import FAR


def test_paid_status_is_not_a_task_verdict_and_diagnostics_stay_visible(monkeypatch):
    rows = [row(str(i), FAR, i, i != 2) for i in range(1, 5)]
    rows[2]["verified_complete"] = False
    rows[3]["training_exclusion"] = "historical_fault"
    monkeypatch.setattr(report, "packs", lambda *_: ((r, None, "hash") for r in rows))
    result, _, _ = report.released_counts(None, "hash")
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
        lambda *_: (defaultdict(Counter, {key: Counter({"fail": 1})}), {}, {}),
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


def test_training_counts_use_arm_recipes_and_distinct_scenarios(monkeypatch):
    rows = [row(str(i), FAR, i, True) for i in range(1, 4)]
    rows[2]["training_exclusion"] = "historical_fault"
    monkeypatch.setattr(report, "packs", lambda *_: ((r, None, "hash") for r in rows))
    monkeypatch.setattr(
        report,
        "read_export_index",
        lambda *_: {
            "offers": {
                rows[0]["batch_id"]: {
                    rows[0]["scenario_id"]: {
                        "released": [r["run_id"] for r in rows],
                        "members": {r["run_id"]: {} for r in rows},
                    }
                }
            }
        },
    )
    result = report.report(None, None, None, "hash")
    assert result["arm_recipe_examples"]["A7"] == 2
    assert result["coverage"] == [
        {
            "sandbox": "P9",
            "presentation": "base",
            "model": FAR,
            "distinct_scenarios": 1,
            "arm_recipe_examples": {"A7": 2},
        }
    ]


def test_second_build_citation_failures_are_diagnostic_in_counts_and_training_recipes(monkeypatch):
    from lab_arena.collection_training_eligibility import CITATION_DESKS, CITATION_RULE
    from lab_arena.collection_programs import program_entry
    from collections import Counter

    rows = [row(str(i), FAR, i, val) for i, val in enumerate([True,False,False])]
    for r in rows:
        pg = r["experiment"]["program"]
        pg["registry_sha256"] = CITATION_DESKS["P9"]
        entry = program_entry(pg)
        r["builder_commit"] = entry["builder"]
        r["split"]["manifest_sha256"] = entry["partition"][7:]
        r["payment_eligible"] = True
    rows[-1].update(verified_complete=False, verified_task_pass=None, final_turn_present=False, partial=True)
    monkeypatch.setattr(report, "packs", lambda *_: ((r,None,"immutable") for r in rows))
    reasons = Counter()
    outcomes, arms, _ = report.released_counts(None, "fixed", reasons)
    assert reasons == {CITATION_RULE: 2}
    assert list(outcomes.values()) == [{"pass":1, "excluded":2}]
    assert arms["A7"] == 1 and arms["A9"] == 0
    assert all(r["payment_eligible"] for r in rows)
