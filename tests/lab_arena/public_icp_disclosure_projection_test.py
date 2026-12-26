"""Published ICP disclosure reads only fields used to compute baseline scores."""

from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from lab_arena import icp_disclosure
from lab_arena.service import ArenaService
from lab_arena.store import ArenaStore, ArenaStoreError


ROUND_ID = "arena-2026-09-20"
BASELINE_ID = "submission-baseline"
NOW = datetime(2026, 9, 21, 0, 1, tzinfo=timezone.utc)
DISCLOSURE_COLUMNS = "run_id,submission_id,kind,attempt,icp_position,per_icp_score"


def _round(status="published"):
    baseline = {"submission_id": BASELINE_ID,
                "miner_hotkey": "5" + "B" * 47, "is_king": True}
    return {
        "round_id": ROUND_ID, "status": status,
        "icp_set_date": "2026-09-19", "evaluation_date": "2026-09-20",
        "benchmark_ref": "arena/benchmark.json", "participants": [baseline],
        "configuration_doc": {
            "benchmark_disclosure_policy": icp_disclosure.CUTOFF_PUBLIC_POLICY,
            "schedule": {"submission_open": "2026-09-19T00:00:00Z",
                         "submission_cutoff": "2026-09-20T00:00:00Z"},
            "stage_1_icp_count": 5, "stage_2_icp_count": 5,
        },
    }


def _full_run(run_id, position, attempt):
    return {
        "run_id": run_id, "round_id": ROUND_ID, "submission_id": BASELINE_ID,
        "kind": "execute", "attempt": attempt, "icp_position": position,
        "per_icp_score": float(position * 10 + attempt),
        "claim_response": {"lease": "x" * 4096},
        "result_doc": {"output": "y" * 4096},
    }


def _disclose(store, row):
    service = SimpleNamespace(_store=store, now=lambda: NOW)
    return ArenaService._public_icp_disclosure(service, row)


def test_published_disclosure_projects_columns_and_keeps_last_page_score():
    full_rows = [_full_run(f"run-{i:04d}", i % 10, 1) for i in range(500)]
    full_rows.append(_full_run("run-0500", 0, 2))
    calls, returned = [], []

    def select(table, **query):
        assert table == "lab_arena_runs"
        calls.append(query)
        assert query["filters"] == {
            "round_id": ROUND_ID, "submission_id": BASELINE_ID, "kind": "execute",
        }
        assert query["columns"] == DISCLOSURE_COLUMNS
        start = 0 if query["after_run_id"] is None else 500
        if start:
            assert query["after_run_id"] == "run-0499"
        page = [
            {key: value for key, value in row.items() if key in DISCLOSURE_COLUMNS.split(",")}
            for row in full_rows[start:start + 500]
        ]
        returned.extend(page)
        return page

    store = ArenaStore(SimpleNamespace(select=select))
    disclosure = _disclose(store, _round())
    assert len(calls) == 2 and len(returned) == 501
    assert [call["after_run_id"] for call in calls] == [None, "run-0499"]
    assert disclosure == icp_disclosure.baseline_disclosure(_round(), full_rows, NOW)
    assert disclosure["baseline_scores"] == {0: 2.0, **{p: float(p * 10 + 1) for p in range(1, 10)}}


def test_unpublished_disclosure_does_not_read_baseline_runs():
    store = SimpleNamespace(list_runs=lambda *_args, **_kwargs: pytest.fail("unexpected run read"))
    disclosure = _disclose(store, _round("stage2"))
    assert disclosure["baseline_scores"] == {}


@pytest.mark.parametrize("status", ["published", "stage2"])
@pytest.mark.parametrize("missing_field", ["round_id", "submission_id"])
def test_missing_baseline_ids_keep_key_error_without_run_read(status, missing_field):
    store = SimpleNamespace(list_runs=lambda *_args, **_kwargs: pytest.fail("unexpected run read"))
    row = _round(status)
    if missing_field == "round_id":
        row.pop("round_id")
    else:
        row["participants"][0].pop("submission_id")
    with pytest.raises(KeyError, match=missing_field):
        _disclose(store, row)


def test_baseline_run_read_error_still_propagates():
    error = ArenaStoreError("baseline run read failed")
    store = SimpleNamespace(list_runs=lambda *_args, **_kwargs: (_ for _ in ()).throw(error))
    with pytest.raises(ArenaStoreError) as raised:
        _disclose(store, _round())
    assert raised.value is error
