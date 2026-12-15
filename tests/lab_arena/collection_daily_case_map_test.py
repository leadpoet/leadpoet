import pytest

from scripts import collection_daily_case_map as report
from scripts import freeze_sales_sandbox as training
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


def test_report_only_compares_potential_matches_and_reads_reasoning_once(monkeypatch):
    from collections import Counter, defaultdict
    from tests.lab_arena.collection_hosted_inkling_c3_test import _hosted_inkling_row

    teacher = row("teacher", FAR, 1, True)
    teacher["tokens"]["reasoning_tokens"] = 10  # Still counts as a prospective teacher.
    negative = _hosted_inkling_row("negative", 1, False)
    positive = _hosted_inkling_row("positive", 2, True)
    excluded = row("excluded", FAR, 3, True)
    excluded["training_exclusion"] = "historical_fault"
    excluded["messages"][0]["content"] = "Vérifier le consentement."
    second = row("second", FAR, 4, True)
    second["experiment"]["program"]["collection"] = "C2"
    rows = [teacher, negative, positive, excluded, second, row("failed", FAR, 5, False)]
    teacher["messages"].append({"role": "assistant", "content": "done"})
    teacher.update(label_turns=[2, 3], no_loss_turns=[2])
    metrics = {"patterns": defaultdict(set), "capture": Counter()}
    compared = []
    contexts = []
    reads = []
    actions = training._assistant_actions
    initial_context = training.initial_context
    reasoning = training.reasoning

    def track_context(record):
        contexts.append(record["run_id"])
        return initial_context(record)

    def track_actions(messages):
        compared.append(next(r["run_id"] for r in rows if r["messages"] is messages))
        return actions(messages)

    def track_reasoning(message):
        reads.append(id(message))
        return reasoning(message)

    monkeypatch.setattr(training, "_assistant_actions", track_actions)
    monkeypatch.setattr(training, "initial_context", track_context)
    monkeypatch.setattr(training, "reasoning", track_reasoning)
    reasons = Counter()
    _, recipes, sources = report._count_released(
        ((record, None, "archive") for record in rows), reasons, metrics
    )
    assert compared == ["teacher", "negative"]
    assert contexts == ["teacher", "negative", "positive"]
    assert recipes["A4"] == recipes["A7"] == 1
    assert sources["P9", "base", FAR] == {"A4": 1, "A7": 1}
    assert reasons == {"historical_fault": 1}
    assert len(set(reads)) == len(reads) == metrics["capture"]["assistant_messages"] == 7
    assert metrics["capture"]["messages_with_readable_reasoning"] == 6


def test_report_checks_student_context_even_without_loss_targets():
    rows = [row(str(i), training.STUDENT, i, False, student=True) for i in (1, 2)]
    for record in rows:
        record["label_turns"] = []
    rows[1]["messages"][0]["content"] = "Different instructions"
    with pytest.raises(ValueError, match="student repeat group crosses cases"):
        report._count_released(((r, None, "hash") for r in rows), None, None)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "\ud800"])
def test_unmatched_report_context_still_requires_valid_json(bad):
    record = row("negative", FAR, 1, False)
    record["tools"] = [{"function": {"description": bad}}]
    with pytest.raises(ValueError):
        training.report_observation(record)


def test_excluded_student_still_validates_protocol():
    record = row("excluded", training.STUDENT, 1, True, student=True)
    record["training_exclusion"] = "historical_fault"
    record["tools"] = [{}]
    with pytest.raises(KeyError, match="function"):
        training.report_observation(record)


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

    def load_index(root, snapshot, *, member_ids_only):
        assert member_ids_only
        return {"offers": {batch: {case: dict(groups, members=list(groups["members"]))}}}

    monkeypatch.setattr(report, "read_export_index", load_index)
    key = ("P9", "base", "C1", case, FAR)
    monkeypatch.setattr(
        report,
        "_count_released",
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


def test_map_distinguishes_frozen_unresolved_bills_from_export_lag(tmp_path, monkeypatch):
    import json
    from hashlib import sha256

    batch, case = "pool-" + "c" * 64, "P9-s10000001"
    members = {"waiting": {"state": "billing_pending"}, "failed": {"state": "partial_billing_pending"},
               "held": {"state": "partial_billing_pending"}, "legacy": {}, "settled": {"state": "settled"}}
    group = {"members": members, "held": {"held": "quarantine"}, "queued": True}
    index = {"schema": "collection.private-export-index.v1", "offers": {batch: {case: group}}}
    raw = json.dumps(index).encode()
    digest = sha256(raw).hexdigest()
    (tmp_path / "snapshots").mkdir()
    path = tmp_path / "snapshots" / (digest + ".json")
    path.write_bytes(raw)
    path.chmod(0o600)
    manifest = tmp_path / "batch.json"
    manifest.write_text("{}")
    manifest.chmod(0o600)

    class DB:
        def rpc(self, name, args):
            assert name == "collection_batch_jobs_v1" and args == {"p_batch": batch}
            return [dict(job_id=j, scenario_id=case, batch_id=batch, model=FAR, status="failed") for j in members]

    result = report.report(tmp_path, tmp_path, DB(), digest)
    assert result["released"] == 0 and result["registered"] == 5
    assert result["totals"] == {"billing_pending": 1, "partial_billing_pending": 1, "held": 1, "pending_export": 2}
    assert result["coverage"][0]["outcomes"] == result["totals"]

    # A failed prefix can be released before its final bill. It has one outcome
    # and one outstanding bill, even if the live ledger has since changed.
    from collections import Counter, defaultdict

    group["released"] = ["failed"]
    raw = json.dumps(index).encode()
    digest = sha256(raw).hexdigest()
    path = tmp_path / "snapshots" / (digest + ".json")
    path.write_bytes(raw)
    path.chmod(0o600)
    key = ("P9", "base", "unclassified", case, FAR)
    monkeypatch.setattr(report, "_count_released",
                        lambda *_: (defaultdict(Counter, {key: Counter(incomplete=1)}), {}, {}))
    result = report.report(tmp_path, tmp_path, DB(), digest)
    assert result["released"] == 1 and sum(result["totals"].values()) == result["registered"] == 5
    assert result["totals"] == {"billing_pending": 1, "incomplete": 1, "held": 1, "pending_export": 2}
    assert result["pending_billing"] == {"billing_pending": 1, "partial_billing_pending": 2}


def test_training_counts_use_arm_recipes_and_distinct_scenarios(monkeypatch):
    rows = [row(str(i), FAR, i, True) for i in range(1, 4)]
    rows[2]["training_exclusion"] = "historical_fault"
    monkeypatch.setattr(report, "packs_from_index", lambda *_: ((r, None, "hash") for r in rows))
    monkeypatch.setattr(
        report,
        "read_export_index",
        lambda *_, member_ids_only: {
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
    # A zero in the case map does not imply an empty signed student download.
    assert result["arm_recipe_scope"] == {
        "source": "released_gateway_trajectories",
        "comparison": ["P9", "P10"],
        "comparison_arms": ["A12", "A13"],
        "other_arms": "all_eligible_sandboxes",
        "includes_signed_student_inputs": False,
        "includes_signed_restatements": False,
        "materialized_counts": "delivery.json:comparisons[comparison].counts",
    }

    assert result["coverage"] == [
        {
            "sandbox": "P9",
            "presentation": "base",
            "model": FAR,
            "distinct_scenarios": 1,
            "observed_v3_patterns": [145],
            "outcomes": {"pass": 2, "excluded": 1},
            "arm_recipe_examples": {"A7": 2},
        }
    ]


def test_report_counts_released_reasoning_and_registered_patterns(monkeypatch):
    rows = [row("pass", FAR, 1, True), row("fail", FAR, 2, False)]
    rows[1]["messages"][-1].pop("reasoning")
    rows[1]["tokens"] = {"known_reasoning_tokens": 0, "unknown_reasoning_tokens_calls": 1}
    rows[0]["tokens"] = {"known_reasoning_tokens": 23, "unknown_reasoning_tokens_calls": 0}
    monkeypatch.setattr(report, "packs_from_index", lambda *_: ((r, None, "hash") for r in rows))
    monkeypatch.setattr(report, "read_export_index", lambda *_, member_ids_only: {"offers": {
        rows[0]["batch_id"]: {rows[0]["scenario_id"]: {"members": ["pass", "fail"], "released": ["pass", "fail"]}}
    }})
    result = report.report(None, None, None, "hash")
    assert result["capture"]["assistant_messages"] == 2
    assert result["capture"]["messages_with_readable_reasoning"] == 1
    assert result["capture"]["known_reasoning_tokens"] == 23
    assert result["capture"]["unknown_reasoning_usage_calls"] == 1
    assert result["coverage"][0]["observed_v3_patterns"] == [145]
    assert result["coverage"][0]["outcomes"] == {"pass": 1, "fail": 1}


def test_report_uses_one_verified_index_for_membership_and_rows(tmp_path, monkeypatch):
    from hashlib import sha256
    from zipfile import ZipFile
    import pytest
    from scripts import freeze_sales_sandbox as freezer

    record = row("released", FAR, 1, True)
    batch, case = record["batch_id"], record["scenario_id"]
    (tmp_path / batch).mkdir()
    archive = tmp_path / batch / ("a" * 64 + ".zip")
    with ZipFile(archive, "w") as z:
        z.writestr("metadata.json", freezer.encoded({"dataset_sha256": "dataset"}))
        z.writestr("trajectories/released.jsonl", freezer.encoded(record))
    group = {
        "file": archive.name, "archive_sha256": sha256(archive.read_bytes()).hexdigest(),
        "dataset_sha256": "dataset", "members": ["released"], "released": ["released"],
    }
    payload = freezer.encoded({"schema": "collection.private-export-index.v1", "offers": {batch: {case: group}}})
    digest = sha256(payload).hexdigest()
    (tmp_path / "snapshots").mkdir()
    path = tmp_path / "snapshots" / (digest + ".json")
    path.write_bytes(payload)
    path.chmod(0o600)

    reads = []
    read = freezer.read_index_bytes

    def track_index(file):
        reads.append(file)
        return read(file)

    monkeypatch.setattr(freezer, "read_index_bytes", track_index)
    result = report.report(tmp_path, None, None, digest)
    assert reads == [path]
    assert result["registered"] == result["released"] == 1
    assert result["totals"] == {"pass": 1}
    path.write_bytes(payload + b" ")
    with pytest.raises(ValueError, match="snapshot hash"):
        report.report(tmp_path, None, None, digest)


def test_private_mirror_contains_only_the_aggregate_report(tmp_path):
    import hashlib
    import json
    from lab_arena.service import LocalObjectStore

    source = b'{"offers":{}}'
    snapshot = hashlib.sha256(source).hexdigest()
    (tmp_path / "snapshots").mkdir()
    (tmp_path / "snapshots" / (snapshot + ".json")).write_bytes(source)
    result = {"snapshot": snapshot, "observed_utc": "2026-11-29T20:00:00+00:00", "totals": {"pass": 1}}
    obj = LocalObjectStore(tmp_path / "objects")
    ref = report.publish_private_map(obj, result, tmp_path)
    payload = obj.get(ref)
    assert json.loads(payload) == result
    assert ref == "collection/case-maps/2026-11-29/" + hashlib.sha256(payload).hexdigest() + ".json"
    assert report.publish_private_map(obj, result, tmp_path) == ref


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


def _case_snapshot(root, records):
    """Each run lives in a separate verified pack, even when it shares a case."""
    from hashlib import sha256
    from zipfile import ZipFile

    offers = {}
    for i, (record, pair) in enumerate(records):
        batch = f"pool-{i:064x}"
        run = record["run_id"]
        (root / batch).mkdir()
        path = root / batch / ("a" * 64 + ".zip")
        with ZipFile(path, "x") as archive:
            archive.writestr("metadata.json", training.encoded({"dataset_sha256": "dataset"}))
            archive.writestr(f"trajectories/{run}.jsonl", training.encoded(dict(record, batch_id=batch)))
            if pair is not None:
                archive.writestr(f"pairs/{run}.jsonl", training.encoded(pair))
        group = {
            "file": path.name, "archive_sha256": sha256(path.read_bytes()).hexdigest(),
            "dataset_sha256": "dataset", "members": [run], "released": [run],
        }
        offers[batch] = {record["scenario_id"]: group}
    payload = training.encoded({"schema": "collection.private-export-index.v1", "offers": offers})
    snapshot = sha256(payload).hexdigest()
    (root / "snapshots").mkdir()
    path = root / "snapshots" / (snapshot + ".json")
    path.write_bytes(payload)
    path.chmod(0o600)
    return snapshot


def test_parallel_report_preserves_global_matching_and_diagnostics(tmp_path, monkeypatch):
    from tests.lab_arena.collection_hosted_inkling_c3_test import _hosted_inkling_row
    from tests.lab_arena.sales_training_freeze_test import correction_rows

    teacher = row("teacher", FAR, 1, True)
    teacher["tokens"]["known_reasoning_tokens"] = 23
    excluded = dict(teacher, run_id="excluded", training_exclusion="historical_fault")
    negative = _hosted_inkling_row("negative", 1, False)
    positive = _hosted_inkling_row("positive", 2, True)
    negative["tokens"]["unknown_reasoning_tokens_calls"] = 3
    records = [(r, None) for r in (teacher, excluded, negative, positive)]
    records.extend((r, p) for r, p, _ in correction_rows(training.CLOSE, "funded_failure"))
    snapshot = _case_snapshot(tmp_path, records)

    serial = report.report(tmp_path, None, None, snapshot)
    monkeypatch.setattr(report, "_ROWS_PER_SCAN", 1)
    monkeypatch.setattr(report, "_SCAN_WORKERS", 2)
    parallel = report.report(tmp_path, None, None, snapshot)
    assert parallel == dict(serial, observed_utc=parallel["observed_utc"])
    assert parallel["arm_recipe_examples"]["A4"] == 1
    assert parallel["arm_recipe_examples"]["A9"] == 2
    assert parallel["training_exclusions"] == {"historical_fault": 1}
    assert parallel["capture"]["known_reasoning_tokens"] == 46
    assert parallel["capture"]["unknown_reasoning_usage_calls"] == 3


@pytest.mark.parametrize(("fault", "message"), [
    ("duplicate", "duplicate trajectory"),
    ("changed", "immutable archive hash mismatch"),
    ("repeat", "student repeat group crosses cases"),
])
def test_parallel_report_rejects_corruption_across_packs(tmp_path, monkeypatch, fault, message):
    from tests.lab_arena.collection_hosted_inkling_c3_test import _hosted_inkling_row

    first = _hosted_inkling_row("first", 1, False)
    other = _hosted_inkling_row("other", 2, True)
    if fault == "duplicate":
        other["run_id"] = first["run_id"]
    if fault == "repeat":
        other["messages"][0]["content"] = "Different instructions"
    snapshot = _case_snapshot(tmp_path, [(first, None), (other, None)])
    if fault == "changed":
        archive, = (tmp_path / f"pool-{1:064x}").glob("*.zip")
        archive.write_bytes(b"changed")
    monkeypatch.setattr(report, "_ROWS_PER_SCAN", 1)
    monkeypatch.setattr(report, "_SCAN_WORKERS", 2)
    with pytest.raises(ValueError, match=message):
        report.report(tmp_path, None, None, snapshot)


def test_scan_balances_rows_without_splitting_or_skipping_batches(monkeypatch):
    monkeypatch.setattr(report, "_ROWS_PER_SCAN", 4)
    offers = {k: {"case": {"released": list(range(n))}} for k, n in
              [("e", 2), ("d", 10), ("c", 0), ("b", 1), ("a", 2)]}
    parts = list(report._scan_parts(offers))
    assert [list(part) for part in parts] == [["a", "b", "c"], ["d"], ["e"]]
    assert all(group is offers[batch] for part in parts for batch, group in part.items())


def test_read_ahead_stays_bounded_and_ordered(monkeypatch):
    from collections import Counter
    from concurrent.futures import Future

    monkeypatch.setattr(report, "_SCAN_WORKERS", 2)
    submitted = []

    class Pool:
        def submit(self, fn, root, part):
            submitted.append(part)
            future = Future()
            future.set_result(([part], {"rows": 1}))
            return future

    capture = Counter()
    items = report._ordered_observations(Pool(), None, iter(range(50)), capture)
    for i, part in enumerate(items):
        assert part == i
        assert len(submitted) - i - 1 <= 2 * report._SCAN_WORKERS
    assert capture == {"rows": 50}
