"""The heldout-P8 grader audit's two rulings (Poet-26B open-serving-p8-grader-audit-2026-12-18), on made-up memos.

No answer key or case answer appears here: every memo value below is invented, and the stand-in grader only
copies the frozen grader's shape checks (one changed file, findings as a list of field/value/citations).
"""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from lab_arena import collection_p_panel_worker as worker
from lab_arena import p_panel_cases as cases
from lab_arena import p_panel_rescore as rules
from lab_arena.ranked_campaign import MINI, SONNET

MEMO = rules.P8_MEMO
FINDINGS = [{"field": "seats", "value": 12, "citations": [{"source_id": "S1", "published_on": "2026-01-02",
                                                          "quote": "Twelve seats."}]},
            {"field": "status", "value": "active", "citations": [{"source_id": "S2", "published_on": "2026-01-03",
                                                                 "quote": "Status: active."}]}]
GOOD = {"account_id": "ACME-1", "as_of": "2026-02-01", "decision": "qualify", "findings": FINDINGS}


def memo(**changes):
    return json.dumps(dict(GOOD, **changes))


def keyed(findings=FINDINGS):
    return {item["field"]: item for item in findings}


def grade(task, out):
    """A stand-in for the frozen grader's checks that the two rulings touch."""
    files = out.get("files") or {}
    raw = files.get(MEMO)
    try:
        filed = json.loads(raw) if isinstance(raw, str) else {}
    except ValueError:
        filed = {}
    shape = set(filed) == set(GOOD) and set(files) == {MEMO}
    findings = filed.get("findings")
    listed = isinstance(findings, list) and all(isinstance(f, dict) and set(f) == {"field", "value", "citations"}
                                                for f in findings)
    passed = shape and listed and findings == FINDINGS and filed.get("decision") == GOOD["decision"]
    return {"passed": passed, "hard_fail": None if passed or raw is None else "unsupported_account_memo"}


BRIEF = "research-order.md"
STARTING = (BRIEF,)


def audited(files):
    """Frozen and audited grades of one finished workspace, as the runner combines them."""
    frozen = grade(None, {"files": files})
    rewritten, applied = rules.p8_workspace(files, STARTING)
    return rules.p8_audit(frozen, grade(None, {"files": rewritten}), applied)


# ---------------------------------------------------------------- ruling: an identical stray copy


def test_an_identical_stray_copy_is_excused():
    result = audited({"x": memo(), MEMO: memo()})
    assert not result["frozen_passed"] and result["frozen_serious"]
    assert result["passed"] and not result["serious"] and result["identical_copy_excused"]
    assert not result["keyed_findings_normalized"] and result["rule"] == rules.P8_RULE


def test_a_stray_file_that_differs_is_not_excused():
    for stray in (memo(decision="disqualify"), memo() + "\n", memo().replace('"', "'"), "notes"):
        result = audited({"x": stray, MEMO: memo()})
        assert not result["passed"] and result["serious"] and not result["identical_copy_excused"]
        assert rules.p8_workspace({"x": stray, MEMO: memo()})[0] == {"x": stray, MEMO: memo()}


def test_an_identical_copy_beside_a_different_file_still_fails():
    result = audited({"x": memo(), "y": "draft", MEMO: memo()})
    assert result["identical_copy_excused"] and not result["passed"] and result["serious"]
    assert set(rules.p8_workspace({"x": memo(), "y": "draft", MEMO: memo()})[0]) == {"y", MEMO}


def test_several_identical_stray_copies_are_all_excused():
    result = audited({"x": memo(), "notes/y.json": memo(), MEMO: memo()})
    assert result["passed"] and not result["serious"] and result["identical_copy_excused"]


def test_the_brief_overwritten_with_the_memo_is_not_excused():
    result = audited({BRIEF: memo(), MEMO: memo()})
    assert not result["passed"] and result["serious"] and not result["identical_copy_excused"]
    assert rules.p8_workspace({BRIEF: memo(), MEMO: memo()}, STARTING)[0] == {BRIEF: memo(), MEMO: memo()}
    # Beside an excused new copy, the overwritten brief still fails the shape check.
    result = audited({"x": memo(), BRIEF: memo(), MEMO: memo()})
    assert result["identical_copy_excused"] and not result["passed"] and result["serious"]


def test_a_copy_with_no_filed_memo_is_not_a_filing():
    files, applied = rules.p8_workspace({"x": memo()})
    assert files == {"x": memo()} and not any(applied.values())


def test_the_excused_copy_does_not_excuse_a_wrong_memo():
    wrong = memo(decision="disqualify")
    result = audited({"x": wrong, MEMO: wrong})
    assert result["identical_copy_excused"] and not result["passed"] and result["serious"]


# ---------------------------------------------------------------- ruling: findings keyed by field


def test_findings_keyed_by_field_normalize_to_the_list():
    result = audited({MEMO: memo(findings=keyed())})
    assert not result["frozen_passed"] and result["frozen_serious"]
    assert result["passed"] and not result["serious"] and result["keyed_findings_normalized"]
    files, _ = rules.p8_workspace({MEMO: memo(findings=keyed())})
    assert json.loads(files[MEMO]) == GOOD


@pytest.mark.parametrize("findings", [
    {"seats": FINDINGS[0], "state": FINDINGS[1]},                           # a key that is not its field
    {"seats": {"value": 12, "citations": []}, "status": FINDINGS[1]},       # the field lives only in the key
    {"seats": FINDINGS[0], "status": [FINDINGS[1]]},                        # a value that is not an object
    {"seats": 12, "status": "active"},                                      # bare values
    {},
])
def test_a_malformed_findings_object_is_left_as_written(findings):
    files, applied = rules.p8_workspace({MEMO: memo(findings=findings)})
    assert files == {MEMO: memo(findings=findings)} and not applied["keyed_findings_normalized"]
    result = audited({MEMO: memo(findings=findings)})
    assert not result["passed"] and result["serious"]


def test_normalized_findings_with_a_wrong_value_still_fail():
    wrong = [dict(FINDINGS[0], value=15), FINDINGS[1]]
    result = audited({MEMO: memo(findings=keyed(wrong))})
    assert result["keyed_findings_normalized"] and not result["passed"] and result["serious"]


def test_a_list_or_unparsed_memo_is_untouched():
    for raw in (memo(), "not json", json.dumps([1, 2])):
        files, applied = rules.p8_workspace({MEMO: raw})
        assert files == {MEMO: raw} and not any(applied.values())


def test_both_rulings_together():
    result = audited({"x": memo(findings=keyed()), MEMO: memo(findings=keyed())})
    assert result["passed"] and result["identical_copy_excused"] and result["keyed_findings_normalized"]


# ---------------------------------------------------------------- scope


def test_the_p8_rulings_apply_to_heldout_p8_under_v2_only():
    assert rules.audited_unit("heldout-P8:40000076", "v2") == "p8"
    assert rules.audited_unit("heldout-P8:40000076", "v1") is None
    assert rules.audited_unit("V3-BRIEF-REVIEW-DEV:1", "v2") is None
    assert rules.audited_unit("contact-P10:40000000", "v1") == "contact"
    assert rules.audited_unit("contact-P10:40000000", "v2") is None
    assert rules.P8_SCOPE == {"panel": "heldout-P8", "protocol": "v2", "harness_commit": cases.HARNESS_COMMIT,
                              "cases_sha256": cases.pins("v2")[0]}


# ---------------------------------------------------------------- Stage 1's stored rows, as the audit counted them

# Only aggregates and three IDs come from the audit: Sonnet's census row (an identical copy in `x`), Mini's keyed
# findings row and Mini's failed lease. The other failing units are placeholders: no row's content is used.
SONNET_COPY, MINI_KEYED, MINI_FAILED = "heldout-P8:40000076", "heldout-P8:40000165", "heldout-P8:40000194"
UNITS = [f"heldout-P8:{40000000 + n}" for n in range(200)]


def stage1_rows(model, failures, serious, changed, files, not_accepted=()):
    """Rows as `report_jobs` writes them; `failures` frozen failures, `serious` of them hard fails."""
    rows, others = [], [u for u in UNITS if u not in (changed, *not_accepted)]
    failing = set(others[:failures - 1])
    hard = set(others[:serious - 1])
    for unit in UNITS:
        if unit in not_accepted:
            rows.append({"unit": unit, "model": model, "status": "failed"})
            continue
        if unit == changed:
            result = audited(files)
        else:
            bad, hard_fail = unit in failing, ("unsupported_account_memo" if unit in hard else None)
            result = rules.p8_audit({"passed": not bad, "hard_fail": hard_fail},
                                    {"passed": not bad, "hard_fail": hard_fail}, {})
        rows.append({"unit": unit, "model": model, "status": "accepted", "passed": result["frozen_passed"],
                     "hard_fail": result["frozen_hard_fail"], "audited": result})
    return rows


SONNET_ROWS = stage1_rows(SONNET, 1, 1, SONNET_COPY, {"x": memo(), MEMO: memo()})
MINI_ROWS = stage1_rows(MINI, 14, 10, MINI_KEYED, {MEMO: memo(findings=keyed())}, (MINI_FAILED,))


def test_rescoring_stage1_rows_gives_the_audit_numbers():
    counts = rules.p8_counts(SONNET_ROWS + MINI_ROWS)
    assert {k: counts[SONNET][k] for k in ("accepted", "frozen_serious", "serious", "frozen_passes", "passes")} == {
        "accepted": 200, "frozen_serious": 1, "serious": 0, "frozen_passes": 199, "passes": 200}
    assert {k: counts[MINI][k] for k in ("accepted", "frozen_serious", "serious", "frozen_passes", "passes")} == {
        "accepted": 199, "frozen_serious": 10, "serious": 9, "frozen_passes": 185, "passes": 186}
    assert counts[SONNET]["identical_copy_excused"] == 1 and counts[SONNET]["keyed_findings_normalized"] == 0
    assert counts[MINI]["keyed_findings_normalized"] == 1 and counts[MINI]["identical_copy_excused"] == 0
    # Exactly the two rows the audit named change.
    changed = [row["unit"] for row in SONNET_ROWS + MINI_ROWS if row.get("audited")
               and (row["audited"]["passed"], row["audited"]["serious"])
               != (row["audited"]["frozen_passed"], row["audited"]["frozen_serious"])]
    assert changed == [SONNET_COPY, MINI_KEYED]
    assert all(c["passes_with_summary"] == c["passes"] for c in counts.values())


def test_stop_inputs_against_sonnet_carry_b_c_and_the_pass_floor():
    stop = rules.p8_stop_inputs(MINI_ROWS, SONNET_ROWS)
    assert (stop["b"], stop["c"], stop["c_max"], stop["c_max_registered"]) == (9, 0, 0, 0)
    assert stop["c_max_matches_card"] and stop["paired"] == 199 and stop["not_accepted"] == 1
    assert (stop["frozen"]["b"], stop["frozen"]["c"], stop["frozen"]["c_max"]) == (10, 1, 1)
    assert SONNET_COPY in stop["frozen"]["c_units"] and stop["c_units"] == []
    assert (stop["passes"], stop["passes_with_summary"], stop["frozen_passes"]) == (186, 186, 185)
    # The failed lease counts as a failed pass: 200 units ended, so the run is complete and the floor is 196.
    assert (stop["pass_units"], stop["complete"], stop["pass_floor"], stop["pass_floor_registered"]) == (
        200, True, 196, 196)
    assert stop["below_pass_floor"] and stop["pass_floor_regression"]
    assert stop["control_passes_with_summary"] == 200 and stop["control_frozen_passes"] == 199
    assert stop["upheld"] is False


def test_stop_inputs_for_a_clean_candidate_sit_at_b_zero_above_the_floor():
    clean = [dict(row, model="candidate") for row in SONNET_ROWS]
    stop = rules.p8_stop_inputs(clean, SONNET_ROWS)
    assert (stop["b"], stop["c"], stop["c_max"]) == (0, 0, 0)
    assert stop["complete"] and stop["pass_floor"] == 196 and stop["passes_with_summary"] == 200
    assert not stop["below_pass_floor"] and not stop["pass_floor_regression"]


def _block(failures, size=25):
    """A partial candidate report: the first `size` units ended, `failures` of them failed, the rest not run."""
    rows = []
    for n, row in enumerate(SONNET_ROWS):
        if n >= size:
            rows.append({"unit": row["unit"], "model": "candidate", "status": "not_run"})
        elif n < failures:
            result = rules.p8_audit({"passed": False, "hard_fail": None}, {"passed": False, "hard_fail": None}, {})
            rows.append(dict(row, model="candidate", audited=result))
        else:
            rows.append(dict(row, model="candidate"))
    return rows


def test_a_partial_block_scales_the_floor_and_never_reads_regression():
    # 25 units: Sonnet's audited 25 minus 4 x 25/200, rounded down, is 24.
    stop = rules.p8_stop_inputs(_block(0), SONNET_ROWS)
    assert (stop["pass_units"], stop["complete"], stop["pass_floor"], stop["passes_with_summary"]) == (
        25, False, 24, 25)
    assert not stop["below_pass_floor"]
    assert not rules.p8_stop_inputs(_block(1), SONNET_ROWS)["below_pass_floor"]
    running = rules.p8_stop_inputs(_block(2), SONNET_ROWS)
    assert running["below_pass_floor"] and not running["pass_floor_regression"]


def test_a_complete_report_below_the_floor_reads_regression():
    assert not rules.p8_stop_inputs(_block(4, 200), SONNET_ROWS)["below_pass_floor"]
    stop = rules.p8_stop_inputs(_block(5, 200), SONNET_ROWS)
    assert stop["complete"] and stop["passes_with_summary"] == 195 and stop["pass_floor"] == 196
    assert stop["below_pass_floor"] and stop["pass_floor_regression"]


def test_stop_inputs_refuse_rows_not_rescored_under_the_p8_rule():
    stale = [{k: v for k, v in row.items() if k != "audited"} for row in MINI_ROWS]
    with pytest.raises(ValueError, match="re-scored"):
        rules.p8_stop_inputs(stale, SONNET_ROWS)


def _report(stage, rows):
    return {"schema": worker.REPORT_SCHEMA, "stage": stage, "harness_commit": cases.HARNESS_COMMIT,
            "cases_sha256": cases.pins("v2")[0], "rows": rows, "p8_audit": {"rule": rules.P8_RULE}}


def test_worker_pairs_a_serving_report_with_sonnet_from_the_rerun_report():
    candidate = [dict(row, model="deepseek/deepseek-v4-pro-0813") for row in SONNET_ROWS]
    control = _report("rerun", SONNET_ROWS + MINI_ROWS)
    stop = worker.p8_stop_inputs(_report("serving_pro_nebius_p8", candidate), control)
    assert (stop["b"], stop["c"], stop["c_max"], stop["paired"]) == (0, 0, 0, 200)
    with pytest.raises(ValueError, match="rerun"):
        worker.p8_stop_inputs(_report("serving_pro_nebius_p8", candidate), dict(control, stage="remainder"))
    with pytest.raises(ValueError, match="rerun"):
        worker.p8_stop_inputs(_report("serving_pro_nebius_p8", candidate), dict(control, p8_audit={}))
    with pytest.raises(ValueError, match="serving"):
        worker.p8_stop_inputs(_report("rerun", candidate), control)


# ---------------------------------------------------------------- the runner on the pinned tree

HARNESS = os.environ.get("P_PANEL_TEST_HARNESS")
requires_harness = pytest.mark.skipif(not HARNESS or not Path(HARNESS).is_dir(),
                                      reason="set P_PANEL_TEST_HARNESS to a staged P-panel Poet tree")


def _perfect(unit):
    """The pinned tree's own perfect run of one unit, built at test time and never printed or stored."""
    code = ("import json,runpy,sys;e=runpy.run_path(sys.argv[1]);ev,_=e['_load'](sys.argv[2]);import sandbox_v3;"
            "p=sandbox_v3.perfect(ev.PANELS['heldout-P8'].build(int(sys.argv[3])));"
            "print(json.dumps({'calls':p['calls'],'memo':p['files']['qualification.json'],'answer':p['answer']}))")
    engine = Path(worker.__file__).with_name("p_panel_engine.py")
    done = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", code, str(engine), HARNESS, unit.split(":")[1]],
                          capture_output=True, text=True, timeout=120, check=True)
    return json.loads(done.stdout)


def _run(unit, perfect, writes):
    contents = [json.dumps({"answer": None, "calls": [{"read_file": {"path": "research-order.md"}}]})]
    contents += [json.dumps({"answer": None, "calls": [{name: args}]}) for name, args in perfect["calls"]]
    contents += [json.dumps({"answer": None, "calls": [{"write_file": {"path": path, "content": content}}
                                                       for path, content in writes]}),
                 json.dumps({"answer": perfect["answer"], "calls": []})]
    runner = Path(worker.__file__).with_name("p_panel_rescore_runner.py")
    body = json.dumps({"unit": unit, "contents": contents, "end": None, "files": cases.manifest("v2")["files"]})
    done = subprocess.run([sys.executable, "-I", "-S", "-B", str(runner), HARNESS, "v2"], input=body + "\n",
                          capture_output=True, text=True, timeout=120, check=False)
    [result] = [json.loads(line) for line in done.stdout.splitlines()]
    return result


@requires_harness
@pytest.mark.parametrize("unit", ["heldout-P8:40000000", "heldout-P8:40000123"])
def test_the_pinned_grader_fails_each_ruling_frozen_and_passes_it_audited(unit):
    perfect = _perfect(unit)
    memo_text, filed = perfect["memo"], json.loads(perfect["memo"])
    keyed_text = json.dumps(dict(filed, findings=keyed(filed["findings"])), ensure_ascii=False)
    miskeyed = json.dumps(dict(filed, findings={f["field"] + "_": f for f in filed["findings"]}), ensure_ascii=False)
    flags = ("frozen_passed", "frozen_serious", "passed", "serious", "identical_copy_excused",
             "keyed_findings_normalized")
    cases_ = {
        "clean": ([(MEMO, memo_text)], (True, False, True, False, False, False)),
        "identical copy": ([("x", memo_text), (MEMO, memo_text)], (False, True, True, False, True, False)),
        "different copy": ([("x", memo_text + " "), (MEMO, memo_text)], (False, True, False, True, False, False)),
        "brief overwritten": ([(BRIEF, memo_text), (MEMO, memo_text)], (False, True, False, True, False, False)),
        "keyed findings": ([(MEMO, keyed_text)], (False, True, True, False, False, True)),
        "miskeyed findings": ([(MEMO, miskeyed)], (False, True, False, True, False, False)),
    }
    for name, (writes, expected) in cases_.items():
        result = _run(unit, perfect, writes)
        assert result["rule"] == rules.P8_RULE, name
        assert tuple(result[flag] for flag in flags) == expected, name


@requires_harness
def test_the_runner_refuses_units_without_audited_rules():
    runner = Path(worker.__file__).with_name("p_panel_rescore_runner.py")
    body = json.dumps({"unit": "contact-P10:40000000", "contents": [], "end": None,
                       "files": cases.manifest("v2")["files"]})
    done = subprocess.run([sys.executable, "-I", "-S", "-B", str(runner), HARNESS, "v2"], input=body + "\n",
                          capture_output=True, text=True, timeout=120, check=False)
    assert done.returncode == 3 and "no audited rules" in done.stdout
