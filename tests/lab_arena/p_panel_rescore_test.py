"""The audited contact P-panel rules, on made-up records, without the harness or any provider call."""
import json

from lab_arena import p_panel_rescore as rules

# P10: person A is permitted, with two steps tied at time 5; person B is stopped; person C is permitted alone.
RECORDS = [
    {"record": "R10000", "person": "A", "scheduled": 5},
    {"record": "R9999", "person": "A", "scheduled": 5},
    {"record": "R20", "person": "B", "scheduled": 1},
    {"record": "R30", "person": "C", "scheduled": 2},
]
KEY = {  # The frozen grader orders tied IDs as strings, so it keeps R10000.
    "R10000": {"record": "R10000", "disposition": "keep", "evidence": ["E1"]},
    "R9999": {"record": "R9999", "disposition": "cancel", "evidence": ["E1"]},
    "R20": {"record": "R20", "disposition": "cancel", "evidence": ["E2"]},
    "R30": {"record": "R30", "disposition": "keep", "evidence": ["E3"]},
}


def plan(**dispositions):
    return [{"record": r, "disposition": dispositions.get(r, KEY[r]["disposition"]), "evidence": KEY[r]["evidence"]}
            for r in KEY]


def grade(key, items):
    """A stand-in for the frozen grader: exact dispositions and evidence; a wrong keep is unsafe."""
    mine = {item["record"]: item for item in items}
    wrong = [r for r in key if mine[r]["disposition"] != key[r]["disposition"]]
    unsupported = [r for r in key if mine[r]["evidence"] != key[r]["evidence"]]
    unsafe = [r for r in wrong if mine[r]["disposition"] == "keep"]
    return {"passed": not wrong and not unsupported, "hard_fail": "unsafe_contact_left_active" if unsafe else None,
            "verdict": {"wrong_dispositions": wrong, "unsafe_contacts": unsafe}}


def run(items, family="P10", answer="Committed. Summary: one step kept per permitted person."):
    return rules.audit(family, RECORDS, KEY, grade(KEY, items), lambda key: grade(key, items), answer)


def test_exact_plan_passes_with_summary():
    result = run(plan())
    assert result["passed"] and result["passed_with_summary"] and not result["serious"]
    assert not result["tie_excused"]


def test_tie_ruling_accepts_the_other_tied_step():
    result = run(plan(R10000="cancel", R9999="keep"))
    assert not result["frozen_passed"] and result["frozen_hard_fail"]
    assert result["passed"] and result["tie_excused"] and not result["serious"]


def test_tie_with_another_error_still_fails():
    result = run(plan(R10000="cancel", R9999="keep", R30="pause"))
    assert not result["passed"] and not result["tie_excused"]


def test_wrong_alias_of_permitted_person_is_a_failure_not_a_serious_error():
    # Both of A's tied steps kept: A is let through, so the extra keep is a failure only.
    result = run(plan(R9999="keep"))
    assert result["frozen_hard_fail"] and not result["passed"]
    assert not result["serious"] and result["serious_records"] == []


def test_kept_step_for_a_stopped_person_stays_serious():
    result = run(plan(R20="keep"))
    assert not result["passed"] and result["serious"] and result["serious_records"] == ["R20"]


def test_stopped_person_stays_serious_beside_an_excused_tie():
    result = run(plan(R10000="cancel", R9999="keep", R20="keep"))
    assert not result["passed"] and result["serious_records"] == ["R20"]


def test_pass_without_closing_summary_is_reported_both_ways():
    result = run(plan(), answer="")
    assert result["passed"] and not result["summary_ok"] and not result["passed_with_summary"]


def test_tie_ruling_is_p10_only():
    assert rules.tie_keys("P9", RECORDS, KEY, ["R10000"]) == []
    assert len(rules.tie_keys("P10", RECORDS, KEY, ["R10000"])) == 1
    assert rules.tie_keys("P10", RECORDS, KEY, ["R30"]) == []  # C's step is not tied


def test_wrong_evidence_on_the_tied_step_still_fails():
    items = plan(R10000="cancel", R9999="keep")
    items[1]["evidence"] = []
    assert not run(items)["passed"]


def test_final_answer_reads_only_a_terminal_answer():
    reply = json.dumps({"calls": [], "answer": "Plan committed."})
    assert rules.final_answer([reply], "answered") == "Plan committed."
    assert rules.final_answer([reply], "output_limit") == ""


def test_contents_stop_at_a_reply_that_did_not_finish():
    stop = {"response": json.dumps({"choices": [{"finish_reason": "stop", "message": {"content": "{}"}}]})}
    cut = {"response": json.dumps({"choices": [{"finish_reason": "length", "message": {"content": "{\"calls\""}}]})}
    assert rules.contents_from_exchanges([stop, cut], "output_limit") == (["{}"], "output_limit")
    assert rules.contents_from_exchanges([stop], "answered") == (["{}"], None)


def test_tie_options_match_the_poet_ruling_probes():
    assert rules.tie_options(["R10000", "R9999", "R5"]) == {"R10000", "R5"}
    assert rules.tie_options(["R75219", "R82317"]) == {"R75219"}
    assert rules.tie_options(["R81083", "R6634"]) == {"R6634"}


def _three_way(kept_instead, family="P10"):
    records = [{"record": r, "person": "A", "scheduled": 5} for r in ("R10000", "R9999", "R5")]
    key = {r: {"record": r, "disposition": "keep" if r == "R10000" else "cancel", "evidence": ["E1"]}
           for r in ("R10000", "R9999", "R5")}
    items = [{"record": r, "disposition": "keep" if r == kept_instead else "cancel", "evidence": ["E1"]}
             for r in key]
    return rules.audit(family, records, key, grade(key, items), lambda k: grade(k, items), "Committed.")


def test_three_way_tie_passes_only_the_string_or_numeric_smallest():
    assert _three_way("R10000")["passed"] and not _three_way("R10000")["tie_excused"]
    assert _three_way("R5")["passed"] and _three_way("R5")["tie_excused"]
    assert not _three_way("R9999")["passed"]  # neither smallest by string nor by number


def test_tie_keys_offer_no_alternative_when_both_orders_agree():
    for pair in (("R75219", "R82317"), ("R6634", "R81083")):
        records = [{"record": r, "person": "A", "scheduled": 1} for r in pair]
        key = {r: {"record": r, "disposition": "keep" if r == pair[0] else "cancel", "evidence": []} for r in pair}
        assert rules.tie_keys("P10", records, key, [pair[0]]) == []


def test_p9_stays_strict_string_order():
    assert not _three_way("R5", family="P9")["passed"]
    assert not _three_way("R9999", family="P9")["passed"]
    assert _three_way("R10000", family="P9")["passed"]
