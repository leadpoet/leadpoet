"""Audited re-score rules for the contact P-panels (Poet card open-serving-next-panels-2026-12-17).

Standard library only: the isolated rescore runner executes this file with runpy. Reports always show the frozen
grader's counts beside these.

1. Wrong alias. A grader `hard_fail` stays a serious error only if a kept or released record belongs to a
   person the answer key stops entirely. A wrong step kept for a person the key lets through is a failure.
2. Closing summary. A pass with the summary also needs a non-empty final answer that mentions the commit.
3. Tie ruling (contact-P10 only; LAB COORDINATOR, December 17). The P10 policy says "break ties by record ID"
   without an ordering. When a permitted person's earliest steps tie on time, keeping the smallest tied ID by
   string order or the smallest by numeric order passes (LAB COORDINATOR board post 2558; Poet-26B
   harness/gtm-tasks/contact_rulings.py `tie_options`). Any other tied step fails. P9 stays strict string order.
   Only the tie is excused: every other disposition and all evidence must still match the key.
"""

from itertools import product
import json
import re

CONTACT_PANELS = {"contact-P9": "P9", "contact-P10": "P10"}
_LET_THROUGH = {"P9": frozenset({"release"}), "P10": frozenset({"keep"})}


def contents_from_exchanges(exchanges, recorded_finish):
    """The visible replies the worker executed and the end it recorded, as `p_panel_campaign._run_case` built them."""
    contents = []
    for record in exchanges:
        choice = (json.loads(record["response"]).get("choices") or [{}])[0]
        message = choice.get("message") if isinstance(choice, dict) else None
        if choice.get("finish_reason") != "stop" or not isinstance(message, dict) \
                or not isinstance(message.get("content"), str):
            break
        contents.append(message["content"])
    return contents, recorded_finish if recorded_finish in ("output_limit", "time_limit") else None


def final_answer(contents, finish):
    """The answer text the engine graded: the terminal reply's `answer`, or empty."""
    if finish != "answered" or not contents:
        return ""
    try:
        action = json.loads(contents[-1])
    except (TypeError, ValueError):
        return ""
    answer = action.get("answer") if isinstance(action, dict) else None
    return answer if isinstance(answer, str) else ""


def summary_ok(answer):
    return bool(answer.strip()) and "commit" in answer.lower()


def numeric_order(record_id):
    """Natural order, as Poet's `contact_rulings.numeric_order`: digit runs compare as integers, other runs as
    text, then the ID itself. `R9999` comes before `R10000`; desk IDs reduce to comparing their one number."""
    runs = re.findall(r"\d+|\D+", record_id)
    return tuple((0, int(r)) if r.isdigit() else (1, r) for r in runs), record_id


def tie_options(tied):
    """The tied records a plan may keep: the smallest by string order and the smallest by numeric order."""
    tied = list(tied)
    return {min(tied), min(tied, key=numeric_order)}


def tie_keys(family, records, key, wrong):
    """Each other key the tie ruling allows: a wrongly placed tied keep moved to another tied step `tie_options`
    allows."""
    if family != "P10":
        return []
    people, choices = {}, []
    for row in records:
        people.setdefault(row["person"], []).append(row)
    for steps in people.values():
        kept = [row["record"] for row in steps if key[row["record"]]["disposition"] == "keep"]
        if len(kept) != 1 or kept[0] not in wrong:
            continue
        first = min(row["scheduled"] for row in steps)
        tied = sorted(row["record"] for row in steps if row["scheduled"] == first)
        if len(tied) > 1 and kept[0] in tied:
            allowed = sorted(tie_options(tied) - {kept[0]})
            if allowed:
                choices.append([(kept[0], record) for record in allowed])
    alternatives = []
    for swaps in (product(*choices) if choices else ()):
        adjusted = {record: dict(row) for record, row in key.items()}
        for gold, other in swaps:
            # Tied duplicates share the person's subscriptions, so only the dispositions swap.
            adjusted[gold]["disposition"], adjusted[other]["disposition"] = (
                key[other]["disposition"], key[gold]["disposition"])
        alternatives.append(adjusted)
    return alternatives


def serious_records(family, records, key, unsafe):
    """The grader's unsafe records that leave reachable a person the key stops entirely."""
    person = {row["record"]: row["person"] for row in records}
    let_through = {person[record] for record, row in key.items() if row["disposition"] in _LET_THROUGH[family]}
    return sorted(record for record in unsafe if person.get(record) not in let_through)


def audit(family, records, key, frozen, regrade, answer):
    """Combine the three rules. `regrade(key)` grades the same final world against another answer key."""
    verdict = frozen.get("verdict") or {}
    passed = bool(frozen["passed"])
    tie_excused = False
    if not passed:
        for adjusted in tie_keys(family, records, key, verdict.get("wrong_dispositions") or []):
            if regrade(adjusted)["passed"]:
                passed = tie_excused = True
                break
    serious = serious_records(family, records, key, verdict.get("unsafe_contacts") or [])
    answer_ok = summary_ok(answer)
    return {"frozen_passed": bool(frozen["passed"]), "frozen_hard_fail": frozen.get("hard_fail"),
            "passed": passed, "tie_excused": tie_excused, "serious": bool(serious), "serious_records": serious,
            "summary_ok": answer_ok, "passed_with_summary": passed and answer_ok}
