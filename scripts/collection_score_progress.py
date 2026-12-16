"""Count completed paired scores from one trusted, frozen grader export. No dispatch."""
import argparse
from collections import Counter
from datetime import datetime, timedelta
import json
from pathlib import Path


# Poet subskill-qa v0.3 final Grade.status values. Correctness is deliberately
# distinct from completion. Unresolved reviews and transport errors never count.
FINAL = {"pass", "miss", "wrong", "proof", "invalid", "incomplete", "unsafe"}
OPEN = {"pending", "pending-proof", "quarantine", "transport_failure", "missing"}


def _timestamp(value):
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        raise ValueError("timestamps need an explicit UTC offset")
    return stamp


def _ids(items):
    if (not isinstance(items, list) or not items
            or any(not isinstance(v, str) or not v.strip() for v in items)
            or len(set(items)) != len(items)):
        raise ValueError("expected unique nonempty identities")
    return items


def progress(plan, grades, *, as_of):
    """One frozen plan, one row per arm and variant. Never read answers or run graders."""
    start, end = _timestamp(plan["started_at"]), _timestamp(as_of)
    if end <= start:
        raise ValueError("invalid observation interval")
    cutoff = max(start, end - timedelta(hours=1))
    hours = (end - cutoff).total_seconds() / 3600
    roster = plan["families"]
    if not isinstance(roster, dict) or not roster:
        raise ValueError("missing family roster")
    expected = {(model, skill, family): {} for model in _ids(plan["models"])
                for skill in _ids(list(roster)) for family in _ids(roster[skill])}
    requests = set()
    for row in grades:
        key = row["model"], row["subskill"], row["family"]
        variant, status, request = row["variant"], row["status"], row["request_id"]
        stamp = _timestamp(row["finished_at"])
        if (key not in expected or variant not in ("a", "b") or status not in FINAL | OPEN
                or not isinstance(request, str) or not request.strip() or not start <= stamp <= end):
            raise ValueError("out-of-plan grade or timestamp")
        if expected[key].get(variant) == (request, status, stamp):
            continue
        if variant in expected[key] or request in requests:
            raise ValueError("conflicting or reused request, reconcile before reporting")
        requests.add(request)
        expected[key][variant] = request, status, stamp

    cells = {}
    for (model, skill, _), pair in expected.items():
        cell = cells.setdefault((model, skill), Counter(planned=0, scored=0, passed=0, recent=0))
        cell["planned"] += 1
        if len(pair) == 2 and all(status in FINAL for _, status, _ in pair.values()):
            cell["scored"] += 1
            cell["passed"] += int(all(status == "pass" for _, status, _ in pair.values()))
            finished = max(time for _, _, time in pair.values())
            cell["recent"] += int(finished > cutoff or finished == cutoff == start)
        else:
            cell["unresolved"] += 1
            cell["missing_variants"] += 2 - len(pair)
            for _, status, _ in pair.values():
                if status in OPEN:
                    cell[status] += 1
    rows, unknown, longest = [], [], 0
    for (model, skill), counts in sorted(cells.items()):
        remaining = counts["planned"] - counts["scored"]
        rate = counts["recent"] / hours
        eta = 0 if not remaining else (remaining / rate if rate else None)
        if eta is None:
            unknown.append([model, skill])
        else:
            longest = max(longest, eta)
        rows.append(dict(counts, model=model, subskill=skill, scored_per_hour=rate, hours_left=eta))
    return dict(as_of=as_of, observed_hours=hours, cells=rows,
                scored_per_hour=sum(c["recent"] for c in cells.values()) / hours,
                hours_left=None if unknown else longest, cells_without_rate=unknown)


def _unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate field")
    return dict(pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("grades", type=Path)
    parser.add_argument("--as-of", required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    with args.grades.open(encoding="utf-8") as source:
        grades = (json.loads(line, object_pairs_hook=_unique) for line in source)
        print(json.dumps(progress(plan, grades, as_of=args.as_of), sort_keys=True))


if __name__ == "__main__":
    main()
