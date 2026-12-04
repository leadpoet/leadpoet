"""Read collection worker journal messages on stdin and compare 429 rates at each load.

On the worker host, from the runner directory:
    journalctl -u 'leadpoet-collection-shard@*.service' -u leadpoet-collection-pilot.service \
        --since '1 hour ago' -o cat | python3 -m scripts.summarize_collection_throttles

Overlap counts completed client request intervals for the same model and route at dispatch,
including the starting call. For vault traffic this begins after the local gate. Ongoing
calls and truncated windows can undercount load. Use a drained window for comparisons.
"""

from bisect import bisect_right
from collections import Counter, defaultdict
import json
import sys


_BANDS = ((1, "1"), (4, "2-4"), (16, "5-16"), (64, "17-64"), (float("inf"), "65+"))


def summarize(lines):
    groups = defaultdict(list)
    for line in lines:
        if not line.startswith('{"event":"collection_openrouter_post",'):
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        start, end = event["started_ms"], event["ended_ms"]
        if start is not None and end >= start and event["outcome"] != "not_forwarded":
            groups[event["model"], event["route"]].append(event)

    for (model, route), calls in sorted(groups.items()):
        starts = sorted(c["started_ms"] for c in calls)
        ends = sorted(max(c["ended_ms"], c["started_ms"] + 1) for c in calls)
        bands = defaultdict(Counter)
        reasons = defaultdict(Counter)
        for call in calls:
            t = call["started_ms"]
            overlap = bisect_right(starts, t) - bisect_right(ends, t)
            band = next(label for bound, label in _BANDS if overlap <= bound)
            counts = bands[band]
            counts["calls"] += 1
            if call["outcome"] != "response":
                counts["unconfirmed"] += 1
            elif call["status"] == 429:
                counts["http_429"] += 1
                reasons[band][call.get("limit_source", "unknown")] += 1
            elif call["status"] == 402 and (call.get("limit_source") == "openrouter_in_flight_budget"
                                            or call.get("reason") == "in_flight_budget_exhausted"):
                counts["in_flight_budget_402"] += 1
        for _, band in _BANDS:
            if band not in bands:
                continue
            counts = bands[band]
            responses = counts["calls"] - counts["unconfirmed"]
            yield {
                "model": model, "route": route, "overlap": band, "calls": counts["calls"],
                "responses": responses, "http_429": counts["http_429"],
                "pct_429": round(100 * counts["http_429"] / responses, 2) if responses else None,
                "reasons_429": dict(reasons[band]), "in_flight_budget_402": counts["in_flight_budget_402"],
            }


if __name__ == "__main__":
    for row in summarize(sys.stdin):
        print(json.dumps(row, sort_keys=True))
