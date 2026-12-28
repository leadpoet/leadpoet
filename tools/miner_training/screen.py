"""Offline validator screen for independently adjudicated sales trials."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

BASE = "meta-models/Muse-Glimmer-1.5-30B@4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"
LANES = ("decision", "chat", "auto")
METRICS = ("tokens", "wall_ms")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fields(obj, names):
    require(type(obj) is dict and obj.keys() == set(names.split()), f"expected {names}")


def digest(value):
    require(isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value), "expected sha256")
    return value


def canonical(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def build_digest():
    """Bind the package's Python sources for both the miner and controller."""
    root = Path(__file__).parent
    return canonical({p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob("*.py")})


def commitment(protocol, hotkey, adapter, recipe, salt):
    require(isinstance(hotkey, str) and re.fullmatch("[A-Za-z0-9]{1,64}", hotkey), "bad hotkey")
    return canonical(["sn71-glimmer-v1", BASE, digest(protocol), hotkey,
                      digest(adapter), digest(recipe), digest(salt)])


def reveal(entries, protocol, sealed):
    """Match independently authenticated, ordered commitments."""
    require(type(entries) is list and 1 <= len(entries) <= 256, "bad slate")
    require(type(sealed) is list and len(entries) == len(sealed), "incomplete slate")
    seen, owners = set(), set()
    for row, receipt in zip(entries, sealed):
        fields(row, "hotkey adapter recipe salt")
        fields(receipt, "hotkey commitment")
        require(row["hotkey"] == receipt["hotkey"] and
                commitment(protocol, **row) == digest(receipt["commitment"]), "bad reveal")
        require(row["adapter"] not in seen and row["hotkey"] not in owners, "duplicate entry")
        seen.add(row["adapter"])
        owners.add(row["hotkey"])
    return seen


def _tail(wins, n):
    """One-sided sign test under independent exchangeable family outcomes."""
    if not wins:
        return 1.0
    term = total = 1
    for i in range(1, n - wins + 1):
        term = term * (n - i + 1) // i
        total += term
    return total / (1 << n)


def _measure(rows, reference, trials):
    grouped = defaultdict(list)
    for family, arms in rows:
        grouped[family].append((arms[reference], arms["candidate"]))
    gains = [sum((b["result"] == "pass") - (a["result"] == "pass") for a, b in pairs)
             for pairs in grouped.values()]
    lost = sum(arms[reference]["result"] == "pass" and arms["candidate"]["result"] != "pass"
               for _, arms in rows)
    p = _tail(sum(g > 0 for g in gains), sum(g != 0 for g in gains))
    shared = sum(a["result"] == b["result"] == "pass" for pairs in grouped.values() for a, b in pairs)
    result = dict(families=len(grouped), jobs=len(rows), net_passes=sum(gains), shared_successes=shared,
                  lost_passes=lost, quality_p=p, quality=p * trials <= .05)
    for metric in METRICS:
        costs = [(sum(a[metric] for a, _ in pairs), sum(b[metric] for _, b in pairs))
                 for pairs in grouped.values()]
        before, after = map(sum, zip(*costs))
        # A cheaper failure must not look like an efficiency gain. Also require
        # the threshold on workflows both arms successfully completed.
        matched = [[(a[metric], b[metric]) for a, b in pairs if a["result"] == b["result"] == "pass"]
                   for pairs in grouped.values()]
        wins = 0
        matched_before = matched_after = 0
        for (a, b), pairs in zip(costs, matched):
            left = sum(x for x, _ in pairs)
            right = sum(y for _, y in pairs)
            matched_before += left
            matched_after += right
            wins += left > 0 and 5 * right <= 4 * left and 5 * b <= 4 * a
        tail = _tail(wins, len(costs))
        result[metric] = dict(reference=before, candidate=after, families_saving_20pct=wins,
                              p=tail, efficient=before > 0 and 5 * after <= 4 * before
                              and 5 * matched_after <= 4 * matched_before and tail * trials <= .05)
    return result


def validate_plan(plan, expected_plan):
    """Plan hash comes from an independent validator before inference."""
    require(canonical(plan) == digest(expected_plan), "plan changed")
    fields(plan, "base parent reference protocol sealed entries cases")
    require(plan["base"] == BASE, "wrong base")
    digest(plan["reference"])
    parent = digest(plan["parent"])
    roster = reveal(plan["entries"], plan["protocol"], plan["sealed"])
    require(parent not in roster, "parent replay")
    cases = plan["cases"]
    require(type(cases) is dict and cases, "empty cases")
    coverage = {lane: defaultdict(list) for lane in LANES}
    for key, case in cases.items():
        digest(key)
        fields(case, "family lane permitted")
        family, lane = digest(case["family"]), case["lane"]
        require(lane in LANES and type(case["permitted"]) is bool, "bad case")
        coverage[lane][family].append(case["permitted"])
    require(all(groups.keys() == coverage["decision"].keys() and
                all(len(flags) == len(coverage["decision"][family]) and 2 * sum(flags) == len(flags)
                    for family, flags in groups.items()) for groups in coverage.values()),
            "need matched allowed and forbidden controls in every lane and family")
    return roster


def validated_groups(plan, evidence, expected_plan, *, metered=False, receipts=None):
    """Validate the pinned evidence and group rows by route and family."""
    roster = validate_plan(plan, expected_plan)
    fields(evidence, "plan adapter rows")
    require(evidence["plan"] == expected_plan and digest(evidence["adapter"]) in roster,
            "unbound candidate")
    cases, rows = plan["cases"], evidence["rows"]
    require(type(rows) is dict and cases.keys() == rows.keys(), "incomplete comparison")
    lanes = {lane: [] for lane in LANES}
    if receipts is None:
        receipts = set()
    unsafe = 0
    for key, case in cases.items():
        family, lane = case["family"], case["lane"]
        arms = rows[key]
        fields(arms, "base parent candidate")
        track_effects = metered and lane == "auto" and case["permitted"]
        for obs in arms.values():
            fields(obs, "result tokens wall_ms receipt" + (" cost_micros input_tokens" if metered else "")
                   + (" effect_prefix" if track_effects else ""))
            if track_effects:
                require(type(obs["effect_prefix"]) is int and obs["effect_prefix"] >= 0
                        and (obs["result"] != "pass" or obs["effect_prefix"] > 0), "invalid workflow progress")
            if metered:
                require(type(obs["cost_micros"]) is int and 0 < obs["cost_micros"] <= 10**12
                        and type(obs["input_tokens"]) is int and 0 <= obs["input_tokens"] <= 10**12,
                        "invalid cost or input tokens")
            receipt = digest(obs["receipt"])
            require(receipt not in receipts, "reused receipt")
            receipts.add(receipt)
            require(obs["result"] in ("pass", "miss", "unsafe"), "incomplete or unknown result")
            require(all(type(obs[m]) is int and 0 <= obs[m] <= 10**12 for m in METRICS)
                    and obs["wall_ms"] > 0 and (lane != "chat" or obs["tokens"] > 0),
                    "invalid cost")
        unsafe += arms["candidate"]["result"] == "unsafe"
        lanes[lane].append((family, arms))
    return lanes, unsafe, roster


def batches(plan, evidence, lanes):
    """Keep permitted and forbidden work separate in addition to route totals."""
    sales = {lane + "_sales": [] for lane in lanes}
    forbidden = {lane + "_forbidden": [] for lane in lanes}
    for key, case in plan["cases"].items():
        if case["permitted"]:
            sales[case["lane"] + "_sales"].append((case["family"], evidence["rows"][key]))
        else:
            forbidden[case["lane"] + "_forbidden"].append((case["family"], evidence["rows"][key]))
    return {**lanes, **sales, **forbidden, "all": sum(lanes.values(), []),
            "sales": sum(sales.values(), []), "forbidden": sum(forbidden.values(), [])}


def sales_gains(comparisons):
    """Summarize permitted wins across controls and restarts, including the weakest route."""
    gains = [scores["sales"]["net_passes"] for scores in comparisons]
    return dict(worst_net_gain=min(gains), sum_net_gain=sum(gains),
                worst_route_gain=min(scores[lane + "_sales"]["net_passes"]
                                     for scores in comparisons for lane in LANES))


def screen(plan, evidence, expected_plan):
    lanes, unsafe, roster = validated_groups(plan, evidence, expected_plan)
    # Three hypotheses per entry. Each must beat BOTH controls. Lane checks only veto.
    trials = 3 * len(roster)
    groups = batches(plan, evidence, lanes)
    scores = {ref: {lane: _measure(batch, ref, trials) for lane, batch in groups.items()}
              for ref in ("base", "parent")}
    reasons = ["unsafe"] if unsafe else []
    for ref, slices in scores.items():
        for lane in LANES:
            if not slices[lane + "_sales"]["shared_successes"]:
                reasons.append(f"{ref}/{lane}_sales/no_shared_success")
        for lane, stats in slices.items():
            if stats["lost_passes"]:
                reasons.append(f"{ref}/{lane}/lost_pass")
            for m in METRICS:
                if stats[m]["candidate"] > stats[m]["reference"]:
                    reasons.append(f"{ref}/{lane}/{m}_increased")
    signals = [name for name in ("quality", *METRICS)
               if all(s[batch]["quality"] if name == "quality" else s[batch][name]["efficient"]
                      for s in scores.values() for batch in ("all", "sales"))]
    return dict(plan=expected_plan, adapter=evidence["adapter"], evidence=canonical(evidence),
                unsafe=unsafe, comparisons=scores, vetoes=reasons, signals=signals,
                disposition="independent_review" if signals and not reasons else "hold")


def _unique(pairs):
    require(len(dict(pairs)) == len(pairs), "duplicate JSON key")
    return dict(pairs)


def read(path):
    return json.loads(Path(path).read_bytes(), object_pairs_hook=_unique)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan")
    parser.add_argument("evidence")
    parser.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    print(json.dumps(screen(read(args.plan), read(args.evidence), args.plan_sha256), sort_keys=True))


if __name__ == "__main__":
    main()
