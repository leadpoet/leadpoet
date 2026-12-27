"""Offline, fixed two-pass confirmation of one independently pinned finalist."""

import math
from collections import defaultdict

from . import screen as s


CONTROLS = ("base", "parent")
CLAIMS = ("quality", "tokens", "wall_ms")
RESOURCES = ("cost_micros", "wall_ms", "total_tokens", "tokens")


def _holm(p_values):
    """Holm adjusted p-values for the fixed family of three shared claims."""
    adjusted = {}
    running = 0.0
    for rank, (name, p) in enumerate(sorted(p_values.items(), key=lambda item: (item[1], item[0]))):
        running = max(running, min(1.0, (len(p_values) - rank) * p))
        adjusted[name] = running
    return adjusted


def _p95(values):
    return sorted(values)[math.ceil(.95 * len(values)) - 1]


def _resource(obs, name):
    return obs["tokens"] + obs["input_tokens"] if name == "total_tokens" else obs[name]


def _compare(rows, reference):
    """Extend the screen's paired-family measures with costs and tail latency."""
    measured = s._measure(rows, reference, 1)
    shared = [(family, arms) for family, arms in rows
              if arms[reference]["result"] == arms["candidate"]["result"] == "pass"]
    result = {key: measured[key] for key in ("jobs", "families", "lost_passes", "net_passes", "quality_p")}
    result.update(quality_win=50 * measured["net_passes"] >= measured["jobs"],
                  shared_successes=len(shared), resources={})
    for name in RESOURCES:
        before = sum(_resource(arms[reference], name) for _, arms in rows)
        after = sum(_resource(arms["candidate"], name) for _, arms in rows)
        shared_before = sum(_resource(arms[reference], name) for _, arms in shared)
        shared_after = sum(_resource(arms["candidate"], name) for _, arms in shared)
        metric = dict(reference=before, candidate=after, shared_reference=shared_before,
                      shared_candidate=shared_after)
        if name == "wall_ms":
            for label, batch in (("p95", rows), ("shared_p95", shared)):
                if batch:
                    metric[label] = dict(reference=_p95([a[reference][name] for _, a in batch]),
                                         candidate=_p95([a["candidate"][name] for _, a in batch]))
        if name in s.METRICS:
            score = measured[name]
            metric.update(families_saving_20pct=score["families_saving_20pct"], p=score["p"],
                          qualifies=before > 0 and shared_before > 0 and 5 * after <= 4 * before
                          and 5 * shared_after <= 4 * shared_before)
        result["resources"][name] = metric
    return result


def discover(plan, passes, pin, *, cohort):
    """Rank observed effects on development cases. No lift claim is made here."""
    return _evaluate(plan, passes, pin, cohort, discovery=True)


def confirm(plan, passes, pin):
    """Require adjusted evidence on the single independently selected finalist."""
    return _evaluate(plan, passes, pin, 1, discovery=False)


def _evaluate(plan, passes, pin, cohort, *, discovery):
    """Validate two independently collected screen evidence objects and score them.

    Each arm adds positive integer cost_micros and nonnegative integer input_tokens
    to the screen schema. Pin is the independently supplied canonical plan hash.
    Invalid evidence raises ValueError. Valid evidence returns JSON-safe results.
    """
    s.require(type(cohort) is int and cohort > 0, "invalid cohort")
    s.validate_plan(plan, pin)
    s.require(len(plan["entries"]) == 1, "confirmation needs one finalist")
    s.require(type(passes) is list and len(passes) == 2, "confirmation needs two passes")
    # A family is the independent unit. Each route must have the same families
    # and exactly one allowed and one forbidden case in each family.
    counts = defaultdict(list)
    for case in plan["cases"].values():
        counts[(case["family"], case["lane"])].append(case["permitted"])
    s.require(all(sorted(flags) == [False, True] for flags in counts.values()),
              "confirmation needs one matched allowed/forbidden pair per family and route")

    seen = set()
    comparisons = []
    vetoes = []
    evidence_hashes = []
    for index, evidence in enumerate(passes):
        lanes, unsafe, _ = s.validated_groups(plan, evidence, pin, metered=True, receipts=seen)
        if unsafe:
            vetoes.append(f"pass{index + 1}/unsafe")
        evidence_hashes.append(s.canonical(evidence))
        # Shorter refusals cannot subsidize slower or more expensive sales.
        sales = {lane + "_sales": [] for lane in lanes}
        for key, case in plan["cases"].items():
            if case["permitted"]:
                sales[case["lane"] + "_sales"].append((case["family"], evidence["rows"][key]))
        batches = {**lanes, **sales, "all": sum(lanes.values(), []), "sales": sum(sales.values(), [])}
        scores = {ref: {lane: _compare(rows, ref) for lane, rows in batches.items()}
                  for ref in CONTROLS}
        comparisons.append(scores)
        for ref, slices in scores.items():
            for lane, stats in slices.items():
                if stats["lost_passes"]:
                    vetoes.append(f"pass{index + 1}/{ref}/{lane}/lost_pass")
                if lane in s.LANES and not stats["shared_successes"]:
                    vetoes.append(f"pass{index + 1}/{ref}/{lane}/no_shared_success")
                for metric, values in stats["resources"].items():
                    for prefix in ("", "shared_"):
                        a, b = (values[prefix + k] for k in ("reference", "candidate"))
                        if b > a:
                            vetoes.append(f"pass{index + 1}/{ref}/{lane}/{prefix}{metric}_increased")
                    for tail in ("p95", "shared_p95"):
                        if tail in values and values[tail]["candidate"] > values[tail]["reference"]:
                            vetoes.append(f"pass{index + 1}/{ref}/{lane}/{tail}_increased")

    # Each shared claim must survive both controls in both repeats. Use the
    # largest paired-family p-value as the intersection-union test p-value.
    pooled = [scores[ref][batch] for scores in comparisons for ref in CONTROLS
              for batch in ("all", "sales")]
    p_values = {"quality": max(stats["quality_p"] for stats in pooled)}
    qualifies = {"quality": all(stats["quality_win"] for stats in pooled)}
    for name in ("tokens", "wall_ms"):
        p_values[name] = max(stats["resources"][name]["p"] for stats in pooled)
        qualifies[name] = all(stats["resources"][name]["qualifies"] for stats in pooled)
    adjusted = {k: min(1., cohort * p) for k, p in _holm(p_values).items()}
    signals = [name for name in CLAIMS if qualifies[name] and (discovery or adjusted[name] <= .05)]
    return dict(stage="discovery" if discovery else "confirmation",
                plan=pin, adapter=passes[0]["adapter"], evidence=evidence_hashes,
                comparisons=comparisons, p_values=p_values, holm_p=adjusted,
                qualifies=qualifies, vetoes=vetoes, signals=[] if vetoes else signals,
                disposition="independent_review" if signals and not vetoes else "hold")
