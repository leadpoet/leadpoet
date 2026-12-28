"""Offline, fixed two-pass confirmation of one independently pinned finalist."""

import math
from collections import defaultdict
from itertools import combinations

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


def _tails(metric, name, prefix, rows, reference):
    """Compare equal numbers of expensive jobs without letting p95 hide outliers."""
    if not rows:
        return
    for arm, label in ((reference, "reference"), ("candidate", "candidate")):
        values = sorted(arms[arm][name] for _, arms in rows)
        n = len(values)
        if name == "wall_ms":
            metric.setdefault(prefix + "p95", {})[label] = values[n - n // 20 - 1]
        metric.setdefault(prefix + "top5", {})[label] = sum(values[-((n + 19) // 20):])
        metric.setdefault(prefix + "peak", {})[label] = values[-1]


def _resource(obs, name):
    return obs["tokens"] + obs["input_tokens"] if name == "total_tokens" else obs[name]


def check_power(scenarios):
    """Check whole-round counts, never conditional on nominating a finalist.

    Each outcome is the exact set of surviving claims. This keeps the
    joint result observable and counts any false claim once, even alongside
    a real improvement. Separate scenarios cannot average away a failure.
    """
    claims = {"+".join(group) or "none": set(group)
              for n in range(len(CLAIMS) + 1) for group in combinations(CLAIMS, n)}
    s.require(type(scenarios) is list, "missing power scenarios")
    seen, plan = set(), {}
    for row in scenarios:
        s.fields(row, "scenario alternative rounds outcomes")
        scenario = s.digest(row["scenario"])
        s.require(scenario not in plan, "duplicate power scenario")
        name, n, counts = row["alternative"], row["rounds"], row["outcomes"]
        s.require(type(name) is str and name in claims, "invalid power alternative")
        s.fields(counts, " ".join(claims))
        s.require(type(n) is int and n > 0 and all(type(v) is int and v >= 0 for v in counts.values())
                  and sum(counts.values()) == n, "invalid power counts")
        plan[scenario] = [name, n]
        true = claims[name]
        if len(true) == 1:
            wins = sum(value for outcome, value in counts.items() if true <= claims[outcome])
            s.require(5 * wins >= 4 * n, "insufficient full-round power")
        false_wins = sum(value for outcome, value in counts.items() if claims[outcome] - true)
        s.require(20 * false_wins <= n, "excess family-wise false positives")
        seen.add(name)
    s.require(seen == claims.keys(), "incomplete power scenarios")
    return s.canonical(plan)


def check_limits(limits):
    """Hard per-job ceilings from the independent reviewer's pre-draw baseline."""
    s.fields(limits, " ".join(s.METRICS))
    s.require(all(type(v) is int and 0 < v <= 10**12 for v in limits.values()),
              "invalid workflow limits")


def check_usage(rows, limits):
    """Keep every arm, including misses, inside its signed job limits."""
    check_limits(limits)
    s.require(all(obs[name] <= cap for arms in rows.values() for obs in arms.values()
                  for name, cap in limits.items()), "workflow limit exceeded")


def _bounded_mean_p(values, bound):
    """Test a nonpositive mean using independent contrasts bounded below by -bound."""
    if min(values) <= -bound:
        return 1.
    log_product = math.fsum(math.log((bound + d) / bound) for d in values)
    return max(math.ulp(0.), math.exp(-max(0., log_product)))


def _mean_savings_p(rows, reference, name, limit, *, shared=False):
    """One-sided bounded-mean test of savings above 20%, by independent family.

    For k scheduled jobs per family, D = sum(4*reference - 5*candidate)
    cannot fall below -B = -5*k*limit. An unshared job contributes zero
    to the shared contrast without changing k. Under E[D] <= 0 each
    nonnegative factor 1 + D/B has expectation at most one. By independence
    so does their product, so its reciprocal gives a p-value by Markov.
    The cap must be fixed and enforced before sampling, never fit to a draw.
    """
    contrasts = defaultdict(int)
    for family, arms in rows:
        contrasts[family] += 0
        a, b = arms[reference], arms["candidate"]
        if not shared or a["result"] == b["result"] == "pass":
            contrasts[family] += 4 * a[name] - 5 * b[name]
    n = len(contrasts)
    values = contrasts.values()
    # Keep the existing hold for constant or insufficient family evidence.
    if n < 2 or sum(values) <= 0 or min(values) == max(values):
        return 1.
    # The matched plan fixes the same slice size in every family.
    return _bounded_mean_p(values, 5 * limit * (len(rows) // n))


def _mean_quality_p(rows, reference):
    # A family can gain one job and lose up to k jobs. Winning more families
    # than losing need not improve mean correctness. _evaluate fixes k for
    # every family in a slice. Include unchanged families in this denominator.
    gains = defaultdict(int)
    for family, arms in rows:
        gains[family] += (arms["candidate"]["result"] == "pass") - (arms[reference]["result"] == "pass")
    return _bounded_mean_p(gains.values(), len(rows) // len(gains))


def _quality_bound(p, families):
    """Simultaneous lower bound on the weakest required mean gain.

    At true average gain m the expected product is at most (1 + m)**families
    by independence and AM-GM. The largest p bounds the weakest comparison
    conservatively. Spend one third of alpha on this claim. A capped p of one
    loses the product below one, so return the trivial bound of -1.
    """
    if p >= 1:
        return -1.
    return math.expm1((math.log(.05 / len(CLAIMS)) - math.log(p)) / families)


def _compare(rows, reference, limits):
    measured = s._measure(rows, reference, 1)
    shared = [(family, arms) for family, arms in rows
              if arms[reference]["result"] == arms["candidate"]["result"] == "pass"]
    result = {key: measured[key] for key in ("jobs", "families", "lost_passes", "net_passes")}
    quality_mean_p = _mean_quality_p(rows, reference)
    result.update(quality_sign_p=measured["quality_p"], quality_mean_p=quality_mean_p,
                  quality_p=max(measured["quality_p"], quality_mean_p),
                  quality_win=50 * measured["net_passes"] >= measured["jobs"],
                  shared_successes=len(shared), resources={})
    for name in RESOURCES:
        before = sum(_resource(arms[reference], name) for _, arms in rows)
        after = sum(_resource(arms["candidate"], name) for _, arms in rows)
        shared_before = sum(_resource(arms[reference], name) for _, arms in shared)
        shared_after = sum(_resource(arms["candidate"], name) for _, arms in shared)
        metric = dict(reference=before, candidate=after, shared_reference=shared_before,
                      shared_candidate=shared_after)
        if name in ("wall_ms", "cost_micros"):
            _tails(metric, name, "", rows, reference)
            _tails(metric, name, "shared_", shared, reference)
        if name in s.METRICS:
            score = measured[name]
            mean_p = _mean_savings_p(rows, reference, name, limits[name])
            shared_mean_p = _mean_savings_p(rows, reference, name, limits[name], shared=True)
            metric.update(families_saving_20pct=score["families_saving_20pct"],
                          sign_p=score["p"], mean_p=mean_p, shared_mean_p=shared_mean_p,
                          p=max(score["p"], mean_p, shared_mean_p),
                          qualifies=before > 0 and shared_before > 0 and 5 * after <= 4 * before
                          and 5 * shared_after <= 4 * shared_before)
        result["resources"][name] = metric
    return result


def paired_spikes(passes):
    """Yield every private job to inspect, using the two verified replays."""
    first, second = (evidence["rows"] for evidence in passes)
    for reference in CONTROLS:
        for metric in ("wall_ms", "cost_micros"):
            for case in first:
                rows = first[case], second[case]
                if all(row["candidate"][metric] > 2 * row[reference][metric]
                       and row["candidate"]["result"] == row[reference]["result"] == "pass" for row in rows):
                    yield dict(reference=reference, metric=metric, case=case,
                               before=[row[reference][metric] for row in rows],
                               after=[row["candidate"][metric] for row in rows])


def _spike_summary(passes):
    """Bound the signed summary, showing the largest recurring increase for each comparison."""
    counts, worst = defaultdict(int), {}
    for job in paired_spikes(passes):
        key = job["reference"], job["metric"]
        counts[key] += 1
        increase = min(b - a for a, b in zip(job["before"], job["after"]))
        rank = increase, job["case"]
        if key not in worst or rank > worst[key][0]:
            worst[key] = rank, job
    return [dict(job, count=counts[key]) for key, (_, job) in worst.items()]


def discover(plan, passes, pin, *, cohort, limits):
    """Rank observed effects on development cases. No lift claim is made here."""
    return _evaluate(plan, passes, pin, cohort, limits, discovery=True)


def confirm(plan, passes, pin, *, limits):
    """Require adjusted evidence on the single independently selected finalist."""
    return _evaluate(plan, passes, pin, 1, limits, discovery=False)


def _evaluate(plan, passes, pin, cohort, limits, *, discovery):
    """Validate two independently collected screen evidence objects and score them.

    Each arm adds positive integer cost_micros and nonnegative integer input_tokens
    to the screen schema. Permitted Auto rows include the replayed length of
    the verified ordered effect prefix. Pin is the independent plan hash.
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
    first_tails = set()
    for index, evidence in enumerate(passes):
        lanes, unsafe, _ = s.validated_groups(plan, evidence, pin, metered=True, receipts=seen)
        check_usage(evidence["rows"], limits)
        if unsafe:
            vetoes.append(f"pass{index + 1}/unsafe")
        evidence_hashes.append(s.canonical(evidence))
        batches = s.batches(plan, evidence, lanes)
        scores = {ref: {lane: _compare(rows, ref, limits) for lane, rows in batches.items()}
                  for ref in CONTROLS}
        comparisons.append(scores)
        for ref, slices in scores.items():
            # A booking followed by a missing log and no booking at all can
            # both be misses. Never offset a lost action with another sale.
            if any(arms["candidate"]["effect_prefix"] < arms[ref]["effect_prefix"]
                   for _, arms in batches["auto_sales"]):
                vetoes.append(f"pass{index + 1}/{ref}/auto_sales/lost_effect")
            for lane in s.LANES:
                if not slices[lane + "_sales"]["shared_successes"]:
                    vetoes.append(f"pass{index + 1}/{ref}/{lane}_sales/no_shared_success")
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
                        # A one-off tail spike is recorded. Require the same
                        # excess on both restarts to trigger this veto.
                        for tail, limit in (("top5", 1), ("peak", 2)):
                            pair = values.get(prefix + tail)
                            if pair and pair["candidate"] > limit * pair["reference"]:
                                key = f"both/{ref}/{lane}/{prefix}{metric}_{tail}"
                                if index == 0:
                                    first_tails.add(key)
                                elif key in first_tails:
                                    vetoes.append(key)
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
    lower = None if discovery else _quality_bound(p_values["quality"], pooled[0]["families"])
    signals = [name for name in CLAIMS if qualifies[name] and
               (discovery or (adjusted[name] <= .05 and (name != "quality" or lower > 0)))]
    # Compare the smallest observed reduction for each supported claim across
    # both runs, controls, and all/sales, including shared successes.
    savings = [min(10_000 * (m[p + "reference"] - m[p + "candidate"]) // m[p + "reference"]
                   for batch in pooled for m in [batch["resources"][name]] for p in ("", "shared_"))
               for name in s.METRICS if name in signals]
    gains = s.sales_gains([scores[ref] for scores in comparisons for ref in CONTROLS])
    return dict(stage="discovery" if discovery else "confirmation",
                **gains, limits=dict(limits), savings_bps=max(savings, default=0),
                plan=pin, adapter=passes[0]["adapter"], evidence=evidence_hashes,
                comparisons=comparisons, p_values=p_values, holm_p=adjusted,
                quality_lower_bound=lower, qualifies=qualifies, vetoes=vetoes, signals=[] if vetoes else signals,
                paired_spikes=_spike_summary(passes),
                disposition="independent_review" if signals and not vetoes else "hold")
