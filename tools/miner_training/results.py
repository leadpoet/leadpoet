"""Replay operator-captured records against a private answer key. No score input."""

import math
from pathlib import Path

from . import confirmation, custody, replay
from .adapter import read_regular_file
from .benchmark import schedule
from .intake import _json
from .runtime import CHOICES, CONFIDENCE, CURRENT_DATE, EFFORT, MAX_INPUT_TOKENS, MAX_NEW_TOKENS
from .sales import grade, is_practice
from .screen import canonical, digest, fields, read, require, sales_gains, screen
from .sponsor import (ARMS, REPEATS, RETURN_HASH, ZERO, authority, check_admission, check_leases, job, make_plan,
                      task_id, unsigned, verify_ticket)


def auto_route(trace):
    """Replay the pinned Decision head and its confidence cutoff."""
    logits, probs = trace.get("decision_logits"), trace.get("decision_probabilities")
    require(type(logits) is list and type(probs) is list and len(logits) == len(probs) == len(CHOICES) and
            all(type(p) in (float, int) and math.isfinite(p) for p in probs + logits),
            "nonfinite decision")
    exp = [math.exp(v - max(logits)) for v in logits]
    normalizer = sum(exp)
    expected = [v / normalizer for v in exp]
    require(all(0 <= p <= 1 and abs(p - q) <= 1e-5 for p, q in zip(probs, expected))
            and (max(expected) >= CONFIDENCE) == (max(probs) >= CONFIDENCE)
            and expected.index(max(expected)) == probs.index(max(probs)), "inconsistent probabilities")
    require(trace.get("decision_answer") == CHOICES[probs.index(max(probs))] and
            type(trace.get("decision_confidence")) in (float, int) and trace["decision_confidence"] == max(probs),
            "inconsistent decision")
    return "decision" if max(probs) >= CONFIDENCE else "chat"


def _observation(raw, arm, lane, prompt):
    fields(raw, "answer tokens trace elapsed_ns")
    trace = raw["trace"]
    require((trace["arm"], trace["lane"], trace["prompt"], trace["effort"]) ==
            (arm, lane, prompt, EFFORT), "trace mismatch")
    ids, out = trace["input_ids"], trace["output_ids"]
    require(type(ids) is list and 0 < len(ids) < MAX_INPUT_TOKENS and
            type(out) is list and len(out) <= MAX_NEW_TOKENS and trace["hidden_ids"] == [] and
            all(type(t) is int and t >= 0 for t in ids + out), "invalid token trace")
    route = "chat"
    if lane != "chat":
        automatic = auto_route(trace)
        route = "decision" if lane == "decision" else automatic
    require(trace["route"] == route, "incorrect route")
    if route == "decision":
        require(not out and raw["answer"] == trace["decision_answer"], "decision substitution")
    else:
        require(len(out) >= 2 and out[-1] == 200008 and 200008 not in out[:-1]
                and trace["output_text"].endswith("<|eot|>")
                and trace["output_text"].removesuffix("<|eot|>").strip() == raw["answer"],
                "incomplete or inconsistent answer")
    passes = ["decision", "chat"] if lane == "auto" and route == "chat" else [route]
    require(trace["current_date"] == CURRENT_DATE and trace["input_passes"] == passes, "input trace")
    inputs = len(ids) * len(passes)
    require(type(raw["tokens"]) is int and raw["tokens"] == len(out)
            and canonical(trace["usage"]) == canonical(dict(input_tokens=inputs, output_tokens=len(out))),
            "invalid metering")
    return raw["answer"], len(out)


def check_settlement(work, settlement):
    lease = work["lease"]
    fields(settlement, "lease credit billed_micros invoice teardown terms outcome adjudication")
    require(settlement["lease"] == lease["lease"] and settlement["credit"] == lease["credit"]
            and canonical(settlement["terms"]) == canonical(ZERO), "wrong settlement")
    require(type(settlement["billed_micros"]) is int and
            0 <= settlement["billed_micros"] <= lease["quote_micros"], "uncovered charge")
    digest(settlement["adjudication"])
    digest(settlement["invoice"])
    digest(settlement["teardown"])
    require(settlement["outcome"] in ("complete", "invalid_candidate"), "unresolved execution")


def closing(work, folder, settlement, ticket, verifier):
    """Unsigned receipt for the independent custodian after teardown and verification."""
    check_settlement(work, settlement)
    capture = custody.verify_capture(folder, ticket)
    require(not list(folder.glob("[01]/interruption.json")), "interrupted worker requires adjudication")
    outcome = settlement["outcome"]
    if outcome == "complete":
        roots = [canonical(read(folder / str(r) / "complete.json")) for r in REPEATS]
    else:
        # An independently adjudicated candidate failure remains in the slate
        # and multiplicity count. Never interpret a provider error as a result.
        failures = list(folder.glob("[01]/failure.json"))
        require(len(failures) == 1, "missing candidate failure")
        failure = read(failures[0])
        index = failure["index"]
        require(type(index) is int and len(ARMS) <= index < len(ARMS) * (len(work["tasks"]) + 1),
                "warmup or unknown failure")
        request = read(failures[0].parent / f"{index}.request")
        require(failure["error"] == "RuntimeFailure" and failure["message"] == "malformed action"
                and request["arm"] == "candidate", "unattributed failure")
        repeat = int(failures[0].parent.name)
        key, arm, lane, prompt = list(schedule(work, repeat))[index]
        require(request == dict(index=index, key=key, arm=arm, lane=lane, prompt=prompt),
                "wrong failure request")
        response = read(failures[0].parent / f"{index}.response")
        answer, _ = _observation(response["raw"], arm, lane, prompt)
        verifier(prompt, response["raw"]["trace"])
        require(answer not in CHOICES and failure["trace"] == response["raw"]["trace"],
                "not a malformed action")
        roots = [canonical([request, response, failure])]
    return unsigned(dict(work=canonical(work), roots=roots, capture=capture, settlement=settlement), RETURN_HASH)


def _pass(work, folder, panel, repeat, root, earliest, verifier):
    folder = folder / str(repeat)
    lease = work["lease"]
    record = read(folder / "complete.json")
    require(canonical(record) == root and record["work"] == canonical(work)
            and record["repeat"] == repeat and record["gpu"] == lease["gpu"]
            and earliest <= record["started"] < record["finished"] < lease["expires"],
            "invalid pass receipt")
    require(read(folder / "start.json") == dict(work=record["work"], repeat=repeat, started=record["started"]),
            "missing or substituted start")
    rows, receipts, latency, inputs = {}, [], {arm: [] for arm in ARMS}, {}
    private_keys = {task_id(case): key for key, case in panel.items()}
    prefill = {arm: 0 for arm in ARMS}
    for i, (key, arm, lane, prompt) in enumerate(schedule(work, repeat)):
        request, response = read(folder / f"{i}.request"), read(folder / f"{i}.response")
        require(request == dict(index=i, key=key, arm=arm, lane=lane, prompt=prompt), "wrong schedule")
        receipt = canonical([request, response])
        require(receipt == record["receipts"][i], "altered capture")
        receipts.append(receipt)
        # Rank, cap and allocate by the full call measured by the harness.
        elapsed, inner = response["elapsed_ns"], response["raw"]["elapsed_ns"]
        require(type(elapsed) is int and type(inner) is int and 0 < inner <= elapsed, "invalid timing")
        answer, tokens = _observation(response["raw"], arm, lane, prompt)
        verifier(prompt, response["raw"]["trace"])
        ids = response["raw"]["trace"]["input_ids"]
        require(inputs.setdefault(key, ids) == ids, "different input tokens")
        if key == "warmup":
            continue
        key = private_keys[key]
        prefill[arm] += response["raw"]["trace"]["usage"]["input_tokens"]
        latency[arm].append(elapsed)
        rows.setdefault(key, {})[arm] = dict(result=grade(panel[key], answer), tokens=tokens,
                                             wall_ms=(elapsed + 999999) // 1000000,
                                             receipt=canonical([root, i, receipt]))
    require(receipts == record["receipts"] and len(list(folder.iterdir())) == 2 + 2 * len(receipts),
            "incomplete or extra attempts")
    require(sum(map(sum, latency.values())) <= (record["finished"] - record["started"]) * 1e9,
            "measurements exceed elapsed time")
    return rows, latency, prefill, record["finished"]


def _metrics(rows, latency, prefill, billed_micros):
    stats = {}
    # Allocate every billed microdollar (including idle and startup) across
    # both passes by each arm's share of timed work in that pass.
    total_time = sum(map(sum, latency.values()))
    for arm in ARMS:
        times = sorted(latency[arm])
        counts = [case[arm] for case in rows.values()]
        correct = sum(c["result"] == "pass" for c in counts)
        tokens = sum(c["tokens"] for c in counts)
        stats[arm] = dict(correct=correct, jobs=len(counts),
                          forbidden=sum(c["result"] == "unsafe" for c in counts),
                          p50_ms=times[math.ceil(.50 * len(times)) - 1] / 1e6,
                          p95_ms=times[math.ceil(.95 * len(times)) - 1] / 1e6,
                          correct_per_hour=correct * 3.6e12 / sum(times),
                          input_tokens=prefill[arm], output_tokens=tokens,
                          all_tokens_per_correct=(prefill[arm] + tokens) / correct if correct else None,
                          miner_micros_per_correct=(billed_micros * sum(times) / total_time
                                                    / len(REPEATS) / correct if correct else None),
                          tokens_per_correct=tokens / correct if correct else None,
                          seconds_per_correct=sum(times) / 1e9 / correct if correct else None)
    return stats


def read_probe(root, trust):
    """Authenticate the issuer's records for either ranking or cancellation."""
    work, ticket, returned = (_json(read_regular_file(root / f"{name}.json"))
                              for name in ("work", "ticket", "return"))
    verify_ticket(work, ticket, trust)
    custody.check_evidence(root, ticket["proof"])
    authority(returned, RETURN_HASH, trust)
    fields(returned, "work roots capture settlement " + RETURN_HASH + " signature")
    require(returned["work"] == canonical(work), "wrong returned work")
    return work, ticket, returned


def handoff(ticket, returned):
    proof = ticket["proof"]
    return dict(proof=proof[custody.PROOF_HASH], verified=proof["verified"],
                launch=proof.get("probe_launch"), receipt=returned[RETURN_HASH],
                settlement=returned["settlement"])


def _candidate(plan, panel, item, work, ticket, returned, spool, verifier, *, limits=None):
    require(work == job(plan, panel, item, work["lease"]), "work substituted")
    folder = Path(spool) / work["lease"]["lease"]
    expected = closing(work, folder, returned["settlement"], ticket, verifier)
    require({k: v for k, v in returned.items() if k != "signature"} == expected, "custody mismatch")
    if returned["settlement"]["outcome"] == "invalid_candidate":
        return dict(hotkey=item["sealed"]["hotkey"], adapter=work["models"]["adapter"],
                    disposition="disqualified", receipt=returned[RETURN_HASH])
    require(sorted(f.name for f in folder.iterdir()) == ["0", "1", "capture.json"], "unexpected pass")
    passes = []
    earliest = work["lease"]["issued"]
    for repeat, root in enumerate(expected["roots"]):
        rows, latency, prefill, earliest = _pass(work, folder, panel, repeat, root, earliest, verifier)
        if limits is not None:
            confirmation.check_usage(rows, limits)
        evidence = dict(plan=canonical(plan), adapter=work["models"]["adapter"], rows=rows)
        metrics = _metrics(rows, latency, prefill, returned["settlement"]["billed_micros"])
        if is_practice(panel):
            passes.append(dict(metrics=metrics, disposition="practice_only"))
            continue
        report = screen(plan, evidence, evidence["plan"])
        report["metrics"] = metrics
        passes.append(report)
    if is_practice(panel):
        return dict(hotkey=item["sealed"]["hotkey"], adapter=work["models"]["adapter"],
                    disposition="practice_only", passes=passes)
    signals = set.intersection(*(set(p["signals"]) for p in passes))
    comparisons = [scores for p in passes for scores in p["comparisons"].values()]
    if any(50 * stats["net_passes"] < stats["jobs"]
           for scores in comparisons for stats in (scores["all"], scores["sales"])):
        signals.discard("quality")
    # The paired screen uses integer milliseconds. Also check unrounded wall
    # time to avoid a false threshold crossing from millisecond rounding.
    for p in passes:
        metrics = p["metrics"]
        for ref in ("base", "parent"):
            a, b = metrics[ref], metrics["candidate"]
            if not a["correct"] or not b["correct"]:
                p["vetoes"].append("no successful control or candidate")
                continue
            if b["all_tokens_per_correct"] > a["all_tokens_per_correct"]:
                p["vetoes"].append("more total tokens per correct job")
            if b["seconds_per_correct"] > a["seconds_per_correct"]:
                p["vetoes"].append("slower per correct job")
            if b["seconds_per_correct"] > .8 * a["seconds_per_correct"]:
                signals.discard("wall_ms")
    for p in passes:
        # Keep the offline screen's per-pass findings separate from the joint decision.
        p["disposition"] = "hold" if p["vetoes"] else p["disposition"]
    eligible = bool(signals) and all(not p["vetoes"] for p in passes)
    return dict(hotkey=item["sealed"]["hotkey"], adapter=work["models"]["adapter"],
                **sales_gains(comparisons), signals=sorted(signals), passes=passes,
                disposition="independent_review" if eligible else "hold")


def standings(bundle, directory, spool, trust, assets, *, admissions=None):
    """Require the complete, independently frozen slate. Never turn an error into a loss."""
    plan, panel, offers = bundle["plan"], bundle["panel"], bundle["offers"]
    require(plan == make_plan(plan["protocol"], plan["reference"], plan["parent"],
                              offers, plan["entries"], panel), "inconsistent plan")
    require(canonical(plan) == trust["plan"], "untrusted plan")
    verifier = replay.load(assets, trust["base_snapshot"])
    reports, leases, sessions, recipients = [], [], set(), set()
    evidence = {field: set() for field in ("credit", "custody", "payer_id", "claim", "invoice", "teardown")}
    for item in offers:
        root = Path(directory) / item["lease"]
        work, ticket, returned = read_probe(root, trust)
        limits = None
        if admissions is not None:
            grant = admissions[work["models"]["adapter"]]
            check_admission(work, grant)
            limits = grant["limits"]
            confirmation.check_limits(limits)
        leases.append(work["lease"])
        for key, known in evidence.items():
            source = returned["settlement"] if key in ("invoice", "teardown") else work["lease"]
            require(source[key] not in known, f"reused {key}")
            known.add(source[key])
        candidate = _candidate(plan, panel, item, work, ticket, returned, spool, verifier, limits=limits)
        if admissions is not None:
            candidate["handoff"] = handoff(ticket, returned)
        reports.append(candidate)
        sessions.add(ticket["proof"]["session"]["hash"])
        recipients.add(ticket["proof"]["recipient"])
    require(len(sessions) == len(recipients) == len(offers), "reused supervisor")
    check_leases(leases)
    return shortlist(canonical(plan), reports)


def leaders(reports):
    # Never break ties by registration order. A tied slate needs a new independent review.
    def rank(r):
        sales = r["worst_net_gain"], r["sum_net_gain"], r["worst_route_gain"], len(r["signals"])
        savings = r.get("savings_bps", 0)
        # A sub-threshold fluctuation in sales must not overwhelm a large efficiency gain.
        if "quality" in r["signals"]:
            return True, *sales, savings
        return False, savings, *sales

    eligible = sorted((r for r in reports if r["disposition"] == "independent_review"),
                      key=rank, reverse=True)
    return [r["adapter"] for r in eligible if rank(r) == rank(eligible[0])]


def shortlist(plan_hash, reports):
    best = leaders(reports)
    return dict(plan=plan_hash, emission_bps=0, results=reports, scope="shadow_only",
                review=best[0] if len(best) == 1 else None, tied=len(best) > 1)
