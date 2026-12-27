"""Replay operator-captured records against a private answer key. No score input."""

import math
from pathlib import Path

from . import custody, replay
from .benchmark import schedule
from .runtime import CHOICES, CONFIDENCE, CURRENT_DATE, EFFORT, MAX_INPUT_TOKENS, MAX_NEW_TOKENS
from .sales import grade, is_practice
from .screen import canonical, digest, fields, read, require, screen
from .sponsor import ARMS, REPEATS, RETURN_HASH, ZERO, authority, job, make_plan, task_id, unsigned, verify_ticket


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
        logits, probs = trace["decision_logits"], trace["decision_probabilities"]
        require(len(logits) == len(probs) == len(CHOICES) and
                all(type(p) in (float, int) and math.isfinite(p) for p in probs + logits),
                "nonfinite decision")
        exp = [math.exp(v - max(logits)) for v in logits]
        require(all(0 <= p <= 1 and abs(p - v / sum(exp)) <= 1e-5 for p, v in zip(probs, exp)),
                "inconsistent probabilities")
        require(trace["decision_answer"] == CHOICES[probs.index(max(probs))] and
                trace["decision_confidence"] == max(probs), "inconsistent decision")
        if lane == "decision" or max(probs) >= CONFIDENCE:
            route = "decision"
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


def closing(work, folder, settlement, ticket, verifier):
    """Unsigned receipt for the independent custodian after teardown and verification."""
    lease = work["lease"]
    fields(settlement, "lease credit billed_micros invoice teardown terms outcome adjudication")
    require(settlement["lease"] == lease["lease"] and settlement["credit"] == lease["credit"]
            and canonical(settlement["terms"]) == canonical(ZERO), "wrong settlement")
    require(type(settlement["billed_micros"]) is int and
            0 <= settlement["billed_micros"] <= lease["quote_micros"], "uncovered charge")
    digest(settlement["adjudication"])
    digest(settlement["invoice"])
    digest(settlement["teardown"])
    capture = custody.verify_capture(folder, ticket)
    require(not list(folder.glob("[01]/interruption.json")), "interrupted worker requires adjudication")
    outcome = settlement["outcome"]
    if outcome == "complete":
        roots = [canonical(read(folder / str(r) / "complete.json")) for r in REPEATS]
    else:
        # An independently adjudicated candidate failure remains in the slate
        # and multiplicity count. Never interpret a provider error as a result.
        require(outcome == "invalid_candidate", "unresolved execution")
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
        elapsed = response["raw"]["elapsed_ns"]
        require(type(elapsed) is int and type(response["elapsed_ns"]) is int and
                0 < elapsed <= response["elapsed_ns"], "invalid timing")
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


def _candidate(plan, panel, item, work, ticket, returned, spool, trust, verifier):
    require(work == job(plan, panel, item, work["lease"]), "work substituted")
    verify_ticket(work, ticket, trust)
    folder = Path(spool) / work["lease"]["lease"]
    authority(returned, RETURN_HASH, trust)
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
    gains = [scores["sales"]["net_passes"] for scores in comparisons]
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
                worst_net_gain=min(gains), signals=sorted(signals), passes=passes,
                disposition="independent_review" if eligible else "hold")


def standings(bundle, directory, spool, trust, assets, *, consumed=None, admissions=None):
    """Require the complete, independently frozen slate. Never turn an error into a loss."""
    plan, panel, offers = bundle["plan"], bundle["panel"], bundle["offers"]
    require(plan == make_plan(plan["protocol"], plan["reference"], plan["parent"],
                              offers, plan["entries"], panel), "inconsistent plan")
    require(canonical(plan) == trust["plan"], "untrusted plan")
    verifier = replay.load(assets, trust["base_snapshot"])
    reports, devices, sessions, recipients = [], set(), set(), set()
    evidence = {field: set() for field in ("credit", "custody", "payer_id", "claim", "invoice", "teardown")}
    for item in offers:
        root = Path(directory) / item["lease"]
        work, ticket, returned = (read(root / f"{name}.json") for name in ("work", "ticket", "return"))
        if admissions is not None:
            grant = admissions[work["models"]["adapter"]]
            for key, term in (("credit", "deposit"), ("claim", "claim"), ("payer_id", "payer_id"),
                              ("prepaid_micros", "prepaid_micros")):
                require(work["lease"][key] == grant[term], "wrong admission")
        devices.add(work["lease"]["gpu"]["name"])
        for key, known in evidence.items():
            source = returned["settlement"] if key in ("invoice", "teardown") else work["lease"]
            require(source[key] not in known, f"reused {key}")
            known.add(source[key])
        custody.check_evidence(root, ticket["proof"])
        candidate = _candidate(plan, panel, item, work, ticket, returned, spool, trust, verifier)
        if admissions is not None:
            candidate["settlement"] = returned["settlement"]
            proof = ticket["proof"]
            candidate["handoff"] = dict(verified=proof["verified"], launch=proof.get("probe_launch"),
                                        receipt=returned[RETURN_HASH])
        reports.append(candidate)
        sessions.add(ticket["proof"]["session"]["hash"])
        recipients.add(ticket["proof"]["recipient"])
    require(len(sessions) == len(recipients) == len(offers), "reused supervisor")
    require(len(devices) == 1, "hardware mismatch")
    if consumed is not None:
        # A payer can compete again. The funding and capture evidence is single-use.
        for key in ("custody", "invoice", "teardown"):
            consumed.extend(evidence[key])
        consumed.extend(canonical(value) for value in sessions | recipients)
    return shortlist(canonical(plan), reports)


def shortlist(plan_hash, reports):
    # Never break ties by registration order. A tied slate needs a new independent review.
    def rank(r):
        sales = r["worst_net_gain"], len(r["signals"]), r.get("sum_net_gain", 0)
        savings = r.get("savings_bps", 0)
        # A sub-threshold fluctuation in sales must not overwhelm a large efficiency gain.
        if "quality" in r["signals"]:
            return True, *sales, savings
        return False, savings, *sales

    eligible = sorted((r for r in reports if r["disposition"] == "independent_review"),
                      key=rank, reverse=True)
    best = [r["adapter"] for r in eligible if rank(r) == rank(eligible[0])]
    return dict(plan=plan_hash, emission_bps=0, results=reports, scope="shadow_only",
                review=best[0] if len(best) == 1 else None, tied=len(best) > 1)
