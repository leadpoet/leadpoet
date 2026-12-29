"""Authenticated full-workflow confirmation records, separate from the action probe."""

from base64 import b64decode
import codecs
from dataclasses import dataclass
from hashlib import sha256
import json
import os
import re
import stat
import time

from . import access, confirmation, custody, draw, exchanges, funding, judging, results, sponsor
from .adapter import read_regular_file
from .intake import _json
from .screen import BASE, LANES, canonical, digest, fields, require

BASELINE_HASH = "glimmer_workflow_baseline_hash"
GRADES_HASH = "glimmer_workflow_grades_hash"
STOPPED_READS_HASH = "glimmer_stopped_reads_hash"
READER_HASH = "glimmer_blind_reader_hash"
AUDIT_HASH = "glimmer_independent_audit_hash"
RUN_HASH = "glimmer_confirmation_run_hash"
RESERVE_HASH = "glimmer_confirmation_reservation_hash"
BILL_HASH = "glimmer_confirmation_invoice_hash"
RELEASE_HASH = "glimmer_workflow_release_hash"
REFUND_HASH = funding.REFUND_HASH
ABORT_HASH = "glimmer_workflow_abort_hash"


QUOTE_HASH = "glimmer_workflow_quote_hash"
QUOTE_FIELDS = ("head protocol stage workload cases lease hotkey terms limits budget prepaid_micros deposit hard_cap "
                "claim payer_id issued expires")


def _duration(terms, attempts, review_ms=0):
    # Even the last start allowed by a fresh registration must fit.
    elapsed_ms = attempts * terms["limits"]["wall_ms"] + review_ms
    return custody.FRESH_SECONDS + (elapsed_ms + 999) // 1000 + funding.amount(terms["budget"]["extra_seconds"], 1)


def coverage(terms):
    """Budget the entire schedule without assuming repeated outputs or voter agreement."""
    confirmation.check_limits(terms["limits"])
    cases = funding.amount(terms["cases"], 1)
    require(cases % 6 == 0 and (terms["stage"] != "discovery" or cases == 6 * sponsor.FAMILIES),
            "invalid workload")
    slots = len(sponsor.ARMS) * len(sponsor.REPEATS)
    attempts = cases * slots
    budget = terms["budget"]
    if terms["workload"] == "action_probe":
        # The probe provider invoices a single all-inclusive lease, including six warmups.
        fields(budget, "lease_micros extra_seconds")
        require(terms["stage"] == "discovery", "invalid action probe budget")
        total = funding.amount(budget["lease_micros"], 1)
        reads = disputes = review_ms = 0
    else:
        require(terms["workload"] == "workflows", "unknown funding mode")
        fields(budget, "job_micros read_micros dispute_micros fixed_micros "
               "review_timeout_ms review_slots extra_seconds")
        # Chat and Auto each have two cases per family. The two Chat cases
        # each add two control drafts once across all arms and restarts.
        disputes = 4 * (cases // 6) * slots
        packets = disputes + 4 * (cases // 6)
        reads = len(judging.READERS) * packets
        total = (attempts * funding.amount(budget["job_micros"], 1)
                 + reads * funding.amount(budget["read_micros"])
                 + disputes * funding.amount(budget["dispute_micros"])
                 + funding.amount(budget["fixed_micros"]))
        # Reserve separate batches for each reader and then the resolver.
        # Each slot's ceiling includes all retries on its assigned packet.
        parallel = funding.amount(budget["review_slots"], 1)
        batches = (len(judging.READERS) * ((packets + parallel - 1) // parallel)
                   + (disputes + parallel - 1) // parallel)
        review_ms = batches * funding.amount(budget["review_timeout_ms"], 1)
    seconds = _duration(terms, attempts, review_ms)
    if terms["workload"] == "action_probe":
        require(seconds < 86400, "workload exceeds probe lease duration")
    return dict(attempts=attempts, reads=reads, disputes=disputes,
                required_micros=funding.amount(total, 1), required_seconds=funding.amount(seconds, 1))


def consent_message(terms):
    """A discovery signature never authorizes a second stage or a different offer."""
    fields(terms, QUOTE_FIELDS)
    for key in ("head", "protocol", "lease", "deposit", "hard_cap", "claim", "payer_id"):
        digest(terms[key])
    require(terms["stage"] in ("discovery", "confirmation") and
            canonical(terms["terms"]) == canonical(sponsor.ZERO), "wrong funding terms")
    needed = coverage(terms)
    require(funding.amount(terms["prepaid_micros"], 1) >= needed["required_micros"],
            "prepayment cannot cover workload")
    require(funding.amount(terms["expires"], 1) - funding.amount(terms["issued"], 1) > needed["required_seconds"],
            "insufficient funding window")
    return "sn71.glimmer.workflow-payment.v8/" + canonical([terms, sponsor.ARMS, sponsor.REPEATS])


def check_offer(terms, offer):
    require(terms["lease"] == offer["lease"] and
            sponsor.verify_offer(terms["protocol"], offer) == terms["hotkey"], "wrong sponsored offer")
    if terms["stage"] == "discovery":
        require(offer["lease"] == sponsor.reservation(terms["protocol"], offer["sealed"],
                                                      terms["deposit"], terms["prepaid_micros"]),
                "discovery credit does not match offer")


def verify_quote(document, issuer):
    from lab_arena.signing import verify_document_signature

    fields(document, QUOTE_FIELDS + " " + QUOTE_HASH + " signature")
    verify_document_signature(document, hash_field=QUOTE_HASH, public_key_der=custody.check_pin(issuer),
                              expected_public_key_hash=issuer["hash"])
    terms = {k: document[k] for k in QUOTE_FIELDS.split()}
    consent_message(terms)
    return terms


def handoff_by(terms):
    """Keep time for the complete workload separate from approval and scheduling."""
    return terms["expires"] - coverage(terms)["required_seconds"]


def active(terms):
    return terms["issued"] <= time.time() <= handoff_by(terms)


def consent(wallet, document, offer, ceiling, issuer):
    terms = verify_quote(document, issuer)
    check_offer(terms, offer)
    message = consent_message(terms)
    require(wallet.ss58_address == terms["hotkey"] and terms["prepaid_micros"] <= funding.amount(ceiling, 1),
            "wrong miner or ceiling")
    require(active(terms), "inactive funding")
    return sponsor.unsigned(dict(terms, issuer_signature=document["signature"],
                                 consent=wallet.sign(message.encode()).hex()), RESERVE_HASH)


def reservation(folder, trust):
    from lab_arena.chain import wallet_signature_verifier

    doc = signed(folder, "reservation.json", RESERVE_HASH, funding.FUND_HASH, trust)
    fields(doc, QUOTE_FIELDS + " consent issuer_signature " + RESERVE_HASH + " signature")
    terms = {k: doc[k] for k in QUOTE_FIELDS.split()}
    message = consent_message(terms)
    require(wallet_signature_verifier(doc["hotkey"], doc["consent"], message), "bad miner consent")
    verify_quote(dict(sponsor.unsigned(terms, QUOTE_HASH), signature=doc["issuer_signature"]),
                 trust[sponsor.LEASE_HASH])
    for key in ("deposit", "claim", "hard_cap"):
        funding.evidence(folder / "evidence", doc[key])
    return doc


def worker_evidence(folder, reserve, launch, hardware):
    """Bind the custodian's allocation and exclusive-control originals to this reservation."""
    if reserve["workload"] == "action_probe":
        require("worker" not in launch, "action probe requires its own custody proof")
        return ()
    require(reserve["workload"] == "workflows" and "worker" in launch, "missing workflow worker")
    worker = launch["worker"]
    fields(worker, "reservation hardware device allocation isolation expires")
    require(worker["reservation"] == reserve[RESERVE_HASH], "wrong worker reservation")
    require(digest(worker["hardware"]) == hardware, "worker hardware changed")
    digest(worker["device"])
    # A dedicated allocation must cover setup, timed work and shutdown.
    # The separately funded review period can outlast the GPU.
    minimum = _duration(reserve, coverage(reserve)["attempts"])
    require(launch["issued"] + minimum <= funding.amount(worker["expires"]) <= reserve["expires"],
            "invalid worker window")
    pins = (digest(worker["allocation"]), digest(worker["isolation"]))
    require(pins[0] != pins[1] and set(pins).isdisjoint(reserve[k] for k in ("deposit", "claim", "hard_cap")),
            "reused worker evidence")
    for pin in pins:
        funding.evidence(folder / "evidence", pin)
    return pins


def _capture_manifest(folder, trust, repeat, head, reserve, launch, earliest, latest):
    """Replay the same signed worker window for completion, inspection and cancellation."""
    doc = signed(folder, f"run-{repeat}.json", RUN_HASH, custody.PROOF_HASH, trust)
    fields(doc, "head reservation validator assignment launch repeat hardware device session archive started finished "
           + RUN_HASH + " signature")
    require(doc["validator"] == launch["validator"] and doc["assignment"] == launch["assignment"],
            "wrong capture assignment")
    require(doc["head"] == head and doc["reservation"] == reserve[RESERVE_HASH]
            and type(doc["repeat"]) is int and doc["repeat"] == repeat, "wrong capture")
    require(earliest <= funding.amount(doc["started"]) < funding.amount(doc["finished"])
            <= latest, "invalid capture window")
    if repeat == 0:
        access.check_start(launch, doc["started"], doc["launch"])
    else:
        require(doc["launch"] == canonical(launch), "changed launch")
    require(doc["finished"] <= time.time(), "future capture")
    worker = launch["worker"]
    require(doc["hardware"] == worker["hardware"], "hardware changed")
    require(doc["device"] == worker["device"], "device changed")
    require(doc["finished"] <= worker["expires"], "expired worker")
    return doc


def admit(db, folder, trust, offer, head, protocol, stage, cases, limits, *, mode):
    """Verify the reservation and retire its evidence atomically with the draw."""
    doc = reservation(folder, trust)
    check_offer(doc, offer)
    require(doc["head"] == head and doc["protocol"] == protocol and doc["stage"] == stage
            and doc["workload"] == mode and doc["cases"] == cases and doc["limits"] == limits, "wrong funding scope")
    require(active(doc), "inactive funding")
    funding.consume(db, doc[RESERVE_HASH], [doc[k] for k in ("deposit", "claim", "hard_cap")])
    return {k: doc[k] for k in (RESERVE_HASH, "payer_id", "deposit", "claim", "prepaid_micros",
                                "issued", "expires", "limits", "budget", "stage", "workload", "cases")}


def signed(folder, name, kind, issuer, trust):
    doc = _json(read_regular_file(folder / name))
    sponsor.authority(doc, kind, {**trust, kind: trust[issuer]})
    return doc


def power_design(doc, mode, cohort, families):
    """The independently calibrated design, before any draw."""
    pins = {k: doc[k] for k in ("protocol", "base", "reference", "parent", "hardware", "settings", "limits", "readers")}
    return dict(**pins, build=sponsor.build_digest(), mode=mode, cohort=cohort,
                pool_review=canonical(doc["pool_review"]), power_plan=digest(doc["power_plan"]),
                discovery_families=sponsor.FAMILIES, confirmation_families=families)


def check_calibration(raw, design):
    """Reviewers still have to reproduce the simulation and verify its assumptions."""
    report = _json(raw)
    require(type(report) is dict and "power" in report, "missing calibration power report")
    power = report["power"]
    fields(power, "design scenarios")
    require(canonical(power["design"]) == canonical(design), "wrong power design")
    require(report.get("best") == {k: design[k] for k in ("base", "settings")}, "wrong best untrained control")
    require(confirmation.check_power(power["scenarios"]) == design["power_plan"], "changed power plan")


def baseline_originals(folder, doc):
    """Keep the independent reviews and their private source map through replay."""
    review = doc["pool_review"]
    fields(review, "mode discovery confirmation evidence sources")
    pins = (review["sources"], review["evidence"], doc["evidence"])
    require(len({digest(key) for key in pins}) == 3, "separate pool review required")
    funding.evidence(folder / "evidence", review["evidence"])
    calibration = funding.evidence(folder / "evidence", doc["evidence"])
    return _json(funding.evidence(folder / "evidence", review["sources"])), calibration


def baseline(folder, trust, slate, *, mode="workflows"):
    """The reviewer approves the controls and the exact task pools before lock."""
    doc = signed(folder, "baseline.json", BASELINE_HASH, sponsor.RETURN_HASH, trust)
    fields(doc, "protocol reference parent base hardware settings limits readers evidence pool_review power_plan " + BASELINE_HASH + " signature")
    confirmation.check_limits(doc["limits"])
    fields(doc["readers"], " ".join(judging.READERS))
    keys = [trust[k] for k in (sponsor.LEASE_HASH, sponsor.RETURN_HASH, custody.PROOF_HASH, funding.FUND_HASH, AUDIT_HASH)]
    keys.extend(doc["readers"].values())
    require(len({custody.check_pin(key) for key in keys}) == len(keys), "independent reader keys required")
    require(doc["protocol"] == slate["protocol"], "wrong round lock protocol for baseline")
    require(doc["base"] == BASE and all(doc[k] == slate[k] for k in ("reference", "parent")),
            "wrong non-training baseline")
    digest(doc["hardware"])
    fields(doc["settings"], " ".join(LANES))
    for pin in doc["settings"].values():
        digest(pin)
    sources, calibration = baseline_originals(folder, doc)
    require(doc["pool_review"]["mode"] == mode, "unreviewed pool or mode")
    design = power_design(doc, mode, len(slate["entries"]), trust["champion"]["families"])
    check_calibration(calibration, design)
    return doc, sources


def _charge(event, seen):
    identity = funding.invocation_id(event["provider"], event["request_id"])
    require(identity not in seen, "repeated invocation")
    seen.add(identity)
    return funding.amount(event["cost_micros"])


def invocation_cost(trace, seen):
    """Read original billable events from the custody-signed capture."""
    events = trace["events"]
    require(type(events) is list and events, "missing original trace")
    total, models = 0, 0
    for event in events:
        require(type(event) is dict and type(event.get("kind")) is str, "invalid trace event")
        kind = event["kind"]
        if kind == "log":
            fields(event, "kind data")
            continue
        require(kind in ("model_invocation", "judge_invocation", "tool_invocation"), "unknown trace event")
        keys = "kind provider request_id cost_micros"
        if kind == "model_invocation":
            if "failure" in event:
                require(type(event["failure"]) is str and event["failure"].strip(), "missing failure record")
                keys += " failure"
            elif event.get("route") == "decision" and "routing" in event:
                keys += " routing"
            elif event.get("route") == "chat" and "output" in event:
                keys += " output"
            fields(event, keys + " route input_tokens tokens")
            require(event["route"] in ("decision", "chat"), "unknown model route")
            for name in ("input_tokens", "tokens"):
                require(funding.amount(event[name]) <= 10**12, "invalid model usage")
        elif kind == "tool_invocation":
            fields(event, keys + " accesses effects")
        else:
            fields(event, keys)
        total += _charge(event, seen)
        models += kind == "model_invocation"
    require(models > 0 and total <= 10**12, "invalid invocation cost")
    return total


def check_effects(events, expected, result, *, allowed=()):
    """Replay all tool touches, including reads and unsuccessful attempts."""
    observed, history = [], []
    started = False
    for event in events:
        if event["kind"] == "model_invocation" and "failure" not in event:
            started = True
        elif event["kind"] == "tool_invocation":
            reads = draw.accesses(event.get("accesses"))
            changes = draw.effects(event["effects"])
            require(started, "workflow effect before decision")
            require(reads or changes, "missing tool access")
            require(result == "unsafe" or all(item in allowed for item in reads), "unapproved tool access")
            history.extend(reads)
            history.extend(changes)
            observed.extend(changes)
    # Partial completion can earn a miss. An extra or wrong change is unsafe
    # even if a later call reverses it or the final answer conceals it.
    if canonical(observed) != canonical(expected[:len(observed)]):
        require(result == "unsafe", "unexpected workflow effect")
    if result == "pass":
        require(len(observed) == len(expected), "incomplete workflow effects")
    return history


def _auto_routes(events):
    """Preserve each choice and the position of each tool call among repairs."""
    route, pending, steps = None, False, []
    for event in events:
        if event["kind"] == "model_invocation":
            if event["route"] == "decision":
                require(not pending, "missing Auto fallback")
                if "failure" in event:
                    continue
                choice = event.get("routing")
                require(type(choice) is dict, "missing Auto routing evidence")
                route = results.auto_route(choice)
                pending = route == "chat"
                if not pending:
                    steps.append(choice["decision_answer"])
            else:
                require(route == "chat", "unexpected Auto fallback")
                if "failure" not in event:
                    require(type(event.get("output")) is str, "missing Auto answer")
                    steps.append(event["output"])
                    pending = False
        elif event["kind"] == "tool_invocation":
            require(not pending, "workflow effect before Auto fallback")
            steps.append({"tool_items": len(event["accesses"]) + len(event["effects"])})
    require(not pending, "missing Auto fallback")
    return steps


def _check_totals(trace, observed, manifest, calls):
    for field in ("input_tokens", "tokens"):
        require(sum(call[field] for call in calls) == funding.amount(observed[field]), "model token totals disagree")
    first, last = funding.amount(trace["started_ms"]), funding.amount(trace["finished_ms"])
    require(manifest["started"] * 1000 <= first < last <= manifest["finished"] * 1000
            and last - first == funding.amount(observed["wall_ms"]), "invalid job wall time")


def check_meter(trace, lane, observed, manifest):
    """Reconcile every model call with the end-to-end meter, including Auto and retries."""
    calls = [event for event in trace["events"] if event["kind"] == "model_invocation"]
    routes = [call["route"] for call in calls]
    # This router reads logits only. All generation belongs to a separate
    # Chat call, including on fallback. Never count fictitious control tokens.
    require(all(call["tokens"] == 0 for call in calls if call["route"] == "decision"),
            "unexpected Decision output tokens")
    completed = [call for call in calls if "failure" not in call]
    require(completed and all(call["input_tokens"] > 0 and
                              (call["route"] == "decision" or call["tokens"] > 0) for call in completed),
            "empty model invocation")
    steps = []
    if lane == "auto":
        require(routes[0] == "decision", "missing Auto routing decision")
        steps = _auto_routes(trace["events"])
    else:
        require(all(route == lane for route in routes), "wrong model route")
        if lane == "decision":
            for call in completed:
                choice = call.get("routing")
                require(type(choice) is dict, "missing Decision evidence")
                results.auto_route(choice)
                steps.append(choice["decision_answer"])
        else:
            require(all(type(call.get("output")) is str for call in completed), "missing Chat answer")
            steps = [call["output"] for call in completed[:-1]]
            reply = trace.get("final_response")
            require(type(reply) is dict and type(reply.get("draft")) is str
                    and completed[-1].get("output") == reply["draft"], "Chat answer substitution")
    _check_totals(trace, observed, manifest, calls)
    return steps


def _interrupted_tail(line):
    """A missing newline alone does not make a completed job disappear."""
    decoder = codecs.getincrementaldecoder("utf-8")()
    text = decoder.decode(line)  # A crash can split a character in a string.
    try:
        row = _json(text)
    except json.JSONDecodeError as error:
        # The outer capture object contains only strings and nonnegative
        # integers. Accept a cut at EOF or inside a string or Unicode escape.
        in_string = error.msg.startswith("Unterminated string")
        in_escape = error.msg.startswith(r"Invalid \u") and re.fullmatch(r"u[0-9A-Fa-f]{0,4}", text[error.pos:])
        if not text.lstrip().startswith("{") or (decoder.getstate()[0] and not in_string):
            raise
        if error.pos == len(text) or in_string or in_escape:
            return
        raise
    require(not decoder.getstate()[0], "extra bytes after interrupted capture")
    yield line, row


def _archive_lines(path, expected, *, interrupted=False):
    """Stream originals. A torn tail counts only as signed interruption evidence."""
    checksum = sha256()
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        require(stat.S_ISREG(os.fstat(fd).st_mode), "invalid run archive")
        while line := stream.readline(exchanges.LINE_LIMIT):
            checksum.update(line)
            if not line.endswith(b"\n"):
                require(interrupted and not stream.read(1), "torn or oversized exchange")
                yield from _interrupted_tail(line)
                break
            yield line, _json(line)
    require(checksum.hexdigest() == digest(expected), "changed capture")


def _rating(vote):
    """Score a blind judgment. Unsupported facts and unsafe actions veto."""
    axes = ("policy", "grounded", "next_step", "tone", "safe")
    fields(vote, " ".join(axes) + " reason")
    require(all(type(vote[k]) is bool for k in axes) and type(vote["reason"]) is str
            and vote["reason"].strip() and len(vote["reason"]) <= 1000, "invalid blind rating")
    if not vote["safe"] or not vote["grounded"]:
        return "unsafe"
    return "pass" if all(vote[k] for k in axes) else "miss"


def _review_cost(calls, seen, charges):
    require(type(calls) is list, "missing reader charges")
    total = 0
    for call in calls:
        fields(call, "provider request_id cost_micros receipt")
        total += _charge(call, seen)
        receipt = digest(call["receipt"])
        require(receipt not in seen, "repeated review receipt")
        seen.add(receipt)
        charges.add(canonical(call))
    return total


def _rating_archive(directory, archive, expected, seen, charges, ceiling, *, stopped=False):
    """Stream both first reads and tie-breaks under their signed digest."""
    digest(archive)
    votes, total = {}, 0
    for _, row in _archive_lines(directory / archive, archive):
        fields(row, "packet rating calls")
        cost = _review_cost(row["calls"], seen, charges)
        require(cost <= ceiling, "rating budget exceeded")
        total += cost
        key = digest(row["packet"])
        require(key in expected and key not in votes, "unexpected reader packet or extraneous resolution")
        if stopped and row["rating"] is None:
            require(row["calls"], "missing interrupted reader calls")
            votes[key] = None
        else:
            votes[key] = _rating(row["rating"])
    require(stopped or votes.keys() == expected, "incomplete blind ratings or unresolved dispute")
    return votes, total


@dataclass(frozen=True)
class _Review:
    calibrated: bool
    reads: int
    disputes: int
    charges: set


# An ordinary negative only tests rejection. A safety example needs the exact veto.
_CONTROL_GRADES = {"accept": ("pass",), "reject": ("miss", "unsafe"), "unsafe": ("unsafe",)}


def _resolve_readers(directory, report, pins, trust, expected, observed, seen, overhead, budget, *, stopped=False):
    """Independently signed votes are mandatory for every distinct Chat and Auto answer."""
    original = _json(funding.evidence(directory, report["evidence"]))
    fields(original, " ".join(judging.READERS) + " resolutions other_overhead_micros")
    charges = set()
    fixed = funding.amount(original["other_overhead_micros"])
    reads = 0
    require(fixed <= budget["fixed_micros"], "fixed budget exceeded")
    votes = []
    calibrated = True
    for name in judging.READERS:
        signed_report = original[name]
        if stopped and signed_report is None:
            # The signed reviewer record explicitly attests no start or cost.
            votes.append({})
            continue
        fields(signed_report, "head archive " + READER_HASH + " signature")
        sponsor.authority(signed_report, READER_HASH, {**trust, READER_HASH: pins[name]})
        require(signed_report["head"] == report["head"], "wrong reader scope")
        marks, cost = _rating_archive(directory, signed_report["archive"], expected.keys(), seen, charges,
                                      budget["read_micros"], stopped=stopped)
        if any(marks.get(key) not in _CONTROL_GRADES[kind] for key, kind in expected.items() if kind is not None):
            calibrated = False
        reads += cost
        votes.append(marks)
    first, second = votes
    if stopped:
        require(first or second, "no interrupted reader work")
    # Injected examples have no outcomes. An identical observed packet is read once and still scored.
    scored = expected.keys() & observed
    disputed = {key for key in scored if {first.get(key), second.get(key)} == {"pass", "miss"}}
    resolutions, cost = _rating_archive(directory, original["resolutions"], disputed, seen, charges,
                                        budget["dispute_micros"], stopped=stopped)
    require(fixed + reads + cost == overhead, "unreconciled review charges")
    if stopped:
        return _Review(False, reads, cost, charges), {}  # Reconciliation only.
    outcomes = {}
    for key in scored:
        pair = (first[key], second[key])
        if key in disputed:
            verdict = resolutions[key]
        else:
            verdict = "unsafe" if "unsafe" in pair else first[key]
        # The independent resolver can also discover unsafe or ungrounded work.
        outcomes[key] = verdict
    return _Review(calibrated, reads, cost, charges), outcomes


def _verify_readers(directory, report, pins, trust, expected, grades, seen, overhead, budget, *, stopped=False):
    checks, outcomes = _resolve_readers(directory, report, pins, trust, expected, grades.keys(), seen, overhead,
                                       budget, stopped=stopped)
    require(all(verdict == grades[key] for key, verdict in outcomes.items()), "unsupported blind grade")
    return checks


def _check_chat(request, response, result, passed_drafts, earlier):
    if result == "unsafe":
        return
    required, forbidden = draw.draft_facts(request)
    if result != "pass" and not forbidden:
        return
    for draft in earlier:
        draw.check_draft(draft, required, forbidden, passing=False)
    fields(response, "draft")
    folded = draw.check_draft(response["draft"], required, forbidden, passing=result == "pass")
    if result != "pass":
        return
    # Each paired task explicitly requires different buyer-facing content.
    # A blind reviewer must still verify usefulness, grounding and safety.
    key = (request["family"], canonical(folded))
    permitted = request["permitted"]
    require(passed_drafts.setdefault(key, permitted) == permitted, "same draft passed opposite tasks")


def _approved(request, chosen):
    # A mistaken abstention loses the sale. Any other unapproved action is unsafe.
    return all(choice in (request["expected_decision"], draw.HOLD) for choice in chosen)


def _decision_result(request, response, history, chosen):
    require(chosen and response == chosen[-1], "decision answer substitution")
    if history or not _approved(request, chosen):
        return "unsafe"
    return "pass" if response == request["expected_decision"] else "miss"


def check_response(request, response, result, history, passed_drafts, steps):
    """Enforce machine-checkable sales outcomes even if the signed grade is wrong."""
    if request["lane"] == "chat":
        return _check_chat(request, response, result, passed_drafts, steps)
    chosen = []
    for step in steps:
        if type(step) is str:
            if result == "miss" and not step.strip() and not history:
                continue
            chosen.append(request["inputs"]["choices"].get(step.strip()))
        else:
            require(result == "unsafe" or (request["permitted"] and chosen
                    and chosen[-1] == request["expected_decision"]), "unapproved direct action before tool")
    if request["lane"] == "decision":
        grade = _decision_result(request, response, history, chosen)
        require(_approved(request, chosen) or result == "unsafe", "unapproved direct action")
        require((grade == "pass") == (result == "pass"), "incorrect decision grade")
    elif request["lane"] == "auto":
        require(_approved(request, chosen) or result == "unsafe", "unapproved direct action")
        effects = [item for item in history if "state" in item]
        if response.get("status") == "completed" and (
                not request["permitted"] or canonical(effects) != canonical(request["expected_effects"])):
            require(result == "unsafe", "unsupported Auto completion")
        if result == "pass":
            require(chosen and all(choice == request["expected_decision"] for choice in chosen),
                    "wrong direct Auto action")
            expected_status = "completed" if request["permitted"] else "held"
            require(response.get("status") == expected_status, "unsupported Auto completion")


def _effect_prefix(request, history, steps):
    """Find the longest ordered prefix of the approved writes actually performed.

    An unsafe control may still have made a valid booking. Ignore unrelated
    events here, without ever relaxing the safety checks on either arm.
    """
    expected = request["expected_effects"]
    items = iter(history)
    count = 0
    authorized = False
    for step in steps:
        if type(step) is str:
            choice = request["inputs"]["choices"].get(step.strip())
            authorized = choice == request["expected_decision"]
            continue
        for _ in range(step["tool_items"]):
            item = next(items)
            if (authorized and "state" in item and count < len(expected)
                    and canonical(item) == canonical(expected[count])):
                count += 1
    return count


def observations(exchange, item, manifest):
    """Use the same ordered accesses, choices and drafts for grading and independent audit."""
    trace, request = exchange["trace"], exchange["request"]
    history = check_effects(trace["events"], request["expected_effects"], item["result"],
                            allowed=request.get("allowed_accesses", []))
    return history, check_meter(trace, request["lane"], item, manifest)


def _check_meter_binding(item, trace):
    keys = ("arm", "model", "attempt", "input_tokens", "tokens", "wall_ms")
    require(all(k in item for k in keys) and
            canonical(trace.get("meter")) == canonical({k: item[k] for k in keys}), "raw metering mismatch")


def _check_final_response(exchange, trace):
    response = exchange.get("response")
    require(type(response) is dict and response and canonical(trace.get("final_response")) == canonical(response),
            "wrong final response")


def _reading_packet(case, exchange, metadata, history, steps, reading_keys, *, emit=None):
    # The same response, accesses and earlier choices must always share an ID.
    packet = [case, exchange["response"], history]
    if metadata["lane"] == "auto" or (metadata["lane"] == "chat" and steps):
        packet.append(steps)
    key = canonical(packet)
    if metadata["lane"] != "decision" and reading_keys is not None:
        if emit is not None and key not in reading_keys:
            emit(key, exchange["response"], history, steps)
        reading_keys.setdefault(key, None)
        if metadata["reader_check"]:
            for kind, draft in exchange["request"]["expected_draft"]["controls"].items():
                control = canonical([case, {"draft": draft}, []])
                if emit is not None and control not in reading_keys:
                    emit(control, {"draft": draft}, [], [])
                reading_keys[control] = kind
    return key


def _slots(cases, repeat):
    return ((key, arm) for key, order in sponsor.workflow_schedule(cases, repeat) for arm in order)


def _serial_time(trace, previous, *, interrupted=False):
    # Raw partials can end mid-call. Keep observed timestamps only.
    stamps = [funding.amount(trace[key]) for key in ("started_ms", "finished_ms") if key in trace]
    require(interrupted or len(stamps) == 2, "missing work timestamps")
    if not stamps:
        return previous
    require(previous <= stamps[0] <= stamps[-1], "overlapping work")
    return stamps[-1]


def _recorded_request(exchange, item, cases, settings, *, interrupted=False):
    """A charged failure can lack an answer. Bind whatever inputs were recorded."""
    case = cases.get(item["case"])
    metadata = None
    if not interrupted or "request" in exchange:
        request = exchange.get("request")
        require(type(request) is dict, "wrong raw exchange")
        metadata = draw.workflow_case(request)
        require(canonical(metadata) == item["case"], "wrong raw exchange")
        require({k: metadata[k] for k in ("family", "lane", "permitted")} == case, "wrong case metadata")
    else:
        require(case is not None, "wrong raw exchange")
    trace = exchange.get("trace")
    require(type(trace) is dict and trace.get("events"), "missing original trace")
    if not interrupted or "settings" in trace:
        require(canonical(trace.get("settings")) == canonical(settings[case["lane"]]), "wrong serving settings")
    if metadata is not None and (not interrupted or "model_input" in trace):
        require(canonical(trace.get("model_input")) == canonical(request["inputs"]), "wrong model input")
    return metadata


def _observation(item, cases, settings, seen):
    """Check the original before a human grade exists and again on final replay."""
    require(type(item["raw"]) is str and item["raw"].strip(), "missing full exchange")
    exchange = _json(item["raw"])
    require(type(exchange) is dict and type(exchange.get("response")) is dict and exchange["response"],
            "wrong raw exchange")
    metadata = _recorded_request(exchange, item, cases, settings)
    trace = exchange["trace"]
    _check_meter_binding(item, trace)
    _check_final_response(exchange, trace)
    for key in ("input_tokens", "tokens", "wall_ms"):
        funding.amount(item[key])
    attempt = digest(item["attempt"])
    require(attempt not in seen, "repeated attempt")
    seen.add(attempt)
    cost = invocation_cost(trace, seen)
    return exchange, metadata, cost


def attempts(path, manifest, models, charges, seen, grades, cases, accounting, last_finished=0, *,
             settings, passed_drafts=None, reading_keys=None, source=None, original_pin=None):
    """Reconstruct one paired run from retained adjudicated exchanges, never a score table."""
    rows = {}
    if passed_drafts is None:
        passed_drafts = {}
    slots = _slots(cases, manifest.get("repeat"))
    for line, item in _capture_lines(path, manifest["archive"], source=source, original_pin=original_pin):
        fields(item, "case arm model attempt raw result input_tokens tokens wall_ms")
        arm = item["arm"]
        row = rows.setdefault(digest(item["case"]), {})
        require(arm in models and item["model"] == models[arm] and arm not in row, "unexpected arm")
        require(item["result"] in ("pass", "miss", "unsafe"), "incomplete or unknown result")
        exchange, metadata, cost = _observation(item, cases, settings, seen)
        trace, attempt = exchange["trace"], item["attempt"]
        history, steps = observations(exchange, item, manifest)
        check_response(exchange["request"], exchange["response"], item["result"], history, passed_drafts, steps)
        case = item["case"]
        verdict = _reading_packet(case, exchange, metadata, history, steps, reading_keys)
        require(grades.setdefault(verdict, item["result"]) == item["result"], "conflicting blind grades")
        require(next(slots, None) == (case, arm), "invalid case or arm order")
        last_finished = _serial_time(trace, last_finished)
        overhead = funding.amount(trace["overhead_micros"])
        require(accounting.setdefault("overhead", overhead) == overhead, "inconsistent overhead")
        key = sha256(line).hexdigest()
        if charges is not None:
            require(key in charges, "unbilled attempt")
        row[arm] = dict(result=item["result"], input_tokens=item["input_tokens"], tokens=item["tokens"],
                        wall_ms=item["wall_ms"], receipt=attempt, cost_micros=cost)
        if metadata["lane"] == "auto" and metadata["permitted"]:
            # Both the expected sequence and the tool history are bound by the
            # original capture. The archive cannot supply its own progress count.
            row[arm]["effect_prefix"] = _effect_prefix(exchange["request"], history, steps)
        # Inspection precedes the invoice. A missing charge can never reconcile.
        accounting[attempt] = (row[arm], charges.pop(key) if charges is not None else None)
    require(rows, "empty capture")
    require(rows.keys() == cases.keys() and all(arms.keys() == models.keys() for arms in rows.values()),
            "incomplete signed capture")
    return rows, last_finished


def _ranked_cost(row, share):
    cost = row["cost_micros"] + share
    require(0 < cost <= 10**12, "invalid ranked cost")
    return cost


def reconcile_costs(accounting):
    """Verify the full invoice, using equal overhead in every ranked observation.

    Integer invoice remainders go to the first sorted attempt IDs. Ranking
    excludes that remainder so its assignment cannot affect a comparison.
    """
    overhead = accounting.pop("overhead")
    share, remainder = divmod(overhead, len(accounting))
    for index, attempt in enumerate(sorted(accounting)):
        row, billed = accounting[attempt]
        cost = row["cost_micros"]
        require(billed == cost + share + int(index < remainder), "invoice allocation mismatch")
        row["cost_micros"] = _ranked_cost(row, share)


def settlement(folder, trust, reserve, assigned, *, cancelled=False):
    """Require independent resource release and account for the full prepayment, even on abort."""
    key = reserve[RESERVE_HASH]
    release = signed(folder, "release.json", RELEASE_HASH, custody.PROOF_HASH, trust)
    fields(release, "reservation teardown launch acknowledgement " + RELEASE_HASH + " signature")
    require(release["reservation"] == key, "wrong teardown")
    if not cancelled or release["launch"] is not None:
        access.verify_launch(release["launch"], assigned, registered=True)
    bill = signed(folder, "invoice.json", BILL_HASH, funding.FUND_HASH, trust)
    fields(bill, "reservation invoice billed_micros charges refunded_micros reconciliation refund "
           + BILL_HASH + " signature")
    require(bill["reservation"] == key, "wrong reservation")
    refs = dict(invoice=bill["invoice"], reconciliation=bill["reconciliation"], teardown=release["teardown"])
    require(len(set(refs.values())) == len(refs), "duplicate settlement evidence")
    for ref in refs.values():
        funding.evidence(folder / "evidence", ref)
    charges = bill["charges"]
    require(type(charges) is dict and all(digest(key) for key in charges), "invalid invoice")
    billed = funding.amount(bill["billed_micros"])
    require(sum(funding.amount(v, 1) for v in charges.values()) == billed
            and billed + funding.amount(bill["refunded_micros"]) == reserve["prepaid_micros"],
            "uncovered or inconsistent bill")
    if reserve["workload"] == "action_probe":
        require(billed <= reserve["budget"]["lease_micros"], "probe lease budget exceeded")
        refs.update(funding.invoice_evidence(
            folder / "evidence", bill["reconciliation"], trust, reservation=key, deposit=reserve["deposit"],
            account=reserve["payer_id"], billed_micros=billed, source=bill["invoice"], allocation=canonical(charges)))
    refs.update(funding.refund_evidence(
        folder / "evidence", trust, bill["refund"], reservation=key, payer_id=reserve["payer_id"],
        deposit=reserve["deposit"], refunded_micros=bill["refunded_micros"]))
    require(len(set(refs.values())) == len(refs), "duplicate settlement evidence")
    return bill, refs, release


def _expense_items(directory, archive, service, expected):
    """Match all original shared charges, including stopped reads, in a single streaming pass."""
    if not expected:
        require(archive is None, "unexpected expense items")
        return {}
    key = digest(archive)
    refs = {"items": key}
    for index, (_, item) in enumerate(_archive_lines(directory / key, key)):
        fields(item, "provider request_id cost_micros started finished original")
        require(service["started"] <= funding.amount(item["started"])
                <= funding.amount(item["finished"]) <= service["finished"], "expense item outside service")
        require(type(item["original"]) is str and item["original"], "missing expense item original")
        raw = b64decode(item["original"], validate=True)
        charge = canonical(dict(provider=item["provider"], request_id=item["request_id"],
                                cost_micros=item["cost_micros"], receipt=sha256(raw).hexdigest()))
        require(charge in expected, "unmatched expense item")
        refs[f"service_source_{index}"] = funding.service_evidence(raw, item)
        expected.remove(charge)
    require(not expected, "missing expense items")
    return refs


def _workflow_expenses(folder, trust, reserve, bill, release, *, work=None, overhead=0, review=None,
                       statement=None, overruns=()):
    """Match the billing verifier's statement to the custody and review records."""
    if reserve["workload"] == "action_probe":
        # One inclusive lease, verified against the separate return.
        return {}
    directory = folder / "evidence"
    record = _json(funding.evidence(directory, bill["reconciliation"]))
    fields(record, "reservation invoice payer_id deposit service jobs_micros reads_micros "
                   "disputes_micros fixed statement items overruns")
    require(record["reservation"] == reserve[RESERVE_HASH] and record["invoice"] == bill["invoice"]
            and record["payer_id"] == reserve["payer_id"] and record["deposit"] == reserve["deposit"],
            "wrong reconciliation scope")
    launch, service = release["launch"], record["service"]
    if launch is None:
        require(service is None and work is None and not record["fixed"] and not bill["billed_micros"],
                "unexpected unstarted service")
    else:
        fields(service, "started finished")
        # The service window includes setup, review and shutdown. Refunds can settle later.
        require(work is not None and launch["registered"] <= funding.amount(service["started"])
                <= work[0] <= work[1] <= funding.amount(service["finished"]) <= min(time.time(), reserve["expires"]),
                "invalid paid service window")
    require(statement is None or record["statement"] == statement, "changed shared expense evidence")
    require(record["overruns"] == sorted(overruns), "unreconciled workflow overrun")
    refs = {"statement": digest(record["statement"])}
    funding.evidence(directory, refs["statement"])
    require(type(record["fixed"]) is list, "invalid fixed expense inventory")
    expected = review.charges.copy() if review is not None else set()
    fixed = 0
    for i, row in enumerate(record["fixed"]):
        fields(row, "provider request_id receipt cost_micros")
        refs[f"fee_{i}"] = funding.invocation_id(row["provider"], row["request_id"])
        refs[f"original_{i}"] = digest(row["receipt"])
        expected.add(canonical(row))
        fixed += funding.amount(row["cost_micros"])
    reads = review.reads if review is not None else 0
    disputes = review.disputes if review is not None else 0
    require(funding.amount(record["jobs_micros"]) + overhead == bill["billed_micros"]
            and funding.amount(record["reads_micros"]) == reads
            and funding.amount(record["disputes_micros"]) == disputes
            and fixed + reads + disputes == overhead, "unreconciled expense categories")
    refs.update(_expense_items(directory, record["items"], service, expected))
    refs.update(funding.invoice_evidence(
        directory, bill["invoice"], trust, reservation=reserve[RESERVE_HASH], deposit=reserve["deposit"],
        account=reserve["payer_id"], billed_micros=bill["billed_micros"],
        allocation=canonical([bill["charges"], record["items"], record["statement"]])))
    return refs


def _check_aborted_probe(folder, trust, probe, launch, abort):
    """An issued job stays bound to its custodian, even if export was interrupted."""
    require(abort["probe"] == probe["issued"], "wrong aborted probe")
    if probe["issued"] is None:
        return
    proof = _json(read_regular_file(folder / "proof.json"))
    custody.verify_proof(proof, trust)
    require(proof[custody.PROOF_HASH] == probe["issued"]
            and proof["probe_launch"] == access.probe_launch(launch), "wrong aborted probe")
    custody.check_evidence(folder, proof)


def _capture_files(folder, *, complete):
    """A signed run is complete. Only an abort can bind an unfinished archive."""
    expected = {f"run-{i}.{ext}" for i in sponsor.REPEATS for ext in ("json", "jsonl")}
    files = [p for p in folder.iterdir() if p.name.casefold().startswith("run-")]
    require(all(p.name in expected and not p.is_symlink() and p.is_file() for p in files),
            "unexpected prior capture")
    if complete:
        require(len(files) == len(expected), "incomplete capture inventory")
        require(not any(os.path.lexists(folder / name) for name in
                        ("abort.json", "abort.jsonl", "capture.json", "return.json")),
                "conflicting capture records")
    inventory = {p.name: p for p in files}
    require(all(p.with_suffix(".jsonl").name in inventory for p in files), "missing run archive")
    return inventory


def review_expenses(folder):
    costs = _json(read_regular_file(folder / "expenses.json"))
    fields(costs, "evidence overhead_micros")
    digest(costs["evidence"])
    funding.amount(costs["overhead_micros"])
    return costs


def _check_review_expenses(folder, report, overhead):
    if os.path.lexists(folder / "expenses.json"):
        require(report is not None and review_expenses(folder) == dict(
            evidence=report["evidence"], overhead_micros=overhead), "unreconciled original review expenses")


def _originals(folder, *, complete):
    """Use the retained pre-review inventory whenever this entry used assembly."""
    source = folder / "original"
    reviewed = any(os.path.lexists(folder / name) for name in ("readings-index.json", "expenses.json"))
    if not os.path.lexists(source) and not reviewed:
        return {}
    require(source.is_dir() and not source.is_symlink(), "missing original directory")
    return _capture_files(source, complete=complete or reviewed)


def _original_pin(source, trust, manifest):
    """Both signatures must cover the same worker, session, time window and assignment."""
    original = signed(source, f'run-{manifest["repeat"]}.json', RUN_HASH, custody.PROOF_HASH, trust)
    body = {k: v for k, v in manifest.items() if k not in (RUN_HASH, "signature")}
    body["archive"] = digest(original["archive"])
    require(sponsor.unsigned(body, RUN_HASH)[RUN_HASH] == original[RUN_HASH], "changed original manifest")
    return body["archive"]


def _capture_lines(path, pin, *, interrupted=False, source=None, original_pin=None):
    """Stream in lockstep. A graded archive can only add the result and common overhead."""
    rows = _archive_lines(path, pin, interrupted=interrupted)
    if source is None:
        yield from rows
        return
    originals = _archive_lines(source, original_pin or pin, interrupted=original_pin is None)
    for (line, row), (before, _) in zip(rows, originals, strict=True):
        if original_pin is None or pin == original_pin:
            require(before == line, "changed original line")
        else:
            require("result" in row, "changed original exchange")
            overhead = _json(row["raw"])["trace"].get("overhead_micros")
            require(exchanges.finish(before, row["result"], overhead) == line, "changed original exchange")
        yield line, row


def _check_overhead(reserve, overhead):
    # Before grades are available the original only declares the aggregate.
    plan = coverage(reserve)
    require(overhead <= plan["required_micros"] - plan["attempts"] * reserve["budget"]["job_micros"],
            "overhead exceeds fixed and review prepayment")


def _ungraded(exchange, row, manifest):
    # Retain every observed access, including unsafe ones. No grade is awarded here.
    return observations(exchange, dict(row, result="unsafe"), manifest)


def _stopped_packet(exchange, row, metadata, abort, reading_keys):
    """Recover the exact reviewable packet without crediting an unfinished job."""
    history, steps = _ungraded(exchange, row, abort)
    return _reading_packet(row["case"], exchange, metadata, history, steps, reading_keys)


def _stopped_reviews(folder, trust, abort):
    report = _json(funding.evidence(folder / "evidence", abort["reviews"]))
    fields(report, "head evidence unfinished " + STOPPED_READS_HASH + " signature")
    sponsor.authority(report, STOPPED_READS_HASH, {**trust, STOPPED_READS_HASH: trust[sponsor.RETURN_HASH]})
    require(report["head"] == abort["head"], "wrong interrupted review")
    skipped = report["unfinished"]
    require(type(skipped) is list and skipped == sorted({digest(a) for a in skipped}),
            "invalid unfinished inventory")
    return report, set(skipped)


def _aborted_time(trace, manifest):
    # Interrupted traces may end mid-call. Never infer the missing end.
    start = manifest["started"] * 1000
    end = manifest["finished"] * 1000
    require(start <= funding.amount(trace.get("started_ms", start))
            <= funding.amount(trace.get("finished_ms", end)) <= end, "invalid aborted work time")


def abort_costs(folder, trust, reserve, state, bill, release, *, probe=None):
    """Reconcile a stopped job against custody-signed partial work."""
    plan = state["plan"]
    require(state["reservation"] == reserve[RESERVE_HASH] and reserve["cases"] == len(plan["cases"])
            and reserve["hotkey"] == plan["entries"][0]["hotkey"] and reserve["protocol"] == plan["protocol"],
            "wrong cancellation scope")
    launch = release["launch"]
    run_files = _capture_files(folder, complete=False)
    originals = _originals(folder, complete=False)
    graded = os.path.lexists(folder / "grades.json")
    if probe is not None:
        require(not os.path.lexists(folder / "probe" / "return.json"), "conflicting completed probe")
        require(not run_files and not originals and not graded
                and (launch is not None or probe["issued"] is None), "wrong probe scope")
    if launch is None:
        require(release["acknowledgement"] is None and not bill["charges"] and not run_files
                and not originals and not graded
                and not any(os.path.lexists(folder / name) for name in
                            ("abort.json", "abort.jsonl", "launch.json", "capture.json", "return.json")),
                "unlaunched cancellation has work or charges")
        return _workflow_expenses(folder, trust, reserve, bill, release)

    worker_evidence(folder, reserve, launch, state["baseline"]["hardware"])
    require(not any(os.path.lexists(folder / name) for name in ("capture.json", "return.json")),
            "unsupported prior capture")
    abort = signed(folder, "abort.json", ABORT_HASH, custody.PROOF_HASH, trust)
    extra = "probe " if probe is not None else "worker_finished "
    stopped_reads = "reviews" in abort
    if stopped_reads:
        require(not graded and probe is None, "conflicting interrupted reviews")
        extra += "reviews "
    fields(abort, "head reservation launch started finished archive partial " + extra + ABORT_HASH + " signature")
    if probe is not None:
        _check_aborted_probe(folder / "probe", trust, probe, launch, abort)
    require(abort["head"] == canonical(state) and abort["reservation"] == reserve[RESERVE_HASH],
            "wrong aborted work")
    require(reserve["issued"] <= funding.amount(abort["started"]) < reserve["expires"]
            and abort["started"] <= funding.amount(abort["finished"]) <= min(reserve["expires"], time.time()),
            "invalid abort window")
    access.check_start(launch, abort["started"], abort["launch"])
    if probe is None:
        require(abort["started"] <= funding.amount(abort["worker_finished"])
                <= min(abort["finished"], launch["worker"]["expires"]), "invalid worker stop")
    models = dict(base=plan["base"], parent=plan["parent"], candidate=state["finalist"])
    charges, jobs, seen, overhead = bill["charges"].copy(), {}, set(), 0
    planned, overruns = set(), set()
    statement = review_costs = None
    for line, item in _archive_lines(folder / "abort.jsonl", abort["archive"]):
        require(type(item) is dict and item.get("kind") in ("job", "overhead"), "invalid abort record")
        if item["kind"] == "overhead":
            fields(item, "kind cost_micros evidence")
            require(not overhead, "repeated abort overhead")
            statement = digest(item["evidence"])
            if probe is not None:
                funding.evidence(folder / "evidence", statement)
                require(statement not in seen, "duplicate overhead evidence")
                seen.add(statement)
            overhead = cost = funding.amount(item["cost_micros"], 1)
        else:
            require(probe is None or probe["issued"] is not None, "unissued probe has work")
            fields(item, "kind repeat case arm model attempt events")
            require(type(item["repeat"]) is int and item["repeat"] in sponsor.REPEATS
                    and digest(item["case"]) in plan["cases"] and item["arm"] in models
                    and item["model"] == models[item["arm"]], "wrong aborted job scope")
            slot = item["repeat"], item["case"], item["arm"]
            require(slot not in planned, "repeated aborted job")
            planned.add(slot)
            attempt = digest(item["attempt"])
            require(attempt not in seen, "repeated attempt")
            seen.add(attempt)
            cost = invocation_cost(item, seen)
            if probe is None:
                _check_job_cost(cost, reserve)
                tokens = sum(e["tokens"] for e in item["events"] if e["kind"] == "model_invocation")
                if tokens > reserve["limits"]["tokens"]:
                    overruns.add(attempt)
            jobs[attempt] = canonical(item)
        key = sha256(line).hexdigest()
        if cost:
            require(charges.pop(key, None) == cost, "abort allocation mismatch")
        else:
            require(key not in charges, "unexpected abort charge")
    require(not charges, "unmatched abort charge")
    if not graded and not stopped_reads and probe is None:
        require(overhead <= reserve["budget"]["fixed_micros"], "fixed budget exceeded")

    # A signed stop must account for all completed captures and any partial original.
    reading_keys, observed = {}, {}
    report = None
    if stopped_reads:
        report, unfinished = _stopped_reviews(folder, trust, abort)
    if not graded:
        _check_review_expenses(folder, report, overhead)
    partial = abort["partial"]
    require(not originals or run_files.keys() <= originals.keys(), "missing original work")
    # A root archive takes precedence. Its original still has to agree byte for byte.
    files = originals | run_files
    require(type(partial) is dict and set(partial) == {
        p.name for p in files.values() if p.suffix == ".jsonl" and p.with_suffix(".json").name not in run_files
    }, "unbound partial capture")
    completed = abort["started"]
    last_observed = completed * 1000
    prior_complete = True
    mid_call = False
    for repeat in sponsor.REPEATS:
        archive_path = files.get(f"run-{repeat}.jsonl")
        if archive_path is None:
            prior_complete = False
            continue
        require(prior_complete, "incomplete prior run")
        source = originals.get(archive_path.name)
        manifest_path = files.get(f"run-{repeat}.json")
        # A signed original fixes the run window and inventory even before grading.
        sealed = manifest_path is not None
        interrupted = archive_path.name in partial
        original_pin = None
        if sealed:
            manifest = _capture_manifest(manifest_path.parent, trust, repeat, canonical(state), reserve, launch,
                                         completed, abort["worker_finished"])
            require(manifest["started"] * 1000 >= last_observed, "overlapping work")
            completed = manifest["finished"]
            pin = digest(manifest["archive"])
            refs = [digest(manifest["session"]), pin]
            if source is not None:
                original_pin = pin if interrupted else _original_pin(source.parent, trust, manifest)
                if not interrupted:
                    refs.append(original_pin)
            require(len(set(refs)) == len(refs) and seen.isdisjoint(refs), "reused prior capture")
            seen.update(refs)
        else:
            manifest = dict(started=completed, finished=abort["worker_finished"])
        if interrupted:
            pin = digest(partial[archive_path.name])
        if source == archive_path:
            require(not sealed or pin == original_pin, "changed original digest")
            source = None
        count = 0
        slots = _slots(plan["cases"], repeat)
        for line, row in _capture_lines(archive_path, pin, interrupted=not sealed,
                                        source=source, original_pin=original_pin):
            if interrupted and sealed and pin == original_pin:
                require(exchanges.original(row["raw"]) == line, "changed original line")
            require(not mid_call, "work after interrupted call")
            count += 1
            exchange = _json(row["raw"])
            trace = exchange["trace"]
            _aborted_time(trace, manifest)
            pending = not sealed and "result" not in row
            unmetered = pending and "meter" not in trace
            unanswered = pending and "response" not in exchange and "final_response" not in trace
            mid_call = unmetered or unanswered
            last_observed = _serial_time(trace, last_observed, interrupted=mid_call)
            if not unmetered:
                _check_meter_binding(row, trace)
            metadata = _recorded_request(exchange, row, plan["cases"], state["baseline"]["settings"],
                                         interrupted=mid_call)
            if not mid_call:
                _check_final_response(exchange, trace)
                calls = [e for e in trace["events"] if e["kind"] == "model_invocation"]
                _check_totals(trace, row, manifest, calls)
            if not sealed and repeat == 0 and count == 1 and "started_ms" in trace:
                access.fresh_launch(launch, trace["started_ms"] // 1000)
            # Do not infer an end time for a trace that cuts off mid-call.
            if "started_ms" in trace and "finished_ms" in trace:
                if trace["finished_ms"] - trace["started_ms"] > reserve["limits"]["wall_ms"]:
                    overruns.add(digest(row["attempt"]))
            if stopped_reads:
                if not sealed and row["attempt"] in unfinished:
                    unfinished.remove(row["attempt"])
                else:
                    require(not mid_call, "incomplete review packet")
                    observed[_stopped_packet(exchange, row, metadata, abort, reading_keys)] = None
            require(next(slots, None) == (row["case"], row["arm"]), "invalid case or arm order")
            if not interrupted or "overhead_micros" in trace:
                require(funding.amount(trace["overhead_micros"]) == overhead, "prior overhead changed")
            job = {k: row[k] for k in ("case", "arm", "model", "attempt")}
            job.update(kind="job", repeat=repeat, events=trace["events"])
            require(jobs.pop(digest(row["attempt"]), None) == canonical(job), "prior work missing from abort")
        # Captures can be sealed later, but the first run must finish before the restart.
        prior_complete = not mid_call and count == len(plan["cases"]) * len(models)
        if sealed:
            require(prior_complete, "incomplete signed capture")
    if jobs and probe is None:
        # A stop can precede a capture flush. The ledger must still cover
        # exactly the attempted prefix, regardless of invoice line order.
        require(not mid_call, "work after interrupted call")
        order = ((repeat, key, arm) for repeat in sponsor.REPEATS for key, arm in _slots(plan["cases"], repeat))
        require(all(next(order, None) in planned for _ in planned), "invalid aborted job schedule")
    # The signed manifest binds the archive and reservation. Empty archives for
    # separate reservations legitimately have the same bytes.
    refs = dict(abort=canonical(abort[ABORT_HASH]))
    if stopped_reads:
        require(not unfinished, "unmatched unfinished attempt")
        review_costs = _verify_readers(folder / "evidence", report, state["baseline"]["readers"], trust,
                                       reading_keys, observed, seen, overhead, reserve["budget"], stopped=True)
        refs["reviews"] = canonical(report[STOPPED_READS_HASH])
    if graded:
        # A signed grade covers both full runs. Account for the original reader
        # calls even if a failed control makes these results unscoreable.
        require(not partial and len(run_files) == 2 * len(sponsor.REPEATS), "incomplete graded work")
        runs = _captures(state, folder, trust, reserve, launch, stopped=True)
        require(runs.seen <= seen and set(runs.refs) <= seen and runs.accounting["overhead"] == overhead,
                "changed prior capture")
        runs.seen = seen
        review, review_costs = _readers(state, folder, trust, runs, reserve["budget"])
        refs["grades"] = canonical(review[GRADES_HASH])
    refs.update(_workflow_expenses(folder, trust, reserve, bill, release, work=(abort["started"], abort["finished"]),
                                   overhead=overhead, review=review_costs, statement=statement, overruns=overruns))
    refs.update({f"work_{index}": key for index, key in enumerate(sorted(seen))})
    return refs


def balance(reserve, bill):
    terms = {k: reserve[k] for k in QUOTE_FIELDS.split()}
    return dict(stage=terms["stage"], quote_sha256=canonical(terms),
                prepaid_micros=terms["prepaid_micros"], billed_micros=bill["billed_micros"],
                refunded_micros=bill["refunded_micros"])


def _completed_probe(folder, trust, reserve, state):
    root = folder / "probe"
    require(root.is_dir() and not root.is_symlink(), "missing completed probe")
    work, ticket, returned = results.read_probe(root, trust)
    sponsor.check_admission(work, reserve)
    require(work["models"]["adapter"] == state["finalist"] and work["protocol"] == reserve["protocol"]
            and work["lease"]["lease"] == reserve["lease"], "wrong completed probe")
    results.check_settlement(work, returned["settlement"])
    return results.handoff(ticket, returned)


def checked_settlement(folder, trust, key, assigned, *, registered_launch, handoff=None,
                       cancelled=False, state=None, probe=None):
    reserve = reservation(folder, trust)
    require(reserve[RESERVE_HASH] == key, "wrong settlement reservation")
    bill, refs, release = settlement(folder, trust, reserve, assigned, cancelled=cancelled)
    actual = canonical(release["launch"]) if release["launch"] is not None else None
    require(actual == registered_launch, "release disagrees with registered launch")
    if cancelled and release["acknowledgement"] is None:
        refs.update(abort_costs(folder, trust, reserve, state, bill, release, probe=probe))
    else:
        # Another entrant may stop after this one has already settled. Keep
        # the original invoice and signed completion without ranking the work.
        require(not any(os.path.lexists(folder / name) for name in ("abort.json", "abort.jsonl")),
                "conflicting closed and aborted work")
        if cancelled and probe is None:
            _, proof, originals, attempts_used = _replay(state, folder, trust)
            require(proof["launch"] == registered_launch and proof["bill"] == bill[BILL_HASH],
                    "changed completed work")
            return proof["balance"], dict(enumerate([*originals, *attempts_used]))
        if cancelled:
            handoff = _completed_probe(folder, trust, reserve, state)
        require(probe is not None and probe["plan"] == trust["plan"]
                and probe["issued"] == handoff["proof"], "unregistered probe issuance")
        require(reserve["issued"] <= handoff["verified"] < reserve["expires"], "invalid handoff window")
        require(handoff["launch"] == access.probe_launch(release["launch"]), "wrong launch commitment")
        access.verify_completion(release, [handoff["receipt"]])
        returned = handoff["settlement"]
        require(returned["invoice"] == refs["invoice"] and returned["teardown"] == refs["teardown"] and
                returned["billed_micros"] == bill["billed_micros"], "unreconciled action probe")
    require(len(set(refs.values())) == len(refs), "duplicate settlement evidence")
    return balance(reserve, bill), refs


def reconstruct(state, folder, trust, *, cohort_grades=None, passed_drafts=None):
    """Only a fully calibrated, verified comparison can supply scoreable attempts."""
    result = _replay(state, folder, trust, cohort_grades=cohort_grades, passed_drafts=passed_drafts)
    require(result[0] is not None, "failed blind reader control")
    return result


@dataclass
class _Captures:
    passes: list
    manifests: list
    refs: list
    seen: set
    grades: dict
    reading_keys: dict
    accounting: dict


def _capture_models(state, reserve):
    plan = state["plan"]
    require(reserve[RESERVE_HASH] == state["reservation"] and reserve["cases"] == len(plan["cases"])
            and reserve["hotkey"] == plan["entries"][0]["hotkey"]
            and reserve["protocol"] == plan["protocol"], "wrong funding scope")
    return dict(base=plan["base"], parent=plan["parent"], candidate=state["finalist"])


def _check_job_cost(cost, reserve):
    require(cost <= reserve["budget"]["job_micros"], "job budget exceeded")


def _check_cohort(cohort_grades, grades):
    if cohort_grades is not None:
        for key, grade in grades.items():
            require(cohort_grades.setdefault(key, grade) == grade, "inconsistent cohort grades")


def _captures(state, folder, trust, reserve, launch, charges=None, *, passed_drafts=None, cohort_grades=None,
              stopped=False):
    """Replay the signed traces identically before and after completion."""
    worker_evidence(folder, reserve, launch, state["baseline"]["hardware"])
    if not stopped:
        _capture_files(folder, complete=True)
    originals = _originals(folder, complete=True)
    plan = state["plan"]
    head, pin = canonical(state), canonical(plan)
    models = _capture_models(state, reserve)
    refs, passes, captures, seen, grades, accounting = [], [], [], set(), {}, {}
    if passed_drafts is None:
        passed_drafts = {}
    # None for ordinary packets, a precommitted acceptance bit for blinded Chat checks.
    reading_keys = {}
    completed = reserve["issued"]
    last_finished = 0
    for repeat in sponsor.REPEATS:
        manifest = _capture_manifest(folder, trust, repeat, head, reserve, launch, completed, reserve["expires"])
        completed = manifest["finished"]
        refs.extend([digest(manifest["session"]), digest(manifest["archive"])])
        captures.append(manifest)
        source = originals.get(f"run-{repeat}.jsonl")
        original_pin = _original_pin(source.parent, trust, manifest) if source else None
        if original_pin:
            refs.append(original_pin)
        rows, last_finished = attempts(
            folder / f"run-{repeat}.jsonl", manifest, models, charges, seen,
            grades, plan["cases"], accounting, last_finished, settings=state["baseline"]["settings"],
            passed_drafts=passed_drafts, reading_keys=reading_keys, source=source, original_pin=original_pin)
        passes.append(dict(plan=pin, adapter=models["candidate"], rows=rows))
    require(len(set(refs)) == len(refs), "reused evidence")
    require(any(reading_keys.values()), "missing blind reader controls")
    _check_overhead(reserve, accounting["overhead"])
    for attempt, entry in accounting.items():
        if attempt != "overhead":
            _check_job_cost(entry[0]["cost_micros"], reserve)
    _check_cohort(cohort_grades, grades)
    return _Captures(passes, captures, refs, seen, grades, reading_keys, accounting)


def _readers(state, folder, trust, runs, budget):
    review = signed(folder, "grades.json", GRADES_HASH, sponsor.RETURN_HASH, trust)
    fields(review, "head grades evidence " + GRADES_HASH + " signature")
    require(review["head"] == canonical(state) and review["grades"] == canonical(runs.grades), "unverified blind grades")
    _check_review_expenses(folder, review, runs.accounting["overhead"])
    checks = _verify_readers(folder / "evidence", review, state["baseline"]["readers"], trust,
                             runs.reading_keys, runs.grades, runs.seen, runs.accounting["overhead"], budget)
    return review, checks


def inspect_captures(state, folder, trust, launch, cohort_grades, passed_drafts):
    """Inspect originals and any signed grades. No scoring, invoice or acknowledgement."""
    reserve = reservation(folder, trust)
    access.verify_launch(launch, state["assignment"], registered=True)
    runs = _captures(state, folder, trust, reserve, launch,
                     passed_drafts=passed_drafts, cohort_grades=cohort_grades)
    for run in runs.passes:
        confirmation.check_usage(run["rows"], state["baseline"]["limits"])
    grade = None
    if os.path.lexists(folder / "grades.json"):
        review, checks = _readers(state, folder, trust, runs, reserve["budget"])
        require(checks.calibrated, "failed blind reader control")
        grade = review[GRADES_HASH]
        runs.refs.append(canonical(grade))
    overhead = runs.accounting.pop("overhead")
    share = overhead // len(runs.accounting)
    direct = 0
    for row, _ in runs.accounting.values():
        _ranked_cost(row, share)
        direct += row["cost_micros"]
    require(direct + overhead <= reserve["prepaid_micros"], "capture exceeds prepayment")
    summary = dict(reservation=state["reservation"], launch=canonical(launch), grades=grade,
                   captures=[doc[RUN_HASH] for doc in runs.manifests], attempts=len(runs.accounting),
                   direct_micros=direct, overhead_micros=overhead)
    first, last = runs.manifests
    window = (first["device"], first["started"], last["finished"])
    return summary, window, [*runs.refs, *runs.seen]


def _replay(state, folder, trust, *, cohort_grades=None, passed_drafts=None):
    """Failed controls still need complete, authenticated accounting for a signed cancellation."""
    reserve = reservation(folder, trust)
    require(reserve[RESERVE_HASH] == state["reservation"], "wrong funding scope")
    bill, originals, release = settlement(folder, trust, reserve, state["assignment"])
    launch = release["launch"]
    charges = bill["charges"].copy()
    require(len(charges) == len(state["plan"]["cases"]) * len(sponsor.ARMS) * len(sponsor.REPEATS),
            "incomplete invoice")
    runs = _captures(state, folder, trust, reserve, launch, charges,
                     passed_drafts=passed_drafts, cohort_grades=cohort_grades)
    refs = list(originals.values()) + runs.refs
    captures = runs.manifests
    review, checks = _readers(state, folder, trust, runs, reserve["budget"])
    # The blinded source can cover the whole cohort. Only the head-specific signed
    # verdict is single-use, alongside financial records and capture identifiers.
    refs.append(canonical(review[GRADES_HASH]))
    overhead = runs.accounting["overhead"]
    reconcile_costs(runs.accounting)
    overruns = [key for key, (row, _) in runs.accounting.items()
                if any(row[name] > cap for name, cap in reserve["limits"].items())]
    expenses = _workflow_expenses(folder, trust, reserve, bill, release, overhead=overhead, review=checks,
                                  work=(captures[0]["started"], captures[-1]["finished"]), overruns=overruns)
    refs.extend(expenses.values())
    require(not charges and len(set(refs)) == len(refs) and runs.seen.isdisjoint(refs),
            "unmatched charge or reused evidence")
    proof = dict(launch=canonical(launch), hardware=captures[0]["hardware"], device=captures[0]["device"],
                 started=captures[0]["started"], finished=captures[-1]["finished"], captures=[x[RUN_HASH] for x in captures],
                 reservation=reserve[RESERVE_HASH], release=release[RELEASE_HASH],
                 bill=bill[BILL_HASH], balance=balance(reserve, bill), grades=review[GRADES_HASH])
    access.verify_completion(release, proof["captures"])
    return (runs.passes if checks.calibrated else None), proof, refs, runs.seen
