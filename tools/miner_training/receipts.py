"""Authenticated full-workflow confirmation records, separate from the action probe."""

from hashlib import sha256
import os
import stat
import time

from . import access, custody, draw, funding, sponsor
from .adapter import read_regular_file
from .intake import _json
from .screen import canonical, digest, fields, require

GRADES_HASH = "glimmer_workflow_grades_hash"
RUN_HASH = "glimmer_confirmation_run_hash"
RESERVE_HASH = "glimmer_confirmation_reservation_hash"
BILL_HASH = "glimmer_confirmation_invoice_hash"
RELEASE_HASH = "glimmer_workflow_release_hash"


QUOTE_HASH = "glimmer_workflow_quote_hash"
QUOTE_FIELDS = "head protocol stage cases lease hotkey terms prepaid_micros deposit hard_cap claim payer_id issued expires"


def consent_message(terms):
    """A discovery signature never authorizes a second stage or a different offer."""
    fields(terms, QUOTE_FIELDS)
    for key in ("head", "protocol", "lease", "deposit", "hard_cap", "claim", "payer_id"):
        digest(terms[key])
    require(terms["stage"] in ("discovery", "confirmation") and
            canonical(terms["terms"]) == canonical(sponsor.ZERO), "wrong funding terms")
    cases = funding.amount(terms["cases"], 1)
    require(cases % 6 == 0 and (terms["stage"] != "discovery" or cases == 6 * sponsor.FAMILIES),
            "invalid workload")
    require(funding.amount(terms["prepaid_micros"], 1) >= cases * len(sponsor.ARMS) * len(sponsor.REPEATS),
            "cap cannot cover positive line charges")
    require(funding.amount(terms["issued"], 1) < funding.amount(terms["expires"], 1), "invalid funding window")
    return "sn71.glimmer.workflow-payment.v2/" + canonical([terms, sponsor.ARMS, sponsor.REPEATS])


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


def active(terms):
    return terms["issued"] <= time.time() < terms["expires"]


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


def admit(db, folder, trust, offer, head, protocol, stage, cases):
    """Verify the reservation and retire its evidence atomically with the draw."""
    doc = reservation(folder, trust)
    check_offer(doc, offer)
    require(doc["head"] == head and doc["protocol"] == protocol and doc["stage"] == stage
            and doc["cases"] == cases, "wrong funding scope")
    require(active(doc), "inactive funding")
    funding.consume(db, doc[RESERVE_HASH], [doc[k] for k in ("deposit", "claim", "hard_cap")])
    return {k: doc[k] for k in (RESERVE_HASH, "payer_id", "deposit", "claim", "prepaid_micros")}


def signed(folder, name, kind, issuer, trust):
    doc = _json(read_regular_file(folder / name))
    sponsor.authority(doc, kind, {**trust, kind: trust[issuer]})
    return doc


def attempts(path, expected, models, charges, seen, grades, cases):
    """Reconstruct one paired run from retained adjudicated exchanges, never a score table."""
    rows, stream_hash = {}, sha256()
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        require(stat.S_ISREG(os.fstat(fd).st_mode), "invalid run archive")
        while line := stream.readline(16 * 1024 * 1024):
            require(line.endswith(b"\n"), "torn or oversized exchange")
            stream_hash.update(line)
            item = _json(line)
            fields(item, "case arm model attempt raw result input_tokens tokens wall_ms")
            arm = item["arm"]
            row = rows.setdefault(digest(item["case"]), {})
            require(arm in models and item["model"] == models[arm] and arm not in row, "unexpected arm")
            require(type(item["raw"]) is str and item["raw"].strip(), "missing full exchange")
            exchange = _json(item["raw"])
            require(type(exchange) is dict and type(exchange.get("request")) is dict
                    and type(exchange.get("response")) is dict and exchange["response"], "wrong raw exchange")
            metadata = draw.workflow_case(exchange["request"])
            require(canonical(metadata) == item["case"], "wrong raw exchange")
            metadata.pop("input_sha256")
            require(metadata == cases.get(item["case"]), "wrong case metadata")
            observed = {key: item[key] for key in ("arm", "model", "attempt", "input_tokens", "tokens", "wall_ms")}
            trace = exchange.get("trace")
            require(type(trace) is dict and trace.get("events"), "missing original trace")
            require(canonical(trace.get("meter")) == canonical(observed), "raw metering mismatch")
            require(canonical(trace.get("model_input")) == canonical(exchange["request"]["inputs"]),
                    "wrong model input")
            require(canonical(trace.get("final_response")) == canonical(exchange["response"]),
                    "wrong final response")
            # Blind grading excludes model identity, timings, and submission order.
            verdict = canonical([item["case"], exchange["response"]])
            require(grades.setdefault(verdict, item["result"]) == item["result"], "conflicting blind grades")
            attempt = digest(item["attempt"])
            require(attempt not in seen, "repeated attempt")
            seen.add(attempt)
            key = sha256(line).hexdigest()
            require(key in charges, "unbilled attempt")
            row[arm] = dict(result=item["result"], input_tokens=item["input_tokens"], tokens=item["tokens"],
                            wall_ms=item["wall_ms"], receipt=attempt, cost_micros=charges.pop(key))
    require(stream_hash.hexdigest() == digest(expected), "changed capture")
    return rows


def settlement(folder, trust, reserve, assigned, *, cancelled=False):
    """Require independent resource release and account for the full prepayment, even on abort."""
    key = reserve[RESERVE_HASH]
    release = signed(folder, "release.json", RELEASE_HASH, custody.PROOF_HASH, trust)
    fields(release, "reservation teardown launch acknowledgement " + RELEASE_HASH + " signature")
    require(release["reservation"] == key, "wrong teardown")
    if not cancelled or release["launch"] is not None:
        access.verify_launch(release["launch"], assigned)
    bill = signed(folder, "invoice.json", BILL_HASH, funding.FUND_HASH, trust)
    fields(bill, "reservation invoice billed_micros charges refunded_micros reconciliation "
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
    return bill, refs, release


def balance(reserve, bill):
    terms = {k: reserve[k] for k in QUOTE_FIELDS.split()}
    return dict(stage=terms["stage"], quote_sha256=canonical(terms),
                prepaid_micros=terms["prepaid_micros"], billed_micros=bill["billed_micros"],
                refunded_micros=bill["refunded_micros"])


def checked_settlement(folder, trust, key, assigned, *, handoff=None, cancelled=False):
    reserve = reservation(folder, trust)
    require(reserve[RESERVE_HASH] == key, "wrong settlement reservation")
    bill, refs, release = settlement(folder, trust, reserve, assigned, cancelled=cancelled)
    if not cancelled:
        require(handoff is not None and reserve["issued"] <= handoff["verified"] < reserve["expires"],
                "invalid handoff window")
        require(handoff["launch"] == access.probe_launch(release["launch"]), "wrong launch commitment")
        access.verify_completion(release, [handoff["receipt"]])
    return balance(reserve, bill), refs


def reconstruct(state, folder, trust, *, cohort_grades=None):
    """Verify independent custody and accounting, then pair every attempt with one charge."""
    plan = state["plan"]
    head, pin = canonical(state), canonical(plan)
    models = dict(base=plan["base"], parent=plan["parent"], candidate=state["finalist"])
    reserve = reservation(folder, trust)
    require(reserve[RESERVE_HASH] == state["reservation"] and reserve["cases"] == len(plan["cases"])
            and reserve["hotkey"] == plan["entries"][0]["hotkey"]
            and reserve["protocol"] == plan["protocol"], "wrong funding scope")
    bill, originals, release = settlement(folder, trust, reserve, state["assignment"])
    launch = release["launch"]
    refs = list(originals.values())
    charges = bill["charges"].copy()
    require(len(charges) == len(plan["cases"]) * 6, "incomplete invoice")
    passes, captures, seen, grades = [], [], set(), {}
    completed = reserve["issued"]
    for repeat in sponsor.REPEATS:
        manifest = signed(folder, f"run-{repeat}.json", RUN_HASH, custody.PROOF_HASH, trust)
        fields(manifest, "head reservation validator assignment launch repeat hardware session archive started finished "
               + RUN_HASH + " signature")
        require(manifest["validator"] == launch["validator"] and manifest["assignment"] == launch["assignment"],
                "wrong capture assignment")
        require(manifest["head"] == head and manifest["reservation"] == reserve[RESERVE_HASH]
                and type(manifest["repeat"]) is int and manifest["repeat"] == repeat, "wrong capture")
        require(completed <= funding.amount(manifest["started"]) <= funding.amount(manifest["finished"])
                <= reserve["expires"], "invalid capture window")
        if repeat == 0:
            access.check_start(launch, manifest["started"], manifest["launch"])
        else:
            require(manifest["launch"] == captures[0]["launch"], "changed launch")
        completed = manifest["finished"]
        refs.extend([digest(manifest["session"]), digest(manifest["archive"])])
        digest(manifest["hardware"])
        if captures:
            require(captures[0]["hardware"] == manifest["hardware"], "hardware changed")
        captures.append(manifest)
        rows = attempts(folder / f"run-{repeat}.jsonl", manifest["archive"], models, charges, seen, grades,
                        plan["cases"])
        passes.append(dict(plan=pin, adapter=models["candidate"], rows=rows))
    review = signed(folder, "grades.json", GRADES_HASH, sponsor.RETURN_HASH, trust)
    fields(review, "head grades evidence " + GRADES_HASH + " signature")
    require(review["head"] == head and review["grades"] == canonical(grades), "unverified blind grades")
    funding.evidence(folder / "evidence", review["evidence"])
    # The blinded source can cover the whole cohort. Only the head-specific signed
    # verdict is single-use, alongside financial records and capture identifiers.
    refs.append(canonical(review[GRADES_HASH]))
    if cohort_grades is not None:
        for key, grade in grades.items():
            require(cohort_grades.setdefault(key, grade) == grade, "inconsistent cohort grades")
    require(not charges and len(set(refs)) == len(refs), "unmatched charge or reused evidence")
    proof = dict(hardware=captures[0]["hardware"], captures=[x[RUN_HASH] for x in captures],
                 reservation=reserve[RESERVE_HASH], release=release[RELEASE_HASH],
                 bill=bill[BILL_HASH], balance=balance(reserve, bill), grades=review[GRADES_HASH])
    access.verify_completion(release, proof["captures"])
    return passes, proof, refs, seen
