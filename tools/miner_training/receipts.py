"""Authenticated full-workflow confirmation records, separate from the action probe."""

from hashlib import sha256
import os
import stat

from . import custody, funding, sponsor
from .adapter import read_regular_file
from .intake import _json
from .screen import canonical, digest, fields, require

RUN_HASH = "glimmer_confirmation_run_hash"
RESERVE_HASH = "glimmer_confirmation_reservation_hash"
BILL_HASH = "glimmer_confirmation_invoice_hash"


def consent_message(reservation, cases):
    """A discovery offer never authorizes the much larger confirmation bill."""
    terms = {key: reservation[key] for key in ("head", "hotkey", "terms", "prepaid_micros", "deposit", "claim")}
    funding.amount(terms["prepaid_micros"], 1)
    return "sn71.glimmer.workflow-payment.v1/" + canonical([terms, cases, sponsor.ARMS, sponsor.REPEATS])


def signed(folder, name, kind, issuer, trust):
    doc = _json(read_regular_file(folder / name))
    sponsor.authority(doc, kind, {**trust, kind: trust[issuer]})
    return doc


def attempts(path, expected, models, charges, seen):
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
            require(type(exchange) is dict and type(exchange.get("request")) is dict and
                    exchange["request"] and canonical(exchange["request"]) == item["case"]
                    and exchange.get("response") is not None, "wrong raw exchange")
            attempt = digest(item["attempt"])
            require(attempt not in seen, "repeated attempt")
            seen.add(attempt)
            key = sha256(line).hexdigest()
            require(key in charges, "unbilled attempt")
            row[arm] = dict(result=item["result"], input_tokens=item["input_tokens"], tokens=item["tokens"],
                            wall_ms=item["wall_ms"], receipt=attempt, cost_micros=charges.pop(key))
    require(stream_hash.hexdigest() == digest(expected), "changed capture")
    return rows


def reconstruct(state, folder, trust):
    """Verify independent custody and accounting, then pair every attempt with one charge."""
    from lab_arena.chain import wallet_signature_verifier

    plan = state["plan"]
    head, pin = canonical(state), canonical(plan)
    models = dict(base=plan["base"], parent=plan["parent"], candidate=state["finalist"])
    reserve = signed(folder, "reservation.json", RESERVE_HASH, funding.FUND_HASH, trust)
    fields(reserve, "head hotkey terms prepaid_micros deposit claim consent " + RESERVE_HASH + " signature")
    require(reserve["head"] == head and reserve["hotkey"] == plan["entries"][0]["hotkey"]
            and canonical(reserve["terms"]) == canonical(sponsor.ZERO), "wrong funding scope")
    require(wallet_signature_verifier(reserve["hotkey"], reserve["consent"],
                                      consent_message(reserve, len(plan["cases"]))), "bad miner consent")
    bill = signed(folder, "invoice.json", BILL_HASH, funding.FUND_HASH, trust)
    fields(bill, "reservation invoice billed_micros charges " + BILL_HASH + " signature")
    require(bill["reservation"] == reserve[RESERVE_HASH], "wrong reservation")
    refs = [reserve["deposit"], reserve["claim"], bill["invoice"]]
    for key in refs:
        funding.evidence(folder / "evidence", key)
    charges = bill["charges"]
    require(type(charges) is dict and len(charges) == len(plan["cases"]) * 6, "incomplete invoice")
    require(sum(funding.amount(v, 1) for v in charges.values()) == funding.amount(bill["billed_micros"], 1)
            <= funding.amount(reserve["prepaid_micros"], 1), "uncovered or inconsistent bill")
    passes, captures, seen = [], [], set()
    for repeat in sponsor.REPEATS:
        manifest = signed(folder, f"run-{repeat}.json", RUN_HASH, custody.PROOF_HASH, trust)
        fields(manifest, "head reservation repeat hardware session archive " + RUN_HASH + " signature")
        require(manifest["head"] == head and manifest["reservation"] == reserve[RESERVE_HASH]
                and type(manifest["repeat"]) is int and manifest["repeat"] == repeat, "wrong capture")
        refs.extend([digest(manifest["session"]), digest(manifest["archive"])])
        digest(manifest["hardware"])
        if captures:
            require(captures[0]["hardware"] == manifest["hardware"], "hardware changed")
        captures.append(manifest)
        rows = attempts(folder / f"run-{repeat}.jsonl", manifest["archive"], models, charges, seen)
        passes.append(dict(plan=pin, adapter=models["candidate"], rows=rows))
    require(not charges and len(set(refs)) == len(refs), "unmatched charge or reused evidence")
    proof = dict(hardware=captures[0]["hardware"], captures=[x[RUN_HASH] for x in captures], reservation=reserve[RESERVE_HASH],
                 bill=bill[BILL_HASH], billed_micros=bill["billed_micros"])
    return passes, proof, refs, seen
