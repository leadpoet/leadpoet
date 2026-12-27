"""One offline Glimmer champion from verified discovery and fresh confirmation.

Only a private research lineage changes here. A win cannot deploy a model,
move funds, claim a job, change emissions or submit weights.
"""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import secrets

from . import access, confirmation, custody, draw, funding, receipts, results, shadow, sponsor
from .adapter import read_regular_file
from .benchmark import write
from .intake import _json
from .screen import BASE, canonical, digest, fields, read, require, reveal, validate_plan

RULES = "sn71.glimmer.single-champion.v2"
ROUND_HASH = "glimmer_champion_round_hash"
REVIEW_HASH = "glimmer_champion_review_hash"
STOP_HASH = "glimmer_champion_stop_hash"
MIN_FAMILIES = 5120
HOLD = dict(scope=RULES, emission_bps=0, authorized=False, production=False, training=False)


def genesis(trust):
    policy = trust["champion"]
    fields(policy, "genesis reference families")
    require(type(policy["families"]) is int and policy["families"] >= MIN_FAMILIES,
            "confirmation below registered floor")
    keys = (sponsor.LEASE_HASH, sponsor.RETURN_HASH, funding.FUND_HASH, custody.PROOF_HASH)
    require(len({custody.check_pin(trust[k]) for k in keys}) == len(keys), "separate custody required")
    return dict(**HOLD, stage="ready", champion=digest(policy["genesis"]), round=0,
                policy=canonical([RULES, BASE, policy, [trust[k]['hash'] for k in keys]]), reference=digest(policy["reference"]))


@contextmanager
def ledger(trust):
    """One writer across issuer, scorer and cancellation. Never reset on restart."""
    initial = genesis(trust)
    with funding.journal() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS champion_events (
            previous TEXT PRIMARY KEY, digest TEXT UNIQUE, record TEXT NOT NULL)""")
        db.execute("CREATE TABLE IF NOT EXISTS retired (id TEXT PRIMARY KEY)")
        row = db.execute("SELECT digest,record FROM champion_events ORDER BY rowid DESC LIMIT 1").fetchone()
        state = json.loads(row[1]) if row else initial
        require(state["policy"] == initial["policy"] and (not row or canonical(state) == row[0]),
                "changed policy or damaged head")
        yield db, state


def status(trust):
    with ledger(trust) as (_, state):
        return state


def append(db, state, stage, *, winner=None, **details):
    previous = canonical(state)
    event = dict(**HOLD, stage=stage, champion=winner or state["champion"],
                 round=state["round"] + int(stage == "discovery"), previous=previous,
                 policy=state["policy"], reference=state["reference"], **details)
    db.execute("INSERT INTO champion_events VALUES (?,?,?)", (previous, canonical(event), json.dumps(event)))
    return event


def verify(document, kind, issuer, trust):
    sponsor.authority(document, kind, {**trust, kind: trust[issuer]})


def lock_request(state, slate, pool, holdout, count, retired, mode):
    """Bind the complete admitted cohort and both task pools before either draw."""
    require(state["stage"] in ("ready", "retained", "replaced", "cancelled"), "round in progress")
    require(mode in ("workflows", "action_probe"), "wrong discovery mode")
    fields(slate, "protocol reference parent offers entries")
    require(slate["parent"] == state["champion"] and slate["reference"] == state["reference"],
            "stale incumbent or schema")
    offers = slate["offers"]
    require(type(offers) is list and 1 <= len(offers) <= sponsor.MAX_ENTRIES, "invalid cohort")
    for offer in offers:
        sponsor.verify_offer(slate["protocol"], offer)
    roster = reveal(slate["entries"], slate["protocol"], [o["sealed"] for o in offers])
    require(slate["parent"] not in roster and len({o["lease"] for o in offers}) == len(offers),
            "incumbent or lease replay")
    discovery = canonical(pool)
    confirmation_pin = canonical(holdout)
    draw.available(pool, discovery, sponsor.FAMILIES, retired, workflows=mode == "workflows")
    draw.available(holdout, confirmation_pin, count, retired, workflows=True)
    require(identifiers(pool, pool).isdisjoint(identifiers(holdout, holdout)), "overlapping confirmation pool")
    return sponsor.unsigned(dict(scope=RULES, previous=canonical(state), slate=canonical(slate),
                                 build=sponsor.build_digest(), mode=mode, discovery=discovery,
                                 confirmation=confirmation_pin), ROUND_HASH)


def identifiers(pool, selected):
    ids = set(selected)
    for key in selected:
        ids.add(pool[key]["family"])
        if "input_sha256" in pool[key]:
            ids.add(pool[key]["input_sha256"])
    return ids


def sample(db, pool, pin, count, context, *, workflows=True):
    """Take the draw once, after lock. Retire even if a later run is cancelled."""
    seed = canonical([RULES, context, secrets.token_hex(32)])
    used = {r[0] for r in db.execute("SELECT id FROM retired")}
    cases = draw.select(pool, pin, seed, count, used, workflows=workflows)
    db.executemany("INSERT INTO retired VALUES (?)", ((key,) for key in identifiers(pool, cases)))
    return seed, cases


def request(db, state, trust, slate, pool, holdout, mode="workflows"):
    retired = {row[0] for row in db.execute("SELECT id FROM retired")}
    return lock_request(state, slate, pool, holdout, trust["champion"]["families"], retired, mode)


def quote(trust, offer, funding_info, *, slate=None, lock=None):
    """Build a miner-visible payment request without exporting a plan, seed or labels."""
    fields(funding_info, "prepaid_micros deposit hard_cap claim payer_id issued expires")
    state = status(trust)
    if lock is not None:
        verify(lock, ROUND_HASH, sponsor.LEASE_HASH, trust)
        require(lock["previous"] == canonical(state) and lock["slate"] == canonical(slate)
                and lock["build"] == sponsor.build_digest() and offer in slate["offers"], "wrong lock")
        stage, head, protocol, count = "discovery", canonical(lock), slate["protocol"], sponsor.FAMILIES
    else:
        require(state["stage"] == "nominated" and state["offer"] == offer
                and state["payer_id"] == funding_info["payer_id"], "wrong finalist")
        stage, head, protocol = "confirmation", canonical(state), state["plan"]["protocol"]
        count = trust["champion"]["families"]
    terms = dict(**funding_info, head=head, protocol=protocol, stage=stage, cases=count * 6,
                 lease=offer["lease"], hotkey=offer["sealed"]["hotkey"], terms=sponsor.ZERO)
    receipts.consent_message(terms)
    receipts.check_offer(terms, offer)
    return sponsor.unsigned(terms, receipts.QUOTE_HASH)


def begin(trust, slate, pool, holdout, lock, records):
    verify(lock, ROUND_HASH, sponsor.LEASE_HASH, trust)
    with ledger(trust) as (db, state):
        expected = request(db, state, trust, slate, pool, holdout, lock["mode"])
        require({k: v for k, v in lock.items() if k != "signature"} == expected, "wrong round lock")
        funding.consume(db, lock[ROUND_HASH], [slate["protocol"], *(o["lease"] for o in slate["offers"])])
        admissions = {
            entry["adapter"]: receipts.admit(db, records / entry["adapter"], trust, offer,
                                              canonical(lock), slate["protocol"], "discovery",
                                              sponsor.FAMILIES * 6)
            for entry, offer in zip(slate["entries"], slate["offers"])
        }
        require(len({item["payer_id"] for item in admissions.values()}) == len(admissions),
                "duplicate funding account")
        assigned = access.verify(_json(read_regular_file(records / "assignment.json")), trust, "discovery",
                                 canonical(lock), slate["offers"])
        seed, cases = sample(db, pool, lock["discovery"], sponsor.FAMILIES, lock[ROUND_HASH],
                             workflows=lock["mode"] == "workflows")
        plan = dict(base=BASE, cases=cases, sealed=[o["sealed"] for o in slate["offers"]],
                    **{key: slate[key] for key in ("parent", "reference", "protocol", "entries")})
        validate_plan(plan, canonical(plan))
        return append(db, state, "discovery", lock=lock, seed=seed, plan=plan,
                      admissions=admissions, offers=slate["offers"], assignment=assigned)


def nominate(trust, bundle, directory, spool, assets, records):
    """Recompute the shortlist from sealed GPU returns. Never accept a ranking file."""
    state = status(trust)
    require(state["stage"] == "discovery", "no open discovery")
    plan, lock = state["plan"], state["lock"]
    require(lock["mode"] == "action_probe", "wrong discovery mode")
    require(lock["build"] == sponsor.build_digest() and canonical(bundle["plan"]) == canonical(plan),
            "wrong discovery build or plan")
    slate = {key: plan[key] for key in ("protocol", "reference", "parent", "entries")}
    require(canonical(dict(slate, offers=bundle["offers"])) == lock["slate"], "wrong roster")
    consumed = []
    report = results.standings(bundle, directory, spool, trust, assets, consumed=consumed,
                               admissions=state["admissions"])
    for candidate in report["results"]:
        adapter = candidate["adapter"]
        key = state["admissions"][adapter][receipts.RESERVE_HASH]
        balance, refs = receipts.checked_settlement(
            records / adapter, trust, key, state["assignment"], handoff=candidate.pop("handoff"))
        returned = candidate.pop("settlement")
        require(returned["invoice"] == refs["invoice"] and returned["teardown"] == refs["teardown"] and
                returned["billed_micros"] == balance["billed_micros"], "unreconciled action probe")
        # The shadow replay already retires the invoice and teardown.
        consumed.append(refs["reconciliation"])
        candidate["proof"] = dict(balance=balance)
    return advance(trust, state, report, consumed)


def entrant(state, index):
    """Project one committed contender onto the identical cohort draw."""
    plan = state["plan"]
    entry = plan["entries"][index]
    single = dict(plan, entries=[entry], sealed=[plan["sealed"][index]])
    return dict(cohort=canonical(state), plan=single, finalist=entry["adapter"], assignment=state["assignment"],
                reservation=state["admissions"][entry["adapter"]][receipts.RESERVE_HASH])


def compare(trust, directory):
    """Screen full sales workflows with the same signed format used for confirmation."""
    state = status(trust)
    require(state["stage"] == "discovery", "no open discovery")
    require(state["lock"]["mode"] == "workflows", "wrong discovery mode")
    require(state["lock"]["build"] == sponsor.build_digest(), "different discovery build")
    plan = state["plan"]
    reports, consumed, hardware, grades = [], [], set(), {}
    for index, entry in enumerate(plan["entries"]):
        single = entrant(state, index)
        folder = directory / entry["adapter"]
        passes, proof, refs, attempts = receipts.reconstruct(single, folder, trust, cohort_grades=grades)
        result = confirmation.discover(single["plan"], passes, canonical(single["plan"]),
                                       cohort=len(plan["entries"]))
        hardware.add(proof["hardware"])
        consumed.extend(refs)
        consumed.extend(attempts)
        reports.append(dict(result, proof=proof))
    require(len(hardware) == 1, "cohort hardware mismatch")
    report = results.shortlist(canonical(plan), reports)
    return advance(trust, state, report, consumed)


def advance(trust, state, report, consumed):
    plan, lock = state["plan"], state["lock"]
    keys = ("adapter", "disposition", "signals", "worst_net_gain", "sum_net_gain",
            "savings_bps", "vetoes", "proof", "holm_p")
    standings = [{k: r[k] for k in keys if k in r} for r in report["results"]]
    with ledger(trust) as (db, live):
        require(canonical(live) == canonical(state), "round already advanced")
        funding.consume(db, canonical(state), consumed)
        if not report["review"]:
            return append(db, live, "retained", report=canonical(report), standings=standings,
                          reason="tie" if report["tied"] else "no_qualifier")
        finalist = report["review"]
        candidate, = [r for r in report["results"] if r["adapter"] == finalist]
        require(candidate["disposition"] == "independent_review" and candidate["signals"],
                "unqualified finalist")
        i, = [i for i, row in enumerate(plan["entries"]) if row["adapter"] == finalist]
        # Nomination does not disclose or retire any holdout case.
        single = dict(plan, cases={}, entries=[plan["entries"][i]], sealed=[plan["sealed"][i]])
        return append(db, live, "nominated", plan=single, build=lock["build"],
                      pool=lock["confirmation"], offer=state["offers"][i],
                      payer_id=state["admissions"][finalist]["payer_id"],
                      owners=state["assignment"]["owners"],
                      report=canonical(report), standings=standings, finalist=finalist, signals=candidate["signals"])


def confirm_draw(trust, pool, folder):
    """The finalist signs the separate confirmation cap before any holdout is exposed."""
    with ledger(trust) as (db, state):
        require(state["stage"] == "nominated", "no pending finalist")
        require(state["build"] == sponsor.build_digest(), "different confirmation build")
        count = trust["champion"]["families"]
        head = canonical(state)
        grant = receipts.admit(db, folder, trust, state["offer"], head,
                               state["plan"]["protocol"], "confirmation", count * 6)
        require(grant["payer_id"] == state["payer_id"], "changed funding account")
        assigned = access.verify(_json(read_regular_file(folder / "assignment.json")), trust, "confirmation",
                                 head, [state["offer"]], prior_owners=state["owners"])
        seed, cases = sample(db, pool, state["pool"], count, head)
        fresh = dict(state["plan"], cases=cases)
        validate_plan(fresh, canonical(fresh))
        return append(db, state, "confirmation", seed=seed, plan=fresh, build=state["build"],
                      assignment=assigned, reservation=grant[receipts.RESERVE_HASH], finalist=state["finalist"],
                      signals=state["signals"], standings=state["standings"])


def review_request(state, folder, trust):
    """Build a request only after checking the original ledgers and signed billing."""
    require(state["stage"] == "confirmation", "no open confirmation")
    require(state["build"] == sponsor.build_digest(), "different confirmation build")
    passes, proof, refs, attempts = receipts.reconstruct(state, folder, trust)
    result = confirmation.confirm(state["plan"], passes, canonical(state["plan"]))
    claims = sorted(set(state["signals"]).intersection(result["signals"]))
    review = sponsor.unsigned(dict(scope=RULES, previous=canonical(state), proof=proof,
                                   result=result, claims=claims), REVIEW_HASH)
    return review, refs, attempts


def finish(trust, folder, review):
    """Bad or unverified evidence never changes the champion or closes a round."""
    state = status(trust)
    verify(review, REVIEW_HASH, sponsor.RETURN_HASH, trust)
    expected, refs, attempts = review_request(state, folder, trust)
    require(review[REVIEW_HASH] == expected[REVIEW_HASH], "review disagrees with evidence")
    with ledger(trust) as (db, live):
        require(canonical(live) == canonical(state), "round already advanced")
        funding.consume(db, review[REVIEW_HASH], refs)
        funding.consume(db, review[REVIEW_HASH], attempts)
        winner = state["finalist"] if expected["claims"] else None
        return append(db, live, "replaced" if winner else "retained", winner=winner,
                      incumbent=state["champion"], finalist=state["finalist"],
                      claims=expected["claims"], review=review)


def cancel(trust, stop, records=None):
    """Close only after the last outstanding prepaid stage is reconciled."""
    fields(stop, "previous incident " + STOP_HASH + " signature")
    verify(stop, STOP_HASH, sponsor.LEASE_HASH, trust)
    with ledger(trust) as (db, state):
        require(state["stage"] in ("discovery", "nominated", "confirmation") and stop["previous"] == canonical(state),
                "wrong cancellation")
        digest(stop["incident"])
        # Nomination has no open hold. Discovery already settled before nomination,
        # and no holdout is drawn until its own reservation is admitted.
        if state["stage"] == "discovery":
            outstanding = {k: v[receipts.RESERVE_HASH] for k, v in state["admissions"].items()}
        elif state["stage"] == "confirmation":
            outstanding = {state["finalist"]: state["reservation"]}
        else:
            outstanding = {}
        require(not outstanding or records is not None, "missing settlement records")
        bills = {}
        for adapter, key in outstanding.items():
            folder = records / adapter if state["stage"] == "discovery" else records
            bills[adapter], refs = receipts.checked_settlement(
                folder, trust, key, state["assignment"], cancelled=True)
            funding.consume(db, stop[STOP_HASH], refs.values())
        return append(db, state, "cancelled", stop=stop, settlements=bills)


STATEMENT_HASH = "glimmer_miner_outcome_hash"


def statement(trust, offer, closure):
    """Only a closed round can produce a redacted, per-offer result, including after a restart."""
    with ledger(trust) as (db, _):
        def event(key):
            found = db.execute("SELECT record FROM champion_events WHERE digest=?", (digest(key),)).fetchone()
            require(found, "unknown event")
            doc = json.loads(found[0])
            require(canonical(doc) == key, "damaged event")
            return doc

        closed = event(closure)
        require(closed["stage"] in ("retained", "replaced", "cancelled"), "round still open")
        trail = []
        discovery = closed
        for _ in range(3):
            trail.append(discovery)
            discovery = event(discovery["previous"])
            if discovery["stage"] == "discovery":
                break
        require(discovery["stage"] == "discovery" and discovery["round"] == closed["round"],
                "wrong discovery round")
        plan = discovery["plan"]
        owner = sponsor.verify_offer(plan["protocol"], offer)
        require(offer in discovery["offers"], "other offer")
        entry, = [item for item in plan["entries"] if item["hotkey"] == owner]
        adapter = entry["adapter"]
        finalist = closed.get("finalist") == adapter
        balances = []
        for record in reversed(trail):
            for row in record.get("standings", []):
                if row["adapter"] == adapter and record["stage"] != "confirmation":
                    balances.append(row["proof"]["balance"])
            if adapter in record.get("settlements", {}):
                balances.append(record["settlements"][adapter])
        if finalist:
            balances.append(closed["review"]["proof"]["balance"])
        if closed["stage"] == "cancelled":
            result = "cancelled"
        elif finalist:
            result = "champion" if closed["stage"] == "replaced" else "not_confirmed"
        else:
            result = closed.get("reason", "not_nominated")
        # No rubric, examples, scores, other identities or development signals.
        return sponsor.unsigned(dict(**HOLD, round=closed["round"], closure=closure, offer=canonical(offer),
                                     protocol=plan["protocol"], outcome=result, balances=balances,
                                     claims=closed["claims"] if result == "champion" else []), STATEMENT_HASH)


def verify_statement(doc, offer, key, pin):
    from lab_arena.signing import load_public_key_from_document, verify_document_signature

    fields(doc, " ".join(HOLD) + " round closure offer protocol outcome balances claims " + STATEMENT_HASH + " signature")
    verify_document_signature(doc, hash_field=STATEMENT_HASH, public_key_der=load_public_key_from_document(key),
                              expected_public_key_hash=pin)
    sponsor.verify_offer(doc["protocol"], offer)
    require(canonical({k: doc[k] for k in HOLD}) == canonical(HOLD) and doc["offer"] == canonical(offer),
            "unrelated statement")
    require(type(doc["round"]) is int and doc["round"] > 0 and digest(doc["closure"]) and
            doc["outcome"] in ("cancelled", "champion", "not_confirmed", "not_nominated", "tie", "no_qualifier")
            and type(doc["claims"]) is list and all(k in confirmation.CLAIMS for k in doc["claims"])
            and (doc["outcome"] == "champion") == bool(doc["claims"]), "invalid outcome")
    balances = doc["balances"]
    require(type(balances) is list and len(balances) in (1, 2), "invalid balances")
    for line, stage in zip(balances, ("discovery", "confirmation")):
        fields(line, "stage quote_sha256 prepaid_micros billed_micros refunded_micros")
        require(line["stage"] == stage and digest(line["quote_sha256"])
                and funding.amount(line["prepaid_micros"], 1)
                == funding.amount(line["billed_micros"]) + funding.amount(line["refunded_micros"]),
                "invalid balance")
    require(doc["outcome"] == "cancelled" or
            (len(balances) == 2) == (doc["outcome"] in ("champion", "not_confirmed")), "wrong stages")
    return {key: doc[key] for key in ("round", "closure", "outcome", "claims", "balances")}


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)

    def command(name, *paths):
        parser = commands.add_parser(name)
        for key in (*paths, "out"):
            parser.add_argument(key, type=str if key == "adapter" else Path)
        return parser

    command("status")
    command("statement", "offer", "closed")
    command("lock", "slate", "pool", "holdout").add_argument(
        "--mode", choices=("workflows", "action_probe"), default="workflows")
    command("discovery-quote", "slate", "lock", "offer", "funds")
    command("confirmation-quote", "offer", "funds")
    command("draw", "slate", "pool", "holdout", "lock", "records")
    command("entrant", "adapter")
    command("compare", "directory")
    command("confirm-draw", "pool", "folder")
    command("nominate", "bundle", "directory", "spool", "assets", "records")
    command("review", "folder")
    command("finish", "folder", "signed")
    command("cancel", "stop").add_argument("--records", type=Path)
    args = cli.parse_args(argv)
    trust = read(shadow.TRUST)

    def load(path):
        return _json(read_regular_file(path))

    if args.command == "status":
        result = status(trust)
    elif args.command == "statement":
        result = statement(trust, load(args.offer), canonical(load(args.closed)))
    elif args.command == "lock":
        with ledger(trust) as (db, state):
            result = request(db, state, trust, load(args.slate), load(args.pool), load(args.holdout), args.mode)
    elif args.command in ("discovery-quote", "confirmation-quote"):
        context = dict(slate=load(args.slate), lock=load(args.lock)) if args.command == "discovery-quote" else {}
        result = quote(trust, load(args.offer), load(args.funds), **context)
    elif args.command == "draw":
        result = begin(trust, load(args.slate), load(args.pool), load(args.holdout), load(args.lock), args.records)
    elif args.command == "entrant":
        state = status(trust)
        require(state["stage"] == "discovery" and state["lock"]["mode"] == "workflows",
                "no workflow discovery")
        index = [e["adapter"] for e in state["plan"]["entries"]].index(digest(args.adapter))
        result = entrant(state, index)
    elif args.command == "compare":
        result = compare(trust, args.directory)
    elif args.command == "confirm-draw":
        result = confirm_draw(trust, load(args.pool), args.folder)
    elif args.command == "nominate":
        result = nominate(trust, load(args.bundle), args.directory, args.spool, args.assets, args.records)
    elif args.command == "review":
        result, _, _ = review_request(status(trust), args.folder, trust)
    elif args.command == "finish":
        result = finish(trust, args.folder, load(args.signed))
    else:
        result = cancel(trust, load(args.stop), args.records)
    # A failed export can be recovered with status. Never redraw on recovery.
    write(args.out, result)
    print(json.dumps(dict(**HOLD, stage=result.get("stage", "unsigned"), digest=canonical(result))))


if __name__ == "__main__":
    main()
