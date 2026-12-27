"""One offline Glimmer champion from verified discovery and fresh confirmation.

Only a private research lineage changes here. A win cannot deploy a model,
move funds, claim a job, change emissions or submit weights.
"""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import secrets

from . import confirmation, custody, draw, funding, receipts, results, shadow, sponsor
from .adapter import read_regular_file
from .benchmark import write
from .intake import _json
from .screen import BASE, canonical, digest, fields, read, require, reveal, validate_plan

RULES = "sn71.glimmer.single-champion.v1"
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
    draw.available(pool, discovery, sponsor.FAMILIES, retired)
    excluded = set(pool) | {case["family"] for case in pool.values()}
    draw.available(holdout, confirmation_pin, count, retired)
    require(excluded.isdisjoint(holdout) and
            all(case["family"] not in excluded for case in holdout.values()), "overlapping confirmation pool")
    return sponsor.unsigned(dict(scope=RULES, previous=canonical(state), slate=canonical(slate),
                                 build=sponsor.build_digest(), mode=mode, discovery=discovery,
                                 confirmation=confirmation_pin), ROUND_HASH)


def sample(db, pool, pin, count, context):
    """Take the draw once, after lock. Retire even if a later run is cancelled."""
    seed = canonical([RULES, context, secrets.token_hex(32)])
    used = {r[0] for r in db.execute("SELECT id FROM retired")}
    cases = draw.select(pool, pin, seed, count, used)
    identifiers = set(cases) | {c["family"] for c in cases.values()}
    db.executemany("INSERT INTO retired VALUES (?)", ((key,) for key in identifiers))
    return seed, cases


def request(db, state, trust, slate, pool, holdout, mode="workflows"):
    retired = {row[0] for row in db.execute("SELECT id FROM retired")}
    return lock_request(state, slate, pool, holdout, trust["champion"]["families"], retired, mode)


def begin(trust, slate, pool, holdout, lock):
    verify(lock, ROUND_HASH, sponsor.LEASE_HASH, trust)
    with ledger(trust) as (db, state):
        expected = request(db, state, trust, slate, pool, holdout, lock["mode"])
        require({k: v for k, v in lock.items() if k != "signature"} == expected, "wrong round lock")
        funding.consume(db, lock[ROUND_HASH], [slate["protocol"], *(o["lease"] for o in slate["offers"])])
        seed, cases = sample(db, pool, lock["discovery"], sponsor.FAMILIES, lock[ROUND_HASH])
        plan = dict(base=BASE, cases=cases, sealed=[o["sealed"] for o in slate["offers"]],
                    **{key: slate[key] for key in ("parent", "reference", "protocol", "entries")})
        validate_plan(plan, canonical(plan))
        return append(db, state, "discovery", lock=lock, seed=seed, plan=plan)


def nominate(trust, bundle, directory, spool, assets, pool):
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
    report = results.standings(bundle, directory, spool, trust, assets, consumed=consumed)
    return advance(trust, state, report, pool, consumed)


def entrant(state, index):
    """Project one committed contender onto the identical cohort draw."""
    plan = state["plan"]
    entry = plan["entries"][index]
    single = dict(plan, entries=[entry], sealed=[plan["sealed"][index]])
    return dict(cohort=canonical(state), plan=single, finalist=entry["adapter"])


def compare(trust, directory, pool):
    """Screen full sales workflows with the same signed format used for confirmation."""
    state = status(trust)
    require(state["stage"] == "discovery", "no open discovery")
    require(state["lock"]["mode"] == "workflows", "wrong discovery mode")
    require(state["lock"]["build"] == sponsor.build_digest(), "different discovery build")
    plan = state["plan"]
    reports, consumed, hardware = [], [], set()
    for index, entry in enumerate(plan["entries"]):
        single = entrant(state, index)
        folder = directory / entry["adapter"]
        passes, proof, refs, attempts = receipts.reconstruct(single, folder, trust)
        result = confirmation.discover(single["plan"], passes, canonical(single["plan"]),
                                       cohort=len(plan["entries"]))
        hardware.add(proof["hardware"])
        consumed.extend(refs)
        consumed.extend(attempts)
        gains = [scores["sales"]["net_passes"] for run in result["comparisons"] for scores in run.values()]
        reports.append(dict(result, proof=proof, worst_net_gain=min(gains)))
    require(len(hardware) == 1, "cohort hardware mismatch")
    report = results.shortlist(canonical(plan), reports)
    return advance(trust, state, report, pool, consumed)


def advance(trust, state, report, pool, consumed):
    plan, lock = state["plan"], state["lock"]
    keys = ("adapter", "disposition", "signals", "worst_net_gain", "vetoes", "proof", "holm_p")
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
        seed, cases = sample(db, pool, lock["confirmation"], trust["champion"]["families"],
                             [canonical(state), canonical(report)])
        i, = [i for i, row in enumerate(plan["entries"]) if row["adapter"] == finalist]
        fresh = dict(plan, cases=cases, entries=[plan["entries"][i]], sealed=[plan["sealed"][i]])
        validate_plan(fresh, canonical(fresh))
        return append(db, live, "confirmation", seed=seed, plan=fresh, build=lock["build"],
                      report=canonical(report), standings=standings, finalist=finalist, signals=candidate["signals"])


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


def cancel(trust, stop):
    """Allow a failed run to close without scoring or reusing exposed cases."""
    fields(stop, "previous incident " + STOP_HASH + " signature")
    verify(stop, STOP_HASH, sponsor.LEASE_HASH, trust)
    with ledger(trust) as (db, state):
        require(state["stage"] in ("discovery", "confirmation") and stop["previous"] == canonical(state),
                "wrong cancellation")
        digest(stop["incident"])
        return append(db, state, "cancelled", stop=stop)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)

    def command(name, *paths):
        parser = commands.add_parser(name)
        for key in (*paths, "out"):
            parser.add_argument(key, type=str if key == "adapter" else Path)
        return parser

    command("status")
    command("lock", "slate", "pool", "holdout").add_argument(
        "--mode", choices=("workflows", "action_probe"), default="workflows")
    command("draw", "slate", "pool", "holdout", "lock")
    command("entrant", "adapter")
    command("compare", "directory", "pool")
    command("nominate", "bundle", "directory", "spool", "assets", "pool")
    command("review", "folder")
    command("finish", "folder", "signed")
    command("cancel", "stop")
    args = cli.parse_args(argv)
    trust = read(shadow.TRUST)

    def load(path):
        return _json(read_regular_file(path))

    if args.command == "status":
        result = status(trust)
    elif args.command == "lock":
        with ledger(trust) as (db, state):
            result = request(db, state, trust, load(args.slate), load(args.pool), load(args.holdout), args.mode)
    elif args.command == "draw":
        result = begin(trust, load(args.slate), load(args.pool), load(args.holdout), load(args.lock))
    elif args.command == "entrant":
        state = status(trust)
        require(state["stage"] == "discovery" and state["lock"]["mode"] == "workflows",
                "no workflow discovery")
        index = [e["adapter"] for e in state["plan"]["entries"]].index(digest(args.adapter))
        result = entrant(state, index)
    elif args.command == "compare":
        result = compare(trust, args.directory, load(args.pool))
    elif args.command == "nominate":
        result = nominate(trust, load(args.bundle), args.directory, args.spool, args.assets, load(args.pool))
    elif args.command == "review":
        result, _, _ = review_request(status(trust), args.folder, trust)
    elif args.command == "finish":
        result = finish(trust, args.folder, load(args.signed))
    else:
        result = cancel(trust, load(args.stop))
    # A failed export can be recovered with status. Never redraw on recovery.
    write(args.out, result)
    print(json.dumps(dict(**HOLD, stage=result.get("stage", "unsigned"), digest=canonical(result))))


if __name__ == "__main__":
    main()
