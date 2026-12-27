"""Offline operator workflow for prepaid sales evaluation and blind judge replay."""
import argparse
from decimal import Decimal, ROUND_CEILING, localcontext
from hashlib import sha256
import json
from pathlib import Path

from . import funding, judging, sales1000 as sales, shadow
from .adapter import read_regular_file
from .benchmark import write
from .intake import _json
from .screen import canonical, digest, fields, read, require

LIMIT = 256 * 1024 * 1024


def batch_for(server, cases, mechanical, folder, plan, inventory_sha256, grant, policy):
    terms = grant["consent"]["terms"]
    require(terms["plan"] == canonical(plan) and terms["policy"] == canonical(policy), "scope mismatch")
    packets, occurrences = {}, {}
    for slot, records, votes in sales.authenticated_slots(server, folder, plan, inventory_sha256):
        require(not votes, "mixed reviews")
        sales.grade(server.bench, cases, mechanical, records, [])
        occurrences[slot] = set()
        eligible = judging.collect(server.bench, cases, records, occurrences=occurrences[slot])
        for token, packet in eligible.items():
            require(packets.setdefault(token, packet) == packet, "different writing for identical digest")
    requests = judging.requests(packets, policy["readers"])
    unit = policy["judge_per_call_micros"]
    require(len(requests) * unit <= terms["caps"][funding.JUDGE], "uncovered judge requests")
    return dict(**sales.HOLD, funding=grant[funding.FUND_HASH], inventory=inventory_sha256,
                expires=terms["expires"], max_per_call_micros=unit, requests=requests), occurrences


def usage_micros(raw):
    # Never truncate a fractional micro when checking an individual ceiling.
    usage = json.loads(raw, parse_float=Decimal)["usage"]
    cost = usage["cost"]
    require(usage.get("is_byok") is False and type(cost) in (int, Decimal)
            and 0 <= cost <= 2**63 and len(str(cost)) <= 24, "invalid provider charge")
    require(Decimal(cost).as_tuple().exponent >= -18, "unbounded price precision")
    return Decimal(cost) * 1_000_000


def exchanges(batch, path, archive_hash, evidence):
    """Require the original settlement-bound responses, including failed attempts.

    A stopped broker accounts for unsent requests explicitly. A timeout without
    independently resolved billing remains pending and cannot close the hold.
    """
    raw = read_regular_file(path, LIMIT)
    require(sha256(raw).hexdigest() == digest(archive_hash), "changed judge archive")
    rows, references, cost = {}, [], Decimal(0)
    for line in raw.splitlines():
        row = _json(line)
        fields(row, "request endpoint status raw billed_micros generation receipt")
        key = digest(row["request"])
        require(key in batch["requests"] and key not in rows, "unknown or repeated request")
        request = batch["requests"][key]
        require([row["endpoint"]] == request["body"]["provider"]["only"], "wrong judge endpoint")
        billed = funding.amount(row["billed_micros"])
        require(billed <= batch["max_per_call_micros"], "over per-call cap")
        require(type(row["raw"]) is str, "missing raw exchange")
        status = row["status"]
        require(status in ("failed", "cancelled", "complete"), "unresolved judge call")
        if status == "cancelled":
            require(not billed and not row["raw"] and row["generation"] is None
                    and row["receipt"] is None, "billed unsent request")
        else:
            # Independent verifier retains the route, privacy and charge proof,
            # including affirmative no-charge evidence on a network timeout.
            funding.evidence(evidence, row["receipt"])
            references.append(row["receipt"])
        if billed:
            require(row["generation"] is not None, "missing billed generation")
        if row["generation"] is not None:
            require(isinstance(row["generation"], str) and row["generation"].strip(), "invalid generation")
            references.append(canonical(["openrouter-generation", row["generation"]]))
        actual = billed
        if status == "complete" or row["raw"].lstrip().startswith("{"):
            response = _json(row["raw"])
            if status == "complete" or response.get("id"):
                require(row["generation"] and row["generation"] == response["id"], "wrong generation")
            if status == "complete" or (response.get("usage") or {}).get("cost") is not None:
                actual = usage_micros(row["raw"])
                require(actual.to_integral_value(rounding=ROUND_CEILING) == billed, "provider usage mismatch")
        rows[key] = row
        with localcontext() as ctx:
            ctx.prec = 48
            cost += actual
    require(rows.keys() == batch["requests"].keys(), "incomplete judge receipts")
    return rows, int(cost.to_integral_value(rounding=ROUND_CEILING)), references


def settle(grant, bill, evidence, trust, queue_path=None, archive_path=None):
    """Allow a shutdown before judging, never silently drop an issued batch."""
    require((queue_path is None) == (archive_path is None), "need both queue and archive")
    if queue_path is None:
        batch_hash, cost, references = None, 0, []
    else:
        batch = _json(read_regular_file(queue_path, LIMIT))
        batch_hash = canonical(batch)
        with funding.journal() as db:
            require(funding.held(db, grant) == batch_hash, "changed queue")
        rows, cost, references = exchanges(batch, archive_path, bill["archive"], evidence)
        if any(row["status"] != "complete" for row in rows.values()):
            require(bill["lines"][funding.JUDGE]["status"] == "failed", "unfinished judges")
    return funding.close(grant, bill, evidence, trust, batch_hash, cost, references)


def score(args, grant, policy, bill, archive_path, evidence):
    """Recompute every request and vote without modifying signed input files."""
    with funding.journal() as db:
        row = db.execute("SELECT queue,final FROM holds WHERE id=?", (grant[funding.FUND_HASH],)).fetchone()
        require(row and row[1] and canonical(json.loads(row[1])) == canonical(bill), "not reconciled")
    lines = bill["lines"]
    require(lines["benchmark_gpu"]["status"] == lines[funding.JUDGE]["status"] == "complete"
            and all(line["status"] != "failed" for line in lines.values()), "failed evaluation")
    batch, occurrences = batch_for(*args, grant, policy)
    require(canonical(batch) == row[0], "different judge batch")
    rows, _, _ = exchanges(batch, archive_path, bill["archive"], evidence)
    votes = [judging.vote(batch["requests"][key], _json(rec["raw"])) for key, rec in rows.items()]
    panel = {slot: [v for v in votes if v["packet"] in tokens] for slot, tokens in occurrences.items()}
    result = sales.replay(*args, panel=panel)
    return dict(result, automated_review=True, unique_judge_calls=len(rows),
                funding=grant[funding.FUND_HASH], settlement=bill[funding.BILL_HASH])


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="action", required=True)
    quote = subs.add_parser("quote")
    quote.add_argument("slate", type=Path)
    quote.add_argument("policy", type=Path)
    quote.add_argument("out", type=Path)
    quote.add_argument("--slate-sha256", required=True)
    quote.add_argument("--lease", required=True)
    quote.add_argument("--expires", type=int, required=True)
    consent = subs.add_parser("consent")
    consent.add_argument("quote", type=Path)
    consent.add_argument("out", type=Path)
    consent.add_argument("--wallet", required=True)
    consent.add_argument("--hotkey", required=True)
    consent.add_argument("--max-micros", required=True, type=int)
    for action in ("reserve", "queue", "settle", "score"):
        p = subs.add_parser(action)
        p.add_argument("package", type=Path)
        if action in ("queue", "score"):
            p.add_argument("node", type=Path)
            p.add_argument("captures", type=Path)
            p.add_argument("out", type=Path)
            p.add_argument("--inventory-sha256", required=True)
        if action == "queue":
            p.add_argument("--recover", action="store_true")
        if action == "settle":
            p.add_argument("--queue", type=Path)
        if action in ("settle", "score"):
            p.add_argument("--archive", type=Path, required=action == "score")
    args = cli.parse_args(argv)
    if args.action == "quote":
        write(args.out, funding.quote(read(args.slate), args.slate_sha256, args.lease,
                                      read(args.policy), args.expires))
        return
    if args.action == "consent":
        from bittensor_wallet import Wallet
        wallet = Wallet(name=args.wallet, hotkey=args.hotkey)
        write(args.out, funding.consent(wallet.hotkey, read(args.quote), args.max_micros))
        return
    package = args.package

    def load(name):
        return _json(read_regular_file(package / (name + ".json"), 1024 * 1024))

    grant, policy, slate = load("grant"), load("policy"), load("slate")
    trust, evidence = read(shadow.TRUST), package / "evidence"
    if args.action == "reserve":
        result = funding.reserve(grant, slate, policy, evidence, trust)
    else:
        terms = funding.verify(grant, slate, policy, evidence, trust)
        if args.action == "settle":
            result = settle(grant, load("bill"), evidence, trust, args.queue, args.archive)
        else:
            plan = sales.prepare(slate, trust["sales_slate"], terms["lease"])
            with sales.evaluator(args.node) as evaluator:
                inputs = (*evaluator, args.captures, plan, args.inventory_sha256)
                if args.action == "queue":
                    batch, _ = batch_for(*inputs, grant, policy)
                    funding.queue_once(grant, canonical(batch), recover=args.recover)
                    write(args.out, batch)
                    result = dict(**sales.HOLD, batch=canonical(batch), requests=len(batch["requests"]))
                else:
                    report = score(inputs, grant, policy, load("bill"), args.archive, evidence)
                    write(args.out, report)
                    result = dict(**sales.HOLD, report=canonical(report))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
