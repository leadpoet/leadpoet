"""Offline operator workflow for prepaid sales evaluation and blind judge replay."""
import argparse
from decimal import Decimal, ROUND_CEILING, localcontext
from hashlib import sha256
import json
from pathlib import Path
import re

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
    return _batch(grant, inventory_sha256, requests, policy["judge_per_call_micros"]), occurrences


def _batch(grant, inventory, requests, unit):
    terms = grant["consent"]["terms"]
    cap = terms["caps"][funding.JUDGE]
    require(type(requests) is dict and funding.amount(unit, 1) * funding.MAX_READS == cap
            and len(requests) * unit <= cap, "uncovered judge requests")
    return dict(**sales.HOLD, funding=grant[funding.FUND_HASH], inventory=digest(inventory),
                expires=terms["expires"], max_per_call_micros=unit, requests=requests)


def _failed_response(raw):
    # Error details are opaque. Never choose between conflicting billing fields.
    def billing_fields(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result or key not in ("id", "model", "provider", "usage", "cost", "is_byok"),
                    "ambiguous failed response")
            result[key] = value
        return result

    try:
        response = json.loads(raw, object_pairs_hook=billing_fields, parse_float=Decimal)
    except json.JSONDecodeError:
        # A transport diagnostic or a prefix before the first JSON value
        # has no fields to cross-check. Never discard a partial value and
        # pretend the receipt resolved it, even on a zero-charge failure.
        transport = not any(char in raw for char in '{}[]"')
        before_value = re.fullmatch(r'\{\s*(?:"[a-zA-Z0-9_]+"\s*:?)?', raw.strip())
        require(transport or before_value, "ambiguous partial provider response")
        return {}
    require(type(response) is dict, "invalid provider error envelope")
    return response


def _micros(cost):
    require(type(cost) in (int, Decimal) and 0 <= cost <= 2**63 and len(str(cost)) <= 24,
            "invalid provider charge")
    require(Decimal(cost).as_tuple().exponent >= -18, "unbounded price precision")
    with localcontext() as ctx:
        ctx.prec = 48
        return Decimal(cost) * 1_000_000


def _response_charge(row, request):
    """Check the actual response before settlement, including unscorable work."""
    if row["status"] == "complete":
        response = _json(row["raw"], parse_float=Decimal)
        judging.vote(request, response)
        resolved = None
    else:
        value = row["resolved_micros"]
        require(type(value) is str and re.fullmatch(r"(?:0|[1-9][0-9]{0,18})(?:\.[0-9]{1,12})?", value),
                "missing exact failure charge")
        resolved = Decimal(value)
        response = _failed_response(row["raw"])
    if "model" in response:
        require(response["model"] == request["body"]["model"], "wrong completion model")
    usage = response.get("usage")
    has_cost = type(usage) is dict and "cost" in usage
    if type(usage) is dict and (has_cost or "is_byok" in usage):
        require(usage.get("is_byok") is False, "invalid provider charge")
    # An error before generation may carry an HTTP correlation ID only.
    error_only = (resolved == 0 and row["generation"] is None and response.get("error")
                  and not response.get("choices") and not has_cost)
    if resolved is None or ("id" in response and not error_only):
        require(row["generation"] and row["generation"] == response.get("id"), "wrong generation")
    if resolved is not None and not has_cost:
        return response, resolved
    require(has_cost, "missing provider charge")
    # Keep the exact decimal through summation, including partial failures.
    actual = _micros(usage["cost"])
    require(resolved is None or actual == resolved, "failure charge contradicts usage")
    return response, actual


def _provider_record(directory, account, row, request, response, actual):
    """Cross-check the independent account export, including the exact pre-rounding charge."""
    receipt = _json(funding.evidence(directory, row["receipt"]))
    fields(receipt, "account request endpoint provider_name source")
    require(receipt["account"] == account and receipt["request"] == row["request"]
            and receipt["endpoint"] == row["endpoint"], "wrong provider receipt scope")
    raw = funding.evidence(directory, receipt["source"])
    record = _json(raw, parse_float=Decimal)
    if row["generation"] is None:
        # A failed request with no generation needs a reconciled zero on the account ledger.
        fields(record, "status account request cost_micros currency")
        require(row["status"] == "failed" and actual == 0 and receipt["provider_name"] is None
                and record["account"] == account and record["request"] == row["request"]
                and record["currency"] == "USD" and record["status"] == "no_charge"
                and funding.amount(record["cost_micros"]) == 0, "missing zero-charge evidence")
        return
    # OpenRouter /generation. The display name alone cannot identify the routed endpoint.
    require("provider" not in response or response["provider"] == receipt["provider_name"],
            "inconsistent provider name")
    data = record.get("data") if type(record) is dict else None
    require(type(data) is dict and data.get("id") == row["generation"]
            and data.get("model") == request["body"]["model"] and data.get("is_byok") is False
            and type(data.get("cancelled")) is bool and (not data["cancelled"] or row["status"] == "failed")
            and type(receipt["provider_name"]) is str and receipt["provider_name"].strip()
            and data.get("provider_name") == receipt["provider_name"]
            and _micros(data.get("total_cost")) == actual, "generation record disagrees with exchange")


def exchanges(batch, path, archive_hash, evidence, account):
    """Require the original settlement-bound responses, including failed attempts.

    A stopped broker accounts for unsent requests explicitly. A timeout without
    independently resolved billing remains pending and cannot close the hold.
    """
    raw = read_regular_file(path, LIMIT)
    require(sha256(raw).hexdigest() == digest(archive_hash), "changed judge archive")
    rows, cost = {}, Decimal(0)
    for line in raw.splitlines():
        row = _json(line)
        keys = "request endpoint status raw billed_micros generation receipt"
        fields(row, keys + (" resolved_micros" if type(row) is dict and row.get("status") == "failed" else ""))
        key = digest(row["request"])
        require(key in batch["requests"] and key not in rows, "unknown or repeated request")
        request = batch["requests"][key]
        require(judging._hash(request) == key, "wrong judge request digest")
        if row["status"] != "complete":
            judging.validate_request(request)
        require([row["endpoint"]] == request["body"]["provider"]["only"], "wrong judge endpoint")
        billed = funding.amount(row["billed_micros"])
        require(billed <= batch["max_per_call_micros"], "over per-call cap")
        require(type(row["raw"]) is str, "missing raw exchange")
        status = row["status"]
        require(status in ("failed", "cancelled", "complete"), "unresolved judge call")
        if status == "cancelled":
            require(not billed and not row["raw"] and row["generation"] is None
                    and row["receipt"] is None, "billed unsent request")
        if billed:
            require(row["generation"] is not None, "missing billed generation")
        actual = Decimal(0)
        if status != "cancelled":
            response, actual = _response_charge(row, request)
            require(actual.to_integral_value(rounding=ROUND_CEILING) == billed, "provider usage mismatch")
            _provider_record(evidence, account, row, request, response, actual)
        rows[key] = row
        with localcontext() as ctx:
            ctx.prec = 48
            cost += actual
    require(rows.keys() == batch["requests"].keys(), "incomplete judge receipts")
    return rows, int(cost.to_integral_value(rounding=ROUND_CEILING))


def _settle(grant, bill, evidence, trust, batch, archive_path, *, recover):
    """Derive every row and charge here. Only a verified archive can consume a hold."""
    key = grant[funding.FUND_HASH]
    require((batch is None) == (archive_path is None), "need both queue and archive")
    batch_hash = canonical(batch) if batch is not None else None
    if not recover:
        with funding.journal() as db:
            require(funding.held(db, grant) == batch_hash, "changed queue")
    if batch is None:
        cost, rows = 0, {}
    else:
        expected = _batch(grant, batch.get("inventory"), batch.get("requests"), batch.get("max_per_call_micros"))
        require(canonical(expected) == batch_hash, "wrong judge funding")
        account = grant["funding"][funding.JUDGE]["account"]
        rows, cost = exchanges(batch, archive_path, bill["archive"], evidence, account)
    spent, receipts = funding.verify_bill(grant, bill, evidence, trust, batch_hash, cost, rows)
    with funding.journal() as db:
        if recover:
            row = db.execute("SELECT queue,final,grant_json FROM holds WHERE id=?", (key,)).fetchone()
            require(row and row[0] == batch_hash and row[1] and canonical(_json(row[1])) == canonical(bill)
                    and canonical(_json(row[2])) == canonical(grant), "not reconciled")
            expected = [*funding.reservation_refs(grant), *receipts]
            used = {ref for ref, in db.execute("SELECT ref FROM used WHERE owner=?", (key,))}
            require(len(expected) == len(used) and set(expected) == used, "missing or changed settlement evidence")
        else:
            require(funding.held(db, grant) == batch_hash, "wrong queue")
            funding.consume(db, key, receipts)
            db.execute("UPDATE holds SET final=? WHERE id=?", (json.dumps(bill), key))
    total = grant["consent"]["terms"]["total_micros"]
    return dict(**sales.HOLD, funding=key, billed_micros=spent,
                refunded_micros=total - spent, unused_micros=total - spent), rows


def settle(grant, bill, evidence, trust, queue_path=None, archive_path=None, *, recover=False):
    """Allow a shutdown before judging, never silently drop an issued batch."""
    batch = _json(read_regular_file(queue_path, LIMIT)) if queue_path is not None else None
    require(queue_path is None or type(batch) is dict, "invalid judge batch")
    result, _ = _settle(grant, bill, evidence, trust, batch, archive_path, recover=recover)
    return result


def score(args, grant, policy, bill, archive_path, evidence):
    """Recover the exact settlement and apply both original votes to each occurrence."""
    lines = bill["lines"]
    require(lines["benchmark_gpu"]["status"] == lines[funding.JUDGE]["status"] == "complete"
            and all(line["status"] != "failed" for line in lines.values()), "failed evaluation")
    batch, occurrences = batch_for(*args, grant, policy)
    _, rows = _settle(grant, bill, evidence, read(shadow.TRUST), batch, archive_path, recover=True)
    votes = [judging.vote(batch["requests"][key], _json(rec["raw"])) for key, rec in rows.items()]
    panel = {slot: [v for v in votes if v["packet"] in tokens] for slot, tokens in occurrences.items()}
    result = sales.replay(*args, panel=panel)
    return dict(result, automated_review=True, unique_judge_calls=len(rows),
                funding=grant[funding.FUND_HASH], settlement=bill[funding.BILL_HASH])


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="action", required=True)
    subs.add_parser("init-journal", help="Create the private ledger once. Refuse any existing file.")
    quote = subs.add_parser("quote")
    quote.add_argument("slate", type=Path)
    quote.add_argument("policy", type=Path)
    quote.add_argument("out", type=Path)
    quote.add_argument("--slate-sha256", required=True)
    quote.add_argument("--lease", required=True)
    quote.add_argument("--expires", type=int, required=True)
    quote.add_argument("--payer-id", required=True, help="Verified SHA-256 identifier of the original payer.")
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
        if action in ("queue", "settle"):
            p.add_argument("--recover", action="store_true")
        if action == "settle":
            p.add_argument("--queue", type=Path)
        if action in ("settle", "score"):
            p.add_argument("--archive", type=Path, required=action == "score")
    args = cli.parse_args(argv)
    if args.action == "init-journal":
        funding.init_journal()
        print(json.dumps(dict(initialized=True, authorized=False)))
        return
    if args.action == "quote":
        write(args.out, funding.quote(read(args.slate), args.slate_sha256, args.lease,
                                      read(args.policy), args.expires, payer_id=args.payer_id))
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
            result = settle(grant, load("bill"), evidence, trust, args.queue, args.archive, recover=args.recover)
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
