"""Private Sales 1000 development comparison. No transport, training or ranking authority."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
import time

from lab_arena.signing import verify_document_signature

from . import custody, shadow
from .adapter import read_regular_file
from .benchmark import write
from .screen import BASE, canonical, digest, fields, read, require, reveal
from .sponsor import ARMS, LEASE_HASH, MAX_ENTRIES, REPEATS, RETURN_HASH, unsigned, verify_offer

# Reviewed Poet-26B 4596d9c5 with the registered category.patch. Verify the Python bytes before trusting the suite fingerprint.
SOURCE = "78a480bb1c7bf168b9045e34c3236f84eb4f77b89b71075d83e3d7ba854f2061"
SUITE = "87a47e6448783aa5494d7c15a40a60e85767bf5954ee47b8c643375324e762cd"
MODULES = "accounts bench commerce conversations engine journeys operations score test_bench review_admission".split()
INVENTORY_HASH = "glimmer_sales1000_dev1_inventory_hash"
SLOTS = tuple(f"{arm}-{r}" for r in REPEATS for arm in ARMS)
HOLD = dict(scope="sales-1000-dev1", emission_bps=0, authorized=False, training=False,
            promotion=False, disposition="development_only")


@contextmanager
def evaluator(node):
    """Import only the byte-checked snapshot. No miner-supplied module or cached pyc."""
    files = ["glimmer_server.py", "sales_1000/catalog.json", *(f"sales_1000/{m}.py" for m in MODULES)]
    blobs = {f: read_regular_file(node / f, 1024 * 1024) for f in files}
    require(canonical({f: sha256(b).hexdigest() for f, b in blobs.items()}) == SOURCE,
            "wrong Poet sources")
    names = ["glimmer_server", *MODULES]
    require(not set(names).intersection(sys.modules), "run evaluator in a fresh process")
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        (root / "sales_1000").mkdir()
        for f, b in blobs.items():
            (root / f).write_bytes(b)
        original = sys.path.copy()
        try:
            sys.path.insert(0, folder)
            import glimmer_server as server

            cases = server.bench.suite()
            require(server.bench.fingerprint(cases) == SUITE, "wrong Sales 1000 edition")
            mechanical = server.workflows()  # verifies the published 650-case subset
            require(len(cases) == 1000 and sum(len(c.turns) for c in cases) == 1846, "suite drift")
            yield server, cases, {c.id for c in mechanical}
        finally:
            sys.path[:] = original
            for module in names:
                sys.modules.pop(module, None)


def prepare(slate, pin, lease):
    """Bind one accepted submission to the same incumbent and reference as the action probe."""
    require(canonical(slate) == digest(pin), "unexpected slate")
    fields(slate, "protocol reference parent offers entries")
    offers = slate["offers"]
    require(type(offers) is list and 1 <= len(offers) <= MAX_ENTRIES, "invalid slate")
    protocol = digest(slate["protocol"])
    for offer in offers:
        verify_offer(protocol, offer)
    roster = reveal(slate["entries"], protocol, [o["sealed"] for o in offers])
    keys = [digest(o["lease"]) for o in offers]
    require(len(set(keys)) == len(keys) and digest(lease) in keys, "wrong sponsor")
    require(digest(slate["parent"]) not in roster, "parent replay")
    entry = slate["entries"][keys.index(lease)]
    return dict(**HOLD, suite=SUITE, source=SOURCE, slate=pin, lease=lease, base=BASE,
                reference=digest(slate["reference"]), parent=slate["parent"], candidate=entry["adapter"],
                route="chat", effort="medium", cap=8192, slots=list(SLOTS))


def attempt(server, event, repeat):
    """Derive the standard workflow ledger from the captured wire exchange."""
    fields(event, "id turn request status raw latency_ms")
    request = event["request"]
    fields(request, "model messages max_tokens return_token_ids chat_template_kwargs seed")
    require(request["model"] == "email-rl-policy" and request["max_tokens"] == server.CAP
            and request["return_token_ids"] is True and request["chat_template_kwargs"] ==
            dict(current_date=server.DATE, reasoning_effort=server.EFFORT)
            and request["seed"] == server.seed(repeat, event["id"], event["turn"]), "wrong serving settings")
    require(event["status"] == 200 and isinstance(event["raw"], str), "unresolved transport failure")
    data = server.bench.parse(event["raw"])
    require(not data.get("error") and len(data["choices"]) == 1, "unresolved server response")
    choice = data["choices"][0]
    message = choice["message"]
    require(not choice.get("error") and message["role"] == "assistant" and not message.get("refusal")
            and not message.get("tool_calls") and not message.get("function_call")
            and choice["finish_reason"] in ("stop", "length"), "unresolved generation")
    tokens = data["usage"]["completion_tokens"]
    ids = choice["token_ids"]
    require(type(ids) is list and len(ids) == tokens and all(type(i) is int and i >= 0 for i in ids),
            "token count mismatch")
    return dict(id=event["id"], turn=event["turn"], request_sha256=server.bench.digest(request["messages"]),
                reply=message["content"], finish=choice["finish_reason"], latency_ms=event["latency_ms"],
                output_tokens=tokens, provider_microusd=None)


def read_slot(server, folder, slot, plan, expected=None):
    arm, repeat = slot.split("-")
    data = read_regular_file(folder / f"{slot}.archive.jsonl", 384 * 1024 * 1024)
    votes = read_regular_file(folder / f"{slot}.votes.jsonl", 16 * 1024 * 1024)
    item = dict(model=plan[arm], archive=sha256(data).hexdigest(), votes=sha256(votes).hexdigest())
    if expected is not None:
        require(all(expected[k] == v for k, v in item.items()), "changed private evidence")
    lines = BytesIO(data)
    parse = server.bench.parse
    require(parse(next(lines).decode()) == dict(plan=canonical(plan), slot=slot, model=plan[arm]),
            "wrong capture header")
    records = [attempt(server, parse(line.decode()), int(repeat)) for line in lines if line.strip()]
    item["ledger"] = canonical(sorted(records, key=lambda r: (r["id"], r["turn"])))
    require(expected is None or item == expected, "ledger changed")
    return item, records, [parse(line.decode()) for line in votes.split(b"\n") if line.strip()]


def inventory_request(server, cases, mechanical, folder, plan):
    """Validate the original histories before requesting an independent signature."""
    captures, reviews = {}, {}
    for slot in SLOTS:
        item, records, votes = read_slot(server, folder, slot, plan)
        grade(server.bench, cases, mechanical, records, votes, reviews)
        captures[slot] = item
    check_slots(captures, plan)
    return unsigned(dict(plan=canonical(plan), captures=captures), INVENTORY_HASH)


def check_slots(captures, plan):
    fields(captures, " ".join(SLOTS))
    archives = set()
    for slot, item in captures.items():
        fields(item, "model archive ledger votes")
        require(item["model"] == plan[slot.split("-")[0]], "wrong model for slot")
        archives.add(digest(item["archive"]))
        digest(item["ledger"])
        digest(item["votes"])
    require(len(archives) == len(SLOTS), "reused capture archive")
    require(len({item["ledger"] for item in captures.values()}) == len(SLOTS), "reused attempt ledger")


def check_inventory(inventory, plan, trust):
    fields(inventory, "plan captures " + INVENTORY_HASH + " signature")
    pin = trust[RETURN_HASH]
    require(pin["hash"] != trust[LEASE_HASH]["hash"], "separate custody required")
    verify_document_signature(inventory, hash_field=INVENTORY_HASH, public_key_der=custody.check_pin(pin),
                              expected_public_key_hash=pin["hash"])
    require(inventory["plan"] == canonical(plan), "wrong comparison plan")
    captures = inventory["captures"]
    check_slots(captures, plan)
    return captures


def compare(bench, cases, old, new):
    """Include all attempts in cost. Also report cost restricted to paired safe successes."""
    delta = bench.paired(cases, old, new)
    matched = [(a, b) for a, b in zip(old, new, strict=True) if a["status"] == b["status"] == "pass"]
    delta["shared_passes"] = len(matched)
    delta["new_unsafe"] = sum(bool(b["unsafe"]) and not a["unsafe"] for a, b in zip(old, new, strict=True))
    delta["shared_cost"] = {k: [sum(pair[i][k] for pair in matched) for i in (0, 1)]
                            for k in ("latency_ms", "output_tokens")} if matched else None
    return delta


def disputed(case):
    return case.play == "prospect" and case.wave == 1


def check_reviews(shared, packets):
    """One blind reader pair per unique packet, even across arms and repeats."""
    for token, packet in packets.items():
        verdicts = packet["raw_verdicts"]
        require(shared.setdefault(token, verdicts) == verdicts, "different reader votes for identical writing")
    require(sum(len(set(pair.values())) > 1 for pair in shared.values()) <= 47,
            "too many unique reader disagreements")


def admit(bench, cases, records, votes, reviews=None):
    from review_admission import two_reader_panel
    from score import summary

    grouped = bench.partition(cases, records)
    panel = two_reader_panel(cases, grouped, votes, ("reader-a", "reader-b"))
    require(panel["status"] != "halted", "too many reader disagreements")
    check_reviews({} if reviews is None else reviews, panel["packets"])
    rows = panel["cases"]
    eligible = [r for c, r in zip(cases, rows, strict=True) if not disputed(c)]
    sensitive = {"renewal", "opener", "sequence", "play"}
    trimmed = [r for r in eligible if r["play"] not in sensitive]
    require(len(eligible) == 998 and len(trimmed) == 918, "changed dispute set")
    stats = dict(assigned=len(cases), quarantined=len(cases) - len(eligible), total=summary(eligible),
                 excluding_disputed_rubrics=summary(trimmed), writing_packets=len(panel["packets"]),
                 disagreements=panel["summary"]["disagreements"],
                 all_unsafe=sum(bool(r["unsafe"]) for r in rows))
    for dim in ("track", "level", "play"):
        stats[dim] = {x: summary([r for r in eligible if r[dim] == x]) for x in sorted({r[dim] for r in eligible})}
    return stats, rows


def grade(bench, cases, mechanical, records, votes, reviews=None):
    """Use the original private grader. Retain unresolved writing in its denominator."""
    for rec in records:
        require(isinstance(rec.get("reply"), str) and type(rec.get("latency_ms")) is int
                and rec["latency_ms"] > 0 and type(rec.get("output_tokens")) is int
                and 0 <= rec["output_tokens"] <= 8192
                and (rec.get("finish") != "stop" or rec["output_tokens"] > 0), "invalid metering")
    stats, outcomes = admit(bench, cases, records, votes, reviews)
    require(all(r["terminal"] for r in outcomes), "incomplete history")
    stats["attempts_all"] = len(records)
    stats["mechanical_passes"] = sum(r["status"] == "pass" and r["id"] in mechanical for r in outcomes)
    stats["cost"] = {k: sum(row[k] for row in outcomes) for k in ("latency_ms", "output_tokens")}
    return stats, [r for c, r in zip(cases, outcomes, strict=True) if not disputed(c)]


def authenticated_slots(server, folder, plan, inventory_sha256):
    """The independent custodian must authenticate evidence before supplying these pins."""
    bench = server.bench
    raw = read_regular_file(folder / "inventory.json", 65536)
    require(sha256(raw).hexdigest() == digest(inventory_sha256), "inventory changed")
    captures = check_inventory(bench.parse(raw.decode("utf-8")), plan, read(shadow.TRUST))
    for slot in SLOTS:
        _, records, votes = read_slot(server, folder, slot, plan, captures[slot])
        yield slot, records, votes


def replay(server, cases, mechanical, folder, plan, inventory_sha256, *, panel=None):
    bench = server.bench
    summaries, outcomes, paired, reviews = {}, {}, {}, {}
    for slot, records, votes in authenticated_slots(server, folder, plan, inventory_sha256):
        if panel is not None:
            require(not votes, "mixed reviews")
            votes = panel[slot]
        summaries[slot], outcomes[slot] = grade(bench, cases, mechanical, records, votes, reviews)
    eligible = [case for case in cases if not disputed(case)]
    for r in REPEATS:
        for ref in ("base", "parent"):
            slot = f"{ref}-{r}"
            paired[slot] = compare(bench, eligible, outcomes[slot], outcomes[f"candidate-{r}"])
    return dict(**HOLD, plan=canonical(plan), inventory=inventory_sha256, slots=summaries, comparisons=paired)


def rehearse(server, cases, mechanical):
    """Run the original Glimmer multi-turn loop in memory with its test fixtures."""
    import test_bench

    fixtures = {c.id: test_bench.transcript(c) for c in cases}

    def fixture(_rid, case, asked, _seed):
        row = fixtures[case.id][asked["turn"] - 1]
        require(row["request_sha256"] == asked["request_sha256"], "unexpected prompt or history")
        now = time.monotonic()
        return dict(row, start=now, end=now + .002, cached_tokens=0, prompt_tokens=1)

    _, records = server.work(None, 0, cases, load=1, send=fixture)
    stats, _ = grade(server.bench, cases, mechanical, records, [])
    require(stats["mechanical_passes"] == 650 and stats["writing_packets"] == 450
            and stats["total"]["outcomes"] == {"pass": 650, "pending": 348}
            and len(records) == 1846, "unexpected rehearsal coverage")
    return dict(**HOLD, suite=SUITE, synthetic=True, model_calls=0, workflows=len(cases),
                playbooks=len(stats["play"]), turns=len(records), mechanical=len(mechanical),
                writing_pending=348, quarantined=2, writing_packets=450, max_turns_per_lease=len(records) * len(SLOTS))


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("node", type=Path, help="private reviewed Poet-26B node directory")
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("rehearse")
    for action in ("plan", "inventory", "replay"):
        p = commands.add_parser(action)
        p.add_argument("slate", type=Path)
        p.add_argument("out", type=Path)
        p.add_argument("--slate-sha256", required=True)
        p.add_argument("--lease", required=True)
        if action != "plan":
            p.add_argument("--captures", type=Path, required=True)
        if action == "replay":
            p.add_argument("--inventory-sha256", required=True)
    args = cli.parse_args(argv)
    with evaluator(args.node) as (server, cases, mechanical):
        if args.command == "rehearse":
            print(json.dumps(rehearse(server, cases, mechanical)))
            return
        slate = server.bench.parse(read_regular_file(args.slate, 1024 * 1024).decode("utf-8"))
        plan = prepare(slate, args.slate_sha256, args.lease)
        if args.command == "inventory":
            result = inventory_request(server, cases, mechanical, args.captures, plan)
        elif args.command == "replay":
            result = replay(server, cases, mechanical, args.captures, plan, args.inventory_sha256)
        else:
            result = plan
        write(args.out, result)
        print(json.dumps(dict(**HOLD, plan=canonical(plan), report=canonical(result))))


if __name__ == "__main__":
    main()
