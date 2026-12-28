"""Private accounting for one prepaid Sales 1000 development comparison.

No money movement or network access. The independent verifier attests actual
escrow and provider ceilings. A single persistent controller fences replays.
"""
from contextlib import closing, contextmanager
from functools import cache
from hashlib import sha256
import json
import os
import re
import sqlite3
import stat
import time

from . import custody, judging, sales1000, shadow, sponsor
from .adapter import read_regular_file
from .intake import _json
from .screen import canonical, digest, fields, require

DOMAIN = "sn71.glimmer.sales1000.prepaid.v2"
FUND_HASH = "glimmer_sales_funding_hash"
BILL_HASH = "glimmer_sales_settlement_hash"
REFUND_HASH = "glimmer_workflow_refund_hash"
LINES = ("benchmark_gpu", "verification_gpu", "buyers", "tools", "adjudication")
JUDGE = "openrouter"
JUDGE_HASH = "glimmer_sales_judge_manifest_hash"
MAX_READS = 450 * len(sales1000.SLOTS) * 2
TERMS = dict(scope=DOMAIN, payer="miner", control="validator", emission_bps=0,
             validator_overhead=["cpu", "storage", "bandwidth"], subsidy_micros=0,
             failed_attempts="included", fallback=False)


def amount(n, minimum=0):
    require(type(n) is int and minimum <= n < 2**63, "invalid miner amount")
    return n


def ceilings(policy):
    """Reserve the worst case before the first GPU call, including both readers."""
    fields(policy, "readers caps judge_per_call_micros")
    judging.validate_policy(policy["readers"])
    caps = policy["caps"]
    fields(caps, " ".join(LINES))
    result = {k: amount(v, int(k.endswith("_gpu"))) for k, v in caps.items()}
    result[JUDGE] = MAX_READS * amount(policy["judge_per_call_micros"], 1)
    amount(sum(result.values()), 1)
    return result


def quote(slate, pin, lease, policy, expires, *, payer_id):
    plan = sales1000.prepare(slate, pin, lease)
    owner = next(o["sealed"]["hotkey"] for o in slate["offers"] if o["lease"] == lease)
    caps = ceilings(policy)
    return dict(**TERMS, hotkey=owner, lease=lease, plan=canonical(plan), policy=canonical(policy),
                payer_id=digest(payer_id), expires=amount(expires, 1), caps=caps, total_micros=sum(caps.values()))


def message(terms):
    fields(terms, " ".join(TERMS) + " hotkey lease plan policy payer_id expires caps total_micros")
    require(canonical({k: terms[k] for k in TERMS}) == canonical(TERMS), "wrong terms")
    fields(terms["caps"], " ".join((*LINES, JUDGE)))
    for key in ("plan", "lease", "policy", "payer_id"):
        digest(terms[key])
    require(sum(amount(v) for v in terms["caps"].values()) == amount(terms["total_micros"], 1),
            "wrong total")
    amount(terms["expires"], 1)
    return DOMAIN + "/" + canonical(terms)


def consent(wallet, terms, miner_max):
    require(wallet.ss58_address == terms["hotkey"] and terms["total_micros"] <= amount(miner_max, 1),
            "wrong miner or ceiling")
    return dict(terms=terms, signature=wallet.sign(message(terms).encode()).hex())


def authority(doc, kind, trust):
    pins = [custody.check_pin(trust[k]) for k in (sponsor.LEASE_HASH, sponsor.RETURN_HASH, FUND_HASH)]
    require(len(set(pins)) == 3, "separate verifier required")
    return sponsor.authority(doc, kind, {**trust, kind: trust[FUND_HASH]})


def evidence(directory, key):
    blob = read_regular_file(directory / digest(key), 16 * 1024 * 1024)
    require(blob and sha256(blob).hexdigest() == key, "missing or changed original")
    return blob


def verify(grant, slate, policy, directory, trust):
    """Authenticate escrow, scope and original records. Expiry gates new holds only."""
    from lab_arena.chain import wallet_signature_verifier

    fields(grant, "consent issued claim clearance routing funding " + FUND_HASH + " signature")
    authority(grant, FUND_HASH, trust)
    signed = grant["consent"]
    fields(signed, "terms signature")
    terms = signed["terms"]
    text = message(terms)
    require(isinstance(signed["signature"], str) and re.fullmatch("[0-9a-f]{128}", signed["signature"])
            and wallet_signature_verifier(terms["hotkey"], signed["signature"], text), "bad miner consent")
    require(terms["policy"] == digest(trust["sales_policy"]) and
            canonical(quote(slate, trust["sales_slate"], terms["lease"], policy, terms["expires"],
                            payer_id=terms["payer_id"]))
            == canonical(terms), "unapproved plan or budget")
    require(grant["clearance"] == digest(trust["sales_clearance"]), "wrong clearance")
    require(0 < terms["expires"] - amount(grant["issued"], 1) <= 86400, "invalid funding window")
    active = {k: v for k, v in terms["caps"].items() if v}
    fields(grant["funding"], " ".join(active))
    origins = [digest(grant["claim"]), grant["clearance"], digest(grant["routing"])]
    for kind, line in grant["funding"].items():
        fields(line, "deposit account hard_cap prepaid_micros")
        digest(line["account"])
        require(amount(line["prepaid_micros"]) == active[kind], "uncovered charge")
        origins.extend([digest(line["deposit"]), digest(line["hard_cap"])])
    require(len(set(origins)) == len(origins), "reused funding evidence")
    for key in origins:
        evidence(directory, key)
    return terms


_SCHEMA = {
    "holds": """CREATE TABLE holds (
        id TEXT PRIMARY KEY, lease TEXT UNIQUE, plan TEXT UNIQUE, grant_json TEXT,
        queue TEXT, final TEXT)""",
    "used": "CREATE TABLE used (ref TEXT PRIMARY KEY, owner TEXT)",
    "champion_events": """CREATE TABLE champion_events (
        previous TEXT PRIMARY KEY, digest TEXT UNIQUE, record TEXT NOT NULL)""",
    "retired": "CREATE TABLE retired (id TEXT PRIMARY KEY)",
    "champion_registry": """CREATE TABLE champion_registry (
        identity TEXT PRIMARY KEY, owner TEXT NOT NULL, cumulative INTEGER NOT NULL)""",
    "champion_launches": """CREATE TABLE champion_launches (
        reservation TEXT PRIMARY KEY, digest TEXT UNIQUE NOT NULL, record TEXT NOT NULL)""",
    "champion_sources": """CREATE TABLE champion_sources (
        reservation TEXT PRIMARY KEY, parent TEXT NOT NULL, directory TEXT NOT NULL,
        lease TEXT NOT NULL, adapter TEXT NOT NULL)""",
}


def _ledger_path():
    folder = shadow.SPOOL
    file = folder / "sales.sqlite"
    info = folder.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077,
            "untrusted accounting path")
    return file


def _layout(db):
    # Check constraints as well as column names. Recreating a missing table
    # would erase the evidence needed to reject a replay.
    def normalized(sql):
        return tuple(re.findall(r"[a-z_][a-z_0-9]*|[0-9]+|[^\s]", sql.lower())) if sql is not None else None

    return frozenset((kind, name, table, normalized(sql)) for kind, name, table, sql in
                     db.execute("SELECT type,name,tbl_name,sql FROM sqlite_master"))


@cache
def _expected_layout():
    # Let the same SQLite build derive the indexes implied by the constraints.
    with closing(sqlite3.connect(":memory:")) as db:
        for sql in _SCHEMA.values():
            db.execute(sql)
        return _layout(db)


def _check_schema(db):
    require(_layout(db) == _expected_layout(), "invalid ledger schema")
    require(db.execute("PRAGMA quick_check").fetchall() == [("ok",)], "corrupt ledger")


def init_journal():
    """Create a new ledger once. Existing paths, including empty files, are refused."""
    file = _ledger_path()
    fd = os.open(file, os.O_CREAT | os.O_EXCL | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
    os.close(fd)
    # A failed or interrupted initialization remains unusable until an operator
    # investigates. Never remove or overwrite an existing ledger automatically.
    with closing(sqlite3.connect(file.as_uri() + "?mode=rw", uri=True)) as db, db:
        db.execute("PRAGMA synchronous=FULL")
        db.execute("BEGIN IMMEDIATE")
        for sql in _SCHEMA.values():
            db.execute(sql)
        _check_schema(db)
    directory = os.open(file.parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


@contextmanager
def journal():
    """Open only an initialized, intact private ledger. Never start over."""
    file = _ledger_path()
    info = file.lstat()
    require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o077
            and info.st_nlink == 1 and info.st_size > 0, "invalid ledger")
    with closing(sqlite3.connect(file.as_uri() + "?mode=rw", uri=True)) as db, db:
        try:
            db.execute("PRAGMA synchronous=FULL")
            db.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            if getattr(exc, "sqlite_errorcode", None) != sqlite3.SQLITE_BUSY:
                raise
            # No write has begun. The other issuer may already be advancing
            # this round, so recheck the ledger before retrying the same request.
            raise ValueError("ledger busy, recheck status before retrying") from exc
        _check_schema(db)
        yield db


def active(grant):
    require(grant["issued"] <= time.time() < grant["consent"]["terms"]["expires"], "funding inactive")


def invocation_id(provider, request_id):
    """Use one ledger identity for provider calls across both workflows."""
    require(type(provider) is str and re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", provider)
            and type(request_id) is str and re.fullmatch(r"[!-~]{1,256}", request_id),
            "invalid invocation identity")
    if provider in ("api.openrouter.ai", "openrouter.ai"):
        provider = JUDGE
    return canonical(["sn71.glimmer.invocation.v1", provider, request_id])


def consume(db, owner, references):
    try:
        db.executemany("INSERT INTO used VALUES (?,?)", ((digest(ref), owner) for ref in references))
    except sqlite3.IntegrityError as exc:
        raise ValueError("reused evidence") from exc


def reserve(grant, slate, policy, directory, trust):
    terms = verify(grant, slate, policy, directory, trust)
    key = grant[FUND_HASH]
    with journal() as db:
        active(grant)
        try:
            db.execute("INSERT INTO holds(id,lease,plan,grant_json) VALUES (?,?,?,?)",
                       (key, terms["lease"], terms["plan"], json.dumps(grant)))
        except sqlite3.IntegrityError as exc:
            raise ValueError("duplicate reservation") from exc
        refs = [grant["claim"], grant["routing"]]
        for row in grant["funding"].values():
            refs.extend([row["deposit"], row["hard_cap"]])
        consume(db, key, refs)
    return dict(**sales1000.HOLD, funding=key, reserved_micros=terms["total_micros"])


def held(db, grant):
    row = db.execute("SELECT queue,final,grant_json FROM holds WHERE id=?", (grant[FUND_HASH],)).fetchone()
    require(row and row[1] is None, "missing or closed reservation")
    require(canonical(json.loads(row[2])) == canonical(grant), "changed reservation")
    return row[0]


def queue_once(grant, batch, *, recover=False):
    with journal() as db:
        existing = held(db, grant)
        if recover:
            # A lost export may still be needed to settle after expiry. This
            # returns only the original batch, with its original expiry.
            require(existing == digest(batch), "only an identical queued batch can be recovered")
            return
        active(grant)
        require(existing is None, "already queued")
        db.execute("UPDATE holds SET queue=? WHERE id=?", (digest(batch), grant[FUND_HASH]))


def refund_evidence(directory, trust, ref, *, reservation, payer_id, deposit, refunded_micros):
    """Bind each return to its signed original payer, prepayment and amount."""
    refund = _json(evidence(directory, ref))
    sponsor.authority(refund, REFUND_HASH, {**trust, REFUND_HASH: trust[FUND_HASH]})
    fields(refund, "reservation payer_id deposit refunded_micros transfer " + REFUND_HASH + " signature")
    require(refund["reservation"] == reservation and refund["payer_id"] == payer_id
            and refund["deposit"] == deposit and amount(refund["refunded_micros"]) == refunded_micros,
            "wrong refund")
    refs = dict(refund=canonical(refund[REFUND_HASH]))
    if refunded_micros:
        evidence(directory, refund["transfer"])
        refs["transfer"] = refund["transfer"]
    else:
        require(refund["transfer"] is None, "unexpected refund transfer")
    return refs


def _service_calls(directory, line, deposit):
    """Reconcile allocated invoice amounts and keep one ledger across services."""
    manifest = _json(evidence(directory, line["attempts"]))
    fields(manifest, "deposit calls")
    calls = manifest["calls"]
    require(manifest["deposit"] == deposit and type(calls) is list, "wrong attempt manifest")
    require(line["status"] == "failed" or bool(calls) == (line["status"] == "complete"),
            "inconsistent service status")
    refs, total = [], 0
    for call in calls:
        fields(call, "provider request_id cost_micros receipt")
        evidence(directory, call["receipt"])
        refs.extend((invocation_id(call["provider"], call["request_id"]), call["receipt"]))
        total += amount(call["cost_micros"])
    require(total == line["billed_micros"], "attempt charges do not match invoice")
    return refs


def judge_manifest(grant, batch, archive, judge_cost, rows):
    """Expected reconciliation. Only the independent reviewer can attest it."""
    return dict(funding=grant[FUND_HASH], deposit=grant["funding"][JUDGE]["deposit"],
                batch=batch, archive=archive, billed_micros=judge_cost,
                calls={key: canonical(row) for key, row in rows.items()},
                resolved_failures=sorted(key for key, row in rows.items() if row["status"] == "failed"))


def verify_bill(grant, statement, directory, trust, batch, judge_cost, rows):
    """Final itemized bill. Missing, uncertain or over-cap lines stay held."""
    fields(statement, "funding batch archive lines " + BILL_HASH + " signature")
    authority(statement, BILL_HASH, trust)
    key = grant[FUND_HASH]
    require(statement["funding"] == key and statement["batch"] == batch, "wrong settlement")
    fields(statement["lines"], " ".join(grant["funding"]))
    if batch is None:
        require(statement["archive"] is None and statement["lines"][JUDGE]["status"] == "unused"
                and not rows, "unqueued settlement")
    else:
        digest(batch)
        digest(statement["archive"])
    receipts, spent = [], 0
    for name, line in statement["lines"].items():
        fields(line, "invoice attempts account billed_micros status refund")
        deposit = grant["funding"][name]
        billed = amount(line["billed_micros"])
        require(line["status"] in ("complete", "failed", "unused") and
                (line["status"] != "unused" or billed == 0), "unresolved charge")
        require(line["account"] == deposit["account"] and billed <= deposit["prepaid_micros"],
                "wrong account or excess charge")
        evidence(directory, line["invoice"])
        if name == JUDGE:
            require(billed == judge_cost, "judge invoice mismatch")
            require(not rows or line["status"] != "unused", "issued judge batch marked unused")
            if any(row["status"] != "complete" for row in rows.values()):
                require(line["status"] == "failed", "unfinished judges")
            manifest = _json(evidence(directory, line["attempts"]))
            sponsor.authority(manifest, JUDGE_HASH, {**trust, JUDGE_HASH: trust[sponsor.RETURN_HASH]})
            expected = judge_manifest(grant, batch, statement["archive"], judge_cost, rows)
            require(manifest[JUDGE_HASH] == sponsor.unsigned(expected, JUDGE_HASH)[JUDGE_HASH],
                    "judge attempts or resolved failures disagree")
            for row in rows.values():
                if row["status"] != "cancelled":
                    evidence(directory, row["receipt"])
                    receipts.append(row["receipt"])
                if row["generation"] is not None:
                    receipts.append(invocation_id(JUDGE, row["generation"]))
        else:
            receipts.extend(_service_calls(directory, line, deposit["deposit"]))
        receipts.extend((line["invoice"], line["attempts"]))
        receipts.extend(refund_evidence(
            directory, trust, line["refund"], reservation=key, payer_id=grant["consent"]["terms"]["payer_id"],
            deposit=deposit["deposit"], refunded_micros=deposit["prepaid_micros"] - billed).values())
        spent += billed
    return spent, receipts


def close(grant, statement, directory, trust, batch, judge_cost, rows):
    key = grant[FUND_HASH]
    spent, receipts = verify_bill(grant, statement, directory, trust, batch, judge_cost, rows)
    with journal() as db:
        require(held(db, grant) == batch, "wrong queue")
        consume(db, key, receipts)
        db.execute("UPDATE holds SET final=? WHERE id=?", (json.dumps(statement), key))
    total = grant["consent"]["terms"]["total_micros"]
    return dict(**sales1000.HOLD, funding=key, billed_micros=spent,
                refunded_micros=total - spent, unused_micros=total - spent)
