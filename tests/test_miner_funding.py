"""Offline, independently signed miner funding and settlement contracts."""

from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
from threading import Barrier
import time
from types import SimpleNamespace

from bittensor_wallet import Keypair
import pytest

from lab_arena.signing import LocalSigner, sign_document
from tools.miner_training import evaluation, funding as f, intake, judging, shadow, sponsor
from tools.miner_training.screen import canonical, read
from test_miner_intake import sample
from test_miner_judging import completion, packet


FIXTURE_ISSUER = LocalSigner.generate()


def sign_posting(record, issuer=FIXTURE_ISSUER):
    body = {k: v for k, v in record.items() if k not in (f.POSTING_HASH, "signature")}
    return json.dumps(sign_document(issuer, sponsor.unsigned(body, f.POSTING_HASH),
                                    hash_field=f.POSTING_HASH), sort_keys=True)


def posting(kind, reservation, deposit, micros, source, **scope):
    return sign_posting(dict(kind=kind, reservation=reservation, deposit=deposit, currency="USD",
                             provider="fixture", record_id=canonical([kind, deposit]), status="settled",
                             amount_micros=micros, source=source, **scope))


def service_record(item):
    source = b64encode(json.dumps(item, sort_keys=True).encode()).decode()
    return json.dumps(dict(item, currency="USD", status="settled", source=source), sort_keys=True)


@pytest.fixture
def funded(tmp_path, monkeypatch, sample, request):
    """A real signed two-miner slate, synthetic private evidence and fixed ledger."""
    directory = tmp_path / "evidence"
    directory.mkdir(mode=0o700)
    spool = tmp_path / "saved"
    spool.mkdir(mode=0o700)
    ledger = spool / "sales.sqlite"
    ledger.touch(mode=0o600)
    monkeypatch.setattr(shadow, "SPOOL", spool)
    monkeypatch.setattr(shadow, "TRUST", tmp_path / "trust.json")

    pin = intake.prepare(sample.root, sample.pin)
    slate = read(sample.root / "slate.json")
    policy = {
        "readers": {"reader-a": "first/model", "reader-b": "second/model",
                    "providers": {"reader-a": "first", "reader-b": "second"}, "max_tokens": 256},
        "caps": dict(benchmark_gpu=100, verification_gpu=200, buyers=30, tools=0, adjudication=10),
        "judge_per_call_micros": 2,
    }
    signer = LocalSigner.generate()
    reviewer = LocalSigner.generate()
    def pin_key(key):
        return dict(der=key.public_key_der.hex(), hash=key.public_key_hash)

    trust = {
        sponsor.LEASE_HASH: pin_key(FIXTURE_ISSUER),
        sponsor.RETURN_HASH: pin_key(reviewer),
        f.FUND_HASH: pin_key(signer),
        "sales_slate": pin, "sales_policy": canonical(policy), "sales_clearance": sha256(b"clearance").hexdigest(),
    }
    shadow.TRUST.write_text(json.dumps(trust))

    def original(value):
        blob = value.encode()
        key = sha256(blob).hexdigest()
        (directory / key).write_bytes(blob)
        return key

    original("clearance")

    def signed(body, kind, key=signer):
        return sign_document(key, sponsor.unsigned(body, kind), hash_field=kind)

    def grant_for(index=0, serial="one", issued=None, expires=None):
        now = int(time.time())
        issued = now - 5 if issued is None else issued
        expires = now + 1800 if expires is None else expires
        offer = slate["offers"][index]
        wallet = Keypair.create_from_uri(("//Alice", "//Bob")[index])
        terms = f.quote(slate, pin, offer["lease"], policy, expires, payer_id=canonical(["payer", serial]))
        funding = {
            name: dict(deposit=original(f"{serial}/{name}/deposit"),
                       hard_cap=original(f"{serial}/{name}/cap"),
                       account=canonical([serial, name, "account"]), prepaid_micros=cap)
            for name, cap in terms["caps"].items() if cap
        }
        return signed(dict(consent=f.consent(wallet, terms, terms["total_micros"]),
                           issued=issued, claim=original(f"{serial}/claim"), routing=original(f"{serial}/routing"),
                           clearance=trust["sales_clearance"], funding=funding), f.FUND_HASH)

    if hasattr(request, "param"):
        monkeypatch.setattr(f, "MAX_READS", request.param)
    grant = grant_for()
    plan = f.sales1000.prepare(slate, pin, slate["offers"][0]["lease"])

    def queue(label):
        prompts = [packet(answer={"body": f"{label} {i}"}) for i in range(2)]
        requests = judging.requests({p["packet"]: p for p in prompts}, policy["readers"])
        value = dict(**f.sales1000.HOLD, funding=grant[f.FUND_HASH], inventory=canonical(label),
                     expires=grant["consent"]["terms"]["expires"], max_per_call_micros=policy["judge_per_call_micros"],
                     requests=requests)
        key = canonical(value)
        (tmp_path / key).write_text(json.dumps(value))
        return key

    def judge_rows(batch, cost):
        if batch is None:
            return {}
        rows = {}
        for key, job in read(tmp_path / batch)["requests"].items():
            micros = min(cost, policy["judge_per_call_micros"])
            cost -= micros
            reply = completion(job)
            reply["id"] = "fixture-" + key
            reply["usage"].update(is_byok=False, cost=micros / 1_000_000)
            row = dict(request=key, endpoint=job["body"]["provider"]["only"][0], status="complete",
                       billed_micros=micros, generation=reply["id"], raw=json.dumps(reply))
            row["receipt"] = judge_receipt(original, grant, row, job["body"]["model"], cost=micros / 1_000_000)
            rows[key] = row
        assert cost == 0
        return rows

    def statement(batch, judge_cost=0, grant=None, key=signer, status="complete", *, rows=None, archive=None):
        """Sign an itemized synthetic closed bill for the selected grant."""
        selected = initial_grant if grant is None else grant
        lines = {}
        for name, deposit in selected["funding"].items():
            billed = judge_cost if name == f.JUDGE else min(3, deposit["prepaid_micros"])
            remaining = deposit["prepaid_micros"] - billed
            source = f"{selected[f.FUND_HASH]}/{batch}/{name}"
            transfer = None
            if remaining:
                transfer = original(posting("refund", selected[f.FUND_HASH], deposit["deposit"], remaining,
                                            original(source + "/transfer"), payer_id=selected["consent"]["terms"]["payer_id"]))
            refund = signed(dict(reservation=selected[f.FUND_HASH], payer_id=selected["consent"]["terms"]["payer_id"],
                                 deposit=deposit["deposit"], refunded_micros=remaining, transfer=transfer), f.REFUND_HASH)
            charge = dict(provider="fixture", request_id=deposit["deposit"], cost_micros=billed)
            calls = [dict(charge, receipt=original(service_record(charge)))]
            manifest = dict(deposit=deposit["deposit"], calls=calls if status != "unused" else [])
            lines[name] = dict(refund=original(json.dumps(refund)),
                               attempts=original(json.dumps(manifest)),
                               account=deposit["account"], billed_micros=billed, status=status)
        if rows is None:
            rows = judge_rows(batch, judge_cost)
        if archive is None and batch is not None:
            raw = "".join(json.dumps(row) + "\n" for row in rows.values()).encode()
            archive = sha256(raw).hexdigest()
            (tmp_path / archive).write_bytes(raw)
        manifest = f.judge_manifest(selected, batch, archive, judge_cost, rows)
        lines[f.JUDGE]["attempts"] = original(json.dumps(signed(manifest, f.JUDGE_HASH, reviewer)))
        for name, line in lines.items():
            source = original(f"{selected[f.FUND_HASH]}/{batch}/{name}/invoice")
            line["invoice"] = original(posting(
                "invoice", selected[f.FUND_HASH], selected["funding"][name]["deposit"], line["billed_micros"],
                source, account=line["account"], allocation=line["attempts"]))
        return signed(dict(funding=selected[f.FUND_HASH], batch=batch, archive=archive,
                           lines=lines), f.BILL_HASH, key)

    initial_grant = grant
    return SimpleNamespace(grant=grant, slate=slate, policy=policy, trust=trust, directory=directory,
                           signer=signer, plan=plan, spool=spool, ledger=ledger, original=original,
                           signed=signed, grant_for=grant_for, queue=queue, statement=statement, reviewer=reviewer)


def reserve(x, grant=None):
    return f.reserve(x.grant if grant is None else grant, x.slate, x.policy, x.directory, x.trust)


def judge_receipt(original, grant, row, expected_model, cost=0.0000004, **changes):
    account = grant["funding"][f.JUDGE]["account"]
    provider_name = "Display name" if row["generation"] is not None else None
    if provider_name:
        data = dict(id=row["generation"], model=expected_model, provider_name=provider_name,
                    total_cost=cost, cancelled=False, is_byok=False)
        source = dict(data={**data, **changes})
    else:
        source = dict(status="no_charge", currency="USD", account=account, cost_micros=0, request=row["request"])
        source.update(changes)
    return original(json.dumps(dict(account=account, request=row["request"], endpoint=row["endpoint"],
                                    provider_name=provider_name, source=original(json.dumps(source)))))


def close(x, bill, batch, grant=None, *, recover=False):
    queue = x.directory.parent / batch if batch is not None else None
    archive = x.directory.parent / bill["archive"] if batch is not None else None
    return evaluation.settle(x.grant if grant is None else grant, bill, x.directory, x.trust, queue, archive,
                             recover=recover)


def resign_grant(x, grant):
    body = {k: v for k, v in grant.items() if k not in (f.FUND_HASH, "signature")}
    return x.signed(body, f.FUND_HASH)


def resign_bill(x, bill):
    body = {k: v for k, v in bill.items() if k not in (f.BILL_HASH, "signature")}
    return x.signed(body, f.BILL_HASH)


@pytest.mark.parametrize("fault", ["charge", "wrong payer", "pending", "invoice", "wrong currency", "no source"])
def test_consistent_signed_totals_cannot_override_source_records(funded, fault):
    x = funded
    reserve(x)
    batch = x.queue("source mismatch")
    f.queue_once(x.grant, batch)
    bill = x.statement(batch)
    line = bill["lines"]["benchmark_gpu"]
    if fault in ("charge", "no source"):
        manifest = read(x.directory / line["attempts"])
        call, = manifest["calls"]
        charge = read(x.directory / call["receipt"])
        if fault == "charge":
            charge["cost_micros"] = 99
        else:
            charge["source"] = ""
        call["receipt"] = x.original(json.dumps(charge))
        line["attempts"] = x.original(json.dumps(manifest))
        invoice = read(x.directory / line["invoice"])
        line["invoice"] = x.original(sign_posting(dict(invoice, allocation=line["attempts"])))
    elif fault == "invoice":
        invoice = read(x.directory / line["invoice"])
        line["invoice"] = x.original(sign_posting(dict(invoice, amount_micros=99)))
    else:
        refund = read(x.directory / line["refund"])
        body = {k: v for k, v in refund.items() if k not in (f.REFUND_HASH, "signature")}
        transfer = read(x.directory / body["transfer"])
        if fault == "wrong payer":
            transfer["payer_id"] = canonical("another miner")
        elif fault == "pending":
            transfer["status"] = "pending"
        else:
            transfer["currency"] = "EUR"
        body["transfer"] = x.original(sign_posting(transfer))
        line["refund"] = x.original(json.dumps(x.signed(body, f.REFUND_HASH)))
    with pytest.raises(ValueError):
        close(x, resign_bill(x, bill), batch)
    with f.journal() as db:
        assert f.held(db, x.grant) == batch
    assert close(x, x.statement(batch), batch)["refunded_micros"] > 0


@pytest.mark.parametrize("change", ["billing", "allocation", "source", "alias", "refund alias", "wrong scope"])
def test_account_postings_are_independent_single_use_and_bound_to_the_original(funded, change):
    x = funded
    reserve(x)
    batch = x.queue("account")
    f.queue_once(x.grant, batch)
    bill = x.statement(batch)
    line = bill["lines"]["benchmark_gpu"]
    record = read(x.directory / line["invoice"])
    other = read(x.directory / bill["lines"]["verification_gpu"]["invoice"])
    if change == "billing":
        line["invoice"] = x.original(sign_posting(record, x.signer))
    elif change == "source":
        record["source"] = x.original("unrelated attachment")
        line["invoice"] = x.original(json.dumps(record))
    else:
        if change == "alias":
            record["record_id"] = other["record_id"]
        elif change == "refund alias":
            transfer = read(x.directory / line["refund"])["transfer"]
            record["record_id"] = read(x.directory / transfer)["record_id"]
        elif change == "allocation":
            record["allocation"] = other["allocation"]
        else:
            record["account"] = other["account"]
        line["invoice"] = x.original(sign_posting(record))
    with pytest.raises(ValueError):
        close(x, resign_bill(x, bill), batch)
    with f.journal() as db:
        assert f.held(db, x.grant) == batch
    assert close(x, x.statement(batch), batch)["refunded_micros"] > 0


def test_prepaid_comparison_and_final_bill(funded):
    x = funded
    terms = f.verify(x.grant, x.slate, x.policy, x.directory, x.trust)
    assert terms["hotkey"] == Keypair.create_from_uri("//Alice").ss58_address
    assert terms["plan"] == canonical(x.plan)
    assert terms["caps"][f.JUDGE] == f.MAX_READS * x.policy["judge_per_call_micros"]
    hold = reserve(x)
    assert not hold["authorized"] and hold["reserved_micros"] == terms["total_micros"]
    batch = x.queue("batch")
    f.queue_once(x.grant, batch)
    result = close(x, x.statement(batch, judge_cost=7), batch)
    assert result["billed_micros"] + result["refunded_micros"] == terms["total_micros"]
    assert result["unused_micros"] == result["refunded_micros"]
    assert not result["authorized"] and result["billed_micros"] == 7 + 3 * (len(x.grant["funding"]) - 1)
    with pytest.raises(ValueError):
        reserve(x)
    with pytest.raises(ValueError):
        f.queue_once(x.grant, batch)
    with pytest.raises(ValueError):
        close(x, x.statement(batch, judge_cost=7), batch)


@pytest.mark.parametrize("case", ["grant_signature", "miner_signature", "miner", "verifier",
                                  "policy", "slate", "clearance", "missing", "changed", "reused",
                                  "underfunded", "extra", "window"])
def test_rejects_forged_or_uncovered_grants(funded, case):
    x = funded
    grant = deepcopy(x.grant)
    if case == "grant_signature":
        grant["signature"]["signature_b64"] = "AAAA"
    elif case == "miner_signature":
        grant["consent"]["signature"] = "0" * 128
        grant = resign_grant(x, grant)
    elif case == "miner":
        grant["consent"]["terms"]["hotkey"] = Keypair.create_from_uri("//Bob").ss58_address
        grant = resign_grant(x, grant)
    elif case == "verifier":
        body = {k: v for k, v in grant.items() if k not in (f.FUND_HASH, "signature")}
        grant = x.signed(body, f.FUND_HASH, LocalSigner.generate())
    elif case == "policy":
        x.policy["judge_per_call_micros"] += 1
    elif case == "slate":
        x.slate["entries"].reverse()
    elif case == "clearance":
        grant["clearance"] = canonical("different clearance")
        grant = resign_grant(x, grant)
    elif case in ("missing", "changed"):
        path = x.directory / grant["claim"]
        if case == "missing":
            path.unlink()
        else:
            path.write_bytes(b"changed")
    elif case == "reused":
        a, b = list(grant["funding"].values())[:2]
        a["deposit"] = b["deposit"]
        grant = resign_grant(x, grant)
    elif case == "underfunded":
        next(iter(grant["funding"].values()))["prepaid_micros"] -= 1
        grant = resign_grant(x, grant)
    elif case == "extra":
        grant["funding"]["tools"] = dict(next(iter(grant["funding"].values())))
        grant = resign_grant(x, grant)
    elif case == "window":
        grant["issued"] = grant["consent"]["terms"]["expires"]
        grant = resign_grant(x, grant)
    with pytest.raises((ValueError, OSError)):
        reserve(x, grant)


@pytest.mark.parametrize("value", [False, True, -1, 2**63, 1.5, "1", None])
def test_caps_require_bounded_integer_amounts(value):
    policy = dict(readers={"reader-a": "first/model", "reader-b": "second/model",
                           "providers": {"reader-a": "first", "reader-b": "second"}, "max_tokens": 256},
                  caps=dict(benchmark_gpu=100, verification_gpu=200, buyers=30, tools=0, adjudication=10),
                  judge_per_call_micros=2)
    policy["caps"]["buyers"] = value
    with pytest.raises(ValueError):
        f.ceilings(policy)


def test_distinct_verifier_and_miner_ceiling(funded):
    x = funded
    terms = x.grant["consent"]["terms"]
    with pytest.raises(ValueError):
        f.consent(Keypair.create_from_uri("//Bob"), terms, terms["total_micros"])
    with pytest.raises(ValueError):
        f.consent(Keypair.create_from_uri("//Alice"), terms, terms["total_micros"] - 1)
    x.trust[f.FUND_HASH] = x.trust[sponsor.LEASE_HASH]
    with pytest.raises(ValueError):
        reserve(x)


def test_expired_grant_cannot_reserve(funded):
    now = int(time.time())
    with pytest.raises(ValueError, match="inactive"):
        reserve(funded, funded.grant_for(serial="expired", issued=now-30, expires=now-1))


def test_cross_miner_funding_evidence_cannot_be_reused(funded):
    x = funded
    reserve(x)
    other = x.grant_for(index=1, serial="other")
    other["claim"] = x.grant["claim"]
    other = resign_grant(x, other)
    with pytest.raises(ValueError, match="reused"):
        reserve(x, other)
    # A failed transaction must not leave a hold or consume the other miner's evidence.
    reserve(x, x.grant_for(index=1, serial="other"))


def test_simultaneous_reservations_and_queues_are_single_use(funded):
    x = funded
    def race(fn):
        barrier = Barrier(2)
        def attempt(_):
            barrier.wait(timeout=10)
            try:
                fn()
                return True
            except ValueError:
                return False
        with ThreadPoolExecutor(max_workers=2) as workers:
            return sorted(workers.map(attempt, range(2)))

    assert race(lambda: reserve(x)) == [False, True]
    assert race(lambda: f.queue_once(x.grant, canonical("batch"))) == [False, True]


@pytest.mark.parametrize("case", ["signature", "funding", "batch", "account", "overcap", "pending",
                                  "unused", "invoice", "duplicate", "judge"])
def test_unresolved_bill_stays_held(funded, case):
    x = funded
    reserve(x)
    batch = x.queue("batch")
    f.queue_once(x.grant, batch)
    bill = x.statement(batch, judge_cost=7)
    name = "benchmark_gpu"
    line = bill["lines"][name]
    if case == "signature":
        bill["signature"]["signature_b64"] = "AAAA"
    else:
        if case == "funding":
            bill["funding"] = "wrong"
        elif case == "batch":
            bill["batch"] = canonical("wrong batch")
        elif case == "account":
            line["account"] = canonical("other account")
        elif case == "overcap":
            line["billed_micros"] = x.grant["funding"][name]["prepaid_micros"] + 1
        elif case == "pending":
            line["status"] = "pending"
        elif case == "unused":
            line["status"] = "unused"
        elif case == "invoice":
            line["invoice"] = canonical("missing invoice")
        elif case == "duplicate":
            line["invoice"] = bill["lines"][f.JUDGE]["invoice"]
        elif case == "judge":
            bill["lines"][f.JUDGE]["billed_micros"] = 8
        bill = resign_bill(x, bill)
    with pytest.raises((ValueError, OSError)):
        close(x, bill, batch)
    result = close(x, x.statement(batch, judge_cost=7), batch)
    assert result["billed_micros"] > 0


def test_queue_rejects_changed_grant(funded):
    x = funded
    reserve(x)
    altered = deepcopy(x.grant)
    altered["consent"]["terms"]["expires"] += 86400
    batch = x.queue("batch")
    with pytest.raises(ValueError):
        f.queue_once(altered, batch)
    f.queue_once(x.grant, batch)


def test_close_rejects_changed_grant(funded):
    x = funded
    reserve(x)
    batch = x.queue("batch")
    f.queue_once(x.grant, batch)
    altered = deepcopy(x.grant)
    altered["funding"]["benchmark_gpu"]["prepaid_micros"] *= 100
    altered["consent"]["terms"]["total_micros"] *= 100
    with pytest.raises(ValueError):
        close(x, x.statement(batch), batch, grant=altered)
    close(x, x.statement(batch), batch)


def test_queue_requires_a_digest(funded):
    x = funded
    reserve(x)
    with pytest.raises(ValueError):
        f.queue_once(x.grant, None)
    f.queue_once(x.grant, canonical("batch"))


def test_unqueued_settlement_is_rejected(funded):
    x = funded
    reserve(x)
    with pytest.raises(ValueError):
        close(x, x.statement(None), None)


def test_ledger_cannot_be_recreated_or_linked(funded):
    x = funded
    x.ledger.unlink()
    with pytest.raises((ValueError, OSError)):
        reserve(x)
    assert not x.ledger.exists()
    target = x.spool / "other.sqlite"
    target.touch(mode=0o600)
    x.ledger.symlink_to(target)
    with pytest.raises((ValueError, OSError)):
        reserve(x)
    assert target.stat().st_size == 0


def test_missing_refund_cannot_close_even_before_queue(funded):
    x = funded
    reserve(x)
    bill = x.statement(None)
    bill["archive"] = None
    for line in bill["lines"].values():
        line.update(status="unused", billed_micros=0)
        line.pop("refund", None)
    with pytest.raises(ValueError, match="refund"):
        close(x, resign_bill(x, bill), None)
    with f.journal() as db:
        assert f.held(db, x.grant) is None


def test_recover_same_batch_to_settle_an_expired_grant(funded, monkeypatch):
    x = funded
    reserve(x)
    batch = x.queue("already issued")
    f.queue_once(x.grant, batch)
    monkeypatch.setattr(f.time, "time", lambda: x.grant["consent"]["terms"]["expires"] + 1)
    with pytest.raises(ValueError):
        f.queue_once(x.grant, canonical("different"), recover=True)
    with pytest.raises(ValueError):
        f.queue_once(x.grant, batch)
    f.queue_once(x.grant, batch, recover=True)
    close(x, x.statement(batch), batch)
    with pytest.raises(ValueError, match="closed"):
        f.queue_once(x.grant, batch, recover=True)


@pytest.mark.parametrize("fault", ["payer_id", "deposit", "reservation", "amount", "missing", "reused", "signature"])
def test_each_unused_balance_requires_its_own_return_to_the_payer(funded, fault):
    x = funded
    reserve(x)
    batch = x.queue("batch")
    f.queue_once(x.grant, batch)
    bill = x.statement(batch)
    line = bill["lines"]["benchmark_gpu"]
    receipt = read(x.directory / line["refund"])
    body = {k: v for k, v in receipt.items() if k not in (f.REFUND_HASH, "signature")}
    if fault in ("payer_id", "deposit", "reservation"):
        body[fault] = canonical("another miner")
    elif fault == "amount":
        body["refunded_micros"] -= 1
    elif fault == "missing":
        body["transfer"] = canonical("no such transfer")
    elif fault == "reused":
        body["transfer"] = read(x.directory / bill["lines"]["verification_gpu"]["refund"])["transfer"]
    key = LocalSigner.generate() if fault == "signature" else x.signer
    line["refund"] = x.original(json.dumps(x.signed(body, f.REFUND_HASH, key)))
    with pytest.raises((ValueError, FileNotFoundError)):
        close(x, resign_bill(x, bill), batch)
    assert close(x, x.statement(batch), batch)["refunded_micros"] > 0


@pytest.mark.parametrize("funded", [4], indirect=True)
def test_full_use_requires_zero_refund_without_a_transfer(funded):
    x = funded
    reserve(x)
    batch = x.queue("batch")
    f.queue_once(x.grant, batch)
    cost = x.grant["funding"][f.JUDGE]["prepaid_micros"]
    bill = x.statement(batch, judge_cost=cost)
    line = bill["lines"][f.JUDGE]
    refund = read(x.directory / line["refund"])
    assert refund["refunded_micros"] == 0 and refund["transfer"] is None
    body = {k: v for k, v in refund.items() if k not in (f.REFUND_HASH, "signature")}
    body["transfer"] = x.original("unrelated transfer")
    line["refund"] = x.original(json.dumps(x.signed(body, f.REFUND_HASH)))
    with pytest.raises(ValueError, match="unexpected refund transfer"):
        close(x, resign_bill(x, bill), batch)
    close(x, x.statement(batch, judge_cost=cost), batch)


@pytest.mark.parametrize("fault", ["rebilled", "amount", "opaque", "missing_original", "deposit", "repeated", "source"])
def test_nonjudge_bills_must_reconcile_each_attempt(funded, fault):
    x = funded
    reserve(x)
    batch = x.queue("batch")
    f.queue_once(x.grant, batch)
    bill = x.statement(batch)
    line = bill["lines"]["adjudication"]
    call = dict(provider="openrouter.ai", request_id="already-read", cost_micros=line["billed_micros"])
    call["receipt"] = x.original(service_record(call))
    manifest = dict(deposit=x.grant["funding"]["adjudication"]["deposit"], calls=[call])
    if fault == "rebilled":
        with f.journal() as db:
            f.consume(db, canonical("earlier comparison"), [f.invocation_id("openrouter", "already-read")])
    elif fault == "amount":
        call["cost_micros"] += 1
    elif fault == "missing_original":
        call["receipt"] = canonical("missing")
    elif fault == "deposit":
        manifest["deposit"] = x.grant["funding"]["buyers"]["deposit"]
    elif fault == "repeated":
        repeated = dict(provider=call["provider"], request_id=call["request_id"], cost_micros=0)
        manifest["calls"].append(dict(repeated, receipt=x.original(service_record(repeated))))
    elif fault == "source":
        original = read(x.directory / call["receipt"])
        renamed = dict(provider=call["provider"], request_id="renamed", cost_micros=0)
        reused = x.original(json.dumps({**original, **renamed}))
        manifest["calls"].append(dict(renamed, receipt=reused))
    line["attempts"] = x.original("opaque" if fault == "opaque" else json.dumps(manifest))
    invoice = read(x.directory / line["invoice"])
    line["invoice"] = x.original(sign_posting(dict(invoice, allocation=line["attempts"])))
    match = "reused evidence" if fault in ("rebilled", "repeated", "source") else None
    with pytest.raises((ValueError, FileNotFoundError), match=match):
        close(x, resign_bill(x, bill), batch)
    assert close(x, x.statement(batch), batch)["refunded_micros"] > 0
