"""Synthetic six-slot prepaid review through settlement and vote replay."""

from hashlib import sha256
import json
from types import SimpleNamespace

import pytest

from test_miner_funding import funded, judge_receipt, reserve, resign_bill
from test_miner_intake import sample
from test_miner_judging import packet, completion
from tools.miner_training import evaluation as ev, funding, sales1000 as sales
from tools.miner_training.screen import canonical


@pytest.fixture
def comparison(tmp_path, funded, monkeypatch):
    x = funded
    reserve(x)
    case = SimpleNamespace(id="case", play="followup", wave=1)
    writing = packet()
    bench = SimpleNamespace(
        partition=lambda cases, records: {case.id: records},
        measure=lambda case, records: dict(terminal=True, unsafe=[], checks={}, status="pending", review=[writing]))
    server = SimpleNamespace(bench=bench)
    inputs = (server, [case], set(), tmp_path, x.plan, canonical("inventory"))
    monkeypatch.setattr(sales, "authenticated_slots", lambda *args: [(k, [], []) for k in sales.SLOTS])
    monkeypatch.setattr(sales, "grade", lambda *args: ({}, []))
    monkeypatch.setattr(sales, "replay", lambda *args, panel: dict(**sales.HOLD, panel=panel))
    batch, _ = ev.batch_for(*inputs, x.grant, x.policy)
    assert len(batch["requests"]) == 2
    key = canonical(batch)
    funding.queue_once(x.grant, key)
    queue, archive = tmp_path / "batch", tmp_path / "archive"
    queue.write_text(json.dumps(batch))

    def receipt(row, **changes):
        model = batch["requests"][row["request"]]["body"]["model"]
        return judge_receipt(x.original, x.grant, row, model, **changes)

    records = []
    for i, (token, req) in enumerate(batch["requests"].items()):
        response = completion(req)
        response["id"] = f"demo-{i}"
        response["usage"].update(cost=0.0000004, is_byok=False)
        row = dict(request=token, endpoint=req["body"]["provider"]["only"][0], status="complete",
                   billed_micros=1, generation=response["id"], raw=json.dumps(response))
        row["receipt"] = receipt(row)
        records.append(row)

    def settle(cost=1, status="complete", *, manifest_fault=None):
        archive.write_text("".join(json.dumps(row) + "\n" for row in records))
        bill = x.statement(key, cost, rows={r["request"]: r for r in records},
                           archive=sha256(archive.read_bytes()).hexdigest())
        bill["lines"][funding.JUDGE]["status"] = status
        if manifest_fault:
            line = bill["lines"][funding.JUDGE]
            original = json.loads((x.directory / line["attempts"]).read_bytes())
            body = {k: v for k, v in original.items() if k not in (funding.JUDGE_HASH, "signature")}
            if manifest_fault == "no_resolution":
                body["resolved_failures"] = []
            elif manifest_fault == "different_call":
                body["calls"][records[0]["request"]] = canonical("another call")
            elif manifest_fault == "archive":
                body["archive"] = canonical("different archive")
            signer = x.signer if manifest_fault == "wrong_key" else x.reviewer
            line["attempts"] = x.original(json.dumps(x.signed(body, funding.JUDGE_HASH, signer)))
            if manifest_fault == "opaque":
                line["attempts"] = x.original("no individual proof")
        bill = resign_bill(x, bill)
        result = ev.settle(x.grant, bill, x.directory, x.trust, queue, archive)
        return result, lambda: ev.score(inputs, x.grant, x.policy, bill, archive, x.directory)

    return SimpleNamespace(rows=records, settle=settle, key=key, archive=archive, grant=x.grant, receipt=receipt)


@pytest.mark.parametrize("change", [dict(total_cost=0.0000005), dict(total_cost=True), dict(is_byok=True),
                                    dict(cancelled=True), dict(provider_name="other"), dict(id="other"),
                                    dict(model="wrong/reader"), dict(total_cost=None)])
def test_generation_record_must_agree_before_rounding(comparison, funded, change):
    row = comparison.rows[0]
    # Both 0.4 and 0.5 round up to a single microdollar.
    row["receipt"] = comparison.receipt(row, **change)
    with pytest.raises(ValueError):
        comparison.settle()
    with funding.journal() as db:
        assert funding.held(db, funded.grant) == comparison.key


@pytest.mark.parametrize("fault", ["account", "request", "endpoint", "provider", "missing"])
def test_independently_signed_bill_still_requires_bound_route_and_generation(funded, comparison, fault):
    row = comparison.rows[0]
    receipt = json.loads((funded.directory / row["receipt"]).read_bytes())
    if fault == "provider":
        row["raw"] = json.dumps(dict(json.loads(row["raw"]), provider="Another provider"))
    elif fault == "missing":
        receipt["source"] = canonical("missing original")
    else:
        receipt[fault] = canonical("different scope")
    row["receipt"] = funded.original(json.dumps(receipt))
    with pytest.raises((ValueError, FileNotFoundError)):
        comparison.settle()
    with funding.journal() as db:
        assert funding.held(db, funded.grant) == comparison.key


@pytest.mark.parametrize("fault", [dict(status="pending"), dict(currency="EUR"), dict(cost_micros=1),
                                   dict(request=canonical("unrelated"))])
def test_unresolved_timeout_never_becomes_a_zero_charge(comparison, funded, fault):
    a, b = comparison.rows
    a.update(status="failed", raw="timeout", generation=None, billed_micros=0, resolved_micros="0")
    a["receipt"] = comparison.receipt(a, **fault)
    b.update(status="cancelled", generation=None, raw="", billed_micros=0, receipt=None)
    with pytest.raises(ValueError, match="zero-charge evidence"):
        comparison.settle(cost=0, status="failed")
    with funding.journal() as db:
        assert funding.held(db, funded.grant) == comparison.key


def test_identical_writing_gets_one_pair_and_one_charge(comparison):
    c = comparison
    funding.queue_once(c.grant, c.key, recover=True)
    with pytest.raises(ValueError):
        funding.queue_once(c.grant, canonical("substitute"), recover=True)
    # Round up once for both fractional charges combined.
    result, score = c.settle()
    assert result["billed_micros"] == 1 + 3 * (len(c.grant["funding"]) - 1)
    report = score()
    assert not report["authorized"] and report["automated_review"] and report["unique_judge_calls"] == 2
    assert set(report["panel"]) == set(sales.SLOTS)
    assert len({canonical(v) for v in report["panel"].values()}) == 1
    assert {v["reader"] for v in report["panel"]["base-0"]} == {"reader-a", "reader-b"}
    c.archive.write_bytes(b"")
    with pytest.raises(ValueError, match="changed judge"):
        score()


@pytest.mark.parametrize("change", ["wrong_id", "missing", "repeated", "route", "over", "under",
                                    "no_proof", "duplicate_proof", "duplicate_id", "byok", "timeout"])
def test_missing_or_conflicting_provider_records_never_clear_the_hold(comparison, change):
    c = comparison
    a, b = c.rows
    if change == "wrong_id":
        a["generation"] = "different"
    elif change == "missing":
        c.rows.pop()
    elif change == "repeated":
        c.rows.append(a)
    elif change == "route":
        a["endpoint"] = b["endpoint"]
    elif change == "over":
        a["billed_micros"] = 3
    elif change == "under":
        a["billed_micros"] = 0
    elif change == "no_proof":
        a["receipt"] = canonical("missing")
    elif change == "duplicate_proof":
        a["receipt"] = b["receipt"]
    elif change == "duplicate_id":
        a["generation"] = b["generation"]
        a["raw"] = json.dumps(dict(json.loads(a["raw"]), id=b["generation"]))
    elif change == "byok":
        raw = json.loads(a["raw"])
        raw["usage"]["is_byok"] = True
        a["raw"] = json.dumps(raw)
    elif change == "timeout":
        a.update(status="failed", raw="timeout", generation=None, resolved_micros="1")
    with pytest.raises(ValueError):
        c.settle(status="failed" if change == "timeout" else "complete")
    with funding.journal() as db:
        assert funding.held(db, c.grant) == c.key


def test_zero_cost_generations_still_count_as_used(comparison):
    for row in comparison.rows:
        response = json.loads(row["raw"])
        response["usage"]["cost"] = 0
        row.update(billed_micros=0, raw=json.dumps(response))
        row["receipt"] = comparison.receipt(row, cost=0)
    with pytest.raises(ValueError, match="unused"):
        comparison.settle(cost=0, status="unused")
    with funding.journal() as db:
        assert funding.held(db, comparison.grant) == comparison.key
    result, score = comparison.settle(cost=0)
    assert result["billed_micros"] == 3 * (len(comparison.grant["funding"]) - 1)
    assert score()["unique_judge_calls"] == 2


def test_charge_failed_generation_but_never_score_it(comparison):
    a, b = comparison.rows
    a.update(status="failed", raw="timeout", resolved_micros="1")
    a["receipt"] = comparison.receipt(a, cost=0.000001)
    b.update(status="cancelled", generation=None, raw="", billed_micros=0, receipt=None)
    result, score = comparison.settle(status="failed")
    assert result["billed_micros"] == 1 + 3 * (len(comparison.grant["funding"]) - 1)
    with pytest.raises(ValueError, match="failed evaluation"):
        score()


@pytest.mark.parametrize("raw", ['{"model":"unapproved/reader",', '{"id":"different",',
                                 '{"usage":{"cost":0.000002,"is_byok":false},', '{"usage":{"cost":0.000002',
                                 '{"provider":"Other provider","choices":[', '{"error":null}{"id":"other"}'])
@pytest.mark.parametrize("charged", [False, True])
def test_partial_billing_fields_cannot_disappear_on_transport_failure(comparison, raw, charged):
    a, b = comparison.rows
    a.update(status="failed", raw=raw, resolved_micros="0.4")
    if not charged:
        a.update(billed_micros=0, generation=None, resolved_micros="0")
        a["receipt"] = comparison.receipt(a)
    b.update(status="cancelled", generation=None, raw="", billed_micros=0, receipt=None)
    with pytest.raises(ValueError, match="partial provider response"):
        comparison.settle(cost=int(charged), status="failed")
    with funding.journal() as db:
        assert funding.held(db, comparison.grant) == comparison.key


def test_failed_reply_also_requires_independent_resolution(comparison):
    comparison.rows[0].update(status="failed", raw="timeout", resolved_micros="0.4")
    with pytest.raises(ValueError, match="resolved failures disagree"):
        comparison.settle(status="failed", manifest_fault="no_resolution")


@pytest.mark.parametrize("fault", ["opaque", "archive", "different_call", "wrong_key"])
def test_judge_attempt_manifest_is_independent_and_exact(comparison, fault):
    with pytest.raises(ValueError):
        comparison.settle(manifest_fault=fault)
    assert comparison.settle()[0]["billed_micros"] > 0


def test_shutdown_before_judging_still_accounts_for_gpu(funded):
    x = funded
    reserve(x)
    bill = x.statement(None)
    bill["archive"] = None
    bill["lines"]["benchmark_gpu"]["status"] = "failed"
    bill["lines"][funding.JUDGE]["status"] = "unused"
    result = ev.settle(x.grant, resign_bill(x, bill), x.directory, x.trust)
    assert result["billed_micros"] > 0 and not result["authorized"]


@pytest.mark.parametrize("billed, raw", [
    (1, '{"id":'), (0, '{"id":'),
    (0, '{"error":{"code":429},"id":"http-request-123"}'),
    (0, '{"error":{"code":503},"usage":"unavailable"}'),
    (0, '{"error":{"code":429,"code":503}}'),
    (0, '{"error":{"code":NaN}}'),
])
def test_partial_failed_reply_can_be_reconciled_but_not_scored(comparison, billed, raw):
    a, b = comparison.rows
    a.update(status="failed", raw=raw, billed_micros=billed, resolved_micros=str(billed),
             generation=a["generation"] if billed else None)
    a["receipt"] = comparison.receipt(a, cost=billed / 1_000_000)
    b.update(status="cancelled", generation=None, raw="", billed_micros=0, receipt=None)
    outcome, score = comparison.settle(cost=billed, status="failed")
    assert outcome["billed_micros"] == billed + 3 * (len(comparison.grant["funding"]) - 1)
    assert json.loads(comparison.archive.read_text().splitlines()[0])["raw"] == raw
    with pytest.raises(ValueError, match="failed evaluation"):
        score()


def test_resolved_failures_round_the_total_once(comparison):
    for row in comparison.rows:
        row.update(status="failed", raw="timeout", resolved_micros="0.4")
    with pytest.raises(ValueError, match="invoice mismatch"):
        comparison.settle(cost=2, status="failed")
    outcome, score = comparison.settle(cost=1, status="failed")
    assert outcome["billed_micros"] == 1 + 3 * (len(comparison.grant["funding"]) - 1)
    with pytest.raises(ValueError, match="failed evaluation"):
        score()


@pytest.mark.parametrize("resolved", [None, "NaN", "-1", "", "1e-2", "0.0000000000001", "2", 0.4])
def test_resolved_failure_requires_exact_amount(comparison, resolved):
    comparison.rows[0].update(status="failed", raw="timeout", resolved_micros=resolved)
    with pytest.raises(ValueError):
        comparison.settle(cost=2, status="failed")


@pytest.mark.parametrize("fault", ["usage", "generation", "receipt", "byok", "no_cost_byok", "duplicate", "wrong_model",
                                   "provider", "duplicate_provider", "array"])
def test_failed_replies_still_check_contradictions(comparison, fault):
    a, _ = comparison.rows
    a.update(status="failed", resolved_micros="0.4")
    if fault == "usage":
        a["resolved_micros"] = "0.5"
    elif fault == "generation":
        a["generation"] = "other-generation"
    elif fault == "receipt":
        a.update(raw="timeout", receipt=canonical("absent"))
    elif fault == "byok":
        a["raw"] = '{"usage":{"cost":0.0000004,"is_byok":true}}'
    elif fault == "no_cost_byok":
        a["raw"] = '{"usage":{"is_byok":true}}'
    elif fault == "wrong_model":
        a["raw"] = '{"model":"unapproved/model"}'
    elif fault == "provider":
        a["raw"] = json.dumps(dict(json.loads(a["raw"]), provider="Other provider"))
    elif fault == "duplicate_provider":
        a["raw"] = '{"provider":"Other provider","provider":"Display name"}'
    elif fault == "array":
        a["raw"] = '[{"model":"other/model"}]'
    else:
        a["raw"] = '{"id":"wrong","id":"demo-0"}'
    with pytest.raises(ValueError):
        comparison.settle(status="failed")


def test_wrong_model_cannot_be_billed_as_authorized(comparison):
    a = comparison.rows[0]
    a["raw"] = json.dumps(dict(json.loads(a["raw"]), model="other/model"))
    with pytest.raises(ValueError, match="wrong completion model"):
        comparison.settle()


@pytest.mark.parametrize("provider", ["openrouter", "openrouter.ai", "api.openrouter.ai"])
def test_same_judge_call_cannot_be_charged_to_two_workflows(comparison, provider):
    from tools.miner_training import receipts

    seen = set()
    receipts._charge(dict(provider=provider, request_id=comparison.rows[0]["generation"], cost_micros=1), seen)
    with funding.journal() as db:
        funding.consume(db, canonical("independent contest"), seen)
    with pytest.raises(ValueError, match="reused evidence"):
        comparison.settle()
    with funding.journal() as db:
        assert funding.held(db, comparison.grant) == comparison.key


@pytest.mark.parametrize("stopped", [False, True])
def test_lost_ack_only_replays_the_exact_final_bill(comparison, funded, stopped):
    x = funded
    if stopped:
        comparison.rows[0].update(status="failed", resolved_micros="0.4")
    result, _ = comparison.settle(status="failed" if stopped else "complete")
    queue = comparison.archive.parent / "batch"
    with funding.journal() as db:
        bill = json.loads(db.execute("SELECT final FROM holds").fetchone()[0])
        before = list(db.iterdump())

    def recover(document):
        return ev.settle(x.grant, document, x.directory, x.trust, queue, comparison.archive, recover=True)

    assert recover(bill) == result
    other = json.loads(json.dumps(bill))
    other["lines"]["benchmark_gpu"]["status"] = "failed"
    with pytest.raises(ValueError, match="not reconciled"):
        recover(resign_bill(x, other))
    with funding.journal() as db:
        assert list(db.iterdump()) == before
        db.execute("DELETE FROM used WHERE ref=?", (bill["lines"][funding.JUDGE]["invoice"],))
    with pytest.raises(ValueError, match="settlement evidence"):
        recover(bill)


def test_score_rechecks_original_refund_evidence(comparison, funded):
    _, score = comparison.settle()
    with funding.journal() as db:
        bill = json.loads(db.execute("SELECT final FROM holds").fetchone()[0])
    line = bill["lines"][funding.JUDGE]
    refund = json.loads((funded.directory / line["refund"]).read_bytes())
    (funded.directory / refund["transfer"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed original"):
        score()


@pytest.mark.parametrize("bad", ['{"id":', '{"id":"demo-0","id":"other"}'])
def test_incomplete_or_ambiguous_success_never_settles(comparison, bad):
    comparison.rows[0]["raw"] = bad
    with pytest.raises(ValueError):
        comparison.settle()
