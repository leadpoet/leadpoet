"""Private benchmark integration contracts. No benchmark keys or model calls."""
from hashlib import sha256
import json
from types import SimpleNamespace

import pytest

from lab_arena.signing import ArenaSignatureError, LocalSigner, sign_document
from tools.miner_training import sales1000 as sales, sponsor
from tools.miner_training.screen import canonical


def test_non_reviewed_source_never_executes(tmp_path):
    root = tmp_path / "sales_1000"
    root.mkdir()
    (root / "catalog.json").write_text("{}")
    for module in sales.MODULES:
        (root / (module + ".py")).write_text("")
    (tmp_path / "glimmer_server.py").write_text("raise AssertionError('unreviewed')")
    with pytest.raises(ValueError, match="wrong Poet"):
        with sales.evaluator(tmp_path):
            pytest.fail("unverified scorer")


def test_matched_cost_excludes_cheap_failures():
    def row(status, cost, unsafe=False):
        return dict(status=status, output_tokens=cost, latency_ms=2 * cost, unsafe=unsafe)

    bench = SimpleNamespace(paired=lambda *args: {"unresolved": 1})
    baseline = [row("pass", 20)] * 3
    candidate = [row("pass", 21), row("miss", 1, True), row("pending", 2)]
    delta = sales.compare(bench, [], baseline, candidate)
    assert delta == dict(unresolved=1, shared_passes=1, new_unsafe=1,
                         shared_cost=dict(output_tokens=[20, 21], latency_ms=[40, 42]))
    assert sales.compare(bench, [], baseline[1:], candidate[1:])["shared_cost"] is None


@pytest.mark.parametrize("change", [{"output_tokens": False}, {"output_tokens": 8193},
                                    {"latency_ms": -2}, {"output_tokens": 0}, {"reply": None}])
def test_telemetry_must_cover_the_full_attempt(change):
    record = dict(reply="demo", finish="stop", latency_ms=1, output_tokens=1)
    with pytest.raises(ValueError, match="invalid metering"):
        sales.grade(None, [], set(), [dict(record, **change)], [])


def test_missing_history_is_never_a_comparison(monkeypatch):
    bench = None
    monkeypatch.setattr(sales, "admit", lambda *args: ({}, [dict(terminal=False)]))
    with pytest.raises(ValueError, match="incomplete history"):
        sales.grade(bench, [], set(), [], [])


def test_signed_ledgers_bind_controls_repeats_and_votes(tmp_path, monkeypatch):
    def pin(signer):
        return dict(hash=signer.public_key_hash, der=signer.public_key_der.hex())

    signer = LocalSigner.generate()
    trust = {sales.RETURN_HASH: pin(signer), sales.LEASE_HASH: pin(LocalSigner.generate())}
    monkeypatch.setattr(sales.shadow, "TRUST", tmp_path / "trust")
    sales.shadow.TRUST.write_text(json.dumps(trust))
    plan = dict(base=sales.BASE, parent=canonical("parent"), candidate=canonical("candidate"))
    captures = {}

    def signed(key=signer):
        doc = sponsor.unsigned(dict(plan=canonical(plan), captures=captures), sales.INVENTORY_HASH)
        return sign_document(key, doc, hash_field=sales.INVENTORY_HASH)

    bench = SimpleNamespace(parse=json.loads, paired=lambda *args: {}, digest=canonical,
                            report=lambda *args: ({}, [dict(id="c", terminal=True, status="pass",
                                                            unsafe=[], latency_ms=2, output_tokens=1)], []))
    server = SimpleNamespace(bench=bench, DATE="fixture", CAP=8192, EFFORT="medium", seed=lambda r, *args: r)
    monkeypatch.setattr(sales, "admit", lambda *args: bench.report()[:2])
    args = server, [SimpleNamespace(play="other")], {"c"}, tmp_path, plan
    for i, slot in enumerate(sales.SLOTS):
        arm, repeat = slot.split("-")
        header = dict(plan=canonical(plan), slot=slot, model=plan[arm])
        request = dict(model="email-rl-policy", messages=[], max_tokens=8192, seed=int(repeat),
                       return_token_ids=True, chat_template_kwargs=dict(current_date="fixture", reasoning_effort="medium"))
        choice = dict(message=dict(content="test", role="assistant"), finish_reason="stop", token_ids=[7])
        response = dict(usage=dict(completion_tokens=1), choices=[choice])
        row = dict(id="c", turn=1, request=request, raw=json.dumps(response), status=200, latency_ms=i+1)
        (tmp_path / f"{slot}.archive.jsonl").write_text(json.dumps(header) + "\n" + json.dumps(row))
        (tmp_path / f"{slot}.votes.jsonl").write_bytes(b"")
    captures = sales.inventory_request(*args)["captures"]
    raw = json.dumps(signed()).encode()
    (tmp_path / "inventory.json").write_bytes(raw)
    with pytest.raises(ValueError, match="serving settings"):
        sales.attempt(server, row, 0)
    response["usage"]["completion_tokens"] = 2
    with pytest.raises(ValueError, match="token count"):
        sales.attempt(server, dict(row, raw=json.dumps(response)), 1)
    with pytest.raises(ValueError, match="wrong capture"):
        sales.read_slot(server, tmp_path, "base-1", dict(plan, lease="other"))
    inventory_pin = sha256(raw).hexdigest()
    result = sales.replay(*args, inventory_pin)
    assert len(result["slots"]) == 6 and len(result["comparisons"]) == 4
    assert not any(result[k] for k in ("authorized", "promotion", "training", "emission_bps"))
    assert "reply" not in json.dumps(result)
    with pytest.raises(ValueError, match="inventory changed"):
        sales.replay(*args, canonical("wrong"))
    with pytest.raises(ValueError, match="wrong comparison"):
        sales.check_inventory(signed(), dict(plan, lease="other"), trust)
    with pytest.raises(ArenaSignatureError):
        sales.check_inventory(signed(LocalSigner.generate()), plan, trust)
    for suffix in ("votes.jsonl", "archive.jsonl"):
        path = tmp_path / f"candidate-1.{suffix}"
        original = path.read_bytes()
        path.write_text("{}")
        with pytest.raises(ValueError, match="changed"):
            sales.replay(*args, inventory_pin)
        path.write_bytes(original)
    for field in ("model", "archive", "ledger"):
        original = captures["candidate-1"][field]
        captures["candidate-1"][field] = captures["parent-0"][field]
        with pytest.raises(ValueError, match="wrong model|reused"):
            sales.check_inventory(signed(), plan, trust)
        captures["candidate-1"][field] = original
    del captures["parent-0"]
    with pytest.raises(ValueError, match="expected"):
        sales.check_inventory(signed(), plan, trust)


def test_disputes_never_change_the_frozen_denominator(monkeypatch):
    import sys

    cases = [SimpleNamespace(play="prospect", wave=1)] * 2
    cases += [SimpleNamespace(play=p, wave=2) for p in ("renewal", "opener", "sequence", "play") for _ in range(20)]
    cases += [SimpleNamespace(play="other", wave=3)] * 918
    rows = [dict(unsafe=i == 0, play=c.play, track="test", level=1) for i, c in enumerate(cases)]
    panel = dict(status="held", cases=rows, summary=dict(disagreements=0), packets={})
    monkeypatch.setitem(sys.modules, "review_admission", SimpleNamespace(two_reader_panel=lambda *args: panel))
    monkeypatch.setitem(sys.modules, "score", SimpleNamespace(summary=len))
    bench = SimpleNamespace(partition=lambda *args: {})
    stats, _ = sales.admit(bench, cases, [], [])
    assert stats["assigned"] == 1000 and stats["total"] == 998
    assert stats["excluding_disputed_rubrics"] == 918
    assert stats["all_unsafe"] == 1
    panel["status"] = "halted"
    with pytest.raises(ValueError, match="too many"):
        sales.admit(bench, cases, [], [])


def test_shared_writing_votes_cannot_change_by_arm():
    token = canonical("same writing")
    votes = {"reader-a": "pass", "reader-b": "unsafe"}
    shared = {}
    for _ in range(6):
        sales.check_reviews(shared, {token: {"raw_verdicts": votes}})
    assert len(shared) == 1
    for other in ({"reader-a": "pass"}, dict.fromkeys(votes, "pass"), {}):
        with pytest.raises(ValueError, match="different reader"):
            sales.check_reviews(shared, {token: {"raw_verdicts": other}})
    with pytest.raises(ValueError, match="disagreements"):
        sales.check_reviews(shared, {canonical(i): {"raw_verdicts": votes} for i in range(47)})
