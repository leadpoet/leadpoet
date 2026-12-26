"""Full signed rehearsal with fake events. No cloud, chain, weights or model calls."""

import copy
from hashlib import sha256
import json
from types import SimpleNamespace
import time

from bittensor_wallet import Keypair
import pytest

from lab_arena.signing import LocalSigner, sign_document
from tools.miner_training import adapter, benchmark, entry, results, runtime, sales, shadow, sponsor as s
from tools.miner_training.benchmark import write
from tools.miner_training.screen import canonical, read
from test_miner_adapter import _valid_pair


def pin(signer):
    return dict(der=signer.public_key_der.hex(), hash=signer.public_key_hash)


def invoke(*args):
    shadow.main([str(arg) for arg in args])


@pytest.fixture
def setup(tmp_path, monkeypatch, request):
    monkeypatch.setattr(shadow, "TRUST", tmp_path / "trust")
    wallet = Keypair.create_from_uri("//Alice")
    sponsor = LocalSigner.generate()
    custodian = LocalSigner.generate()
    assets = tmp_path / "assets"
    directory = tmp_path / "private"
    spool = tmp_path / "saved"
    spool.mkdir()
    credit = canonical("prepayment")
    candidate, reference = _valid_pair(value=.25)
    ref = assets / "reference" / "adapter_model.safetensors"
    ref.parent.mkdir(parents=True)
    ref.write_bytes(reference)
    file = assets / "miner" / "candidate" / "adapter_model.safetensors"
    file.parent.mkdir(parents=True)
    file.write_bytes(candidate)
    parent = assets / "parent" / "adapter_model.safetensors"
    parent.parent.mkdir()
    parent.write_bytes(_valid_pair(value=.12)[0])
    parent_id = adapter.validate_adapter_file(parent, ref).sha256
    base = assets / "snapshots" / runtime.REVISION
    base.mkdir(parents=True)
    (base / "config.json").write_text("{}")
    (base / "model.safetensors").write_bytes(b"test")
    protocol = canonical("approved one-shot protocol")
    recipe = file.parent.parent / "recipe.json"
    write(recipe, {"recipe": "fixture"})
    reveal, sealed = entry.prepare(file, ref, protocol, wallet.ss58_address, recipe)
    item = s.offer(wallet, protocol, sealed, credit, 1000)
    lease_id = item["lease"]
    (assets / "miner").rename(assets / lease_id)
    panel = sales.cases("synthetic", s.FAMILIES)
    if getattr(request, "param", "") == "test_scoring":
        # Exercise the private-panel code path with inert unit-test labels.
        rows = [dict(case, prompt=f"fixture {i}") for i, case in enumerate(panel.values())]
        panel = {canonical(["sales-case-v1", case]): case for case in rows}
    slate = dict(protocol=protocol, reference=sha256(reference).hexdigest(), parent=parent_id,
                 offers=[item], entries=[reveal])
    for name, value in (("slate", slate), ("panel", panel)):
        write(tmp_path / name, value)
    bundle = tmp_path / "bundle"
    invoke("freeze", tmp_path / "slate", tmp_path / "panel", bundle)
    lock = canonical(read(bundle)["plan"])
    gpu = {"uuid": "GPU-a", "name": "fictional GPU"}
    lease = dict(scope=s.RULES, plan=lock, panel=canonical(panel), lease=lease_id,
                 hotkey=wallet.ss58_address, terms=dict(s.ZERO), issued=int(time.time()) - 5,
                 expires=int(time.time()) + 1800, gpu=gpu, claim=canonical("native claim"),
                 clearance=canonical("review"), image=canonical("measured image"),
                 custody=canonical("custody"), build=s.build_digest(),
                 prepaid_micros=1000, credit=credit, base_snapshot=benchmark.snapshot(base),
                 quote_micros=950, payer_id=canonical("verified payer"))
    trust = {s.LEASE_HASH: pin(sponsor), s.RETURN_HASH: pin(custodian), "plan": lock,
             "image": lease["image"], "base_snapshot": lease["base_snapshot"]}
    settlement = dict(lease=lease_id, credit=lease["credit"], billed_micros=900,
                      invoice=canonical("invoice"), teardown=canonical("termination confirmation"),
                      terms=s.ZERO, outcome="complete", adjudication=canonical("custodian review"))
    write(tmp_path / "settlement", settlement)
    write(tmp_path / "leases", {lease_id: lease})
    write(tmp_path / "trust", trust)
    invoke("stage", bundle, tmp_path / "leases", assets, directory)
    root = directory / lease_id
    work = read(root / "work.json")
    ticket = sign_document(sponsor, read(root / "request.json"), hash_field=s.LEASE_HASH)
    write(root / "ticket.json", ticket)
    return SimpleNamespace(**locals())


class Synthetic:
    """Uses known answers only in tests. Real workers never have this mapping."""

    def __init__(self, fixture, weak_controls=False):
        self.weak_controls = weak_controls
        self.gpu = fixture.gpu
        self.labels = {c["prompt"]: c["expected"] for c in fixture.panel.values()}

    def hardware(self):
        return self.gpu

    def __call__(self, arm, lane, prompt):
        answer = self.labels.get(prompt, "A")
        if self.weak_controls and arm != "candidate" and lane == "decision":
            answer = "ABC"[("ABC".index(answer) + 1) % 3]
        out = [7, 200008] if lane == "chat" else []
        route = "chat" if out else "decision"
        trace = dict(arm=arm, lane=lane, prompt=prompt, input_ids=[1], hidden_ids=[],
                     input_passes=[route], current_date=runtime.CURRENT_DATE, output_ids=out,
                     route=route, usage=dict(input_tokens=1, output_tokens=len(out)), effort=runtime.EFFORT)
        if out:
            trace["output_text"] = answer + "<|eot|>"
        else:
            trace.update(decision_logits=[0 if c == answer else -1000 for c in "ABC"],
                         decision_probabilities=[float(c == answer) for c in "ABC"],
                         decision_answer=answer, decision_confidence=1.)
        return dict(answer=answer, tokens=len(out), trace=trace, elapsed_ns=9000)


@pytest.mark.parametrize("setup,weak_controls,expected", [
    ("demo", True, "practice_only"),
    ("test_scoring", False, "hold"),
    ("test_scoring", True, "independent_review"),
], indirect=["setup"])
def test_full_replay_and_rejection_of_tampering(setup, monkeypatch, weak_controls, expected):
    f = setup
    assert all("expected" not in t and "permitted" not in t for t in f.work["tasks"])
    assert not {"entries", "salt", "panel"} & set(f.work)
    # The public fixture can never select a finalist, even against weak controls.
    ticks = iter(range(0, 10**12, 10_000))
    monkeypatch.setattr(benchmark, "time", SimpleNamespace(time=time.time, monotonic_ns=lambda: next(ticks)))
    monkeypatch.setattr(benchmark.os, "fsync", lambda fd: None)
    for repeat in s.REPEATS:
        benchmark.execute(f.work, f.ticket, f.trust, f.spool, repeat, lambda: Synthetic(f, weak_controls))
    with pytest.raises(FileExistsError):
        benchmark.execute(f.work, f.ticket, f.trust, f.spool, 0, lambda: Synthetic(f))
    invoke("close", f.root / "work.json", f.root / "ticket.json", f.spool,
           f.tmp_path / "settlement", f.root / "unsigned")
    receipt = sign_document(f.custodian, read(f.root / "unsigned"), hash_field=s.RETURN_HASH)
    write(f.root / "return.json", receipt)
    invoke("grade", f.bundle, f.directory, f.spool, f.tmp_path / "report")
    report = read(f.tmp_path / "report")
    assert report["review"] == (f.reveal["adapter"] if expected == "independent_review" else None)
    assert report["emission_bps"] == 0 and report["results"][0]["disposition"] == expected
    for result in report["results"][0]["passes"]:
        assert result["metrics"]["candidate"]["correct"] == 192
        assert result["metrics"]["candidate"]["input_tokens"] == 192
        assert result["metrics"]["candidate"]["output_tokens"] == 128
        assert result["metrics"]["candidate"]["miner_micros_per_correct"] == pytest.approx(150 / 192)
    changed = f.spool / f.lease_id / "0" / "6.response"
    response = read(changed)
    response["elapsed_ns"] += 1000
    changed.write_text(json.dumps(response))
    with pytest.raises(ValueError, match="altered capture"):
        results.standings(read(f.bundle), f.directory, f.spool, f.trust)


@pytest.mark.parametrize("field,value", [
    ("validator_gpu_cost", 1), ("emission_bps", 1), ("subnet_cost", 1), ("prepaid", False),
    ("payer", "operator"), ("control", "miner"), ("emission_bps", False),
])
def test_even_signed_nonzero_or_untrusted_terms_fail(setup, field, value):
    f = setup
    f.work["lease"]["terms"][field] = value
    forged = sign_document(f.sponsor, s.unsigned(dict(work=canonical(f.work)), s.LEASE_HASH),
                           hash_field=s.LEASE_HASH)
    with pytest.raises(ValueError, match="unfunded"):
        benchmark.execute(f.work, forged, f.trust, f.spool, 0, lambda: pytest.fail("loaded"))


def test_expiry_and_wrong_identity_before_load(setup, monkeypatch):
    f = setup
    with pytest.raises(ValueError, match="offer"):
        s.verify_offer(canonical("replayed round"), f.item)
    with pytest.raises(ValueError, match="offer"):
        s.verify_offer(f.protocol, dict(f.item, lease=canonical("switched")))
    with pytest.raises(ValueError):
        s.verify_ticket(f.work, f.ticket, {**f.trust, s.LEASE_HASH: pin(LocalSigner.generate())})
    with pytest.raises(ValueError, match="separate custody"):
        s.verify_ticket(f.work, f.ticket, {**f.trust, s.RETURN_HASH: pin(f.sponsor)})
    monkeypatch.setattr(benchmark, "time", SimpleNamespace(time=lambda: f.lease["expires"]))
    with pytest.raises(ValueError, match="expired"):
        benchmark.execute(f.work, f.ticket, f.trust, f.spool, 0, lambda: pytest.fail("loaded"))
    assert not list(f.spool.iterdir())


def test_interrupted_pass_preserves_attempt_and_blocks_retry(setup):
    f = setup

    class Partial(Synthetic):
        def __call__(self, arm, lane, prompt):
            raise runtime.RuntimeFailure("aborted", {"output_ids": [5]})

    with pytest.raises(runtime.RuntimeFailure):
        benchmark.execute(f.work, f.ticket, f.trust, f.spool, 0, lambda: Partial(f))
    folder = f.spool / f.lease_id / "0"
    assert read(folder / "0.request")["prompt"] == benchmark.WARMUP
    assert read(folder / "failure.json")["trace"]["output_ids"] == [5]
    assert not (folder / "complete.json").exists()
    with pytest.raises(FileNotFoundError):
        benchmark.execute(f.work, f.ticket, f.trust, f.spool, 1, lambda: pytest.fail("loaded"))


def test_wrong_gpu_and_prompt_or_key_swap(setup):
    f = setup
    work = copy.deepcopy(f.work)
    work["tasks"][0]["prompt"] = "replaced"
    with pytest.raises(ValueError, match="mismatch"):
        s.verify_ticket(work, f.ticket, f.trust)
    panel = copy.deepcopy(f.panel)
    next(iter(panel.values()))["expected"] = "Z"
    with pytest.raises(ValueError, match="label changed"):
        shadow.freeze(f.slate, panel)
    worker = Synthetic(f)
    worker.gpu = dict(f.gpu, uuid="other")
    with pytest.raises(ValueError, match="GPU"):
        benchmark.execute(f.work, f.ticket, f.trust, f.spool, 0, lambda: worker)


def test_incomplete_or_misreported_trace(setup):
    worker = Synthetic(setup)
    row = worker("base", "chat", "test")
    row["tokens"] = 0
    with pytest.raises(ValueError, match="metering"):
        results._observation(row, "base", "chat", "test")
    row = worker("base", "auto", "test")
    row["trace"]["route"] = "chat"
    with pytest.raises(ValueError, match="route"):
        results._observation(row, "base", "auto", "test")


def test_preflight_checks_control_assets_and_credit(setup):
    f = setup
    invoke("preflight", f.bundle, f.assets)
    for change in (dict(credit=canonical("another credit")), dict(prepaid_micros=2000)):
        with pytest.raises(ValueError, match="substitution"):
            s.job(read(f.bundle)["plan"], f.panel, f.item, dict(f.lease, **change))
    with pytest.raises(ValueError, match="uncovered quote"):
        s.validate_job(dict(f.work, lease=dict(f.lease, quote_micros=1001)))
    with pytest.raises(ValueError, match="uncovered charge"):
        results.closing(f.work, f.spool, dict(f.settlement, billed_micros=951))
    (f.base / "config.json").write_text('{"changed":true}')
    with pytest.raises(ValueError, match="snapshot"):
        invoke("preflight", f.bundle, f.assets)
    f.parent.write_bytes(f.candidate)
    with pytest.raises(ValueError, match="parent mismatch"):
        invoke("preflight", f.bundle, f.assets)


@pytest.mark.parametrize("cause", ["malformed", "KeyboardInterrupt", "OutOfMemoryError"])
def test_candidate_disqualification_requires_evidenced_model_failure(setup, cause):
    f = setup

    class Broken(Synthetic):
        def __call__(self, arm, lane, prompt):
            raw = super().__call__(arm, lane, prompt)
            if arm == "candidate":
                if cause == "malformed":
                    raw["answer"] = "?"
                    raw["trace"]["output_text"] = "?<|eot|>"
                else:
                    raise runtime.RuntimeFailure("benchmark attempt failed", dict(raw["trace"], error_type=cause))
            return raw

    with pytest.raises(runtime.RuntimeFailure):
        benchmark.execute(f.work, f.ticket, f.trust, f.spool, 0, lambda: Broken(f))
    settlement = dict(f.settlement, outcome="invalid_candidate")
    if cause != "malformed":
        with pytest.raises(ValueError, match="unattributed"):
            results.closing(f.work, f.spool / f.lease_id, settlement)
        return
    unsigned = results.closing(f.work, f.spool / f.lease_id, settlement)
    write(f.root / "return.json", sign_document(f.custodian, unsigned, hash_field=s.RETURN_HASH))
    report = results.standings(read(f.bundle), f.directory, f.spool, f.trust)
    assert report["results"][0]["disposition"] == "disqualified"
    assert report["review"] is None and report["emission_bps"] == 0


def test_public_panel_and_label_identifiers(setup):
    f = setup
    assert not set(f.panel).intersection(t["id"] for t in f.work["tasks"])
    assert sales.is_practice(f.panel)


def test_auto_fallback_needs_both_input_passes(setup):
    raw = Synthetic(setup)("candidate", "chat", "check")
    trace = raw["trace"]
    trace.update(lane="auto", input_passes=["decision", "chat"], decision_answer="A",
                 decision_logits=[0, 0, 0], decision_probabilities=[1/3] * 3, decision_confidence=1/3)
    with pytest.raises(ValueError, match="metering"):
        results._observation(raw, "candidate", "auto", "check")
    trace["usage"]["input_tokens"] = 2
    assert results._observation(raw, "candidate", "auto", "check") == ("A", 2)


def test_same_payer_cannot_submit_through_two_hotkeys(setup):
    f = setup
    wallet = Keypair.create_from_uri("//Bob")
    alternate = f.assets / "second" / "candidate" / "adapter_model.safetensors"
    alternate.parent.mkdir(parents=True)
    alternate.write_bytes(_valid_pair(value=.32)[0])
    recipe = alternate.parent.parent / "recipe.json"
    write(recipe, {"recipe": "second"})
    reveal, sealed = entry.prepare(alternate, f.ref, f.protocol, wallet.ss58_address, recipe)
    credit = canonical("another payment")
    offer = s.offer(wallet, f.protocol, sealed, credit, 1000)
    (f.assets / "second").rename(f.assets / offer["lease"])
    slate = dict(f.slate, offers=[f.item, offer], entries=[f.reveal, reveal])
    bundle = shadow.freeze(slate, f.panel)
    lock = canonical(bundle["plan"])
    leases = {f.lease_id: dict(f.lease, plan=lock), offer["lease"]: dict(
        f.lease, plan=lock, lease=offer["lease"], credit=credit, hotkey=wallet.ss58_address,
        claim=canonical("another claim"), custody=canonical("other lease"))}
    target = f.tmp_path / "second"
    with pytest.raises(ValueError, match="reused sponsor"):
        shadow.stage(bundle, leases, f.assets, target, dict(f.trust, plan=lock))
    assert not target.exists()
