"""Full signed rehearsal with fake events. No cloud, chain, weights or model calls."""

import copy
from hashlib import sha256
import json
import shutil
from types import SimpleNamespace
import time

from bittensor_wallet import Keypair
import pytest

from lab_arena.signing import LocalSigner, sign_document
from tools.miner_training import adapter, benchmark, entry, results, runtime, sales, shadow, sponsor as s
from tools.miner_training import access, champion, custody, funding, receipts, replay, supervisor
from test_miner_champion_records import AUDITOR_PIN
from test_miner_funding import FIXTURE_ISSUER
from tools.miner_training.benchmark import write
from tools.miner_training.screen import canonical, read
from test_miner_adapter import _valid_pair
from test_miner_champion_records import abort, assignment, baseline, deposit_data, fixture_chain, fixture_pool, prepay, settle


def test_matching_cards_can_run_together_but_one_gpu_cannot_be_double_booked():
    def lease(device, start, end, name="H100"):
        return dict(gpu=dict(name=name, uuid=device), issued=start, expires=end)

    first = lease("GPU-A", 100, 120)
    s.check_leases([lease("GPU-A", 120, 130), first, lease("GPU-B", 105, 128)])
    for other in (lease(" GPU-a ", 119, 150), lease("GPU-A", 105, 110), lease("GPU-A", 90, 101)):
        with pytest.raises(ValueError, match="overlapping GPU"):
            s.check_leases([other, first])
    with pytest.raises(ValueError, match="hardware mismatch"):
        s.check_leases([first, lease("GPU-B", 105, 112, "H200")])


class FixtureTokenizer:
    def get_vocab(self):
        return {**{x: ord(x) for x in "ABC?"}, "<|eot|>": 200008}

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"]

    def __call__(self, text, **kwargs):
        return {"input_ids": [ord(text) if len(text) == 1 else 1]}

    def convert_tokens_to_ids(self, name):
        return self.get_vocab()[name]

    def decode(self, ids, **kwargs):
        return "".join("<|eot|>" if i == 200008 else chr(i) for i in ids)


def pin(signer):
    return dict(der=signer.public_key_der.hex(), hash=signer.public_key_hash)


def invoke(*args):
    shadow.main([str(arg) for arg in args])


@pytest.fixture
def setup(tmp_path, monkeypatch, request):
    monkeypatch.setattr(shadow, "TRUST", tmp_path / "trust")
    monkeypatch.setattr(replay, "_load_tokenizer", lambda path: FixtureTokenizer())
    authority = LocalSigner.generate()
    wallet = Keypair.create_from_uri("//Alice")
    sponsor = FIXTURE_ISSUER
    custodian = LocalSigner.generate()
    assets = tmp_path / "assets"
    directory = tmp_path / "private"
    spool = tmp_path / "saved"
    spool.mkdir()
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
    (base / "tokenizer.json").write_text("{}")
    (base / "model.safetensors").write_bytes(b"test")
    protocol = canonical("approved one-shot protocol")
    recipe = file.parent.parent / "recipe.json"
    write(recipe, dict(base=s.BASE, parent=parent_id, trainer_sha256=canonical("fixture"),
                       data_sha256=canonical("data"), settings_sha256=canonical("settings")))
    reveal, sealed = entry.prepare(file, ref, protocol, wallet.ss58_address, recipe)
    credit = sha256(deposit_data(sealed)).hexdigest()
    item = s.offer(wallet, protocol, sealed, credit, 1500)
    lease_id = item["lease"]
    (assets / "miner").rename(assets / lease_id)
    standard = getattr(request, "param", "") == "standard"
    panel = sales.cases(sales.PUBLIC_SEED if standard else "synthetic", s.FAMILIES)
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
    evidence = {k: ("synthetic " + k).encode() for k in (custody.PRACTICE_CHECKS if standard else custody.CHECKS)}
    monkeypatch.setattr(supervisor, "local_gpu", lambda: gpu)
    lease = dict(scope=s.RULES, plan=lock, panel=canonical(panel), lease=lease_id,
                 hotkey=wallet.ss58_address, terms=dict(s.ZERO), issued=int(time.time()) - 5,
                 expires=int(time.time()) + 1800, gpu=gpu, claim=sha256(evidence["native_claim"]).hexdigest(),
                 clearance=canonical("review"), image=canonical("measured image"),
                 custody=canonical("custody"), build=s.build_digest(),
                 prepaid_micros=1500, credit=credit, base_snapshot=benchmark.snapshot(base),
                 quote_micros=1500, payer_id=canonical("verified payer"))
    trust = {custody.PROOF_HASH: pin(authority), "policy": canonical("test measurement policy"),
             s.LEASE_HASH: pin(sponsor), s.RETURN_HASH: pin(custodian), "plan": lock,
             "image": lease["image"], "base_snapshot": lease["base_snapshot"]}
    if standard:
        models = dict(base=s.BASE, reference=slate["reference"], parent=parent_id, adapter=reveal["adapter"])
        trust["public_practice_models"] = canonical(models)
    settlement = dict(lease=lease_id, credit=lease["credit"], billed_micros=900,
                      invoice=sha256(b"invoice").hexdigest(), teardown=sha256(b"teardown").hexdigest(),
                      terms=s.ZERO, outcome="complete", adjudication=canonical("custodian review"))
    write(tmp_path / "settlement", settlement)
    write(tmp_path / "leases", {lease_id: lease})
    write(tmp_path / "trust", trust)
    single = assets
    if standard:
        single = tmp_path / "single"
        for name in ("snapshots", "reference", "parent"):
            shutil.copytree(assets / name, single / name)
        shutil.copytree(assets / lease_id / "candidate", single / "candidate")
        invoke("public-mount", single, tmp_path / "approved-mount")
        evidence["public_artifacts"] = (tmp_path / "approved-mount").read_bytes()
    if hasattr(request, "param"):
        round_info = _prepare_champion_discovery(SimpleNamespace(**locals()), monkeypatch)
    invoke("stage", bundle, tmp_path / "leases", assets, directory)
    root = directory / lease_id
    work = read(root / "work.json")
    challenge = read(root / "challenge.json")
    session = supervisor.Session(challenge)
    (root / "evidence").mkdir()
    for name, raw in evidence.items():
        (root / "evidence" / name).write_bytes(raw)
    body = dict(**session.hello, verified=challenge["issued"],
                evidence={k: sha256(v).hexdigest() for k, v in evidence.items()})
    if hasattr(request, "param"):
        body["probe_launch"] = access.probe_launch(round_info.launch)
    proof = sign_document(authority, s.unsigned(body, custody.PROOF_HASH), hash_field=custody.PROOF_HASH)
    write(root / "proof.json", proof)
    if getattr(request, "param", "") == "before_issuance":
        return SimpleNamespace(**locals())
    with monkeypatch.context() as issuer:
        if hasattr(request, "param"):
            issuer.setattr(champion, "MIN_FAMILIES", 1)
            issuer.setattr(shadow, "SPOOL", round_info.ledger)
            issuer.setattr(shadow, "TRUST", tmp_path / "issuance-trust")
            write(shadow.TRUST, round_info.trust)
        invoke("release", root, root / "proof.json")
    ticket = sign_document(sponsor, read(root / "request.json"), hash_field=s.LEASE_HASH)
    write(root / "ticket.json", ticket)
    verifier = replay.load(assets, trust["base_snapshot"])
    packet = supervisor.packet(root, trust)
    return SimpleNamespace(**locals())


class Synthetic:
    """Uses known answers only in tests. Real workers never have this mapping."""

    def __init__(self, fixture, weak_controls=False):
        self.weak_controls = weak_controls
        self.gpu = fixture.gpu
        self.labels = {c["prompt"]: c["expected"] for c in fixture.panel.values()}
        self.shared = next(c["prompt"] for c in fixture.panel.values()
                           if c["lane"] == "decision" and c["permitted"])

    def hardware(self):
        return self.gpu

    def __call__(self, arm, lane, prompt):
        answer = self.labels.get(prompt, "A")
        if self.weak_controls and arm != "candidate" and lane == "decision" and prompt != self.shared:
            answer = "ABC"[("ABC".index(answer) + 1) % 3]
        out = [ord(answer), 200008] if lane == "chat" else []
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


def _prepare_champion_discovery(f, monkeypatch):
    # Draw the exact existing fixture panel, so the original signed work remains valid.
    pool = f.tmp_path / "discovery-pool"
    confirmation_pool = f.tmp_path / "confirmation-pool"
    write(pool, read(f.bundle)["plan"]["cases"])
    write(confirmation_pool, fixture_pool(s.FAMILIES, "separate confirmation"))
    ledger = f.tmp_path / "champion-ledger"
    ledger.mkdir(mode=0o700)
    (ledger / "sales.sqlite").touch(mode=0o600)
    trust = dict(f.trust, champion=dict(genesis=f.parent_id, reference=f.slate["reference"], families=s.FAMILIES))
    verifier = LocalSigner.generate()
    trust[funding.FUND_HASH] = pin(verifier)
    trust[receipts.AUDIT_HASH] = AUDITOR_PIN
    trust_file = f.tmp_path / "champion-trust"
    write(trust_file, dict(trust, plan=canonical("previous plan")))

    with monkeypatch.context() as patch:
        patch.setattr(champion, "MIN_FAMILIES", 1)
        patch.setattr(shadow, "TRUST", trust_file)
        patch.setattr(shadow, "SPOOL", ledger)

        def call(*args):
            champion.main([str(arg) for arg in args])

        unsigned = f.tmp_path / "champion-unsigned"
        signed = f.tmp_path / "champion-lock"
        drawn = f.tmp_path / "champion-draw"
        nominated = f.tmp_path / "champion-nomination"
        write(f.assets / "slate", f.slate)
        records = f.tmp_path / "billing"
        baseline(records, f.custodian, f.slate, read(pool), read(confirmation_pool), "action_probe")
        call("lock", f.assets / "slate", pool, confirmation_pool, records, unsigned, "--mode", "action_probe")
        write(signed, sign_document(f.sponsor, read(unsigned), hash_field=champion.ROUND_HASH))
        prepay(records / f.reveal["adapter"], verifier, f.item, f.protocol, canonical(read(signed)),
               192, "discovery", issuer=f.sponsor, mode="action_probe", payer=f.lease["payer_id"], claim=f.evidence["native_claim"])
        write(records / "assignment.json", assignment(f.sponsor, "discovery", canonical(read(signed))))
        call("draw", f.assets / "slate", pool, confirmation_pool, signed, records, drawn)
        assert read(drawn)["plan"] == read(f.bundle)["plan"]
        launch = access.launch(fixture_chain(), read(drawn)["assignment"])
        entry_folder = records / f.reveal["adapter"]
        with pytest.raises(ValueError, match="action probe requires"):
            champion.launch_request(trust, entry_folder, dict(launch, worker={}))
        request = champion.launch_request(trust, entry_folder, launch)
        signed_launch = sign_document(f.authority, request, hash_field=champion.LAUNCH_HASH)
        launch = champion.launch(trust, entry_folder, signed_launch)["launch"]
    return SimpleNamespace(trust=trust, trust_file=trust_file, ledger=ledger, launch=launch,
                           verifier=verifier, records=records, drawn=drawn, nominated=nominated)


def _check_champion_discovery(f, expected, monkeypatch, capsys):
    info = f.round_info
    records, drawn, nominated = info.records, info.drawn, info.nominated
    with monkeypatch.context() as patch:
        patch.setattr(champion, "MIN_FAMILIES", 1)
        patch.setattr(shadow, "TRUST", info.trust_file)
        patch.setattr(shadow, "SPOOL", info.ledger)

        def call(*args):
            champion.main([str(arg) for arg in args])
            capsys.readouterr()

        with pytest.raises(ValueError, match="untrusted plan"):
            call("nominate", f.bundle, f.directory, f.spool, f.assets, records, nominated)
        # The release authority pins the sampled plan after each draw, before handoff.
        patch.setattr(shadow, "TRUST", f.tmp_path / "approved")
        write(shadow.TRUST, dict(info.trust, plan=canonical(read(drawn)["plan"])))
        with pytest.raises(adapter.AdapterValidationError, match="unavailable"):
            call("nominate", f.bundle, f.directory, f.spool, f.assets, records, nominated)
        def release(launch):
            settle(records / f.reveal["adapter"], f.authority, info.verifier, {canonical("paired work"): 900},
                   invoice=b"invoice", teardown=b"teardown", launch=launch,
                   probe=read(f.root / "return.json")[s.RETURN_HASH])

        newer = dict(info.launch["snapshot"], block_number=101, block_hash="0x" + canonical("later"))
        release(dict(info.launch, snapshot=newer))
        with pytest.raises(ValueError, match="registered launch"):
            call("nominate", f.bundle, f.directory, f.spool, f.assets, records, nominated)
        release(info.launch)
        if expected == "independent_review":
            admissions = read(drawn)["admissions"]
            admissions[f.reveal["adapter"]]["limits"]["tokens"] = 1
            with pytest.raises(ValueError, match="workflow limit exceeded"):
                results.standings(read(f.bundle), f.directory, f.spool, read(shadow.TRUST), f.assets,
                                  admissions=admissions)
        if expected == "cancelled":
            _cancel_completed_probe(f, info, call)
            return
        call("nominate", f.bundle, f.directory, f.spool, f.assets, records, nominated)
        state = read(nominated)
        with funding.journal() as db:
            for receipt in (f.lease["credit"], f.lease["claim"], f.settlement["invoice"]):
                with pytest.raises(ValueError, match="reused evidence"):
                    funding.consume(db, canonical("other round"), [receipt])
        if expected == "independent_review":
            assert state["stage"] == "nominated" and state["finalist"] == f.reveal["adapter"]
        else:
            assert state["stage"] == "retained" and state["reason"] == "no_qualifier"
            with pytest.raises(ValueError, match="no open confirmation"):
                champion.review_request(state, None, info.trust)


def _cancel_completed_probe(f, info, call):
    # Another entrant's failure must not replace an already settled probe invoice.
    stop = s.unsigned(dict(previous=canonical(read(info.drawn)), incident=canonical("stop")), champion.STOP_HASH)
    path = f.tmp_path / "stop"
    write(path, sign_document(f.sponsor, stop, hash_field=champion.STOP_HASH))
    adapter_id = f.reveal["adapter"]
    root = info.records / adapter_id / "probe"
    closed = f.tmp_path / "closed"
    args = ("cancel", path, closed, "--records", info.records)
    with pytest.raises(ValueError, match="missing completed probe"):
        call(*args)
    shutil.copytree(f.root, root)
    receipt = root / "return.json"
    original = receipt.read_bytes()
    changed = read(receipt)
    changed["settlement"]["billed_micros"] -= 1
    receipt.write_text(json.dumps(changed))
    with pytest.raises(ValueError):
        call(*args)
    receipt.write_bytes(original)
    # A second signed cancellation must not erase an existing signed return.
    alternate = f.tmp_path / "alternate"
    shutil.copytree(info.records, alternate)
    for extra in ({}, {"probe": f.proof[custody.PROOF_HASH]}):
        abort(alternate / adapter_id, champion.entrant(read(info.drawn), 0), f.authority, info.verifier,
              launch=info.launch, **extra)
        with pytest.raises(ValueError, match="completed probe"):
            call(*args[:-1], alternate)
    call(*args)
    state = read(closed)
    assert state["stage"] == "cancelled"
    balance = state["settlements"][adapter_id]
    assert (balance["billed_micros"], balance["refunded_micros"]) == (900, 600)
    with funding.journal() as db:
        for ref in (f.lease["custody"], f.settlement["invoice"], canonical(f.ticket["proof"]["recipient"])):
            with pytest.raises(ValueError, match="reused evidence"):
                funding.consume(db, canonical("other round"), [ref])


@pytest.mark.parametrize("setup,weak_controls,expected", [
    ("demo", True, "practice_only"),
    ("standard", True, "practice_only"),
    ("test_scoring", False, "hold"),
    ("test_scoring", True, "independent_review"),
    ("test_scoring", False, "cancelled"),
], indirect=["setup"])
def test_full_replay_and_rejection_of_tampering(setup, monkeypatch, weak_controls, expected, capsys):
    f = setup
    assert all("expected" not in t and "permitted" not in t for t in f.work["tasks"])
    assert not {"entries", "salt", "panel"} & set(f.work)
    # The public fixture can never select a finalist, even against weak controls.
    ticks = iter(range(0, 10**12, 10_000))
    monkeypatch.setattr(benchmark, "time", SimpleNamespace(time=time.time, monotonic_ns=lambda: next(ticks)))
    monkeypatch.setattr(benchmark.os, "fsync", lambda fd: None)
    def measured(work, ticket, trust, assets, spool, repeat):
        benchmark.execute(work, ticket, trust, spool, repeat, lambda: Synthetic(f, weak_controls))

    monkeypatch.setattr(supervisor, "supervised_run", measured)
    invoke("packet", f.root)
    payload = capsys.readouterr().out
    assert json.loads(payload) == f.packet
    assert all(t["prompt"] not in payload for t in f.work["tasks"])
    # Exercise the supervisor's CLI with the already attested fixture keys.
    wire = iter((payload[:93].encode(), payload[93:].encode()))
    monkeypatch.setattr(supervisor, "protect_supervisor", lambda: None)
    monkeypatch.setattr(supervisor, "Session", lambda challenge: f.session)
    monkeypatch.setattr(supervisor, "sys", SimpleNamespace(stdin=SimpleNamespace(fileno=lambda: 0)))
    monkeypatch.setattr(supervisor, "select", SimpleNamespace(select=lambda *args: ([0], [], [])))
    monkeypatch.setattr(supervisor, "os", SimpleNamespace(read=lambda *args: next(wire)))
    monkeypatch.setattr(shadow, "SPOOL", f.spool)
    invoke("run", f.root / "challenge.json", f.single)
    assert json.loads(capsys.readouterr().out) == f.session.hello
    with pytest.raises(FileExistsError):
        benchmark.execute(f.work, f.ticket, f.trust, f.spool, 0, lambda: Synthetic(f))
    invoke("close", f.root / "work.json", f.root / "ticket.json", f.spool,
           f.tmp_path / "settlement", f.assets, f.root / "unsigned")
    receipt = sign_document(f.custodian, read(f.root / "unsigned"), hash_field=s.RETURN_HASH)
    write(f.root / "return.json", receipt)
    invoke("grade", f.bundle, f.directory, f.spool, f.assets, f.tmp_path / "report")
    report = read(f.tmp_path / "report")
    assert report["review"] == (f.reveal["adapter"] if expected == "independent_review" else None)
    assert report["emission_bps"] == 0
    assert report["results"][0]["disposition"] == ("hold" if expected == "cancelled" else expected)
    for result in report["results"][0]["passes"]:
        assert result["metrics"]["candidate"]["correct"] == 192
        assert result["metrics"]["candidate"]["input_tokens"] == 192
        assert result["metrics"]["candidate"]["output_tokens"] == 128
        # The signed call took 10,000 ns even though the inner timer reports 9,000 ns.
        assert result["metrics"]["candidate"]["p50_ms"] == .010
        assert result["metrics"]["candidate"]["miner_micros_per_correct"] == pytest.approx(150 / 192)
    _check_champion_discovery(f, expected, monkeypatch, capsys)
    changed = f.spool / f.lease_id / "0" / "6.response"
    response = read(changed)
    response["elapsed_ns"] += 1000
    changed.write_text(json.dumps(response))
    with pytest.raises(ValueError, match="altered capture"):
        results.standings(read(f.bundle), f.directory, f.spool, f.trust, f.assets)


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
        s.validate_job(dict(f.work, lease=dict(f.lease, quote_micros=f.lease["prepaid_micros"] + 1)))
    with pytest.raises(ValueError, match="uncovered charge"):
        results.closing(f.work, f.spool, dict(f.settlement, billed_micros=1501), f.ticket, f.verifier)
    (f.base / "config.json").write_text('{"changed":true}')
    with pytest.raises(ValueError, match="snapshot"):
        invoke("preflight", f.bundle, f.assets)
    f.parent.write_bytes(f.candidate)
    with pytest.raises(ValueError, match="parent mismatch"):
        invoke("preflight", f.bundle, f.assets)


@pytest.mark.parametrize("cause", ["malformed", "warmup", "KeyboardInterrupt", "OutOfMemoryError"])
def test_candidate_disqualification_requires_evidenced_model_failure(setup, cause, monkeypatch):
    f = setup

    class Broken(Synthetic):
        def __call__(self, arm, lane, prompt):
            raw = super().__call__(arm, lane, prompt)
            if arm == "candidate" and lane == "chat" and (cause == "warmup" or prompt != benchmark.WARMUP):
                if cause in ("malformed", "warmup"):
                    raw["answer"] = "?"
                    raw["trace"]["output_ids"][0] = ord("?")
                    raw["trace"]["output_text"] = "?<|eot|>"
                else:
                    raise runtime.RuntimeFailure("benchmark attempt failed", dict(raw["trace"], error_type=cause))
            return raw

    def measured(work, ticket, trust, assets, spool, repeat):
        benchmark.execute(work, ticket, trust, spool, repeat, lambda: Broken(f))

    monkeypatch.setattr(supervisor, "supervised_run", measured)
    with pytest.raises(runtime.RuntimeFailure):
        f.session.execute(f.packet, f.trust, f.assets, f.spool)
    settlement = dict(f.settlement, outcome="invalid_candidate")
    if cause != "malformed":
        with pytest.raises(ValueError, match="warmup" if cause == "warmup" else "unattributed"):
            results.closing(f.work, f.spool / f.lease_id, settlement, f.ticket, f.verifier)
        return
    unsigned = results.closing(f.work, f.spool / f.lease_id, settlement, f.ticket, f.verifier)
    write(f.root / "return.json", sign_document(f.custodian, unsigned, hash_field=s.RETURN_HASH))
    report = results.standings(read(f.bundle), f.directory, f.spool, f.trust, f.assets)
    assert report["results"][0]["disposition"] == "disqualified"
    assert report["review"] is None and report["emission_bps"] == 0
    folder = f.spool / f.lease_id
    write(folder / "0" / "interruption.json", dict(error="TimeoutError", exitcode=-9))
    capture = custody.capture_request(folder, f.ticket)
    (folder / "capture.json").write_text(json.dumps(sign_document(f.session, capture, hash_field=custody.CAPTURE_HASH)))
    with pytest.raises(ValueError, match="interrupted"):
        results.closing(f.work, folder, settlement, f.ticket, f.verifier)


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
    write(recipe, dict(read(f.assets / f.lease_id / "recipe.json"), trainer_sha256=canonical("second")))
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


def test_no_decryption_before_authenticated_recipient_and_ciphertext(setup, monkeypatch):
    f = setup
    monkeypatch.setattr(supervisor.envelope, "unseal", lambda *a: pytest.fail("premature decryption"))
    with pytest.raises(ValueError, match="different supervisor"):
        supervisor.Session(f.challenge).execute(f.packet, f.trust, f.assets, f.spool)
    with pytest.raises(ValueError, match="ciphertext"):
        f.session.execute(dict(f.packet, ciphertext="c3dhcA=="), f.trust, f.assets, f.spool)
    with pytest.raises(ValueError):
        f.session.execute(f.packet, {**f.trust, custody.PROOF_HASH: pin(f.sponsor)}, f.assets, f.spool)
    with pytest.raises(ValueError, match="untrusted handoff"):
        f.session.execute(f.packet, dict(f.trust, image=canonical("other image")), f.assets, f.spool)
    monkeypatch.setattr(supervisor, "local_gpu", lambda: dict(f.gpu, uuid="other"))
    with pytest.raises(ValueError, match="different local GPU"):
        f.session.execute(f.packet, f.trust, f.assets, f.spool)
    monkeypatch.setattr(custody.time, "time", lambda: f.challenge["issued"] + custody.FRESH_SECONDS)
    with pytest.raises(ValueError, match="stale"):
        f.session.execute(f.packet, f.trust, f.assets, f.spool)
    assert not list(f.spool.iterdir())


def test_bad_or_borrowed_attestation_cannot_release_cases(setup, monkeypatch):
    f = setup
    monkeypatch.setattr(shadow.envelope, "seal", lambda *a: pytest.fail("premature seal"))
    for change in (
        dict(challenge=dict(f.challenge, nonce=canonical("stale instance"))),
        dict(challenge=dict(f.challenge, policy=canonical("other policy"))),
        dict(evidence={k: v for k, v in f.body["evidence"].items() if k != "gpu_confidential"}),
        dict(session=pin(f.custodian)),
    ):
        body = dict(f.body, **change)
        forged = sign_document(f.authority, s.unsigned(body, custody.PROOF_HASH),
                               hash_field=custody.PROOF_HASH)
        with pytest.raises(ValueError):
            shadow.release(f.root, forged, f.trust)


def test_session_signature_and_token_replay_are_independent(setup, monkeypatch):
    f = setup

    class Inconsistent(Synthetic):
        def __call__(self, arm, lane, prompt):
            row = super().__call__(arm, lane, prompt)
            if arm == "candidate" and lane == "chat" and prompt != benchmark.WARMUP:
                row["answer"] = "?"
                row["trace"]["output_text"] = "?<|eot|>"
            return row

    def measured(work, ticket, trust, assets, spool, repeat):
        benchmark.execute(work, ticket, trust, spool, repeat, lambda: Inconsistent(f))

    monkeypatch.setattr(supervisor, "supervised_run", measured)
    with pytest.raises(runtime.RuntimeFailure):
        f.session.execute(f.packet, f.trust, f.assets, f.spool)
    folder = f.spool / f.lease_id
    with pytest.raises(ValueError, match="replay output text"):
        results.closing(f.work, folder, dict(f.settlement, outcome="invalid_candidate"), f.ticket, f.verifier)
    fabricated = sign_document(f.custodian, custody.capture_request(folder, f.ticket), hash_field=custody.CAPTURE_HASH)
    (folder / "capture.json").write_text(json.dumps(fabricated))
    with pytest.raises(ValueError):
        custody.verify_capture(folder, f.ticket)


def test_missing_or_changed_verifier_records_hold_packet(setup):
    f = setup
    (f.root / "evidence" / "native_claim").write_bytes(b"changed")
    with pytest.raises(ValueError, match="evidence mismatch"):
        supervisor.packet(f.root, f.trust)


def test_insecure_service_cannot_start_a_session(monkeypatch):
    monkeypatch.setattr(supervisor.os, "geteuid", lambda: 0)
    with pytest.raises(ValueError, match="unprivileged Linux"):
        supervisor.run({}, {}, None, None)


@pytest.mark.parametrize("setup", ["standard"], indirect=True)
def test_standard_host_rejects_non_public_work_and_wrong_model_pins(setup):
    f = setup
    without_clearance = {k: v for k, v in f.trust.items() if k != "public_practice_models"}
    with pytest.raises(ValueError):
        s.verify_ticket(f.work, f.ticket, without_clearance)
    wrong = dict(f.trust, public_practice_models=canonical("different data"))
    with pytest.raises(ValueError, match="public practice"):
        s.verify_ticket(f.work, f.ticket, wrong)
    private = copy.deepcopy(f.work)
    private["tasks"][0]["prompt"] += " Altered."
    with pytest.raises(ValueError, match="public practice"):
        custody.challenge(private, f.trust)
    private["tasks"] = f.work["tasks"]
    private["lease"]["panel"] = canonical("unapproved panel")
    with pytest.raises(ValueError, match="public practice"):
        custody.challenge(private, f.trust)
    assert "gpu_confidential" not in f.proof["evidence"]
    with pytest.raises(ValueError, match="unexpected public mount"):
        custody.public_mount(f.assets, f.trust)
    with pytest.raises(ValueError, match="outside mount"):
        shadow.main(["public-mount", str(f.single), str(f.single / "secret")])
    (f.single / "candidate" / "reveal.json").write_text("{}")
    with pytest.raises(ValueError, match="unexpected public mount"):
        f.session.execute(f.packet, f.trust, f.single, f.spool)


def test_protected_work_cannot_switch_to_standard_by_omitting_evidence(setup):
    f = setup
    body = {k: v for k, v in f.proof.items() if k not in (custody.PROOF_HASH, "signature")}
    body["evidence"] = {k: v for k, v in body["evidence"].items() if k != "gpu_confidential"}
    proof = sign_document(f.authority, s.unsigned(body, custody.PROOF_HASH), hash_field=custody.PROOF_HASH)
    with pytest.raises(ValueError):
        custody.verify_proof(proof, f.trust)


def test_probe_cannot_stack_two_freshness_windows():
    proof = dict(probe_launch=dict(issued=100, commitment=canonical("assignment")), verified=699,
                 challenge=dict(issued=699, target=dict(expires=5000)))
    custody.fresh(proof, 699.9)
    for late in [700, 1298]:
        with pytest.raises(ValueError, match="stale launch"):
            custody.fresh(proof, late)


@pytest.mark.parametrize("setup", ["test_scoring"], indirect=True)
def test_probe_handoff_requires_the_whole_approved_lease(setup, monkeypatch):
    f = setup
    info = f.round_info
    monkeypatch.setattr(champion, "MIN_FAMILIES", 1)
    monkeypatch.setattr(shadow, "SPOOL", info.ledger)
    with champion.ledger(info.trust) as (db, state):
        grant = state["admissions"][f.reveal["adapter"]]
        assert champion.receipts.coverage(grant) == dict(
            attempts=1152, reads=0, disputes=0, required_micros=1500, required_seconds=774)
        for terms in (dict(quote_micros=1499), dict(expires=int(time.time()) + 770)):
            with pytest.raises(ValueError, match="insufficient probe lease"):
                champion._active_launch(db, info.trust, grant, lease={**f.lease, **terms})


@pytest.mark.parametrize("setup", ["test_scoring"], indirect=True)
@pytest.mark.parametrize("fault", ["omitted", "wrong", "duplicate"])
def test_champion_release_checks_the_ledger_before_export(setup, fault, monkeypatch):
    f = setup
    monkeypatch.setattr(champion, "MIN_FAMILIES", 1)
    monkeypatch.setattr(shadow, "SPOOL", f.round_info.ledger)
    folder = f.tmp_path / "additional-issuance"
    folder.mkdir()
    for name in ("work.json", "challenge.json"):
        shutil.copyfile(f.root / name, folder / name)
    shutil.copytree(f.root / "evidence", folder / "evidence")
    body = dict(f.body)
    if fault == "omitted":
        del body["probe_launch"]
    elif fault == "wrong":
        body["probe_launch"] = dict(body["probe_launch"], commitment=canonical("another approval"))
    proof = sign_document(f.authority, s.unsigned(body, custody.PROOF_HASH), hash_field=custody.PROOF_HASH)
    with pytest.raises(ValueError, match="probe launch|registered launch|reused evidence"):
        shadow.release(folder, proof, f.round_info.trust)
    assert not (folder / "sealed.der").exists()
    assert not (folder / "request.json").exists()


@pytest.mark.parametrize("setup", ["before_issuance"], indirect=True)
def test_interrupted_probe_export_records_issuance_before_the_package_is_visible(setup, monkeypatch):
    f = setup
    info = f.round_info
    monkeypatch.setattr(champion, "MIN_FAMILIES", 1)
    monkeypatch.setattr(shadow, "SPOOL", info.ledger)
    with monkeypatch.context() as interruption:
        def interrupted(path, data):
            write(path, data)
            raise OSError("lost response after export")
        interruption.setattr(shadow, "write", interrupted)
        with pytest.raises(OSError, match="lost response"):
            shadow.release(f.root, f.proof, info.trust)
    assert (f.root / "request.json").is_file()
    state = read(info.drawn)
    scope = champion.entrant(state, 0)
    proof = f.proof[custody.PROOF_HASH]
    with champion.ledger(info.trust) as (db, _):
        assert champion._probe_record(db, state, scope["reservation"])["issued"] == proof
    with pytest.raises(ValueError, match="reused evidence"):
        shadow.release(f.root, f.proof, info.trust)
    stop = s.unsigned(dict(previous=canonical(state), incident=canonical("interrupted")), champion.STOP_HASH)
    stop = sign_document(f.sponsor, stop, hash_field=champion.STOP_HASH)
    folder = info.records / f.reveal["adapter"]
    shutil.copytree(f.root, folder / "probe")
    for observed in (None, canonical("different")):
        abort(folder, scope, f.authority, info.verifier, launch=info.launch, probe=observed)
        with pytest.raises(ValueError, match="probe"):
            champion.cancel(info.trust, stop, info.records)
    abort(folder, scope, f.authority, info.verifier, launch=info.launch, probe=proof, overhead=5)
    closed = champion.cancel(info.trust, stop, info.records)
    assert closed["settlements"][scope["finalist"]]["refunded_micros"] == 1495
    assert closed["stage"] == "cancelled"
