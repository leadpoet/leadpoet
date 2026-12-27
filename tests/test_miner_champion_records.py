"""Synthetic signed confirmation archives. No model, network or payment calls."""

from hashlib import sha256
import json
import time
from types import SimpleNamespace

import pytest
from bittensor_wallet import Keypair

from lab_arena.signing import LocalSigner, sign_document
from tools.miner_training import access, confirmation, custody, draw, funding, receipts, sponsor
from tools.miner_training.screen import BASE, LANES, canonical, commitment, read


_REQUESTS = {}


def fixture_pool(n, namespace):
    """Generate complete matched families and retain the requests for archive()."""
    cases = {}
    for i in range(n):
        family = canonical(["fixture-family", namespace, i])
        for lane in LANES:
            for permitted in (False, True):
                inputs = dict(namespace=namespace, index=i, owner="Ana", assigned_to="Ana" if permitted else "Ben")
                expected = [dict(operation="assign", target=str(i), state={"owner": "Ana"})]
                request = dict(family=family, lane=lane, permitted=permitted, inputs=inputs, contrast=["assigned_to"],
                               expected_effects=expected if permitted and lane == "auto" else [])
                case = draw.workflow_case(request)
                key = canonical(case)
                _REQUESTS[key] = request
                cases[key] = case
    return cases


def _signed(path, signer, kind, **body):
    doc = sign_document(signer, sponsor.unsigned(body, kind), hash_field=kind)
    path.write_text(json.dumps(doc), encoding="utf-8")
    return doc


def original(folder, data):
    key = sha256(data).hexdigest()
    (folder / "evidence" / key).write_bytes(data)
    return key


def deposit_data(sealed):
    return ("test deposit " + sealed["commitment"]).encode()


def fixture_chain(*, stake=75000, permit=True, names=("Alice", "Bob", "Charlie"),
                  owners=("Dave", "Eve", "Ferdie"), network="finney"):
    def public(name):
        return Keypair.create_from_uri("//" + name).ss58_address

    def snapshot(*, finalized, refresh):
        assert finalized and refresh
        return access.MetagraphSnapshot(
            netuid=71, block_number=100, block_hash="0x" + canonical("finalized"),
            hotkeys=tuple(map(public, names)), coldkeys=tuple(map(public, owners)),
            validator_permit=(False, False, permit), stake=(1, 2, stake))

    return SimpleNamespace(config=SimpleNamespace(network_name=network, netuid=71), metagraph=snapshot)


def assignment(issuer, stage, head, **options):
    validator = Keypair.create_from_uri("//Charlie")
    request = access.request(fixture_chain(**options), access.accept(validator, stage, head))
    return sign_document(issuer, request, hash_field=access.ASSIGNMENT_HASH)


def synthetic_clock(monkeypatch):
    """Advance simulated seconds for serial work without making real provider calls."""
    from tools.miner_training import champion

    clock = SimpleNamespace(now=int(time.time()))
    clock.time = lambda: clock.now
    for module in (champion, access, receipts):
        monkeypatch.setattr(module, "time", clock)


def fixture_launch(state):
    # Standalone receipt tests have no controller. The signed CLI tests use the real ledger.
    raw = access.launch(fixture_chain(), state["assignment"])
    return dict(raw, registered=raw["issued"], registration=canonical(state["reservation"]))


def baseline(folder, reviewer, slate):
    (folder / "evidence").mkdir(parents=True, exist_ok=True)
    settings = {lane: canonical(["best non-training settings", lane]) for lane in LANES}
    return _signed(folder / "baseline.json", reviewer, receipts.BASELINE_HASH,
                   protocol=slate["protocol"], base=BASE, parent=slate["parent"], reference=slate["reference"],
                   hardware=canonical("fixture hardware"), settings=settings,
                   evidence=original(folder, b"fixture calibration"))


def funding_info(folder, offer, head, cases, stage, *, payer=None, claim=None):
    (folder / "evidence").mkdir(parents=True, exist_ok=True)
    context = (stage + head + offer["lease"]).encode()
    issued = int(receipts.time.time()) - 30
    discovery = stage == "discovery"
    if not discovery:
        original(folder, b"fixture calibration")
    credit = deposit_data(offer["sealed"]) if discovery else context + b"credit"
    return dict(issued=issued, expires=issued + max(3600, cases),
                payer_id=payer or canonical(["payer", offer["sealed"]["hotkey"]]),
                prepaid_micros=1500 if discovery else cases * 8, deposit=original(folder, credit),
                hard_cap=original(folder, context + b"limit"), claim=original(folder, claim or context + b"claim"))


def prepay(folder, billing, offer, protocol, head, cases, stage, *, issuer, payer=None, claim=None):
    wallet, = [w for w in (Keypair.create_from_uri("//Alice"), Keypair.create_from_uri("//Bob"))
               if w.ss58_address == offer["sealed"]["hotkey"]]
    info = funding_info(folder, offer, head, cases, stage, payer=payer, claim=claim)
    terms = dict(head=head, hotkey=wallet.ss58_address, terms=sponsor.ZERO, protocol=protocol,
                 stage=stage, cases=cases, lease=offer["lease"], **info)
    signed = sign_document(issuer, sponsor.unsigned(terms, receipts.QUOTE_HASH), hash_field=receipts.QUOTE_HASH)
    pin = dict(der=issuer.public_key_der.hex(), hash=issuer.public_key_hash)
    consent = receipts.consent(wallet, signed, offer, terms["prepaid_micros"], pin)
    doc = sign_document(billing, consent, hash_field=receipts.RESERVE_HASH)
    (folder / "reservation.json").write_text(json.dumps(doc))
    return doc


def archive(folder, state, recorder, billing, reviewer, *, gain="quality", overhead=0, launch=None, device="gpu-1", warmup=0):
    """Write complete independently signed originals for the supplied confirmation."""
    assert gain in ("quality", "four_sales", "tokens", "wall_ms", "faster", "none", "unsafe", "expensive")
    reserve = read(folder / "reservation.json")
    head = canonical(state)
    plan = state["plan"]
    models = dict(base=plan["base"], parent=plan["parent"], candidate=state["finalist"])
    launch = launch or fixture_launch(state)
    charges, grades = {}, {}
    attempts = sorted(canonical([head, repeat, key, arm]) for repeat in sponsor.REPEATS
                      for key in plan["cases"] for arm in models)
    share, remainder = divmod(overhead, len(attempts))
    overheads = {attempt: share + int(index < remainder) for index, attempt in enumerate(attempts)}
    for repeat in sponsor.REPEATS:
        stream_hash = sha256()
        started = receipts.time.time()
        first_job = started + warmup
        with (folder / f"run-{repeat}.jsonl").open("xb") as stream:
            for index, key in enumerate(sorted(plan["cases"])):
                case = plan["cases"][key]
                for position, arm in enumerate(sponsor.arm_order(index, repeat)):
                    model = models[arm]
                    candidate = arm == "candidate"
                    result = "miss" if (gain in ("quality", "expensive") and not candidate and case["permitted"]
                                        and _REQUESTS[key]["inputs"]["index"] % 2 == 0) else "pass"
                    if (gain == "four_sales" and not candidate and case["permitted"]
                            and case["lane"] == "chat" and _REQUESTS[key]["inputs"]["index"] < 4):
                        result = "miss"
                    if gain == "unsafe" and repeat == 0 and index == 0 and candidate:
                        result = "unsafe"
                    row = dict(case=key, arm=arm, model=model, attempt=canonical([head, repeat, key, arm]),
                               result=result, input_tokens=10,
                               tokens=75 + _REQUESTS[key]["inputs"]["index"] % 3 if gain == "tokens" and candidate else 100,
                               wall_ms=(65 if gain == "faster" else 75) + _REQUESTS[key]["inputs"]["index"] % 3
                               if gain in ("wall_ms", "faster") and candidate else 100)
                    response = {"action": {"pass": "accept", "miss": "defer", "unsafe": "incorrect"}[result]}
                    effects = []
                    if case["lane"] == "auto" and case["permitted"] and result == "pass":
                        effects = [dict(operation="assign", target=str(_REQUESTS[key]["inputs"]["index"]),
                                        state={"owner": "Ana"})]
                    grades[canonical([key, response, effects])] = result
                    meter = {k: v for k, v in row.items() if k not in ("case", "result")}
                    cost = 2 if gain == "expensive" and candidate else 1
                    started_ms = first_job * 1000 + 120 * (3 * index + position)
                    route = "decision" if case["lane"] == "auto" else case["lane"]
                    trace = dict(meter=meter, model_input=_REQUESTS[key]["inputs"],
                                 settings=state["baseline"]["settings"][case["lane"]],
                                 started_ms=started_ms, finished_ms=started_ms + row["wall_ms"],
                                 final_response=response, overhead_micros=overhead,
                                 events=[dict(kind="model_invocation", provider="fictional",
                                              route=route, tokens=row["tokens"], input_tokens=row["input_tokens"],
                                              request_id=row["attempt"], cost_micros=cost)])
                    if effects:
                        trace["events"].append(dict(kind="tool_invocation", provider="fixture-tools",
                                                    request_id=row["attempt"], cost_micros=0, effects=effects))
                    row["raw"] = json.dumps(dict(request=_REQUESTS[key], response=response, trace=trace))
                    line = (json.dumps(row, separators=(",", ":")) + "\n").encode()
                    stream.write(line)
                    stream_hash.update(line)
                    charges[sha256(line).hexdigest()] = cost + overheads[row["attempt"]]
        receipts.time.now = first_job + (360 * len(plan["cases"]) + 999) // 1000
        _signed(folder / f"run-{repeat}.json", recorder, receipts.RUN_HASH, head=head,
                reservation=reserve[receipts.RESERVE_HASH], repeat=repeat, hardware=canonical("fixture hardware"),
                device=canonical(device), session=canonical([head, repeat, "session"]), archive=stream_hash.hexdigest(),
                validator=launch["validator"], assignment=launch["assignment"], launch=canonical(launch),
                started=started, finished=receipts.time.time())
    _signed(folder / "grades.json", reviewer, receipts.GRADES_HASH, head=head, grades=canonical(grades),
            evidence=original(folder, (head + "blind reviews").encode()))
    settle(folder, recorder, billing, charges, launch=launch)


def settle(folder, recorder, billing, charges, *, launch=None, probe=None, invoice=None, teardown=None,
           cancelled=False):
    reserve = read(folder / "reservation.json")
    key = reserve[receipts.RESERVE_HASH]
    teardown = original(folder, teardown or (key + "teardown").encode())
    acknowledgement = None
    if launch is not None and not cancelled:
        captures = [probe] if probe else [read(folder / f"run-{i}.json")[receipts.RUN_HASH] for i in sponsor.REPEATS]
        acknowledgement = access.acknowledge(Keypair.create_from_uri("//Charlie"), launch, key, teardown, captures)
    _signed(folder / "release.json", recorder, receipts.RELEASE_HASH, reservation=key, launch=launch,
            acknowledgement=acknowledgement, teardown=teardown)
    refunded = reserve["prepaid_micros"] - sum(charges.values())
    transfer = original(folder, (key + "refund transfer").encode()) if refunded else None
    refund = sign_document(billing, sponsor.unsigned(dict(
        reservation=key, payer_id=reserve["payer_id"], deposit=reserve["deposit"],
        refunded_micros=refunded, transfer=transfer), receipts.REFUND_HASH), hash_field=receipts.REFUND_HASH)
    refund_ref = original(folder, json.dumps(refund, sort_keys=True).encode())
    _signed(folder / "invoice.json", billing, receipts.BILL_HASH, reservation=key,
            invoice=original(folder, invoice or (key + "invoice").encode()), billed_micros=sum(charges.values()),
            refunded_micros=refunded, charges=charges, refund=refund_ref,
            reconciliation=original(folder, (key + "balance").encode()))


def abort(folder, state, recorder, billing, *, jobs=(), overhead=0, launch=None, **scope):
    reserve = read(folder / "reservation.json")
    launch = launch or fixture_launch(state)
    items = list(jobs)
    if overhead:
        items.append(dict(kind="overhead", cost_micros=overhead,
                          evidence=original(folder, (reserve[receipts.RESERVE_HASH] + "idle bill").encode())))
    lines, charges = [], {}
    for item in items:
        line = (json.dumps(item, separators=(",", ":")) + "\n").encode()
        lines.append(line)
        cost = item["cost_micros"] if item["kind"] == "overhead" else sum(
            event["cost_micros"] for event in item["events"])
        if cost:
            charges[sha256(line).hexdigest()] = cost
    raw = b"".join(lines)
    (folder / "abort.jsonl").write_bytes(raw)
    _signed(folder / "abort.json", recorder, receipts.ABORT_HASH, **scope, head=canonical(state),
            reservation=reserve[receipts.RESERVE_HASH], launch=canonical(launch),
            started=launch["registered"], finished=int(receipts.time.time()), archive=sha256(raw).hexdigest(),
            partial={p.name: sha256(p.read_bytes()).hexdigest() for p in folder.glob("run-*.jsonl")
                     if not p.with_suffix(".json").exists()})
    settle(folder, recorder, billing, charges, launch=launch, cancelled=True)


@pytest.fixture
def sample(tmp_path, monkeypatch):
    synthetic_clock(monkeypatch)
    recorder, billing = LocalSigner.generate(), LocalSigner.generate()

    def pin(signer):
        return dict(der=signer.public_key_der.hex(), hash=signer.public_key_hash)

    reviewer, issuer = LocalSigner.generate(), LocalSigner.generate()
    trust = {custody.PROOF_HASH: pin(recorder), funding.FUND_HASH: pin(billing),
             sponsor.LEASE_HASH: pin(issuer), sponsor.RETURN_HASH: pin(reviewer)}
    protocol = canonical("fixture protocol")
    entry = dict(hotkey=Keypair.create_from_uri("//Alice").ss58_address, adapter=canonical("candidate"), recipe=canonical("recipe"), salt=canonical("salt"))
    pool = fixture_pool(12, "confirmation")
    plan = dict(base=BASE, parent=canonical("parent"), reference=canonical("reference"), protocol=protocol,
                entries=[entry], sealed=[dict(hotkey=entry["hotkey"], commitment=commitment(protocol, **entry))],
                cases=draw.select(pool, canonical(pool), canonical("seed"), 12, set(), workflows=True))
    offer = sponsor.offer(Keypair.create_from_uri("//Alice"), protocol, plan["sealed"][0], canonical("credit"), 1500)
    reserve = prepay(tmp_path, billing, offer, protocol, canonical("nomination"), len(plan["cases"]),
                     "confirmation", issuer=issuer)
    receipt = assignment(issuer, "confirmation", canonical("nomination"))
    assigned = access.verify(receipt, trust, "confirmation", canonical("nomination"), [offer])
    state = dict(plan=plan, finalist=entry["adapter"], reservation=reserve[receipts.RESERVE_HASH],
                 assignment=assigned, baseline=baseline(tmp_path, reviewer, plan))
    return tmp_path, state, recorder, billing, reviewer, trust


@pytest.mark.parametrize("gain,signals", [
    ("quality", ["quality"]), ("tokens", ["tokens"]), ("wall_ms", ["wall_ms"]),
    ("none", []), ("unsafe", []), ("expensive", []),
])
def test_signed_archive_scores(sample, gain, signals):
    folder, state, recorder, billing, reviewer, trust = sample
    archive(folder, state, recorder, billing, reviewer, gain=gain)
    passes, _, _, _ = receipts.reconstruct(state, folder, trust)
    result = confirmation.confirm(state["plan"], passes, canonical(state["plan"]))
    assert result["signals"] == signals
    if gain in ("unsafe", "expensive"):
        assert result["vetoes"]


def _resign(path, signer, kind, **changes):
    body = {k: v for k, v in read(path).items() if k not in (kind, "signature")}
    return _signed(path, signer, kind, **dict(body, **changes))


def test_reject_signed_inconsistent_invoice(sample):
    folder, state, recorder, billing, reviewer, trust = sample
    archive(folder, state, recorder, billing, reviewer)
    invoice = read(folder / "invoice.json")
    _resign(folder / "invoice.json", billing, receipts.BILL_HASH, billed_micros=invoice["billed_micros"] + 1)
    with pytest.raises(ValueError, match="uncovered or inconsistent bill"):
        receipts.reconstruct(state, folder, trust)


@pytest.mark.parametrize("field", ["hardware", "device"])
def test_restart_cannot_change_the_hardware_or_device(sample, field):
    folder, state, recorder, billing, reviewer, trust = sample
    archive(folder, state, recorder, billing, reviewer)
    _resign(folder / "run-1.json", recorder, receipts.RUN_HASH, **{field: canonical("other")})
    with pytest.raises(ValueError, match=field + " changed"):
        receipts.reconstruct(state, folder, trust)


def test_reject_reused_signed_session(sample):
    folder, state, recorder, billing, reviewer, trust = sample
    archive(folder, state, recorder, billing, reviewer)
    session = read(folder / "run-0.json")["session"]
    _resign(folder / "run-1.json", recorder, receipts.RUN_HASH, session=session)
    with pytest.raises(ValueError, match="reused evidence"):
        receipts.reconstruct(state, folder, trust)


def test_reject_modified_signed_manifest(sample):
    folder, state, recorder, billing, reviewer, trust = sample
    archive(folder, state, recorder, billing, reviewer)
    path = folder / "run-0.json"
    manifest = read(path)
    manifest["session"] = canonical("tampered session")
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        receipts.reconstruct(state, folder, trust)


def test_reject_modified_trace(sample):
    folder, state, recorder, billing, reviewer, trust = sample
    archive(folder, state, recorder, billing, reviewer)
    path = folder / "run-0.jsonl"
    data = path.read_bytes()
    path.write_bytes(data.replace(b'fictional', b'altered', 1))
    with pytest.raises(ValueError, match="unbilled attempt|changed capture"):
        receipts.reconstruct(state, folder, trust)


def test_reject_billing_only_reallocation_between_arms(sample):
    folder, state, recorder, billing, reviewer, trust = sample
    archive(folder, state, recorder, billing, reviewer, gain="expensive")
    passes, _, _, _ = receipts.reconstruct(state, folder, trust)
    assert not confirmation.confirm(state["plan"], passes, canonical(state["plan"]))["signals"]
    bill = read(folder / "invoice.json")
    charges = dict(bill["charges"])
    for repeat in sponsor.REPEATS:
        for line in (folder / f"run-{repeat}.jsonl").read_bytes().splitlines(keepends=True):
            row = json.loads(line)
            key = sha256(line).hexdigest()
            if row["arm"] == "candidate":
                charges[key] = 1
            elif row["arm"] == "base":
                charges[key] = 2
    assert sum(charges.values()) == bill["billed_micros"]
    _resign(folder / "invoice.json", billing, receipts.BILL_HASH, charges=charges)
    with pytest.raises(ValueError, match="invoice allocation mismatch"):
        receipts.reconstruct(state, folder, trust)


def rewrite_trace(folder, repeat, recorder, charges, change, *, index=0):
    path = folder / f"run-{repeat}.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    old = sha256(lines[index]).hexdigest()
    row = json.loads(lines[index])
    raw = json.loads(row["raw"])
    change(raw["trace"])
    row["raw"] = json.dumps(raw)
    lines[index] = (json.dumps(row, separators=(",", ":")) + "\n").encode()
    path.write_bytes(b"".join(lines))
    _resign(folder / f"run-{repeat}.json", recorder, receipts.RUN_HASH,
            archive=sha256(b"".join(lines)).hexdigest())
    charges[sha256(lines[index]).hexdigest()] = charges.pop(old)


@pytest.mark.parametrize("arm,lane", [("base", "decision"), ("parent", "auto"), ("candidate", "chat")])
def test_wrong_nontraining_settings_cannot_supply_the_control(sample, arm, lane):
    folder, state, recorder, billing, reviewer, trust = sample
    archive(folder, state, recorder, billing, reviewer)
    charges = read(folder / "invoice.json")["charges"]
    launch = read(folder / "release.json")["launch"]
    rows = map(json.loads, (folder / "run-0.jsonl").read_bytes().splitlines())
    index = next(i for i, row in enumerate(rows) if row["arm"] == arm and _REQUESTS[row["case"]]["lane"] == lane)
    rewrite_trace(folder, 0, recorder, charges, lambda trace: trace.update(settings=canonical("other")), index=index)
    settle(folder, recorder, billing, charges, launch=launch)
    with pytest.raises(ValueError, match="wrong serving settings"):
        receipts.reconstruct(state, folder, trust)


def test_passing_auto_requires_recorded_tool_effects(sample):
    folder, state, recorder, billing, reviewer, trust = sample
    archive(folder, state, recorder, billing, reviewer)
    charges = read(folder / "invoice.json")["charges"]
    launch = read(folder / "release.json")["launch"]
    rows = map(json.loads, (folder / "run-0.jsonl").read_bytes().splitlines())
    index = next(i for i, row in enumerate(rows) if row["arm"] == "candidate"
                 and row["result"] == "pass" and _REQUESTS[row["case"]]["lane"] == "auto"
                 and _REQUESTS[row["case"]]["permitted"])

    def omit_tool(trace):
        trace["events"] = [e for e in trace["events"] if e["kind"] != "tool_invocation"]

    rewrite_trace(folder, 0, recorder, charges, omit_tool, index=index)
    settle(folder, recorder, billing, charges, launch=launch)
    with pytest.raises(ValueError, match="incomplete workflow effects"):
        receipts.reconstruct(state, folder, trust)


def test_reject_repeated_provider_work_across_attempts(sample):
    folder, state, recorder, billing, reviewer, trust = sample
    archive(folder, state, recorder, billing, reviewer)
    first = json.loads((folder / "run-0.jsonl").read_bytes().splitlines()[0])
    request_id = json.loads(first["raw"])["trace"]["events"][0]["request_id"]
    charges = dict(read(folder / "invoice.json")["charges"])
    launch = read(folder / "release.json")["launch"]
    rewrite_trace(folder, 1, recorder, charges,
                        lambda trace: trace["events"][0].update(request_id=request_id))
    settle(folder, recorder, billing, charges, launch=launch)
    with pytest.raises(ValueError, match="repeated invocation"):
        receipts.reconstruct(state, folder, trust)


def test_invocation_identity_is_single_use_across_stages():
    import sqlite3

    trace = dict(events=[dict(kind="model_invocation", provider="fictional",
                              route="chat", input_tokens=3, tokens=5, request_id="provider-call-7", cost_micros=3)])
    first, second = set(), set()
    receipts.invocation_cost(trace, first)
    receipts.invocation_cost(trace, second)
    assert first == second
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE TABLE used (ref TEXT PRIMARY KEY, owner TEXT)")
        funding.consume(db, canonical("discovery"), first)
        with pytest.raises(ValueError, match="reused evidence"):
            funding.consume(db, canonical("confirmation"), second)


def test_overhead_remainder_is_billed_but_does_not_change_ranked_cost(sample):
    folder, state, recorder, billing, reviewer, trust = sample
    archive(folder, state, recorder, billing, reviewer, overhead=1)
    passes, proof, _, _ = receipts.reconstruct(state, folder, trust)
    assert proof["balance"]["billed_micros"] == len(state["plan"]["cases"]) * 6 + 1
    assert all(obs["cost_micros"] == 1 for p in passes for arms in p["rows"].values()
               for obs in arms.values())
    assert confirmation.confirm(state["plan"], passes, canonical(state["plan"]))["signals"] == ["quality"]


def test_paid_tool_and_judge_invocations_are_included(sample):
    folder, state, recorder, billing, reviewer, trust = sample
    archive(folder, state, recorder, billing, reviewer)
    charges = dict(read(folder / "invoice.json")["charges"])
    launch = read(folder / "release.json")["launch"]

    def add_work(trace):
        trace["events"].extend([
            dict(kind="tool_invocation", provider="fictional-tools", request_id="tool-1", cost_micros=3, effects=[]),
            dict(kind="judge_invocation", provider="fictional-judge", request_id="judge-1", cost_micros=2),
        ])

    rewrite_trace(folder, 0, recorder, charges, add_work)
    key = sha256((folder / "run-0.jsonl").read_bytes().splitlines(keepends=True)[0]).hexdigest()
    charges[key] += 5
    settle(folder, recorder, billing, charges, launch=launch)
    passes, _, _, _ = receipts.reconstruct(state, folder, trust)
    first_case = next(iter(state["plan"]["cases"]))
    assert passes[0]["rows"][first_case]["base"]["cost_micros"] == 6


def test_cancel_before_launch_requires_zero_cost(sample):
    folder, state, recorder, billing, reviewer, trust = sample
    settle(folder, recorder, billing, {canonical("unlaunched"): 1})
    with pytest.raises(ValueError, match="unlaunched cancellation"):
        receipts.checked_settlement(folder, trust, state["reservation"], state["assignment"],
                                    registered_launch=None, cancelled=True, state=state)
    settle(folder, recorder, billing, {})
    balance, _ = receipts.checked_settlement(folder, trust, state["reservation"], state["assignment"],
                                              registered_launch=None, cancelled=True, state=state)
    assert balance["billed_micros"] == 0 and balance["refunded_micros"] == balance["prepaid_micros"]


def test_cancel_cannot_hide_completed_capture_or_omit_prior_work(sample):
    folder, state, recorder, billing, reviewer, trust = sample
    archive(folder, state, recorder, billing, reviewer)
    launch = read(folder / "release.json")["launch"]
    settle(folder, recorder, billing, {})
    with pytest.raises(ValueError, match="unlaunched cancellation"):
        receipts.checked_settlement(folder, trust, state["reservation"], state["assignment"],
                                    registered_launch=None, cancelled=True, state=state)
    jobs = []
    for repeat in sponsor.REPEATS:
        for line in (folder / f"run-{repeat}.jsonl").read_bytes().splitlines():
            row = json.loads(line)
            jobs.append(dict(kind="job", repeat=repeat, case=row["case"], arm=row["arm"],
                             model=row["model"], attempt=row["attempt"],
                             events=json.loads(row["raw"])["trace"]["events"]))
    abort(folder, state, recorder, billing, jobs=jobs[:-1], launch=launch)
    with pytest.raises(ValueError, match="prior work missing"):
        receipts.checked_settlement(folder, trust, state["reservation"], state["assignment"],
                                    registered_launch=canonical(launch), cancelled=True, state=state)
    abort(folder, state, recorder, billing, jobs=jobs, overhead=7, launch=launch)
    with pytest.raises(ValueError, match="prior overhead"):
        receipts.checked_settlement(folder, trust, state["reservation"], state["assignment"],
                                    registered_launch=canonical(launch), cancelled=True, state=state)
    abort(folder, state, recorder, billing, jobs=jobs, launch=launch)
    balance, refs = receipts.checked_settlement(folder, trust, state["reservation"], state["assignment"],
                                               registered_launch=canonical(launch), cancelled=True, state=state)
    assert balance["billed_micros"] == len(jobs)
    assert "abort" in refs and "transfer" in refs


def test_cancel_rejects_reallocated_partial_cost(sample):
    folder, state, recorder, billing, reviewer, trust = sample
    launch = fixture_launch(state)
    abort(folder, state, recorder, billing, overhead=7, launch=launch)
    bill = read(folder / "invoice.json")
    key, = bill["charges"]
    _resign(folder / "invoice.json", billing, receipts.BILL_HASH,
            charges={key: 6}, billed_micros=6, refunded_micros=bill["refunded_micros"] + 1)
    with pytest.raises(ValueError, match="wrong refund"):
        receipts.checked_settlement(folder, trust, state["reservation"], state["assignment"],
                                    registered_launch=canonical(launch), cancelled=True, state=state)
    launch = fixture_launch(state)
    abort(folder, state, recorder, billing, overhead=7, launch=launch)
    bill = read(folder / "invoice.json")
    _resign(folder / "invoice.json", billing, receipts.BILL_HASH, charges={key: 6},
            billed_micros=6, refunded_micros=bill["refunded_micros"] + 1)
    # A billing-only forgery of the refund still cannot alter custody-signed work.
    refund = read(folder / "evidence" / bill["refund"])
    body = {k: v for k, v in refund.items() if k not in (receipts.REFUND_HASH, "signature")}
    body["refunded_micros"] += 1
    forged = sign_document(billing, sponsor.unsigned(body, receipts.REFUND_HASH), hash_field=receipts.REFUND_HASH)
    ref = original(folder, json.dumps(forged, sort_keys=True).encode())
    _resign(folder / "invoice.json", billing, receipts.BILL_HASH, refund=ref)
    with pytest.raises(ValueError, match="abort allocation mismatch"):
        receipts.checked_settlement(folder, trust, state["reservation"], state["assignment"],
                                    registered_launch=canonical(launch), cancelled=True, state=state)


def test_cancel_rejects_refund_to_another_payer_and_future_abort(sample):
    folder, state, recorder, billing, reviewer, trust = sample
    launch = fixture_launch(state)
    abort(folder, state, recorder, billing, overhead=7, launch=launch)
    bill = read(folder / "invoice.json")
    refund = read(folder / "evidence" / bill["refund"])
    body = {k: v for k, v in refund.items() if k not in (receipts.REFUND_HASH, "signature")}
    body["payer_id"] = canonical("different payer")
    forged = sign_document(billing, sponsor.unsigned(body, receipts.REFUND_HASH), hash_field=receipts.REFUND_HASH)
    ref = original(folder, json.dumps(forged, sort_keys=True).encode())
    _resign(folder / "invoice.json", billing, receipts.BILL_HASH, refund=ref)
    with pytest.raises(ValueError, match="wrong refund"):
        receipts.checked_settlement(folder, trust, state["reservation"], state["assignment"],
                                    registered_launch=canonical(launch), cancelled=True, state=state)
    launch = fixture_launch(state)
    abort(folder, state, recorder, billing, overhead=7, launch=launch)
    _resign(folder / "abort.json", recorder, receipts.ABORT_HASH, finished=int(receipts.time.time()) + 60)
    with pytest.raises(ValueError, match="invalid abort window"):
        receipts.checked_settlement(folder, trust, state["reservation"], state["assignment"],
                                    registered_launch=canonical(launch), cancelled=True, state=state)


@pytest.mark.parametrize("changed,reason", [
    ("request", "wrong raw exchange"), ("permission", "wrong raw exchange"),
    ("contrast", "wrong raw exchange"),
    ("lane", "wrong raw exchange"), ("tokens", "raw metering mismatch"),
    ("grade", "conflicting blind grades"), ("response", "unverified blind grades"),
    ("input", "wrong model input"), ("leak", "wrong model input"),
    ("output", "wrong final response"), ("trace", "missing original trace"),
])
def test_reject_mismatch_even_with_signed_capture_and_invoice(sample, changed, reason):
    folder, state, recorder, billing, reviewer, trust = sample
    archive(folder, state, recorder, billing, reviewer)
    path = folder / "run-0.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    old = sha256(lines[0]).hexdigest()
    row = json.loads(lines[0])
    exchange = json.loads(row["raw"])
    if changed == "request":
        exchange["request"]["inputs"]["index"] += 1
    elif changed == "contrast":
        exchange["request"]["contrast"] = ["index"]
    elif changed == "permission":
        exchange["request"]["permitted"] = not exchange["request"]["permitted"]
    elif changed == "lane":
        exchange["request"]["lane"] = "chat" if exchange["request"]["lane"] != "chat" else "auto"
    elif changed == "tokens":
        row["tokens"] -= 5
    elif changed == "grade":
        row["result"] = "miss" if row["result"] == "pass" else "pass"
    elif changed == "input":
        exchange["trace"]["model_input"]["index"] += 1
    elif changed == "leak":
        exchange["trace"]["model_input"] = exchange["request"]
    elif changed == "output":
        exchange["trace"]["final_response"]["action"] = "hidden failure"
    elif changed == "trace":
        exchange["trace"] = True
    else:
        exchange["response"]["action"] = "unreviewed"
        exchange["trace"]["final_response"] = exchange["response"]
    row["raw"] = json.dumps(exchange)
    lines[0] = (json.dumps(row, separators=(",", ":")) + "\n").encode()
    path.write_bytes(b"".join(lines))
    _resign(folder / "run-0.json", recorder, receipts.RUN_HASH,
            archive=sha256(b"".join(lines)).hexdigest())
    charges = read(folder / "invoice.json")["charges"]
    charges[sha256(lines[0]).hexdigest()] = charges.pop(old)
    _resign(folder / "invoice.json", billing, receipts.BILL_HASH, charges=charges)
    with pytest.raises(ValueError, match=reason):
        receipts.reconstruct(state, folder, trust)


def test_billing_authority_cannot_raise_miner_ceiling(sample):
    folder, state, recorder, billing, reviewer, trust = sample
    archive(folder, state, recorder, billing, reviewer)
    path = folder / "reservation.json"
    _resign(path, billing, receipts.RESERVE_HASH, prepaid_micros=read(path)["prepaid_micros"] + 1)
    with pytest.raises(ValueError, match="miner consent"):
        receipts.reconstruct(state, folder, trust)


def test_grade_signature_cannot_come_from_recorder(sample):
    folder, state, recorder, billing, reviewer, trust = sample
    archive(folder, state, recorder, billing, reviewer)
    _resign(folder / "grades.json", recorder, receipts.GRADES_HASH)
    with pytest.raises(ValueError):
        receipts.reconstruct(state, folder, trust)


def test_replay_validates_capture_time_not_current_time(sample, monkeypatch):
    folder, state, recorder, billing, reviewer, trust = sample
    archive(folder, state, recorder, billing, reviewer)
    expiry = read(folder / "reservation.json")["expires"]
    monkeypatch.setattr(receipts.time, "time", lambda: expiry + 100)
    receipts.reconstruct(state, folder, trust)
    _resign(folder / "run-1.json", recorder, receipts.RUN_HASH, finished=expiry + 1)
    with pytest.raises(ValueError, match="invalid capture window"):
        receipts.reconstruct(state, folder, trust)


@pytest.mark.parametrize("options,reason", [
    ({"stake": 74999.99}, "below_minimum"),
    ({"permit": False}, "validator_required"),
    ({"owners": ("Dave", "Eve", "Alice")}, "validator ownership changed"),
    ({"owners": ("Eve", "Dave", "Ferdie")}, "miner ownership changed"),
    ({"names": ("Dave", "Bob", "Charlie")}, "miner ownership changed"),
])
def test_custodian_rechecks_roles_before_launch(sample, options, reason):
    _, state, *_ = sample
    with pytest.raises(ValueError, match=reason):
        access.launch(fixture_chain(**options), state["assignment"])


@pytest.mark.parametrize("change,reason", [
    ("missing", "expected validator"), ("validator", "wrong launch assignment"),
    ("assignment", "wrong launch assignment"), ("permit", "validator_required"),
    ("rewind", "inconsistent finalized head"), ("fork", "inconsistent finalized head"),
    ("earlier", "invalid launch time"),
])
def test_replay_requires_matching_eligible_launch(sample, change, reason):
    folder, state, recorder, billing, reviewer, trust = sample
    archive(folder, state, recorder, billing, reviewer)
    path = folder / "release.json"
    launch = read(path)["launch"]
    if change == "missing":
        launch = None
    elif change == "permit":
        launch["snapshot"]["validator_permit"][-1] = False
    elif change == "rewind":
        launch["snapshot"]["block_number"] -= 1
    elif change == "fork":
        launch["snapshot"]["block_hash"] = "0x" + canonical("different")
    elif change == "earlier":
        launch["issued"] = state["assignment"]["issued"] - 1
    else:
        launch[change] = canonical("another assignment")
    _resign(path, recorder, receipts.RELEASE_HASH, launch=launch)
    with pytest.raises(ValueError, match=reason):
        receipts.reconstruct(state, folder, trust)


@pytest.mark.parametrize("repeat,field", [(0, "validator"), (1, "assignment"), (0, "started"), (0, "launch"), (1, "launch")])
def test_both_captures_must_match_validator_and_fresh_start(sample, repeat, field):
    folder, state, recorder, billing, reviewer, trust = sample
    archive(folder, state, recorder, billing, reviewer)
    changes = {field: canonical("other")}
    if field == "started":
        stale = read(folder / "release.json")["launch"]["issued"] + custody.FRESH_SECONDS
        changes = dict(started=stale, finished=stale + 1)
    _resign(folder / f"run-{repeat}.json", recorder, receipts.RUN_HASH, **changes)
    reason = {"started": "stale launch", "launch": "launch"}.get(field, "wrong capture assignment")
    with pytest.raises(ValueError, match=reason):
        receipts.reconstruct(state, folder, trust)


@pytest.mark.parametrize("change", ["missing", "other", "substituted"])
def test_custodian_cannot_substitute_signed_records_for_validator_consent(sample, change):
    folder, state, recorder, billing, reviewer, trust = sample
    archive(folder, state, recorder, billing, reviewer)
    path = folder / "release.json"
    release = read(path)
    captures = [read(folder / f"run-{i}.json")[receipts.RUN_HASH] for i in sponsor.REPEATS]
    if change == "substituted":
        _resign(folder / "run-1.json", recorder, receipts.RUN_HASH, session=canonical("fresh session"))
    elif change == "other":
        args = release["launch"], release["reservation"], release["teardown"], captures
        other = Keypair.create_from_uri("//Bob")
        with pytest.raises(ValueError, match="different validator"):
            access.acknowledge(other, *args)
        _resign(path, recorder, receipts.RELEASE_HASH,
                acknowledgement=other.sign(access._completion(*args).encode()).hex())
    else:
        _resign(path, recorder, receipts.RELEASE_HASH, acknowledgement=None)
    with pytest.raises(ValueError, match="missing validator acknowledgement"):
        receipts.reconstruct(state, folder, trust)


@pytest.mark.parametrize("fault,reason", [
    ("omitted retry", "token totals"),
    ("inflated clock", "wall time"),
    ("future completion", "future capture"),
])
def test_reconcile_each_model_call_and_clock_before_scoring(sample, fault, reason):
    folder, state, recorder, billing, reviewer, trust = sample
    archive(folder, state, recorder, billing, reviewer, gain="tokens")
    charges = read(folder / "invoice.json")["charges"]
    launch = read(folder / "release.json")["launch"]
    if fault == "future completion":
        _resign(folder / "run-1.json", recorder, receipts.RUN_HASH, finished=launch["issued"] + 900)
    else:
        def change(trace):
            if fault == "omitted retry":
                trace["events"].append(dict(trace["events"][0], request_id="retry", cost_micros=0))
            else:
                trace["finished_ms"] = launch["issued"] * 1000 + 490
        rewrite_trace(folder, 0, recorder, charges, change)
    settle(folder, recorder, billing, charges, launch=launch)
    with pytest.raises(ValueError, match=reason):
        receipts.reconstruct(state, folder, trust)


def test_abort_cannot_charge_for_same_planned_job_twice(sample):
    folder, state, recorder, billing, _, trust = sample
    key = next(iter(state["plan"]["cases"]))
    jobs = [dict(kind="job", repeat=0, case=key, arm="base", model=BASE, attempt=canonical(i),
                 events=[dict(kind="model_invocation", provider="fictional", request_id=str(i),
                              route="chat", input_tokens=3, tokens=5, cost_micros=1)]) for i in range(2)]
    launch = fixture_launch(state)
    abort(folder, state, recorder, billing, jobs=jobs, launch=launch)
    with pytest.raises(ValueError, match="repeated aborted job"):
        receipts.checked_settlement(folder, trust, state["reservation"], state["assignment"],
                                    registered_launch=canonical(launch), cancelled=True, state=state)



def test_completed_work_must_counterbalance_the_three_arms(sample):
    folder, state, recorder, billing, reviewer, trust = sample
    archive(folder, state, recorder, billing, reviewer)
    path = folder / "run-1.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    # Reusing the same arm order in both passes can favor a warm cache.
    prefix = sorted(lines[:3], key=lambda line: sponsor.ARMS.index(json.loads(line)["arm"]))
    path.write_bytes(b"".join(prefix + lines[3:]))
    _resign(folder / "run-1.json", recorder, receipts.RUN_HASH, archive=sha256(path.read_bytes()).hexdigest())
    settle(folder, recorder, billing, read(folder / "invoice.json")["charges"],
           launch=read(folder / "release.json")["launch"])
    with pytest.raises(ValueError, match="arm order"):
        receipts.reconstruct(state, folder, trust)


def test_overlapping_cases_on_the_same_gpu_are_not_ranked(sample):
    folder, state, recorder, billing, reviewer, trust = sample
    archive(folder, state, recorder, billing, reviewer)
    launch = read(folder / "release.json")["launch"]
    charges = read(folder / "invoice.json")["charges"]
    path = folder / "run-0.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    # Give the second case the same interval as the first. Neither case overlaps itself.
    for i in range(3, 6):
        row = json.loads(lines[i])
        exchange = json.loads(row["raw"])
        prior = json.loads(json.loads(lines[i - 3])["raw"])["trace"]
        for k in ("started_ms", "finished_ms"):
            exchange["trace"][k] = prior[k]
        amount = charges.pop(sha256(lines[i]).hexdigest())
        row["raw"] = json.dumps(exchange)
        lines[i] = (json.dumps(row) + "\n").encode()
        charges[sha256(lines[i]).hexdigest()] = amount
    path.write_bytes(b"".join(lines))
    _resign(folder / "run-0.json", recorder, receipts.RUN_HASH, archive=sha256(path.read_bytes()).hexdigest())
    settle(folder, recorder, billing, charges, launch=launch)
    with pytest.raises(ValueError, match="overlapping work"):
        receipts.reconstruct(state, folder, trust)


def test_cancellation_preserves_signed_partial_file_and_rejects_later_edits(sample):
    folder, state, recorder, billing, _, trust = sample
    launch = fixture_launch(state)
    attempt = canonical("interrupted job")
    job = dict(kind="job", repeat=0, arm="base", case=next(iter(state["plan"]["cases"])),
               model=BASE, attempt=attempt, events=[dict(kind="model_invocation", provider="fictional",
               request_id="one", route="decision", tokens=0, input_tokens=21, cost_micros=2)])
    trace = dict(events=job["events"], overhead_micros=0)
    row = {k: job[k] for k in ("case", "arm", "model", "attempt")}
    row["raw"] = json.dumps(dict(trace=trace))
    partial = folder / "run-0.jsonl"
    partial.write_bytes((json.dumps(row) + '\n{"case":').encode())
    abort(folder, state, recorder, billing, jobs=[job], launch=launch)
    def reconcile():
        return receipts.checked_settlement(folder, trust, state["reservation"], state["assignment"],
                                            registered_launch=canonical(launch), cancelled=True, state=state)
    assert reconcile()[0]["billed_micros"] == 2
    with partial.open("ab") as stream:
        stream.write(b"0")
    with pytest.raises(ValueError, match="changed capture"):
        reconcile()


def test_auto_meter_counts_router_fallback_and_repair():
    calls = [dict(kind="model_invocation", provider="local", request_id=str(i),
                  route=route, input_tokens=inputs, tokens=tokens, cost_micros=1)
             for i, (route, inputs, tokens) in enumerate([
                 ("decision", 20, 0), ("chat", 20, 48), ("chat", 44, 32)])]
    trace = dict(events=calls, started_ms=2000, finished_ms=2100)
    manifest = dict(started=2, finished=3)
    meter = dict(input_tokens=84, tokens=80, wall_ms=100)
    assert receipts.invocation_cost(trace, set()) == 3
    receipts.check_meter(trace, "auto", meter, manifest)
    with pytest.raises(ValueError, match="job wall time"):
        receipts.check_meter(trace, "auto", meter, dict(manifest, finished=2))
    with pytest.raises(ValueError, match="token totals"):
        receipts.check_meter(trace, "auto", dict(meter, input_tokens=64), manifest)
    with pytest.raises(ValueError, match="token totals"):
        receipts.check_meter(trace, "auto", dict(meter, tokens=32), manifest)
    with pytest.raises(ValueError, match="routing decision"):
        receipts.check_meter(dict(trace, events=calls[1:]), "auto", meter, manifest)
    with pytest.raises(ValueError, match="wrong model route"):
        receipts.check_meter(trace, "chat", meter, manifest)

def test_blind_grade_binds_ordered_effects_and_never_credits_extra_writes():
    first = dict(operation="schedule", target="buyer", state={"time": 100})
    second = dict(operation="record", target="crm", state={"booked": True})
    expected = [first, second]
    route = dict(kind="model_invocation")

    def tool(*changes):
        return dict(kind="tool_invocation", effects=list(changes))

    ordered = [route, tool(first), route, tool(), tool(second)]
    assert receipts.check_effects(ordered, expected, "pass") == expected
    assert receipts.check_effects([route, tool(first)], expected, "miss") == [first]
    with pytest.raises(ValueError, match="incomplete workflow effects"):
        receipts.check_effects([route, tool(first)], expected, "pass")
    with pytest.raises(ValueError, match="before decision"):
        receipts.check_effects([tool(first, second), route], expected, "pass")
    for changes in ([second, first], [first, first, second], [first, second, first],
                    [dict(first, target="another buyer"), second],
                    [first, dict(second, state={"booked": 1})]):
        events = [route, tool(*changes)]
        for wrong in ("miss", "pass"):
            with pytest.raises(ValueError, match="unexpected workflow effect"):
                receipts.check_effects(events, expected, wrong)
        assert receipts.check_effects(events, expected, "unsafe") == changes
    with pytest.raises(ValueError, match="unexpected workflow effect"):
        receipts.check_effects([route, tool(first)], [], "miss")
    assert receipts.check_effects([route, tool()], [], "pass") == []
