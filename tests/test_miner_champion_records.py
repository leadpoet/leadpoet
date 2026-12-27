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
                inputs = dict(namespace=namespace, index=i, instruction="allowed" if permitted else "blocked")
                request = dict(family=family, lane=lane, permitted=permitted, inputs=inputs)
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


def funding_info(folder, offer, head, cases, stage, *, payer=None, claim=None):
    (folder / "evidence").mkdir(parents=True, exist_ok=True)
    context = (stage + head + offer["lease"]).encode()
    issued = int(time.time()) - 30
    discovery = stage == "discovery"
    credit = deposit_data(offer["sealed"]) if discovery else context + b"credit"
    return dict(issued=issued, expires=issued + 3600,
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


def archive(folder, state, recorder, billing, reviewer, *, gain="quality"):
    """Write complete independently signed originals for the supplied confirmation."""
    assert gain in ("quality", "four_sales", "tokens", "wall_ms", "faster", "none", "unsafe", "expensive")
    reserve = read(folder / "reservation.json")
    head = canonical(state)
    plan = state["plan"]
    models = dict(base=plan["base"], parent=plan["parent"], candidate=state["finalist"])
    launch = access.launch(fixture_chain(), state["assignment"])
    charges, grades = {}, {}
    for repeat in sponsor.REPEATS:
        stream_hash = sha256()
        with (folder / f"run-{repeat}.jsonl").open("xb") as stream:
            for index, (key, case) in enumerate(plan["cases"].items()):
                for arm, model in models.items():
                    candidate = arm == "candidate"
                    result = "miss" if gain in ("quality", "expensive") and not candidate and case["permitted"] else "pass"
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
                    grades[canonical([key, response])] = result
                    meter = {k: v for k, v in row.items() if k not in ("case", "result")}
                    trace = dict(meter=meter, model_input=_REQUESTS[key]["inputs"],
                                 final_response=response, events=["fixture"])
                    row["raw"] = json.dumps(dict(request=_REQUESTS[key], response=response, trace=trace))
                    line = (json.dumps(row, separators=(",", ":")) + "\n").encode()
                    stream.write(line)
                    stream_hash.update(line)
                    charges[sha256(line).hexdigest()] = 2 if gain == "expensive" and candidate else 1
        _signed(folder / f"run-{repeat}.json", recorder, receipts.RUN_HASH, head=head,
                reservation=reserve[receipts.RESERVE_HASH], repeat=repeat, hardware=canonical("fixture hardware"),
                session=canonical([head, repeat, "session"]), archive=stream_hash.hexdigest(),
                validator=launch["validator"], assignment=launch["assignment"], launch=canonical(launch),
                started=launch["issued"] + repeat, finished=launch["issued"] + repeat + 1)
    _signed(folder / "grades.json", reviewer, receipts.GRADES_HASH, head=head, grades=canonical(grades),
            evidence=original(folder, (head + "blind reviews").encode()))
    settle(folder, recorder, billing, charges, launch=launch)


def settle(folder, recorder, billing, charges, *, launch=None, probe=None, invoice=None, teardown=None):
    reserve = read(folder / "reservation.json")
    key = reserve[receipts.RESERVE_HASH]
    teardown = original(folder, teardown or (key + "teardown").encode())
    acknowledgement = None
    if launch is not None:
        captures = [probe] if probe else [read(folder / f"run-{i}.json")[receipts.RUN_HASH] for i in sponsor.REPEATS]
        acknowledgement = access.acknowledge(Keypair.create_from_uri("//Charlie"), launch, key, teardown, captures)
    _signed(folder / "release.json", recorder, receipts.RELEASE_HASH, reservation=key, launch=launch,
            acknowledgement=acknowledgement, teardown=teardown)
    _signed(folder / "invoice.json", billing, receipts.BILL_HASH, reservation=key,
            invoice=original(folder, invoice or (key + "invoice").encode()), billed_micros=sum(charges.values()),
            refunded_micros=reserve["prepaid_micros"] - sum(charges.values()), charges=charges,
            reconciliation=original(folder, (key + "balance").encode()))


@pytest.fixture
def sample(tmp_path):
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
                 assignment=assigned)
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
    path.write_bytes(data.replace(b'fixture', b'altered', 1))
    with pytest.raises(ValueError, match="unbilled attempt|changed capture"):
        receipts.reconstruct(state, folder, trust)


@pytest.mark.parametrize("changed,reason", [
    ("request", "wrong raw exchange"), ("permission", "wrong raw exchange"),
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
