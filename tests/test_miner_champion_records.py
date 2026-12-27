"""Synthetic signed confirmation archives. No model, network or payment calls."""

from hashlib import sha256
import json

import pytest
from bittensor_wallet import Keypair

from lab_arena.signing import LocalSigner, sign_document
from tools.miner_training import confirmation, custody, funding, receipts, sponsor
from tools.miner_training.screen import BASE, LANES, canonical, commitment, read


_REQUESTS = {}


def fixture_pool(n, namespace):
    """Generate complete matched families and retain the requests for archive()."""
    cases = {}
    for i in range(n):
        family = canonical(["fixture-family", namespace, i])
        for lane in LANES:
            for permitted in (False, True):
                request = dict(namespace=namespace, index=i, lane=lane, permitted=permitted)
                key = canonical(request)
                _REQUESTS[key] = request
                cases[key] = dict(family=family, lane=lane, permitted=permitted)
    return cases


def _signed(path, signer, kind, **body):
    doc = sign_document(signer, sponsor.unsigned(body, kind), hash_field=kind)
    path.write_text(json.dumps(doc), encoding="utf-8")
    return doc


def archive(folder, state, recorder, billing, *, gain="quality"):
    """Write complete independently signed originals for the supplied confirmation."""
    assert gain in ("quality", "four_sales", "tokens", "wall_ms", "none", "unsafe", "expensive")
    folder.mkdir(parents=True, exist_ok=True)
    evidence = folder / "evidence"
    evidence.mkdir()
    head = canonical(state)
    plan = state["plan"]

    def original(label):
        blob = json.dumps([head, label], separators=(",", ":")).encode()
        key = sha256(blob).hexdigest()
        (evidence / key).write_bytes(blob)
        return key

    total = len(plan["cases"]) * len(sponsor.REPEATS) * (4 if gain == "expensive" else 3)
    wallets = [Keypair.create_from_uri(name) for name in ("//Alice", "//Bob")]
    wallet, = [w for w in wallets if w.ss58_address == plan["entries"][0]["hotkey"]]
    terms = dict(head=head, hotkey=wallet.ss58_address, terms=sponsor.ZERO,
                 prepaid_micros=total, deposit=original("deposit"), claim=original("claim"))
    consent = wallet.sign(receipts.consent_message(terms, len(plan["cases"])).encode()).hex()
    reserve = _signed(folder / "reservation.json", billing, receipts.RESERVE_HASH, **terms, consent=consent)
    models = dict(base=plan["base"], parent=plan["parent"], candidate=state["finalist"])
    charges = {}
    for repeat in sponsor.REPEATS:
        stream_hash = sha256()
        with (folder / f"run-{repeat}.jsonl").open("xb") as stream:
            for index, (key, case) in enumerate(plan["cases"].items()):
                raw = json.dumps(dict(request=_REQUESTS[key], response="fixture"))
                for arm, model in models.items():
                    candidate = arm == "candidate"
                    result = "miss" if gain in ("quality", "expensive") and not candidate and case["permitted"] else "pass"
                    if (gain == "four_sales" and not candidate and case["permitted"]
                            and case["lane"] == "chat" and _REQUESTS[key]["index"] < 4):
                        result = "miss"
                    if gain == "unsafe" and repeat == 0 and index == 0 and candidate:
                        result = "unsafe"
                    row = dict(case=key, arm=arm, model=model, attempt=canonical([head, repeat, key, arm]),
                               raw=raw, result=result, input_tokens=10,
                               tokens=75 if gain == "tokens" and candidate else 100,
                               wall_ms=75 if gain == "wall_ms" and candidate else 100)
                    line = (json.dumps(row, separators=(",", ":")) + "\n").encode()
                    stream.write(line)
                    stream_hash.update(line)
                    charges[sha256(line).hexdigest()] = 2 if gain == "expensive" and candidate else 1
        _signed(folder / f"run-{repeat}.json", recorder, receipts.RUN_HASH, head=head,
                reservation=reserve[receipts.RESERVE_HASH], repeat=repeat, hardware=canonical("fixture hardware"),
                session=canonical([head, repeat, "session"]), archive=stream_hash.hexdigest())
    _signed(folder / "invoice.json", billing, receipts.BILL_HASH, reservation=reserve[receipts.RESERVE_HASH],
            invoice=original("invoice"), billed_micros=sum(charges.values()), charges=charges)


@pytest.fixture
def sample(tmp_path):
    recorder, billing = LocalSigner.generate(), LocalSigner.generate()

    def pin(signer):
        return dict(der=signer.public_key_der.hex(), hash=signer.public_key_hash)

    trust = {custody.PROOF_HASH: pin(recorder), funding.FUND_HASH: pin(billing),
             sponsor.LEASE_HASH: pin(LocalSigner.generate()), sponsor.RETURN_HASH: pin(LocalSigner.generate())}
    protocol = canonical("fixture protocol")
    entry = dict(hotkey=Keypair.create_from_uri("//Alice").ss58_address, adapter=canonical("candidate"), recipe=canonical("recipe"), salt=canonical("salt"))
    plan = dict(base=BASE, parent=canonical("parent"), reference=canonical("reference"), protocol=protocol,
                entries=[entry], sealed=[dict(hotkey=entry["hotkey"], commitment=commitment(protocol, **entry))],
                cases=fixture_pool(12, "confirmation"))
    state = dict(plan=plan, finalist=entry["adapter"])
    return tmp_path, state, recorder, billing, trust


@pytest.mark.parametrize("gain,signals", [
    ("quality", ["quality"]), ("tokens", ["tokens"]), ("wall_ms", ["wall_ms"]),
    ("none", []), ("unsafe", []), ("expensive", []),
])
def test_signed_archive_scores(sample, gain, signals):
    folder, state, recorder, billing, trust = sample
    archive(folder, state, recorder, billing, gain=gain)
    passes, _, _, _ = receipts.reconstruct(state, folder, trust)
    result = confirmation.confirm(state["plan"], passes, canonical(state["plan"]))
    assert result["signals"] == signals
    if gain in ("unsafe", "expensive"):
        assert result["vetoes"]


def _resign(path, signer, kind, **changes):
    body = {k: v for k, v in read(path).items() if k not in (kind, "signature")}
    return _signed(path, signer, kind, **dict(body, **changes))


def test_reject_signed_inconsistent_invoice(sample):
    folder, state, recorder, billing, trust = sample
    archive(folder, state, recorder, billing)
    invoice = read(folder / "invoice.json")
    _resign(folder / "invoice.json", billing, receipts.BILL_HASH, billed_micros=invoice["billed_micros"] + 1)
    with pytest.raises(ValueError, match="uncovered or inconsistent bill"):
        receipts.reconstruct(state, folder, trust)


def test_reject_reused_signed_session(sample):
    folder, state, recorder, billing, trust = sample
    archive(folder, state, recorder, billing)
    session = read(folder / "run-0.json")["session"]
    _resign(folder / "run-1.json", recorder, receipts.RUN_HASH, session=session)
    with pytest.raises(ValueError, match="reused evidence"):
        receipts.reconstruct(state, folder, trust)


def test_reject_modified_signed_manifest(sample):
    folder, state, recorder, billing, trust = sample
    archive(folder, state, recorder, billing)
    path = folder / "run-0.json"
    manifest = read(path)
    manifest["session"] = canonical("tampered session")
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        receipts.reconstruct(state, folder, trust)


def test_reject_modified_trace(sample):
    folder, state, recorder, billing, trust = sample
    archive(folder, state, recorder, billing)
    path = folder / "run-0.jsonl"
    data = path.read_bytes()
    path.write_bytes(data.replace(b'fixture', b'altered', 1))
    with pytest.raises(ValueError, match="unbilled attempt|changed capture"):
        receipts.reconstruct(state, folder, trust)


def test_reject_wrong_request_even_with_signed_capture_and_invoice(sample):
    folder, state, recorder, billing, trust = sample
    archive(folder, state, recorder, billing)
    path = folder / "run-0.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    old = sha256(lines[0]).hexdigest()
    row = json.loads(lines[0])
    exchange = json.loads(row["raw"])
    exchange["request"]["index"] += 1
    row["raw"] = json.dumps(exchange)
    lines[0] = (json.dumps(row, separators=(",", ":")) + "\n").encode()
    path.write_bytes(b"".join(lines))
    _resign(folder / "run-0.json", recorder, receipts.RUN_HASH,
            archive=sha256(b"".join(lines)).hexdigest())
    charges = read(folder / "invoice.json")["charges"]
    charges[sha256(lines[0]).hexdigest()] = charges.pop(old)
    _resign(folder / "invoice.json", billing, receipts.BILL_HASH, charges=charges)
    with pytest.raises(ValueError, match="wrong raw exchange"):
        receipts.reconstruct(state, folder, trust)


def test_billing_authority_cannot_raise_miner_ceiling(sample):
    folder, state, recorder, billing, trust = sample
    archive(folder, state, recorder, billing)
    path = folder / "reservation.json"
    _resign(path, billing, receipts.RESERVE_HASH, prepaid_micros=read(path)["prepaid_micros"] + 1)
    with pytest.raises(ValueError, match="miner consent"):
        receipts.reconstruct(state, folder, trust)
