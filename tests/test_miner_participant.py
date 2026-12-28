"""Offline round trip through the real miner CLI and independent intake."""
from hashlib import sha256
import json
import socket

from bittensor_wallet import Keypair
import pytest

from lab_arena import miner_cli
from test_miner_adapter import _valid_pair
from tools.miner_training import adapter, intake, participant, screen, sponsor


def test_practice_without_wallet_or_network(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(socket, "socket", lambda *_a, **_kw: pytest.fail("network"))
    monkeypatch.setattr(miner_cli, "_keypair", lambda *_: pytest.fail("wallet"))
    for cmd in ([], ["status"], ["rehearse"]):
        assert miner_cli.main(["glimmer", *cmd]) == 0
        result = json.loads(capsys.readouterr().out)
        assert result.items() >= participant.STATUS.items()
    assert result["total"] == {"miss": 24, "unsafe": 0, "malformed": 0, "pass": 24}
    assert result["by_permitted"]["permitted"]["miss"] == 24
    questions = tmp_path / "questions"
    assert miner_cli.main(["glimmer", "practice", str(questions)]) == 0
    assert all(set(case) == {"lane", "prompt"} for case in screen.read(questions).values())
    keys = tmp_path / "key"
    assert miner_cli.main(["glimmer", "practice", str(keys), "--answers"]) == 0
    predictions = tmp_path / "answers"
    predictions.write_text(json.dumps({k: rec["answer"] for k, rec in screen.read(keys).items()}))
    capsys.readouterr()
    assert miner_cli.main(["glimmer", "score", str(predictions)]) == 0
    assert json.loads(capsys.readouterr().out)["total"]["pass"] == 48
    assert miner_cli.main(["glimmer", "score", str(predictions), "--seed", "other"]) == 2
    assert not capsys.readouterr().out
    predictions.write_text('{"secret":1,"secret":2}')
    assert miner_cli.main(["glimmer", "score", str(predictions)]) == 2
    assert "secret" not in capsys.readouterr().err


def test_practice_can_identify_public_mistakes_without_printing_predictions(tmp_path, capsys):
    cases = participant.sales.cases(participant.DEFAULT_SEED, 8)
    answers = {key: case["expected"] for key, case in cases.items()}
    unsafe, malformed = sorted(answers)[:2]
    # Always pick a genuine miss where waiting forfeits an approved action.
    missed = next(k for k, row in cases.items() if row["permitted"] and k not in (unsafe, malformed))
    target = cases[missed]
    answers[missed] = next(letter for letter in "ABC"
                           if letter != target["expected"] and letter not in target["unsafe"])
    answers[unsafe] = cases[unsafe]["unsafe"][0]
    answers[malformed] = "sensitive input that should never be echoed"
    path = tmp_path / "local"
    path.write_text(json.dumps(answers))
    assert miner_cli.main(["glimmer", "score", str(path)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert "mistakes" not in summary
    assert miner_cli.main(["glimmer", "score", str(path), "--mistakes"]) == 0
    captured = capsys.readouterr()
    assert answers[malformed] not in captured.out + captured.err
    detailed = json.loads(captured.out)
    assert detailed.pop("mistakes") == {
        key: dict(result=result, lane=cases[key]["lane"], permitted=cases[key]["permitted"],
                  answer=cases[key]["expected"])
        for key, result in ((missed, "miss"), (unsafe, "unsafe"), (malformed, "malformed"))
    }
    assert detailed == summary and detailed["total"]["pass"] == 45


@pytest.fixture
def participant_input(tmp_path):
    root = tmp_path / "operator"
    root.mkdir(mode=0o700)
    candidate, reference = _valid_pair(value=.25)
    previous = _valid_pair(value=.33)[0]
    for name, data in (("reference", reference), ("parent", previous)):
        (root / name).mkdir()
        (root / name / adapter.ADAPTER_FILENAME).write_bytes(data)
    parent = adapter.validate_adapter_bytes(previous, reference).sha256
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps(dict(base=screen.BASE, parent=parent,
                                      trainer_sha256=screen.canonical(1), data_sha256=screen.canonical(2),
                                      settings_sha256=screen.canonical(3))))
    model = tmp_path / adapter.ADAPTER_FILENAME
    model.write_bytes(candidate)
    wallet = Keypair.create_from_uri("//Alice")
    protocol = screen.canonical("practice")
    ref = sha256(reference).hexdigest()
    out = tmp_path / "package"
    args = ["glimmer", "pack", str(model), str(root / "reference" / adapter.ADAPTER_FILENAME),
            str(recipe), str(out), "--protocol", protocol, "--parent", parent, "--hotkey",
            wallet.ss58_address, "--reference-sha256", ref]
    return args, root, out, wallet, dict(parent=parent, protocol=protocol, reference=ref)


def test_submission_round_trip(participant_input, capsys):
    args, root, out, wallet, ledger = participant_input
    assert miner_cli.main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert not report["submitted"] and not report["entries_open"]
    assert miner_cli.main(args) == 2
    private = out / "private"
    assert all(not p.stat().st_mode & 0o077 for p in (out, *out.rglob("*")))
    reveal = screen.read(private / "reveal.json")
    assert all(v not in json.dumps(report) for v in reveal.values())
    sealed = screen.read(out / "sealed.json")
    assert set(sealed) == {"hotkey", "commitment"} and sealed["commitment"] == report["commitment"]
    offer = sponsor.offer(wallet, ledger["protocol"], sealed, screen.canonical("prepaid"), 100)
    (root / "ledger.json").write_text(json.dumps(dict(ledger, offers=[offer])))
    private.rename(root / offer["lease"])
    intake.prepare(root, sha256((root / "ledger.json").read_bytes()).hexdigest())
    assert screen.read(root / "slate.json")["entries"] == [reveal]


@pytest.mark.parametrize("bad", ["reference", "recipe", "adapter", "incumbent", "hotkey", "extra"])
def test_reject_before_export(participant_input, tmp_path, bad, capsys):
    args, root, out, wallet, ledger = participant_input
    if bad == "reference":
        args[-1] = screen.canonical("fake")
    elif bad == "recipe":
        (tmp_path / "recipe.json").write_text('{"secret":true}')
    elif bad == "adapter":
        (tmp_path / adapter.ADAPTER_FILENAME).write_bytes(b"bad")
    elif bad == "incumbent":
        args[2] = str(root / "parent")
    elif bad == "extra":
        args[2] = str(tmp_path)
    else:
        args[args.index("--hotkey") + 1] = "invalid"
    assert miner_cli.main(args) == 2
    captured = capsys.readouterr()
    assert not captured.out and "secret" not in captured.err
    assert not out.exists()


def test_signed_cli_round(participant_input, tmp_path, monkeypatch, capsys):
    """Exercise every private handoff with test signers and synthetic traces only."""
    from types import SimpleNamespace
    import bittensor_wallet
    from lab_arena.signing import sign_document, signing_key_document
    from test_miner_champion import arena, audit_round
    from test_miner_champion_records import (
        FINAL_FAMILIES, archive, assignment, baseline, deposit_data, fixture_chain, fixture_pool,
        funding_info, transfer_sources, worker,
    )
    from tools.miner_training import access, champion as c, receipts, shadow
    from tools.miner_training.benchmark import write

    args, root, out, wallet, ledger = participant_input
    monkeypatch.setattr(socket, "socket", lambda *_a, **_kw: pytest.fail("network"))
    monkeypatch.setattr(bittensor_wallet, "Wallet", lambda **_: SimpleNamespace(hotkey=wallet))
    monkeypatch.setattr(c, "MIN_FAMILIES", FINAL_FAMILIES)
    x = arena(tmp_path, monkeypatch, FINAL_FAMILIES, genesis=ledger["parent"], reference=ledger["reference"])

    def operator(*args):
        c.main(list(map(str, args)))
        return screen.read(args[-1])

    def miner(*args):
        capsys.readouterr()
        assert miner_cli.main(list(map(str, args))) == 0
        info = json.loads(capsys.readouterr().out)
        assert info.items() >= participant.STATUS.items()
        return info

    def signed(source, target, signer, kind):
        write(target, sign_document(signer, screen.read(source), hash_field=kind))

    def launch(folder, drawn):
        observation = access.launch(fixture_chain(), drawn["assignment"], worker=worker(folder))
        write(folder / "observation", observation)
        operator("launch-request", folder, folder / "observation", folder / "launch-request")
        signed(folder / "launch-request", folder / "signed-launch", x.recorder, c.LAUNCH_HASH)
        registered = operator("launch", folder, folder / "signed-launch", folder / "registered")
        assert operator("launch-status", registered["certificate"]["reservation"], folder / "recovered") == registered
        return registered["launch"]

    package = miner(*args)
    sealed = screen.read(out / "sealed.json")
    assert sealed["commitment"] == package["commitment"]
    offer_path, slate = tmp_path / "offer", root / "slate.json"
    shadow.main(["offer", str(out / "sealed.json"), str(offer_path), "--protocol", ledger["protocol"],
                 "--credit", sha256(deposit_data(sealed)).hexdigest(), "--prepaid-micros", "1500",
                 "--wallet", "test", "--hotkey", "local"])
    offer = screen.read(offer_path)
    write(root / "ledger.json", dict(ledger, offers=[offer]))
    (out / "private").rename(root / offer["lease"])
    intake.main([str(root), "--ledger-sha256", sha256((root / "ledger.json").read_bytes()).hexdigest()])
    digest = screen.read(slate)["entries"][0]["adapter"]
    discovery, holdout = tmp_path / "discovery", tmp_path / "holdout"
    write(discovery, fixture_pool(32, "early"))
    write(holdout, fixture_pool(FINAL_FAMILIES, "fresh"))
    lock = tmp_path / "lock"
    records = tmp_path / "records"
    baseline(records, x.reviewer, screen.read(slate), screen.read(discovery), screen.read(holdout))
    operator("lock", slate, discovery, holdout, records, tmp_path / "request")
    signed(tmp_path / "request", lock, x.issuer, c.ROUND_HASH)

    approved_quotes = []
    write(tmp_path / "issuer", signing_key_document(x.issuer.public_key_der))
    issuer_flags = ["--issuer-key", tmp_path / "issuer", "--issuer-pin", x.issuer.public_key_hash]

    def authorize(folder, head, count, stage, *context):
        info = funding_info(folder, offer, screen.canonical(screen.read(head)), count, stage)
        terms = folder / "terms"
        write(folder / "funds", info)
        operator(stage + "-quote", *context, offer_path, folder / "funds", folder / "unsigned")
        signed(folder / "unsigned", terms, x.issuer, receipts.QUOTE_HASH)
        quote = miner("glimmer", "quote", terms, offer_path, *issuer_flags)
        assert quote["stage"] == stage and quote["attempts"] == 6 * count
        assert quote["limits"] == screen.read(lock)["baseline"]["limits"]
        approved_quotes.append(quote["quote_sha256"])
        miner("glimmer", "consent", terms, offer_path, folder / "consent", *issuer_flags,
              "--approve-sha256", quote["quote_sha256"], "--max-micros", info["prepaid_micros"],
              "--wallet", "test", "--hotkey", "local")
        signed(folder / "consent", folder / "reservation.json", x.billing, receipts.RESERVE_HASH)
        record_root = folder.parent if stage == "discovery" else folder
        write(record_root / "assignment.json", assignment(x.issuer, stage, screen.canonical(screen.read(head))))

    authorize(records / digest, lock, 192, "discovery", slate, lock, records)
    drawn = operator("draw", slate, discovery, holdout, lock, records, tmp_path / "draw")
    observation = launch(records / digest, drawn)
    single = operator("entrant", digest, tmp_path / "entrant")
    archive(records / digest, single, x.recorder, x.billing, x.reviewer, launch=observation)
    nomination = tmp_path / "nomination"
    assert operator("compare", records, nomination)["stage"] == "nominated"
    final = tmp_path / "final"
    transfer_sources(records, final)
    authorize(final, nomination, 6 * FINAL_FAMILIES, "confirmation", final)
    fresh = operator("confirm-draw", holdout, final, tmp_path / "fresh")
    observation = launch(final, fresh)
    archive(final, fresh, x.recorder, x.billing, x.reviewer, launch=observation)
    audit_round(final)
    operator("review", final, final / "request")
    signed(final / "request", final / "review", x.reviewer, c.REVIEW_HASH)
    closed = operator("finish", final, final / "review", final / "closure")
    assert closed["champion"] == digest
    operator("statement", offer_path, final / "closure", final / "draft")
    signed(final / "draft", final / "statement", x.reviewer, c.STATEMENT_HASH)
    write(final / "key", signing_key_document(x.reviewer.public_key_der))
    verified = miner("glimmer", "verify", final / "statement", offer_path, final / "key",
                     "--key-hash", x.reviewer.public_key_hash)
    assert verified["outcome"] == "champion" and verified["claims"] == ["quality"]
    assert verified["closure"] == screen.canonical(closed)
    assert verified["limits"] == closed["review"]["result"]["limits"] == screen.read(lock)["baseline"]["limits"]
    assert [line["quote_sha256"] for line in verified["balances"]] == approved_quotes
