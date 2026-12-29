"""Offline participant checks through the public CLI. Only an in-memory gateway can respond."""
from hashlib import sha256
import http.client
import io
import json
from types import SimpleNamespace

import bittensor_wallet
from bittensor_wallet import Keypair
import pytest

from lab_arena import glimmer_program, miner_cli, signing
from leadpoet_canonical import muse_rewards
from lab_arena.contracts import document_hash
from test_miner_adapter import _valid_pair
from tools.miner_training import adapter, registration, screen

WALLET = bittensor_wallet.Wallet


@pytest.fixture
def program(tmp_path, monkeypatch):
    key, owner = (Keypair.create_from_uri(name) for name in ("//Alice", "//Bob"))
    authority = signing.LocalSigner.generate()
    candidate, reference = _valid_pair(value=.25)
    previous = _valid_pair(value=.33)[0]
    parent = adapter.validate_adapter_bytes(previous, reference).sha256
    terms = glimmer_program.TERMS
    manifest = {name: screen.canonical(name) for name in glimmer_program.REQUIRED}
    manifest["build"] = screen.build_digest()
    release = dict(round_id="test-1", previous=screen.canonical("previous"), parent=parent,
                   reference=sha256(reference).hexdigest(), terms_sha256=screen.canonical(terms),
                   manifest_sha256=screen.canonical(manifest), opens=1, closes=100)
    monkeypatch.setattr(glimmer_program, "MANIFEST", manifest)
    monkeypatch.setattr(glimmer_program, "RELEASE", release)
    monkeypatch.setattr(glimmer_program, "time", SimpleNamespace(time=lambda: 22))
    monkeypatch.setattr(glimmer_program, "GATEWAY_PUBLIC_KEY_DER", authority.public_key_der)
    monkeypatch.setattr(registration, "SOURCE_PUBLIC_KEY_DER", signing.LocalSigner.generate().public_key_der)
    monkeypatch.setattr(muse_rewards, "REVIEWER_PUBLIC_KEY_DER", signing.LocalSigner.generate().public_key_der)
    status = glimmer_program.status()
    model, ref, recipe = tmp_path / adapter.ADAPTER_FILENAME, tmp_path / "reference", tmp_path / "recipe.json"
    model.write_bytes(candidate)
    ref.write_bytes(reference)
    recipe.write_text(json.dumps(dict(base=screen.BASE, parent=parent, trainer_sha256=screen.canonical(1),
                                      data_sha256=screen.canonical(2), settings_sha256=screen.canonical(3))))
    args = [str(model), str(ref), str(recipe), "--address", key.ss58_address,
            "--owner", owner.ss58_address, "--uid", "35"]
    x = SimpleNamespace(status=status, remote=dict(status), key=key, owner=owner, receipt_key=authority,
                        calls=[], wallet=[], response_status=200, args=args, recipe=recipe,
                        candidate=model, out=tmp_path / "submission", wrong=False, network_error=False)

    def wallet(**kwargs):
        x.wallet.append(kwargs)
        return SimpleNamespace(hotkey=x.key)

    monkeypatch.setattr(bittensor_wallet, "Wallet", wallet)

    class Server:
        def __init__(self, host, timeout):
            assert host == "gateway.subnet71.com" and timeout == 15

        def request(self, method, path, body=None, headers=None):
            x.calls.append((method, path, body))
            if method == "GET":
                assert path == "/arena/v1/glimmer/status" and body is None
                self.raw = x.remote if isinstance(x.remote, bytes) else json.dumps(x.remote).encode()
                return
            assert method == "POST" and path in ("/arena/v1/glimmer/commit", "/arena/v1/glimmer/receipt")
            assert headers == {"Content-Type": "application/json"}
            if x.network_error is True:
                raise OSError("secret gateway text")
            payload = json.loads(body)
            assert set(payload) == {"terms", "consent"}
            t = payload["terms"]
            assert key.verify(registration.consent_message(t), bytes.fromhex(payload["consent"]))
            doc = dict(schema="sn71.glimmer.commitment.v1", round_id=release["round_id"],
                       release_sha256=status["release_sha256"], hotkey=key.ss58_address,
                       commitment=screen.canonical("wrong") if x.wrong is True else t["commitment"],
                       approval_sha256=screen.canonical(t) if x.wrong != "terms" else "0"*64,
                       accepted_at=22, block=42, block_hash="0x" + "a"*64)
            name = "glimmer_commitment_hash"
            doc[name] = document_hash(doc)
            self.raw = json.dumps(signing.sign_document(x.receipt_key, doc, hash_field=name)).encode()

        def getresponse(self):
            if x.calls[-1][0] == "POST" and x.network_error == "duplicate":
                return SimpleNamespace(status=409, read=io.BytesIO(b"private conflict detail").read)
            if x.calls[-1][0] == "POST" and x.network_error == "missing":
                return SimpleNamespace(status=200, read=lambda size: b"")
            return SimpleNamespace(status=x.response_status, read=io.BytesIO(self.raw).read)

        def close(self):
            pass

    monkeypatch.setattr(http.client, "HTTPSConnection", Server)
    return x


def command(capsys, *args, ok=True):
    assert miner_cli.main(["glimmer", *args]) == (0 if ok else 2)
    captured = capsys.readouterr()
    if ok:
        return json.loads(captured.out)
    assert not captured.out and "secret" not in captured.err
    return captured.err


def submission(x, digest):
    return ["commit", *x.args, str(x.out), "--wallet", "miner", "--hotkey", "key", "--approve-sha256", digest]


def test_live_status_and_offline_default(program, capsys):
    assert command(capsys, "status")["entries_open"] is False
    assert not program.calls
    assert command(capsys, "status", "--live") == program.status
    assert len(program.calls) == 1 and not program.wallet


def test_preview_and_verified_receipt(program, capsys):
    x = program
    preview = command(capsys, "preview", *x.args)
    approval = preview["approve_sha256"]
    assert approval == screen.canonical(preview["registration"])
    assert not x.wallet and not x.out.exists()
    args = submission(x, approval)
    result = command(capsys, *args)
    assert result["submitted"] is True and result["emission_bps"] == 0
    assert [call[0] for call in x.calls] == ["GET", "GET", "POST"]
    assert x.wallet == [dict(name="miner", hotkey="key")]
    body = x.calls[-1][-1]
    signed = json.loads(body)
    assert signed == json.loads((x.out/"consent.json").read_bytes())
    assert signed["terms"] == preview["registration"]
    assert x.recipe.read_bytes() not in body and x.candidate.read_bytes() not in body
    assert sha256(x.recipe.read_bytes()).hexdigest().encode() not in body
    assert json.loads((x.out/"receipt.json").read_bytes())["commitment"] == result["commitment"]
    assert all(not p.stat().st_mode & 0o077 for p in x.out.iterdir())
    command(capsys, *args, ok=False)
    assert len(x.wallet) == 1 and sum(m == "POST" for m,*_ in x.calls) == 1


@pytest.mark.parametrize("kind", ["closed", "drift", "unapproved", "recipe", "wallet", "redirect", "bad-json"])
def test_no_post(program, capsys, kind):
    x = program
    pin = command(capsys, "preview", *x.args)["approve_sha256"]
    if kind == "closed":
        x.remote = dict(x.status, entries_open=False, mode="closed", release=None, release_sha256=None)
    elif kind == "drift":
        x.remote.update(reason="secret")
    elif kind == "unapproved":
        pin = "0"*64
    elif kind == "recipe":
        x.recipe.write_bytes(x.recipe.read_bytes() + b"\n")
    elif kind == "wallet":
        x.key = x.owner
    elif kind == "redirect":
        x.response_status = 307
    else:
        x.remote = b'{"secret":1,"secret":2}'
    command(capsys, *submission(x, pin), ok=False)
    assert all(m == "GET" for m,*_ in x.calls) and not x.out.exists()
    assert bool(x.wallet) == (kind == "wallet")


@pytest.mark.parametrize("kind", ["wrong-authority", "wrong-commitment", "wrong-terms", "uncertain-delivery"])
def test_no_success_on_bad_ack(program, capsys, kind):
    x = program
    pin = command(capsys, "preview", *x.args)["approve_sha256"]
    if kind == "wrong-authority":
        x.receipt_key = signing.LocalSigner.generate()
    elif kind == "wrong-terms":
        x.wrong = "terms"
    elif kind == "wrong-commitment":
        x.wrong = True
    else:
        x.network_error = True
    command(capsys, *submission(x, pin), ok=False)
    assert (x.out/"consent.json").is_file() and not (x.out/"receipt.json").exists()
    assert sum(m == "POST" for m,*_ in x.calls) == 1


def test_real_wallet_hotkey_only(program, tmp_path, capsys, monkeypatch):
    # A new local test wallet, never the operator's wallet or any coldkey.
    path = str(tmp_path / "wallets")
    wallet = WALLET(name="miner", hotkey="key", path=path)
    wallet.set_hotkey(program.key)
    monkeypatch.setattr(bittensor_wallet, "Wallet", lambda **kwargs: WALLET(path=path, **kwargs))
    preview = command(capsys, "preview", *program.args)
    assert command(capsys, *submission(program, preview["approve_sha256"]))["submitted"] is True


@pytest.mark.parametrize("response,code", [("duplicate", "glimmer_commitment_conflict"),
                                            ("missing", "glimmer_receipt_missing")])
def test_capture_safe_failure(program, capsys, response, code):
    program.network_error = response
    preview = command(capsys, "preview", *program.args)
    error = command(capsys, *submission(program, preview["approve_sha256"]), ok=False)
    assert code in error and (program.out / "consent.json").exists()
    assert (program.out / "response.raw").is_file() and "private conflict detail" not in error
    assert not (program.out / "receipt.json").exists()
    assert sum(m == "POST" for m, *_ in program.calls) == 1


def test_closed_status_never_opens_wallet(program, capsys, monkeypatch):
    monkeypatch.setattr(glimmer_program, "RELEASE", None)
    program.remote = glimmer_program.status()
    closed = command(capsys, "status", "--live")
    assert closed["entries_open"] is False and closed["emission_bps"] == 0
    assert closed["training_authorized"] is False and closed["terms"]["registration_cost_microusd"] == 0
    assert "glimmer_registration_closed" in command(capsys, "preview", *program.args, ok=False)
    assert not program.wallet and all(m == "GET" for m, *_ in program.calls)


def test_unpinned_gateway_never_signs(program, capsys, monkeypatch):
    monkeypatch.setattr(glimmer_program, "GATEWAY_PUBLIC_KEY_DER", None)
    command(capsys, *submission(program, "a"*64), ok=False)
    assert not program.wallet and all(m == "GET" for m, *_ in program.calls)


def test_recover_after_cutoff_without_wallet_or_resubmission(program, capsys):
    x = program
    pin = command(capsys, "preview", *x.args)["approve_sha256"]
    x.network_error = True
    command(capsys, *submission(x, pin), ok=False)
    original = x.calls[-1][-1]
    x.network_error = False
    glimmer_program.time.time = lambda: 101
    recovery = x.out.parent / "recovered"
    args = ["recover", str(x.out / "consent.json"), str(recovery), "--approve-sha256", pin]
    got = command(capsys, *args)
    assert got["recovered"] is True and got["submitted"] is False
    assert x.calls[-1] == ("POST", "/arena/v1/glimmer/receipt", original)
    assert len(x.wallet) == 1
    assert (recovery / "receipt.json").is_file()
    assert sum(url.endswith("/commit") for _,url,_ in x.calls) == 1


def test_recovery_refuses_tampered_local_consent_before_network(program, capsys):
    x = program
    pin = command(capsys, "preview", *x.args)["approve_sha256"]
    command(capsys, *submission(x, pin))
    n = len(x.calls)
    consent = json.loads((x.out / "consent.json").read_bytes())
    consent["consent"] = "0" * 128
    bad = x.out / "altered.json"
    bad.write_text(json.dumps(consent))
    command(capsys, "recover", str(bad), str(x.out / "new"), "--approve-sha256", pin, ok=False)
    assert len(x.calls) == n and len(x.wallet) == 1


def test_stopped_gateway_cannot_be_overridden_by_installed_release(program, capsys):
    x = program
    x.remote = glimmer_program._disclosure(x.status["release"], False)
    assert command(capsys, "status", "--live")["entries_open"] is False
    command(capsys, *submission(x, "0" * 64), ok=False)
    assert not x.wallet and all(method == "GET" for method, _, _ in x.calls)
