"""Replacement never revokes a working grant before server-side validation."""
import json
from types import SimpleNamespace
from uuid import UUID, uuid4

from bittensor_wallet import Keypair
import pytest
import requests

from lab_arena import collection_cli, collection_intake as intake, miner_cli
from lead_order_vault import envelope, trust
from tests.lead_order_vault.vault_test import DEPLOYMENT, OPENROUTER_KEY, MANAGEMENT_KEY, _identity

REAL_LOAD_DEPLOYMENT = trust.load_deployment


@pytest.fixture
def setup(monkeypatch):
    terms = intake.terms("live", intake.POOL_SCOPE, reward_rate_bps=15000)
    monkeypatch.setenv("OPENROUTER_API_KEY", OPENROUTER_KEY)
    monkeypatch.setenv("OPENROUTER_MANAGEMENT_KEY", MANAGEMENT_KEY)
    monkeypatch.setattr(trust, "load_deployment", lambda: DEPLOYMENT)
    monkeypatch.setattr(trust, "connect", lambda _: (_identity(), None))
    monkeypatch.setattr(trust, "on_chain", lambda *_: "owner")
    key = Keypair.create_from_uri("//AtomicTopup1458")
    return terms, key


def args(terms, *extra):
    return miner_cli.build_parser().parse_args([
        "collection-topup", "--spend-limit-usd", "50", "--accept-terms", terms["terms_sha256"], *extra,
    ])


def session(terms, grants, calls, *, status=200):
    def post(url, **kw):
        action = url.rsplit("/", 1)[-1]
        calls.append((action, kw["json"]))
        if action == "statement":
            return SimpleNamespace(status_code=200, json=lambda: {"enrollments": grants})
        assert action == "register", "no separate revocation is safe"
        rid = str(UUID(hex=kw["json"]["authorization"]["request_id"]))
        result = {"status": "enrolled", "registration_id": rid} if status == 200 else {"code": "openrouter_api_key_invalid"}
        return SimpleNamespace(status_code=status, json=lambda: result)
    return SimpleNamespace(get=lambda *a, **kw: SimpleNamespace(status_code=200, json=lambda: terms), post=post)


def grant(**extra):
    return dict(registration_id=str(uuid4()), revoked_at=None, task_scope=intake.POOL_SCOPE, priority=0, **extra)


@pytest.mark.parametrize("error", [trust.TrustError("incomplete configured pin"), ValueError("malformed JSON"), OSError("cannot read")])
def test_unreadable_or_invalid_vault_does_not_send_plaintext(setup, monkeypatch, error):
    terms, key = setup
    monkeypatch.setattr(trust, "load_deployment", lambda: (_ for _ in ()).throw(error))
    calls = []
    assert collection_cli.run(args(terms), lambda _: key, session=session(terms, [grant()], calls)) == 2
    assert calls == []


def test_only_explicitly_empty_deployment_may_use_legacy(setup, monkeypatch, tmp_path):
    terms, key = setup
    path = tmp_path / "deployment.json"
    path.write_text(json.dumps(dict.fromkeys(DEPLOYMENT, None)))
    # Validate the actual parser, independently of the CLI fixture.
    with pytest.raises(trust.VaultNotConfigured):
        REAL_LOAD_DEPLOYMENT(path)
    path.write_text(json.dumps(dict(DEPLOYMENT, app_id=None)))
    with pytest.raises(trust.TrustError) as exc:
        REAL_LOAD_DEPLOYMENT(path)
    assert not isinstance(exc.value, trust.VaultNotConfigured)
    monkeypatch.setattr(trust, "load_deployment", lambda: (_ for _ in ()).throw(trust.VaultNotConfigured("empty")))
    calls = []
    assert collection_cli.run(args(terms), lambda _: key, session=session(terms, [], calls)) == 0
    assert set(calls[-1][1]["credentials"]) == {"openrouter_api_key", "openrouter_management_key"}


def test_local_sealing_failure_never_revokes(setup, monkeypatch):
    terms, key = setup
    monkeypatch.setattr(envelope, "seal_standing_keys", lambda *a, **k: (_ for _ in ()).throw(ValueError("seal failed")))
    calls = []
    assert collection_cli.run(args(terms), lambda _: key, session=session(terms, [grant()], calls)) == 2
    assert [a for a, _ in calls] == ["statement"]


def test_invalid_replacement_key_never_uses_separate_revoke(setup):
    terms, key = setup
    calls = []
    assert collection_cli.run(args(terms), lambda _: key, session=session(terms, [grant()], calls, status=422)) == 2
    assert [a for a, _ in calls] == ["statement", "register"]


def test_unknown_register_response_does_not_repeat_or_revoke(setup, capsys):
    terms, key = setup
    calls = []
    api = session(terms, [grant()], calls)
    prior = api.post
    def post(url, **kw):
        if url.endswith('/register'):
            calls.append(('register', kw['json']))
            raise requests.ReadTimeout('ambiguous response')
        return prior(url, **kw)
    api.post = post
    assert collection_cli.run(args(terms), lambda _: key, session=api) == 2
    assert [a for a, _ in calls] == ['statement', 'register']
    warning = capsys.readouterr().err
    assert 'leadpoet collection-statement --mode live' in warning and 'before retrying' in warning


def test_multiple_active_grants_require_exact_selection_and_preserve_priority(setup):
    terms, key = setup
    a, b = grant(), grant()
    calls = []
    assert collection_cli.run(args(terms), lambda _: key, session=session(terms, [a, b], calls)) == 2
    assert [action for action, _ in calls] == ["statement"]
    calls.clear()
    assert collection_cli.run(args(terms, "--replace-registration-id", b["registration_id"]), lambda _: key,
                              session=session(terms, [a, b], calls)) == 0
    body = calls[-1][1]["authorization"]["body"]
    assert body["replaces_registration_id"] == b["registration_id"] and body["priority"] == 0
    assert a["registration_id"] not in json.dumps(calls[-1])


@pytest.mark.parametrize("selected", ["invalid", "ffffffff-ffff-4fff-8fff-ffffffffffff"])
def test_invalid_or_missing_selection_never_mutates(setup, selected):
    terms, key = setup
    calls = []
    assert collection_cli.run(args(terms, "--replace-registration-id", selected), lambda _: key,
                              session=session(terms, [grant()], calls)) == 2
    assert [a for a, _ in calls] == ["statement"]


def test_legacy_scope_is_not_selected_for_replacement(setup):
    terms, key = setup
    old = grant()
    old["task_scope"] = intake.TASK_SCOPE
    calls = []
    assert collection_cli.run(args(terms), lambda _: key, session=session(terms, [old], calls)) == 0
    assert "replaces_registration_id" not in calls[-1][1]["authorization"]["body"]


@pytest.mark.parametrize("value", [None, 1, "x", "FFFFFFFF-FFFF-4FFF-8FFF-FFFFFFFFFFFF"])
def test_replacement_signed_id_must_be_exact_uuid(value):
    body = dict(credentials_sha256="sha256:" + "a" * 64, terms_sha256=next(iter(intake.POOL_GRANT_HASHES)),
                task_scope=intake.POOL_SCOPE, spend_limit_microusd=1000000, priority=1, replaces_registration_id=value)
    with pytest.raises(intake.IntakeError):
        intake.standing_limit(body)


@pytest.mark.parametrize("wrong_id, status", [(True, "enrolled"), (False, "revoked"), (False, None)])
def test_replacement_needs_confirmation_of_the_signed_grant(setup, capsys, wrong_id, status):
    terms, key = setup
    api = session(terms, [grant()], [])
    original = api.post

    def post(url, **kwargs):
        if url.endswith("/statement"):
            return original(url, **kwargs)
        request_id = kwargs["json"]["authorization"]["request_id"]
        rid = str(uuid4()) if wrong_id else str(UUID(hex=request_id))
        return SimpleNamespace(status_code=200, json=lambda: {"status": status, "registration_id": rid})

    api.post = post
    assert collection_cli.run(args(terms), lambda _: key, session=api) == 2
    output = capsys.readouterr()
    assert not output.out and "collection-statement" in output.err


@pytest.mark.parametrize("command, stage", [
    ("topup", "statement"), ("topup", "register"), ("topup", "confirmation"),
    ("topup", "malformed"), ("register", "register"),
])
def test_interrupted_enrollment_identifies_only_a_possible_write(setup, monkeypatch, capsys, command, stage):
    terms, key = setup
    prior, calls = grant(), []
    api = session(terms, [prior], calls)

    def interrupt():
        if stage == "malformed":
            raise RecursionError("unreadable reply")
        raise KeyboardInterrupt

    def post(url, **kwargs):
        response = api.post(url, **kwargs)
        if url.endswith("/" + stage):
            interrupt()
        if stage in ("confirmation", "malformed") and url.endswith("/register"):
            response.json = interrupt
        return response

    monkeypatch.setattr(miner_cli, "_keypair", lambda _: key)
    monkeypatch.setattr(requests, "get", api.get)
    monkeypatch.setattr(requests, "post", post)
    try:
        assert miner_cli.main([
            "collection-" + command, "--spend-limit-usd", "50", "--accept-terms", terms["terms_sha256"],
        ]) == (2 if stage == "malformed" else 130)
    except KeyboardInterrupt:
        pytest.fail("the command leaked the interrupt")
    output = capsys.readouterr()
    assert not output.out and OPENROUTER_KEY not in output.err and MANAGEMENT_KEY not in output.err
    if stage == "statement":
        assert [a for a, _ in calls] == ["statement"]
        assert "unconfirmed" not in output.err
    else:
        expected = ["statement", "register"] if command == "topup" else ["register"]
        assert [a for a, _ in calls] == expected
        new_grant = str(UUID(hex=calls[-1][1]["authorization"]["request_id"]))
        assert new_grant in output.err and prior["registration_id"] not in output.err
        assert "unconfirmed" in output.err and "collection-statement --mode live" in output.err
