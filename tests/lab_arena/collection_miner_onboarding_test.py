"""Exercise the collection commands miners use without submitting real keys."""

import json
import uuid
from types import SimpleNamespace

import pytest
from bittensor_wallet import Keypair

from lab_arena import collection_cli, collection_intake as intake, contracts, miner_cli
from lab_arena.chain import wallet_signature_verifier


def register_args(scope=intake.TASK_SCOPE, extra=()):
    terms = intake.terms("pilot", scope)
    return miner_cli.build_parser().parse_args([
        "collection-register", "--mode", "pilot", "--task-scope", scope,
        "--wallet-name", "miner", "--hotkey-name", "default",
        "--daily-cap-usd", "0.30", "--accept-terms", terms["terms_sha256"], *extra,
    ])


def test_wallet_read_error_reports_how_to_select_the_wallet(capsys, tmp_path):
    assert miner_cli.main([
        "collection-statement", "--mode", "pilot", "--wallet-path", str(tmp_path),
        "--wallet-name", "miner",
    ]) == 2
    assert "--wallet-name" in capsys.readouterr().err


@pytest.mark.parametrize(("action", "extra", "scope", "label"), [
    ("register", ["--spend-limit-usd", "1"], "sales_sandbox", "sales sandbox"),
    ("terms", ["--task-scope", "sales_sandbox"], "sales_sandbox", "sales sandbox"),
    ("register", ["--spend-limit-usd", "1", "--task-scope", "live_gtm_research",
                  "--fund-provider", "deepline"], "live_gtm_research", "live research"),
])
@pytest.mark.parametrize(("status", "code", "closed"), [
    (404, "collection_inactive", True),
    (404, "private-gateway-diagnostic", False),
    (503, "collection_inactive", False),
])
def test_terms_distinguish_closed_standing_scope_from_failed_read(
    action, extra, scope, label, status, code, closed, capsys
):
    args = miner_cli.build_parser().parse_args(["collection-" + action, *extra])
    urls = []

    def terms(url, **kwargs):
        urls.append(url)
        return SimpleNamespace(status_code=status, json=lambda: {
            "code": code, "detail": "private-gateway-diagnostic",
        })

    session = SimpleNamespace(get=terms, post=lambda *a, **kw: pytest.fail("submitted a key"))
    assert collection_cli.run(args, lambda _: pytest.fail("opened the wallet"), session=session) == 2
    assert len(urls) == 1 and "terms?task_scope=" + scope in urls[0]
    output = capsys.readouterr()
    assert not output.out and "private-gateway-diagnostic" not in output.err
    assert label in output.err and ("closed" in output.err) is closed
    if not closed:
        assert "Could not verify" in output.err and f"HTTP {status}" in output.err


@pytest.mark.parametrize("command", [
    ["collection-terms", "--task-scope", intake.POOL_SCOPE],
    ["collection-register", "--spend-limit-usd", "1"],
])
@pytest.mark.parametrize("wrong", [
    {"task_scope": intake.TASK_SCOPE}, {"mode": "pilot"}, ["unexpected"],
    {"terms": "a different agreement"}, {"terms_sha256": None},
])
def test_standing_terms_cannot_report_an_offer_for_a_different_scope(command, wrong, capsys):
    reply = intake.terms("live", intake.POOL_SCOPE, reward_rate_bps=13000)
    reply = {**reply, **wrong} if isinstance(wrong, dict) else wrong
    args = miner_cli.build_parser().parse_args(command)
    session = SimpleNamespace(get=lambda *a, **kw: SimpleNamespace(status_code=200, json=lambda: reply))
    assert collection_cli.run(args, lambda _: pytest.fail("opened the wallet"), session=session) == 2
    output = capsys.readouterr()
    assert not output.out and "do not match" in output.err


@pytest.mark.parametrize(("terminal", "options", "scope"), [
    (False, [], None),
    (True, [], None),
    (True, ["--inference-model", "*"], "all eligible models (*)"),
    (True, ["--inference-model", "vendor/model-1"], "vendor/model-1"),
])
def test_standing_consent_explains_work_availability_before_signing(terminal, options, scope, monkeypatch, capsys):
    offer = intake.terms("live", intake.POOL_SCOPE, reward_rate_bps=13700)
    args = miner_cli.build_parser().parse_args(["collection-register", "--spend-limit-usd", "1.23", *options])
    session = SimpleNamespace(
        get=lambda *a, **kw: SimpleNamespace(status_code=200, json=lambda: offer),
        post=lambda *a, **kw: pytest.fail("submitted a grant"),
    )
    monkeypatch.setattr(collection_cli.sys, "stdin", SimpleNamespace(isatty=lambda: True) if terminal else None)

    def decline(prompt):
        assert terminal
        message = capsys.readouterr().err
        assert offer["terms"] in message and "$1.23" in message
        assert "1.37x actual settled generator charges for each authorized, verified complete run." in message
        assert "when each run is authorized" in message
        assert ("OpenRouter model consent" in message) is bool(scope)
        if scope:
            assert scope in message and "global" in message and "sales_sandbox" in message
            assert "cannot be increased" in message
        assert "cannot predict whether or when this key will receive work" in message
        return "no"

    monkeypatch.setattr("builtins.input", decline)
    assert collection_cli.run(args, lambda _: pytest.fail("opened the wallet"), session=session) == 2
    assert ("Enrollment cancelled" if terminal else "--accept-terms") in capsys.readouterr().err


@pytest.mark.parametrize("model", ["", "name:online", "issuer/model\nforged", "\x1b[2J", "openrouter/auto", "acme/search"])
def test_invalid_model_scope_never_reaches_consent_or_key_entry(model, monkeypatch, capsys):
    args = miner_cli.build_parser().parse_args([
        "collection-register", "--spend-limit-usd", "1", "--inference-model", model,
    ])
    offer = intake.terms("live", intake.POOL_SCOPE, reward_rate_bps=13000)
    session = SimpleNamespace(
        get=lambda *a, **kw: SimpleNamespace(status_code=200, json=lambda: offer),
        post=lambda *a, **kw: pytest.fail("posted a grant"),
    )
    monkeypatch.setattr(collection_cli.sys, "stdin", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr("builtins.input", lambda *_: pytest.fail("asked for consent"))
    monkeypatch.setattr(collection_cli, "read_masked_credential", lambda _: pytest.fail("asked for a key"))
    assert collection_cli.run(args, lambda _: pytest.fail("opened the wallet"), session=session) == 2
    output = capsys.readouterr()
    assert not output.out and "--inference-model" in output.err
    assert "forged" not in output.err and "\x1b" not in output.err


def test_replacement_reviews_the_new_grant_without_inheriting_optional_consent(monkeypatch, capsys):
    args = miner_cli.build_parser().parse_args(["collection-topup", "--spend-limit-usd", "0.000123"])
    terms = intake.terms("live", intake.POOL_SCOPE, reward_rate_bps=13000)
    session = SimpleNamespace(get=lambda *a, **kw: SimpleNamespace(status_code=200, json=lambda: terms))
    monkeypatch.setattr(collection_cli.sys, "stdin", SimpleNamespace(isatty=lambda: True))

    def decline(prompt):
        review = capsys.readouterr().err
        assert "$0.000123" in review and "does not carry over optional OpenRouter model consent" in review
        return "no"

    monkeypatch.setattr("builtins.input", decline)
    assert collection_cli.run(args, lambda _: pytest.fail("opened wallet"), session=session) == 2
    assert "Enrollment cancelled" in capsys.readouterr().err


@pytest.mark.parametrize("interactive", [True, False])
def test_registration_stops_before_requesting_unusable_secrets(monkeypatch, capsys, interactive):
    for name in ("OPENROUTER_API_KEY", "OPENROUTER_MANAGEMENT_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(collection_cli.sys.stdin, "isatty", lambda: interactive)
    events = []

    def wallet(_):
        events.append("wallet")
        raise OSError("private wallet detail")

    def prompt(_):
        events.append("credential")
        return "fixture" * 8

    monkeypatch.setattr(collection_cli, "read_masked_credential", prompt)
    session = SimpleNamespace(
        get=lambda *a, **kw: SimpleNamespace(status_code=200, json=lambda: intake.terms("pilot")),
        post=lambda *a, **kw: pytest.fail("submitted an enrollment"),
    )
    assert collection_cli.run(register_args(), wallet, session=session) == 2
    assert events == (["wallet"] if interactive else [])
    err = capsys.readouterr().err
    assert ("--wallet-name" in err) is interactive
    assert "private wallet detail" not in err


def test_deepline_terminal_checks_vault_then_signer_before_prompt(monkeypatch, capsys):
    from lead_order_vault import trust
    from tests.lead_order_vault.vault_test import _identity

    scope = collection_cli.LIVE_RESEARCH_POOL_SCOPE
    terms = intake.terms("live", scope, reward_rate_bps=13000, funded_provider="deepline")
    args = miner_cli.build_parser().parse_args([
        "collection-register", "--spend-limit-usd", "0.30", "--task-scope", scope,
        "--fund-provider", "deepline", "--attested-vault", "--accept-terms", terms["terms_sha256"],
    ])
    events = []
    session = SimpleNamespace(
        get=lambda *a, **kw: SimpleNamespace(status_code=200, json=lambda: terms),
        post=lambda *a, **kw: pytest.fail("submitted an enrollment"),
    )
    monkeypatch.setattr(collection_cli.sys.stdin, "isatty", lambda: True)
    monkeypatch.delenv("DEEPLINE_API_KEY", raising=False)
    monkeypatch.setattr(trust, "load_deployment", lambda: {})
    monkeypatch.setattr(trust, "connect", lambda _: (_identity(), None))
    monkeypatch.setattr(trust, "on_chain", lambda *_: events.append("vault"))
    monkeypatch.setattr(collection_cli, "read_masked_credential", lambda _: pytest.fail("asked for a key"))

    def wallet(_):
        events.append("signer")
        raise OSError

    assert collection_cli.run(args, wallet, session=session) == 2
    assert events == ["vault", "signer"]
    assert "--wallet-name" in capsys.readouterr().err


@pytest.mark.parametrize("scope", [intake.TASK_SCOPE, intake.CORRECTION_SCOPE])
@pytest.mark.parametrize("slots", [None, 1, 6])
def test_register_from_terminal_prompts_only_for_funding_keys(scope, slots, monkeypatch, capsys):
    from lab_arena import miner_submit
    for name in ("OPENROUTER_API_KEY", "OPENROUTER_MANAGEMENT_KEY"):
        monkeypatch.delenv(name, raising=False)
    prompts = []
    def masked(prompt):
        prompts.append(prompt)
        return "sk-or-v1-" + ("m" if "management" in prompt.lower() else "g") * 32
    monkeypatch.setattr(miner_submit.getpass, "getpass", masked)
    monkeypatch.setattr(collection_cli.sys.stdin, "isatty", lambda: True)
    key = Keypair.create_from_uri("//CollectionOnboarding")
    opened = []

    def wallet(_):
        assert not prompts
        opened.append(True)
        return key

    def post(url, *, json, **kwargs):
        assert set(json["credentials"]) == {"openrouter_api_key", "openrouter_management_key"}
        signed = json["authorization"]
        assert signed["body"]["daily_cap_microusd"] == 300_000
        assert signed["body"]["task_scope"] == scope
        assert signed["body"].get("max_slots_per_utc_day") == slots
        checked = contracts.validate_signed_request(
            signed,
            expected_scope=intake.SCOPE["register"],
            expected_round_id=intake.scope_id("pilot"),
            now=signed["timestamp"],
            verify_signature=wallet_signature_verifier,
        )
        assert checked["body"] == signed["body"]
        assert signed["body"]["credentials_sha256"] == contracts.document_hash(
            json["credentials"]
        )
        return SimpleNamespace(
            status_code=200, json=lambda: {"status": "enrolled", "registration_id": str(uuid.UUID(hex=signed["request_id"]))}
        )
    session = SimpleNamespace(
        get=lambda *a, **k: SimpleNamespace(
            status_code=200, json=lambda: intake.terms("pilot", scope)
        ),
        post=post,
    )
    extra = [] if slots is None else ["--max-slots-per-day", str(slots)]
    assert collection_cli.run(register_args(scope,extra), wallet, session=session) == 0
    assert len(opened) == 1 and len(prompts) == 2
    output = capsys.readouterr()
    assert "sk-or-v1-" not in output.out + output.err + "".join(prompts)


@pytest.mark.parametrize(("code", "guidance"), [
    ("hotkey_unregistered", "registered"),
    ("revoke_current_registration_first", "collection-statement"),
    ("openrouter_management_key_invalid", "management key"),
    ("sk-or-v1-do-not-echo", "HTTP 422"),
    (["sk-or-v1-do-not-echo"], "HTTP 422"),
])
def test_enrollment_errors_only_show_known_guidance(code, guidance, monkeypatch, capsys):
    for name in ("OPENROUTER_API_KEY", "OPENROUTER_MANAGEMENT_KEY"):
        monkeypatch.setenv(name, "sk-or-v1-" + "m" * 32)
    key = Keypair.create_from_uri("//CollectionOnboarding")
    response = SimpleNamespace(status_code=422, json=lambda: {"code": code, "detail": "sk-or-v1-do-not-echo"})
    session = SimpleNamespace(post=lambda *a, **k: response,
        get=lambda *a, **k: SimpleNamespace(status_code=200, json=lambda: intake.terms("pilot")))
    assert collection_cli.run(register_args(), lambda _: key, session=session) == 2
    message = capsys.readouterr().err
    assert guidance in message
    assert "sk-or" not in message


def test_comparison_rechecks_published_mode_before_using_funding_keys():
    remote = SimpleNamespace(status_code=200, json=lambda: intake.terms("live"))
    session = SimpleNamespace(get=lambda *a, **kw: remote,
                              post=lambda *a, **kw: pytest.fail("credentials were sent"))
    assert collection_cli.run(register_args(), lambda _: pytest.fail("wallet was opened"), session=session) == 2


@pytest.mark.parametrize("slots",[0,7,False,"3",2.5,None])
def test_gateway_rejects_an_invalid_signed_count(slots):
    with pytest.raises(intake.IntakeError,match="collection_consent_invalid"):
        intake.signed_daily_slots(dict.fromkeys(intake.REGISTRATION_FIELDS)|{"max_slots_per_utc_day":slots})


def test_explicit_slots_on_an_older_gateway_fails_before_wallet_or_credentials(monkeypatch):
    old_terms = dict(intake.terms("pilot"))
    old_terms.pop("max_selectable_slots_per_utc_day")
    session = SimpleNamespace(
        get=lambda *a, **kw: SimpleNamespace(status_code=200, json=lambda: old_terms),
        post=lambda *a, **kw: pytest.fail("credentials were sent"),
    )
    monkeypatch.setattr(collection_cli, "read_masked_credential", lambda _: pytest.fail("requested a key"))
    assert collection_cli.run(
        register_args(extra=["--max-slots-per-day", "3"]),
        lambda _: pytest.fail("wallet was opened"),
        session=session,
    ) == 2


OFFER_ID = 'dv-' + 'c' * 64
MODEL = intake.MODELS[2]


def paid_schedule():
    return {'pilot_evidence': {'schema': 'leadpoet.collection.verified_p7_prices.v1',
            'live_batch_id': OFFER_ID, 'prices': {'P': {MODEL: 2822}},
            'budgets': {'P': {MODEL: 30000}}}}


def test_paid_registration_displays_offer_and_signs_only_after_consent(monkeypatch, capsys):
    from lab_arena.service import ArenaService
    service = SimpleNamespace(collection_mode=lambda: 'live', _store=SimpleNamespace(
        _transport=SimpleNamespace(rpc=lambda name, _: False if name == "collection_pool_active_v1" else paid_schedule())))
    offer = ArenaService.collection_terms(service)
    assert offer['offer_id'] == OFFER_ID
    assert offer['fixed_quotes'] == [{'model': MODEL, 'task_class': 'P', 'quote_microusd': 2822, 'cap_microusd': 30000}]
    assert offer['terms_sha256'] != intake.TERMS_HASH
    args = miner_cli.build_parser().parse_args(['collection-register', '--mode', 'live', '--daily-cap-usd', '0.30'])
    monkeypatch.setattr(collection_cli.sys.stdin, 'isatty', lambda: True)
    got = []
    key = Keypair.create_from_uri('//PaidOfferFixture')
    def post(url, *, json, **kwargs):
        signed = contracts.validate_signed_request(json['authorization'], expected_scope=intake.SCOPE['register'],
                expected_round_id=intake.scope_id('live'), now=json['authorization']['timestamp'], verify_signature=wallet_signature_verifier)
        got.append(signed['body'])
        return SimpleNamespace(status_code=200, json=lambda: {"status": "enrolled", "registration_id": str(uuid.UUID(hex=signed["request_id"]))})
    session = SimpleNamespace(get=lambda *a, **kw: SimpleNamespace(status_code=200, json=lambda: offer), post=post)
    monkeypatch.setattr('builtins.input', lambda prompt: 'no')
    assert collection_cli.run(args, lambda _: pytest.fail('wallet accessed before consent'), session=session) == 2
    assert not got
    monkeypatch.setattr('builtins.input', lambda prompt: 'yes')
    for field in ('OPENROUTER_API_KEY', 'OPENROUTER_MANAGEMENT_KEY'):
        monkeypatch.setenv(field, 'sk-or-v1-' + 'g'*40)
    assert collection_cli.run(args, lambda _: key, session=session) == 0
    assert got[0]['offer_id'] == OFFER_ID and got[0]['terms_sha256'] == offer['terms_sha256']
    printed = capsys.readouterr()
    assert '$0.002822' in printed.err and MODEL in printed.err and '$0.30' in printed.err
    assert 'Network votes and token prices determine the actual payout.' in printed.err
    assert offer['logging_policy_notice']['message'] in printed.err
    assert '2026-12-03T20:00:00+00:00' in printed.err


@pytest.mark.parametrize('action', ['statement', 'revoke'])
def test_pilot_funder_can_manage_signed_pilot_registration_after_live_cutover(action):
    from datetime import datetime, timezone
    from lab_arena.service import ArenaService
    from lab_arena.miner_submit import _signed_request
    from time import time
    key = Keypair.create_from_uri('//PilotAccessAfterCutover')
    reg = str(uuid.uuid4())
    body = {'registration_id': reg} if action == 'revoke' else {}
    signed = _signed_request(scope=intake.SCOPE[action], round_id=intake.scope_id('pilot'), body=body, keypair=key, now=time)
    service = object.__new__(ArenaService)
    service._config = SimpleNamespace(verify_signature=wallet_signature_verifier, credential_manager=None)
    service._clock = lambda: datetime.now(timezone.utc)
    service.collection_mode = lambda: 'live'
    calls = []
    service._store = SimpleNamespace(_transport=SimpleNamespace(rpc=lambda name, args: calls.append((name,args)) or {}))
    assert service.handle_collection_request(action, signed) == {}
    assert calls[0][1]['p_mode'] == 'pilot' and calls[0][1]['p_hotkey'] == key.ss58_address and len(calls) == 1


@pytest.mark.parametrize('change', ['no_schedule', 'offer_changed', 'old_terms', 'wrong_scope'])
def test_gateway_denies_inactive_or_stale_paid_offer_before_key_validation(change):
    from tests.lab_arena.collection_intake_test import registration
    signed, creds = registration('X', 'live')
    signed['body'].update(offer_id=OFFER_ID, terms_sha256=intake.PAID_WORKFLOW_TERMS_HASH)
    schedule = paid_schedule()
    if change == 'no_schedule':
        schedule = {}
    elif change == 'offer_changed':
        schedule['pilot_evidence']['live_batch_id'] = 'dv-' + 'd'*64
    elif change == 'old_terms':
        signed['body']['terms_sha256'] = intake.TERMS_HASH
        signed['body'].pop('offer_id')
    else:
        signed['body']['task_scope'] = intake.CORRECTION_SCOPE
    transport = SimpleNamespace(rpc=lambda name, _: schedule if name in {'collection_reward_schedule_v1','collection_offer_schedule_v1'} else pytest.fail(name))
    offer = {**intake.terms('live'), **intake.comparison_offer(transport)}
    service = intake.CollectionIntake(transport, SimpleNamespace(
        validate_openrouter_funding=lambda *a, **kw: pytest.fail('contacted provider before verifying consent')), 'live')
    with pytest.raises(intake.IntakeError):
        service.register(signed, '5' + 'p'*47, creds, published=offer)


def test_paid_allocator_uses_only_the_signed_p7_model_roster():
    calls = []
    db = SimpleNamespace(rpc=lambda name, args: calls.append(args) or None)
    service = intake.CollectionIntake(db, None, 'live')
    def claim(prices, caps, scenarios=('P7-s40401',), digest=intake.PAID_WORKFLOW_TERMS_HASH):
        return service.claim(OFFER_ID, scenarios, 'a'*40, prices, caps, terms_hash=digest, expected_model=None)
    claim({MODEL: 2822}, {MODEL: 30000})
    assert calls[-1]['p_models'] == [MODEL] and calls[-1]['p_prices'] == {MODEL: 2822}
    for fees, caps, cases, digest in (
        ({MODEL: 2822}, {}, ('P7-s40401',), intake.PAID_WORKFLOW_TERMS_HASH),
        ({'no-such-model': 1}, {'no-such-model': 5}, ('P7-s40401',), intake.PAID_WORKFLOW_TERMS_HASH),
        ({MODEL: 2822}, {MODEL: 30000}, ('P6-s40401',), intake.PAID_WORKFLOW_TERMS_HASH),
        ({MODEL: 2822}, {MODEL: 30000}, ('P7-s40401',), intake.TERMS_HASH),
    ):
        with pytest.raises(intake.IntakeError):
            claim(fees, caps, cases, digest)
    assert len(calls) == 1


def test_paid_registration_requires_unattended_offer_pin(monkeypatch):
    from lab_arena.service import ArenaService
    service = SimpleNamespace(collection_mode=lambda: 'live', _store=SimpleNamespace(
        _transport=SimpleNamespace(rpc=lambda name, _: False if name == "collection_pool_active_v1" else paid_schedule())))
    offer = ArenaService.collection_terms(service)
    args = miner_cli.build_parser().parse_args(['collection-register', '--mode', 'live',
            '--daily-cap-usd', '0.30', '--accept-terms', offer['terms_sha256']])
    session = SimpleNamespace(get=lambda *a, **kw: SimpleNamespace(status_code=200, json=lambda: offer),
                              post=lambda *a, **kw: pytest.fail('posted credentials'))
    monkeypatch.setattr(collection_cli.sys.stdin, 'isatty', lambda: False)
    assert collection_cli.run(args, lambda _: pytest.fail('wallet opened'), session=session) == 2
    args.accept_offer = 'dv-' + '0'*64
    assert collection_cli.run(args, lambda _: pytest.fail('wallet opened'), session=session) == 2


def test_standing_vault_cli_never_posts_raw_keys(monkeypatch):
    import json
    from lead_order_vault import envelope, trust
    from tests.lead_order_vault.vault_test import ENCRYPTION, OPENROUTER_KEY, MANAGEMENT_KEY, _identity
    key = Keypair.create_from_uri("//VaultCliTest")
    terms = intake.terms("live",intake.POOL_SCOPE,reward_rate_bps=13000)
    args = miner_cli.build_parser().parse_args(["collection-register","--mode","live","--spend-limit-usd","0.30",
        "--accept-terms",terms["terms_sha256"],"--attested-vault", "--inference-model", "*"])
    monkeypatch.setenv("OPENROUTER_API_KEY",OPENROUTER_KEY)
    monkeypatch.setenv("OPENROUTER_MANAGEMENT_KEY",MANAGEMENT_KEY)
    sent=[]
    def post(url, *, json, **kwargs):
        sent.append(json)
        rid = str(uuid.UUID(hex=json["authorization"]["request_id"]))
        return SimpleNamespace(status_code=200, json=lambda: {"status": "enrolled", "registration_id": rid})

    session = SimpleNamespace(get=lambda *a, **kw: SimpleNamespace(status_code=200, json=lambda: terms), post=post)
    # Empty pins must fail before opening the wallet or posting anything, whatever the repository ships.
    def no_vault():
        raise trust.VaultNotConfigured("The vault is not deployed yet (empty deployment.json).")
    monkeypatch.setattr(trust,"load_deployment",no_vault)
    assert collection_cli.run(args,lambda _:pytest.fail("unverified wallet opened"),session=session)==2
    assert not sent
    monkeypatch.setattr(trust,"load_deployment",lambda:{})
    monkeypatch.setattr(trust,"connect",lambda _:(_identity(),None))
    monkeypatch.setattr(trust,"on_chain",lambda *a:"fixture-owner")
    assert collection_cli.run(args,lambda _:key,session=session)==0
    assert len(sent)==1 and OPENROUTER_KEY not in json.dumps(sent) and MANAGEMENT_KEY not in json.dumps(sent)
    raw,header=envelope.open_envelope(sent[0]["credentials"]["envelope"],ENCRYPTION)
    assert raw==OPENROUTER_KEY and header.miner_hotkey==key.ss58_address
    assert header.purpose==envelope.standing_purpose("paid",contracts.document_hash(sent[0]["authorization"]))
    signed = sent[0]["authorization"]
    consent = signed["body"]["provider_inference_consent"]
    assert consent["model"] == "*" and consent["task_scope"] == intake.POOL_SCOPE
    assert signed["body"]["provider_inference_consent_sha256"] == contracts.document_hash(consent)

    # The exact sealed key and original signed registration are reusable across
    # two distinct OpenRouter workflows without creating a second key store.
    from tests.lead_order_vault.provider_inference_test import Provider, _document, _vault

    upstream = Provider()
    vault = _vault(upstream)
    vault._standing_decision = lambda claim: {"authorized": True, **claim}
    for model, workflow, shape in (
        ("anthropic/claude-sonnet", "lead_qualification", 1),
        ("openai/gpt-4.1", "account_research", 2),
    ):
        request = _document(
            "openrouter", model, workflow, shape,
            envelope=sent[0]["credentials"]["envelope"], consent=consent,
        )
        request["registration"] = signed
        request["grant"]["miner_hotkey"] = signed["hotkey"]
        request["grant"]["registration_hash"] = contracts.document_hash(signed)
        assert vault.provider_inference_call(request)["status"] == 200
    assert len(upstream.requests) == 2


def test_miner_reads_every_page_and_accepts_only_receipts_the_verified_vault_signed(monkeypatch, capsys):
    from datetime import datetime, timezone

    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from fastapi.testclient import TestClient

    from lab_arena.api import create_app
    from lab_arena.service import ArenaService
    from lead_order_vault import trust
    from lead_order_vault.envelope import RECEIPT_SCHEMA, canonical

    miner = Keypair.create_from_uri('//VaultReceiptsReader')
    vault_key, other_key = (ec.generate_private_key(ec.SECP256K1()) for _ in range(2))
    identity = {'receipts': {'public_key': vault_key.public_key().public_bytes(
        serialization.Encoding.X962, serialization.PublicFormat.CompressedPoint).hex()}}

    def call(request, signer=vault_key, method='POST'):
        job = str(uuid.uuid4())
        document = {
            'schema': RECEIPT_SCHEMA, 'miner_hotkey': miner.ss58_address, 'standing_job': job,
            'standing_request': request, 'method': method, 'at': 1, 'provider': 'openrouter', 'key_fingerprint': 'f' * 64,
            'generation_id': 'gen-' + request, 'outcome': 'response', 'response_status': 200,
            'request_sha256': 'a' * 64,
        }
        receipt = {'document': document, 'signature': signer.sign(canonical(document), ec.ECDSA(hashes.SHA256())).hex()}
        return {'job_id': job, 'request_id': request, 'scenario_id': 'C01-s1', 'model': intake.MODELS[0],
                'provider': 'openrouter', 'reserved_at': '2026-12-01T00:00:00+00:00', 'receipt': receipt}

    stored, reads, stuck = [call('turn-1'), call('turn-2')], [], []

    def rpc(name, args):
        reads.append((name, args))
        start = next((i + 1 for i, row in enumerate(stored) if row['job_id'] == args['p_job'] and not stuck), 0)
        return stored[start:start + args['p_limit']]

    service = object.__new__(ArenaService)
    service._config = SimpleNamespace(verify_signature=wallet_signature_verifier, credential_manager=None)
    service._clock = lambda: datetime.now(timezone.utc)
    service.collection_mode = lambda: 'live'
    service._store = SimpleNamespace(_transport=SimpleNamespace(rpc=rpc))
    gateway = TestClient(create_app(service))
    session = SimpleNamespace(post=lambda url, json, **_: gateway.post(url.removeprefix('https://arena.test'), json=json))
    monkeypatch.setattr(intake, 'RECEIPT_PAGE_SIZE', 1)
    monkeypatch.setattr(trust, 'load_deployment', lambda: {})
    monkeypatch.setattr(trust, 'connect', lambda deployment: (identity, ''))
    monkeypatch.setattr(trust, 'on_chain', lambda *a: '')
    args = miner_cli.build_parser().parse_args([
        'collection-receipts', '--mode', 'live', '--wallet-name', 'miner', '--api-base-url', 'https://arena.test'])

    assert collection_cli.run(args, lambda _: miner, session=session) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown['ok'] and shown['vault_verified'] and not shown['bad_receipts']
    assert [c['provider_request_id'] for c in shown['calls']] == ['gen-turn-1', 'gen-turn-2']
    assert all(name == 'collection_vault_receipts_v1' and a['p_hotkey'] == miner.ss58_address and a['p_mode'] == 'live'
               for name, a in reads)
    assert [(a['p_job'], a['p_request']) for _, a in reads] == [
        (None, None), (stored[0]['job_id'], 'turn-1'), (stored[1]['job_id'], 'turn-2')]

    # Another key's signature, or the vault's own receipt for a free cost look-up, is not the call's receipt.
    for wrong in (call('turn-2', other_key), call('turn-2', method='GET')):
        stored[1] = wrong
        assert collection_cli.run(args, lambda _: miner, session=session) == 2
        assert json.loads(capsys.readouterr().out)['bad_receipts'] == [{'job_id': wrong['job_id'], 'request_id': 'turn-2'}]
    stored[1] = dict(call('turn-2'), provider='deepline')
    assert collection_cli.run(args, lambda _: miner, session=session) == 2
    assert json.loads(capsys.readouterr().out)['bad_receipts'] == [
        {'job_id': stored[1]['job_id'], 'request_id': 'turn-2'}
    ]
    # A read that cannot reach its last page reports nothing as checked.
    stored[1] = call('turn-2')
    stuck.append(True)
    assert collection_cli.run(args, lambda _: miner, session=session) == 2
    assert capsys.readouterr().out == ''
    stuck.clear()
    # Without a verified vault nothing is reported as checked.
    monkeypatch.setattr(trust, 'connect', lambda deployment: (_ for _ in ()).throw(trust.TrustError('unverified')))
    assert collection_cli.run(args, lambda _: miner, session=session) == 2
    printed = capsys.readouterr()
    assert printed.out == '' and 'no receipt was checked' in printed.err


def test_live_policy_notice_reaches_existing_funders_without_changing_signed_terms():
    from lab_arena.collection_pool import (
        LIVE_RESEARCH_POOL_TERMS_150, POOL_TERMS_PUBLISHED_RATE, POOL_TERMS_PUBLISHED_RATE_HASH,
    )
    from lab_arena.service import ArenaService

    def rpc(name, args):
        if name == "collection_pool_active_v1":
            return True
        if name == "collection_pool_reward_rate_bps_v1":
            return 15000
        if name == "collection_statement_v1":
            return {"jobs": [], "enrollments": []}
        assert name == "collection_reward_statement_v1"
        return []

    transport = SimpleNamespace(rpc=rpc)
    service = SimpleNamespace(collection_mode=lambda: "live", _store=SimpleNamespace(_transport=transport))
    published = ArenaService.collection_terms(service)
    notice = published["logging_policy_notice"]
    assert notice["effective_at"] == "2026-12-03T20:00:00+00:00"
    assert "unsigned collection reward targets" in notice["message"]
    assert (published["terms"], published["terms_sha256"]) == (POOL_TERMS_PUBLISHED_RATE, POOL_TERMS_PUBLISHED_RATE_HASH)
    assert published["reward_multiplier"] == "1.50"
    research = ArenaService.collection_terms(service, intake.LIVE_RESEARCH_POOL_SCOPE)
    assert research["logging_policy_notice"] == notice
    assert research["terms"] == LIVE_RESEARCH_POOL_TERMS_150
    assert research["terms_sha256"] == contracts.hash_bytes(LIVE_RESEARCH_POOL_TERMS_150.encode())
    assert intake.CollectionIntake(transport, None, "live").statement("miner") == {
        "enrollments": [], "jobs": [], "weight_targets": [], "logging_policy_notice": notice,
    }
    assert "logging_policy_notice" not in intake.terms("pilot")


@pytest.mark.parametrize("last_page, expected", [
    ({"receipts": [], "more": False}, 0),
    ({"receipts": [], "more": True}, 2),
    ({"receipts": [], "more": 0}, 2),
    ({"receipts": [{"job_id": "job", "request_id": "call", "receipt": None, "reserved_at": 1}], "more": False}, 2),
])
def test_receipt_cursor_checks_the_last_page(last_page, expected, capsys):
    key = Keypair.create_from_uri("//ReceiptPages")
    args = miner_cli.build_parser().parse_args(["collection-receipts", "--mode", "live"])
    row = {"job_id": "job", "request_id": "call", "receipt": None, "reserved_at": 1}
    pages = iter([{"receipts": [row], "more": True}, last_page])

    def post(*args, **kwargs):
        return SimpleNamespace(status_code=200, json=lambda: next(pages))

    assert collection_cli.run(args, lambda _: key, session=SimpleNamespace(post=post)) == expected
    output = capsys.readouterr()
    if expected:
        assert not output.out
    else:
        assert len(json.loads(output.out)["awaiting_receipt"]) == 1
