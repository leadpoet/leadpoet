"""Raise an enrollment's spending limit with one hotkey signature and no provider keys."""

from datetime import datetime, timezone
from types import SimpleNamespace
from uuid import UUID
import builtins
import json

import pytest
import requests
from bittensor_wallet import Keypair

from lab_arena import collection_cli, collection_intake as intake, collection_trajectories, contracts, miner_cli, miner_menu
from lab_arena.chain import wallet_signature_verifier
from lab_arena.collection_pool import (
    LIVE_RESEARCH_POOL_TERMS_BY_RATE, POOL_TERMS_BY_RATE, POOL_TERMS_PUBLISHED_RATE_HASH, PUBLIC_SCRAPE_TERMS_BY_RATE,
    LIVE_RESEARCH_PROVIDER_TERMS_BY_RATE, raisable_terms,
)

MINER = Keypair.create_from_uri("//CapIncreaseMiner")
OTHER = Keypair.create_from_uri("//CapIncreaseOther")
GRANT = "1d2c3b4a-0000-4000-8000-000000000001"
RESEARCH = "1d2c3b4a-0000-4000-8000-000000000002"


def raise_request(keypair=MINER, grant=GRANT, before=3_000_000, added=50_000_000, *, timestamp=None):
    return contracts.build_signed_request(
        scope=intake.SCOPE["increase"], round_id=intake.scope_id("live"), hotkey=keypair.ss58_address,
        body={"registration_id": grant, "spend_limit_microusd": before, "increase_microusd": added,
              "new_spend_limit_microusd": before + added},
        timestamp=int(datetime.now(timezone.utc).timestamp()) if timestamp is None else timestamp,
        sign_message=lambda m: keypair.sign(m).hex(),
    )


def test_raise_is_open_only_to_texts_at_or_below_the_published_rate():
    at_130 = set(raisable_terms(13000))
    assert POOL_TERMS_PUBLISHED_RATE_HASH in at_130 and POOL_TERMS_BY_RATE[13000][1] in at_130
    for table in (LIVE_RESEARCH_POOL_TERMS_BY_RATE, LIVE_RESEARCH_PROVIDER_TERMS_BY_RATE, PUBLIC_SCRAPE_TERMS_BY_RATE):
        assert table[13000][1] in at_130 and table[15000][1] not in at_130
    assert POOL_TERMS_BY_RATE[15000][1] not in at_130
    assert POOL_TERMS_BY_RATE[15000][1] in raisable_terms(15000)
    assert POOL_TERMS_BY_RATE[13000][1] not in raisable_terms(12000)
    assert POOL_TERMS_PUBLISHED_RATE_HASH in raisable_terms(12000)


def service_for(calls, *, banned=()):
    from lab_arena.service import ArenaService

    def rpc(name, params):
        calls.append((name, params))
        if name == "collection_pool_reward_rate_bps_v1":
            return 13000
        return {"status": "increased", "registration_id": params["p_registration"],
                "spend_limit_microusd": params["p_to"]}

    service = object.__new__(ArenaService)
    service._clock = lambda: datetime.now(timezone.utc)
    service._config = SimpleNamespace(
        verify_signature=wallet_signature_verifier, credential_manager=None,
        defaults=SimpleNamespace(baseline_hotkey="5" + "Y" * 47), accepted_burn_hotkey="5" + "Z" * 47,
        banned_hotkeys_source=lambda: banned, chain=None)
    service._store = SimpleNamespace(_transport=SimpleNamespace(rpc=rpc))
    service.collection_mode = lambda: "live"
    service._enforce_submission_request_limit = lambda _: None
    return service


def test_gateway_applies_a_signed_raise_with_the_current_owner_and_no_keys(monkeypatch):
    from lab_arena import service as service_module

    owners = []
    monkeypatch.setattr(service_module, "resolve_finalized_owner",
                        lambda chain, hotkey: owners.append(hotkey) or SimpleNamespace(coldkey="5" + "C" * 47))
    calls = []
    signed = raise_request()
    result = service_for(calls).handle_collection_request("increase", signed)
    assert result == {"status": "increased", "registration_id": GRANT, "spend_limit_microusd": 53_000_000}
    assert owners == [MINER.ss58_address]
    name, params = calls[-1]
    assert name == "collection_increase_cap_v1"
    assert params == {
        "p_id": str(UUID(hex=signed["request_id"])), "p_registration": GRANT, "p_hotkey": MINER.ss58_address,
        "p_owner": "5" + "C" * 47, "p_mode": "live", "p_from": 3_000_000, "p_to": 53_000_000,
        "p_request": signed, "p_terms": raisable_terms(13000),
    }
    assert intake._SIGNATURES["increase_cap"][-1] == ("terms", "text[]")


@pytest.mark.parametrize("body, code", [
    ({"new_spend_limit_microusd": 60_000_000}, "collection_request_invalid"),
    ({"increase_microusd": 9_999, "new_spend_limit_microusd": 3_009_999}, "collection_money_invalid"),
    ({"registration_id": "not-a-grant"}, "collection_id_invalid"),
    ({"extra": 1}, "collection_request_invalid"),
    ({"increase_microusd": True}, "collection_money_invalid"),
])
def test_gateway_refuses_malformed_raises_before_the_database(monkeypatch, body, code):
    from lab_arena import service as service_module
    from lab_arena.service import ServiceError

    monkeypatch.setattr(service_module, "resolve_finalized_owner", lambda *a: SimpleNamespace(coldkey="5" + "C" * 47))
    signed = raise_request()
    signed = contracts.build_signed_request(
        scope=signed["scope"], round_id=signed["round_id"], hotkey=MINER.ss58_address,
        body={**signed["body"], **body}, timestamp=signed["timestamp"], sign_message=lambda m: MINER.sign(m).hex())
    calls = []
    with pytest.raises(ServiceError) as raised:
        service_for(calls).handle_collection_request("increase", signed)
    assert raised.value.code == code
    assert all(name != "collection_increase_cap_v1" for name, _ in calls)


def test_gateway_refuses_forged_banned_and_stale_raises(monkeypatch):
    from lab_arena import service as service_module
    from lab_arena.service import ServiceError

    monkeypatch.setattr(service_module, "resolve_finalized_owner", lambda *a: SimpleNamespace(coldkey="5" + "C" * 47))
    forged = dict(raise_request(), hotkey=OTHER.ss58_address)
    stale = raise_request(timestamp=1)
    for request, code in ((forged, "signature_invalid"), (stale, "collection_request_invalid")):
        with pytest.raises(ServiceError) as raised:
            service_for([]).handle_collection_request("increase", request)
        assert raised.value.code == code
    with pytest.raises(ServiceError, match="collection_ineligible_hotkey"):
        service_for([], banned=(MINER.ss58_address,)).handle_collection_request("increase", raise_request())


@pytest.mark.parametrize("text, micros", [
    ("$50", 50_000_000), ("50", 50_000_000), ("12.50", 12_500_000), ("$1,000", 1_000_000_000),
    (" $ 0.01 ", 10_000), ("$10,000", 10_000_000_000), ("12.5", 12_500_000), ("$10,000.00", 10_000_000_000),
])
def test_amounts_are_dollars_and_cents(text, micros):
    assert collection_cli.increase_amount(text) == micros


@pytest.mark.parametrize("text", ["", "abc", "-5", "0", "$0.00", "1.234", "$10,000.01", "nan", "inf", "5e3x",
                                  "1e100", "99999999999999999999999999999", "1,50", "1,0000", "$$5", "5$"])
def test_unusable_amounts_are_refused(text):
    with pytest.raises(collection_cli.MinerSubmissionError):
        collection_cli.increase_amount(text)


class Gateway:
    """The two gateway calls the raise uses, with a statement that follows the applied raises."""

    def __init__(self, limit=3_000_000, left=88_408, *, drop_first=False, code=None):
        self.limit, self.left, self.drop_first, self.code = limit, left, drop_first, code
        self.raises, self.applied, self.statements = [], set(), 0

    def entries(self):
        return [
            {"registration_id": GRANT, "task_scope": "sales_sandbox", "created_at": "2026-12-04T17:21:08+00:00",
             "revoked_at": None, "spend_limit_microusd": self.limit, "available_microusd": self.left, "priority": 0},
            {"registration_id": RESEARCH, "task_scope": "live_gtm_research", "funded_provider": "deepline",
             "source_profile": "public-company-html-v1", "created_at": "2026-12-05T02:10:00+00:00",
             "revoked_at": None, "spend_limit_microusd": 5_000_000, "available_microusd": 5_000_000, "priority": 0},
            {"registration_id": "1d2c3b4a-0000-4000-8000-000000000003", "task_scope": "sales_sandbox",
             "created_at": "2026-11-30T00:00:00+00:00", "revoked_at": "2026-12-01T00:00:00+00:00",
             "spend_limit_microusd": 6_500_000, "available_microusd": 0, "priority": 1},
        ]

    def post(self, url, *, json, **kwargs):
        if url.endswith("/statement"):
            self.statements += 1
            return SimpleNamespace(status_code=200, json=lambda: {"enrollments": self.entries(), "jobs": []})
        assert url.endswith("/increase")
        signed = contracts.validate_signed_request(
            json, expected_scope=intake.SCOPE["increase"], expected_round_id=intake.scope_id("live"),
            now=json["timestamp"], verify_signature=wallet_signature_verifier)
        assert set(json) == {"schema_version", "scope", "round_id", "hotkey", "timestamp", "request_id", "body", "signature"}
        self.raises.append(signed["request_id"])
        if self.code:
            return SimpleNamespace(status_code=409, json=lambda: {"status": "rejected", "code": self.code})
        body = signed["body"]
        if signed["request_id"] not in self.applied:
            assert body["spend_limit_microusd"] == self.limit
            self.applied.add(signed["request_id"])
            self.limit, self.left = body["new_spend_limit_microusd"], self.left + body["increase_microusd"]
        if self.drop_first and len(self.raises) == 1:
            raise requests.ConnectionError("reply lost")
        return SimpleNamespace(status_code=200, json=lambda: {
            "status": "increased", "registration_id": body["registration_id"], "spend_limit_microusd": self.limit})


def test_a_lost_reply_is_resent_with_the_same_signature_and_applied_once(monkeypatch):
    monkeypatch.setattr(collection_cli.time, "sleep", lambda _: None)
    gateway = Gateway(drop_first=True)
    entry = gateway.entries()[0]
    result = collection_cli.send_increase("http://gw/arena/v1/collection/", MINER, entry, 50_000_000, gateway)
    assert result["spend_limit_microusd"] == 53_000_000
    assert len(gateway.raises) == 2 and len(set(gateway.raises)) == 1 and len(gateway.applied) == 1


class Replies:
    """A gateway that answers each send in turn."""

    def __init__(self, *replies):
        self.replies, self.sent = list(replies), []

    def post(self, url, *, json, **kwargs):
        self.sent.append(json["request_id"])
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        status, body = reply

        def read():
            if body in (ValueError, RecursionError):
                raise body("not json")
            return body

        return SimpleNamespace(status_code=status, json=read)


@pytest.mark.parametrize("replies, code", [
    # After a send that may have been applied, every refusal is reported as unconfirmed.
    ((requests.ConnectionError("reply lost"), (429, {"code": "submission_rate_limited"})), "collection_cap_increase_unconfirmed"),
    (((503, {"code": "collection_unavailable"}), (409, {"code": "collection_cap_changed"})), "collection_cap_increase_unconfirmed"),
    ((requests.ConnectionError("reply lost"),) * 3, "collection_cap_increase_unconfirmed"),
    # A success reply that cannot be read is unconfirmed too.
    (((200, ValueError),), "collection_cap_increase_unconfirmed"),
    (((200, RecursionError),), "collection_cap_increase_unconfirmed"),
    (((200, ["increased"]),), "collection_cap_increase_unconfirmed"),
    # A refusal of the first delivery is final.
    (((429, {"code": "submission_rate_limited"}),), "submission_rate_limited"),
    (((400, ["bad"]),), "collection_request_failed"),
])
def test_uncertain_sends_are_never_reported_as_refused(monkeypatch, replies, code):
    monkeypatch.setattr(collection_cli.time, "sleep", lambda _: None)
    gateway = Replies(*replies)
    with pytest.raises(collection_cli.MinerSubmissionError) as raised:
        collection_cli.send_increase("http://gw/arena/v1/collection/", MINER, Gateway().entries()[0], 1_000_000, gateway)
    assert raised.value.code == code and len(set(gateway.sent)) == 1


@pytest.mark.parametrize("code", ["collection_cap_changed", "collection_cap_increase_unavailable",
                                  "collection_cap_increase_revoked", "registration_unknown"])
def test_refusals_are_reported_in_plain_words(code):
    with pytest.raises(collection_cli.MinerSubmissionError) as raised:
        collection_cli.send_increase("http://gw/arena/v1/collection/", MINER, Gateway().entries()[0], 1_000_000,
                                     Gateway(code=code))
    assert raised.value.code == code and code in collection_cli._ERROR_GUIDANCE


@pytest.mark.parametrize(("code", "expected"), [
    ("private-gateway-diagnostic", "Check your submissions"),
    (["private-gateway-diagnostic"], "Check your submissions"),
    ("collection_cap_changed", "The limit changed"),
    ("collection_cap_increase_unavailable", "provider inference"),
])
def test_increase_displays_only_local_refusal_guidance(code, expected, capsys):
    gateway = Gateway(code=code)
    args = miner_cli.build_parser().parse_args([
        "collection-increase", "--registration-id", GRANT, "--increase-usd", "1", "--yes",
    ])
    assert collection_cli.run(args, lambda _: MINER, session=gateway) == 2
    out = capsys.readouterr()
    assert not out.out and "private-gateway-diagnostic" not in out.err
    assert expected in out.err
    assert len(gateway.raises) == 1 and not gateway.applied


def test_no_confirmation_channel_stops_before_opening_the_wallet(monkeypatch, capsys):
    args = miner_cli.build_parser().parse_args([
        "collection-increase", "--registration-id", GRANT, "--increase-usd", "1",
    ])
    monkeypatch.setattr(collection_cli.sys, "stdin", None)
    gateway = Gateway()
    assert collection_cli.run(args, lambda _: pytest.fail("opened wallet"), session=gateway) == 2
    assert "Cancelled" in capsys.readouterr().err
    assert not gateway.statements and not gateway.raises


@pytest.mark.parametrize("stage", ["statement", "increase", "backoff"])
def test_interrupt_never_resigns_an_applied_increase(monkeypatch, capsys, stage):
    gateway = Gateway(drop_first=stage == "backoff")

    def interrupt(*_):
        raise KeyboardInterrupt

    def post(url, **kwargs):
        response = gateway.post(url, **kwargs)
        if url.endswith("/" + stage):
            interrupt()
        return response

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr(collection_cli.time, "sleep", interrupt)
    try:
        assert miner_cli.main([
            "collection-increase", "--hotkey-uri", "//CapIncreaseMiner",
            "--registration-id", GRANT, "--increase-usd", "50", "--yes",
        ]) == 130
    except KeyboardInterrupt:
        pytest.fail("the command leaked the interrupt")
    output = capsys.readouterr()
    assert not output.out and "Nothing changed" not in output.err
    if stage == "statement":
        assert not gateway.applied and "unconfirmed" not in output.err
    else:
        assert gateway.limit == 53_000_000 and len(gateway.raises) == len(gateway.applied) == 1
        assert GRANT in output.err and "unconfirmed" in output.err and "collection-statement --mode live" in output.err


def test_unattended_command_raises_by_registration(monkeypatch, capsys):
    gateway = Gateway()
    args = miner_cli.build_parser().parse_args([
        "collection-increase", "--hotkey-uri", "//CapIncreaseMiner", "--api-base-url", "http://127.0.0.1:9",
        "--registration-id", GRANT, "--increase-usd", "$50", "--yes"])
    assert collection_cli.run(args, miner_cli._keypair, session=gateway) == 0
    assert json.loads(capsys.readouterr().out) == {
        "status": "increased", "registration_id": GRANT, "spend_limit_microusd": 53_000_000}
    args.increase_usd, args.registration_id = "10000", "1d2c3b4a-0000-4000-8000-000000000003"
    assert collection_cli.run(args, miner_cli._keypair, session=gateway) == 2
    assert "Check the registration ID" in capsys.readouterr().err


def test_export_proves_a_raised_limit_from_its_signed_chain():
    first = raise_request(before=3_000_000, added=50_000_000, timestamp=1)
    second = raise_request(before=53_000_000, added=7_000_000, timestamp=2)
    prove = collection_trajectories._raised_limit
    who = dict(hotkey=MINER.ss58_address, registration_id=GRANT, mode="live")
    assert prove(3_000_000, 60_000_000, [first, second], **who) == 60_000_000
    # A raise signed after the export read the current limit waits for the next export.
    assert prove(3_000_000, 53_000_000, [first, second], **who) == 53_000_000
    assert prove(3_000_000, 60_000_000, [], **who) == 3_000_000
    for chain, override in (
        ([second], {}),  # a gap
        ([first, first], {}),  # the same raise twice
        ([first], {"hotkey": OTHER.ss58_address}),
        ([first], {"registration_id": RESEARCH}),
        ([dict(first, body={**first["body"], "increase_microusd": 60_000_000,
                            "new_spend_limit_microusd": 63_000_000})], {}),  # altered after signing
    ):
        with pytest.raises((ValueError, contracts.ArenaContractError)):
            prove(3_000_000, 60_000_000, chain, **{**who, **override})


def drive(monkeypatch, capsys, answers, gateway, args=()):
    replies = iter(answers)
    shown = []

    def typed(prompt=""):
        shown.append(prompt)
        print(prompt, end="")
        value = next(replies)
        print(value)
        return value

    monkeypatch.setattr(builtins, "input", typed)
    parsed = miner_cli.build_parser().parse_args(["interactive", "--api-base-url", "http://127.0.0.1:9", *args])
    code = miner_menu.main(parsed, lambda a: Keypair.create_from_uri("//CapIncreaseMiner"), gateway)
    output = capsys.readouterr()
    return code, output.out + output.err


def test_increase_reports_confirmation_before_reading_the_balance(monkeypatch, capsys):
    gateway = Gateway()
    read = miner_menu.Menu.submissions
    messages = []
    monkeypatch.setattr(miner_menu, "_say", lambda text="": messages.append(text))

    def read_after_increase(menu):
        if gateway.applied:
            assert "Done. Your spending limit is now" in messages[-1]
            raise miner_menu.MinerSubmissionError("collection_statement_unavailable")
        return read(menu)

    monkeypatch.setattr(miner_menu.Menu, "submissions", read_after_increase)
    code, _ = drive(monkeypatch, capsys, ["", "", "4", "1", "50", "y", "6"], gateway)
    assert code == 0 and len(gateway.applied) == 1
    assert any("cap" in line.lower() and "unavailable" in line.lower() for line in messages)


@pytest.mark.parametrize("field,value", [
    ("available_microusd", None),
    ("available_microusd", False),
    ("available_microusd", -1),
    ("available_microusd", 3_000_001),
    ("spend_limit_microusd", "3000000"),
    ("spend_limit_microusd", 0),
    ("spend_limit_microusd", collection_cli.MAX_LIMIT_MICROUSD + 1),
])
def test_missing_cap_data_keeps_stop_available_but_never_offers_an_increase(
        monkeypatch, capsys, field, value):
    gateway = Gateway()
    entry = gateway.entries()[0]
    entry[field] = value
    gateway.entries = lambda: [entry]
    code, screen = drive(monkeypatch, capsys, ["", "", "3", "4", "5", "n", "6"], gateway)
    assert code == 0 and not gateway.raises
    assert "no active submissions" not in screen
    assert "cap unavailable" in screen.lower() and GRANT in screen
    assert "Increase spending capacity by" not in screen
    assert "Stop this submission?" in screen

    args = miner_cli.build_parser().parse_args([
        "collection-increase", "--hotkey-uri", "//CapIncreaseMiner", "--api-base-url", "http://127.0.0.1:9",
        "--registration-id", GRANT, "--increase-usd", "1", "--yes"])
    assert collection_cli.run(args, miner_cli._keypair, session=gateway) == 2
    assert "cap unavailable" in capsys.readouterr().err.lower()
    assert not gateway.raises


@pytest.mark.parametrize("rows", [
    None, [None], [{}], [{"task_scope": "sales_sandbox"}],
    [{"task_scope": "sales_sandbox", "registration_id": "invalid"}],
])
def test_unreadable_registration_is_not_an_empty_statement(monkeypatch, capsys, rows):
    gateway = Gateway()
    gateway.entries = lambda: rows
    code, screen = drive(monkeypatch, capsys, ["", "", "3", "6"], gateway)
    assert code == 0 and "Couldn't load your submissions" in screen
    assert "no active submissions" not in screen


def test_menu_raises_a_submission_by_a_dollar_amount(monkeypatch, capsys):
    gateway = Gateway()
    code, screen = drive(monkeypatch, capsys, ["", "", "4", "1", "fifty", "$50", "y", "6"], gateway)
    assert code == 0 and gateway.limit == 53_000_000 and len(gateway.applied) == 1
    assert "  4. Increase spending cap for existing submission" in screen
    assert "  1. OpenRouter   $3.00 limit   $0.088408 of cap left   added Dec 4 (reserve)" in screen
    assert "  2. Deepline     $5.00 limit       $5.00 of cap left   added Dec 5 (reserve)" in screen
    assert "2026-11-30" not in screen and "$6.50" not in screen  # stopped submissions are not offered
    assert "Enter a dollar amount, like $50." in screen
    assert "Your spending limit will go from $3.00 to $53.00." in screen
    assert "Done. Your spending limit is now $53.00.\n$50.088408 of cap left." in screen
    assert "runtime key" not in screen and "API key" not in screen and "management key" not in screen


def test_menu_cancels_refuses_and_caps_without_changes(monkeypatch, capsys):
    gateway = Gateway(limit=9_990_000_000)
    code, screen = drive(monkeypatch, capsys, ["", "", "4", "1", "$20,000", "$20", "$10", "n", "4", "", "9", "q"], gateway)
    assert code == 0 and gateway.raises == [] and gateway.limit == 9_990_000_000
    assert screen.count("The most one submission can have is $10,000.00. You can add up to $10.00.") == 2
    assert "Cancelled. Nothing changed." in screen
    assert "Enter a number from 1 to 6." in screen

    refused = Gateway(code="collection_cap_increase_unavailable")
    code, screen = drive(monkeypatch, capsys, ["", "", "4", "2", "5", "yes", "6"], refused)
    assert "provider inference" in screen and "fixed rate" in screen
    assert "scope and terms" in screen
    assert "Stop it" not in screen and "was signed under earlier terms" not in screen
    assert refused.limit == 3_000_000


def test_menu_reports_an_unopenable_hotkey(monkeypatch, capsys, tmp_path):
    replies = iter(["nowallet", "nohotkey"])
    monkeypatch.setattr(builtins, "input", lambda prompt="": next(replies))
    parsed = miner_cli.build_parser().parse_args(["interactive", "--wallet-path", str(tmp_path)])
    assert miner_menu.main(parsed, miner_cli._keypair, Gateway()) == 2
    assert "Couldn't open that hotkey. Check the wallet and hotkey names." in capsys.readouterr().out


def test_wallet_options_alone_open_the_menu(monkeypatch):
    seen = []
    monkeypatch.setattr(miner_cli, "interactive", lambda args: seen.append(args.wallet_name) or 0)
    assert miner_cli.main(["--wallet-name", "miner"]) == 0 and seen == ["miner"]


def test_export_accepts_a_raised_pool_grant_only_with_its_signed_raises():
    from lab_arena.collection_pool import POOL_SCOPE, POOL_TERMS_HASH

    body = {"task_scope": POOL_SCOPE, "terms_sha256": POOL_TERMS_HASH, "credentials_sha256": "sha256:" + "a" * 64,
            "spend_limit_microusd": 3_000_000, "priority": 0}
    envelope = contracts.build_signed_request(
        scope=intake.SCOPE["register"], round_id=intake.scope_id("live"), hotkey=MINER.ss58_address, timestamp=1,
        sign_message=lambda m: MINER.sign(m).hex(), body=body)
    grant = str(UUID(hex=envelope["request_id"]))
    job = {"job_id": "run", "miner_hotkey": MINER.ss58_address}
    auth = dict(job, consent=envelope, registration_id=grant, mode="live", generator_calls=1, unresolved=0,
                miner_cost_microusd=25, spend_limit_microusd=53_000_000, priority=0)
    raises = {}

    def rpc(name, params):
        return raises if name == "collection_cap_increases_v1" else [auth]

    def verify():
        return collection_trajectories.verified_grants(
            SimpleNamespace(rpc=rpc), "pool-" + "1" * 64, [job], mode="live", scope=POOL_SCOPE, digest=POOL_TERMS_HASH)

    with pytest.raises(ValueError, match="original enrollment body"):
        verify()  # $53 with no signed raise
    raises[grant] = [raise_request(grant=grant, timestamp=2)]
    assert verify()["run"]["spend_limit_microusd"] == 53_000_000
    raises[grant] = [raise_request(OTHER, grant=grant, timestamp=2)]
    with pytest.raises(ValueError, match="does not continue"):
        verify()  # signed by another hotkey


def test_menu_refuses_a_new_limit_above_the_maximum(monkeypatch, capsys):
    code, screen = drive(monkeypatch, capsys, ["", "", "1", "$20,000", "1e100", "", "6"], Gateway())
    assert code == 0
    assert "The most one submission can have is $10,000.00." in screen and "Enter a dollar amount, like $20." in screen
    assert "Traceback" not in screen and "agreement" not in screen


@pytest.mark.parametrize("missing_cap", [False, True])
@pytest.mark.parametrize("status, returned_id, confirmed", [
    ("revoked", GRANT, True), ("revoked", RESEARCH, False), ("enrolled", GRANT, False),
    (None, GRANT, False), ("revoked", None, False),
])
def test_menu_confirms_only_the_selected_grant(monkeypatch, capsys, status, returned_id, confirmed, missing_cap):
    class StopGateway(Gateway):
        def entries(self):
            rows = super().entries()
            if missing_cap:
                del rows[0]["spend_limit_microusd"]
            return rows

        def post(self, url, *, json, **kwargs):
            if url.endswith("/statement"):
                return super().post(url, json=json, **kwargs)
            assert url.endswith("/revoke") and json["body"] == {"registration_id": GRANT}
            return SimpleNamespace(status_code=200, json=lambda: {"status": status, "registration_id": returned_id})

    code, screen = drive(monkeypatch, capsys, ["", "", "5", "1", "yes", "q"], StopGateway())
    assert code == 0
    assert ("Stopped." in screen) is confirmed
    assert GRANT in screen and RESEARCH in screen
    assert ("Cap unavailable" in screen) is missing_cap
    assert "$5.00 limit" in screen
    assert ("collection-statement" in screen) is not confirmed


def test_interrupted_pilot_revoke_points_to_the_pilot_statement(monkeypatch, capsys):
    def post(url, *, json, **kwargs):
        assert url.endswith("/revoke") and json["body"] == {"registration_id": GRANT}
        raise KeyboardInterrupt

    monkeypatch.setattr(requests, "post", post)
    try:
        assert miner_cli.main([
            "collection-revoke", "--mode", "pilot", "--registration-id", GRANT,
            "--hotkey-uri", "//CapIncreaseMiner",
        ]) == 130
    except KeyboardInterrupt:
        pytest.fail("the command leaked the interrupt")
    output = capsys.readouterr()
    assert not output.out and GRANT in output.err and "collection-statement --mode pilot" in output.err


@pytest.mark.parametrize("choice, answers, action", [
    ("5", ["1", "yes"], "revoke"),
    ("4", ["1", "50", "yes"], "increase"),
])
def test_interrupted_menu_change_leaves_the_selected_id_and_reconciliation_step(
        monkeypatch, capsys, choice, answers, action):
    sent = []

    class InterruptedGateway(Gateway):
        def post(self, url, *, json, **kwargs):
            if url.endswith("/statement"):
                return super().post(url, json=json, **kwargs)
            assert url.endswith("/" + action)
            sent.append(json["body"]["registration_id"])
            raise KeyboardInterrupt

    code, screen = drive(monkeypatch, capsys, ["", "", choice, *answers], InterruptedGateway())
    assert code == 130 and sent == [GRANT]
    assert "Stopped." not in screen and "Done." not in screen and "Nothing changed" not in screen
    assert screen.count(f"unconfirmed for {GRANT}") == 1 and "collection-statement --mode live" in screen


def test_view_signed_allowance_and_payments_without_new_requests(monkeypatch, capsys):
    class Receipts(Gateway):
        def post(self, url, *, json, **kwargs):
            response = super().post(url, json=json, **kwargs)
            rows = response.json()
            rows["weight_targets"] = [
                {"epoch": 27224, "quote_microusd": 15034, "target_microusd": None,
                 "payment": {"status": "awaiting_signature"}},
                {"epoch": 27223, "quote_microusd": 10192, "target_microusd": 9000,
                 "payment": {"status": "pending_receipt", "observed_gross_alpha_rao": "123456"}},
                {"epoch": 27221, "quote_microusd": 1497, "target_microusd": 1497,
                 "payment": {"status": "confirmed", "paid_alpha_rao": "4504626",
                             "distribution_epoch": 27222, "block": 9804636}},
            ]
            response.json = lambda: rows
            return response

    gateway = Receipts()
    code, screen = drive(monkeypatch, capsys, ["", "", "3", "6"], gateway)
    assert code == 0 and gateway.statements == 1
    assert "$0.088408 of cap left" in screen and "provider balance" in screen
    assert "27224   $0.015034 estimate   Awaiting signature" in screen
    assert "27223   $0.009000 target   Awaiting receipt" in screen and "123456" not in screen
    assert "27221   $0.001497 target   Paid 0.004504626 ALPHA in epoch 27222" in screen
    assert not gateway.raises



@pytest.mark.parametrize("status,paid,epoch,expected", [
    ("confirmed", "0", 11, "Paid 0.000000000 ALPHA in epoch 11"),
    ("confirmed", "2160000", 13, "Payment unavailable"),
    ("confirmed", "99999999999999999999", 11, "Payment unavailable"),
    ("confirmed", "1", 11.0, "Payment unavailable"),
    ("confirmed", "x", 11, "Payment unavailable"),
    ("under_review", "100", 11, "Under review"),
    ("unavailable", "100", 11, "Payment unavailable"),
])
def test_payment_needs_matching_final_receipt(status, paid, epoch, expected):
    assert miner_menu._payment_label(10, dict(status=status, paid_alpha_rao=paid,
                                     distribution_epoch=epoch)) == expected


def test_subcent_authorization_is_not_rounded_down_at_enrollment_or_on_review(monkeypatch, capsys):
    limit = collection_cli.daily_cap("0.004999")
    assert collection_cli.dollars(limit) == "$0.004999"
    code, screen = drive(monkeypatch, capsys, ["", "", "3", "6"], Gateway(limit=limit, left=1))
    assert code == 0 and "$0.004999 limit" in screen and "$0.000001 of cap left" in screen
    assert "$0.00 limit" not in screen
