import argparse
import importlib.util
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest


PATH = Path(__file__).resolve().parents[1] / "scripts" / "configure_lab_arena_production.py"
PINNED_BASELINE_URL = "https://github.com/leadpoet/leadpoet-sales-agent/archive/" + "b" * 40 + ".tar.gz"
SPEC = importlib.util.spec_from_file_location("configure_lab_arena_production", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def args():
    return argparse.Namespace(
        bucket="arena-bucket",
        scorer_image="registry.example/team/scorer:production",
        runner_hotkey="runner-key",
        baseline_hotkey="baseline-key",
        chain_endpoint="wss://chain.example",
        api_base_url="https://gateway.example",
        arena_signing_key_hash="sha256:" + "a" * 64,
        network="finney",
        netuid=71,
        daily_cutoff_utc=0,
    )


def existing():
    return {
        "OPENROUTER_API_KEY": "openrouter-secret",
        "SCRAPINGDOG_API_KEY": "scrapingdog-secret",
        "DEEPLINE_API_KEY": "deepline-secret",
        "SUPABASE_URL": "https://db.example",
        "SUPABASE_ANON_KEY": "anon-secret",
    }


def service_key():
    return "sb_secret_scoped-test-value"


@pytest.mark.parametrize("origin", ["https://db.example", "https://gateway.subnet71.com"])
def test_gateway_configuration_uses_existing_aliases_and_disables_rewards(origin):
    values = existing()
    values["SUPABASE_URL"] = origin
    updates = MODULE.gateway_updates(values, args(), service_key())
    assert updates["LAB_ARENA_MODE"] == "live"
    assert updates["LAB_ARENA_REWARDS_ENABLED"] == "false"
    assert updates["LAB_ARENA_OPENROUTER_API_KEY"] == "openrouter-secret"
    assert updates["LAB_ARENA_SUPABASE_URL"] == origin


def test_gateway_nonsecret_configuration_derives_registry_repository():
    updates = MODULE.gateway_nonsecret_updates(args())
    assert updates["LAB_ARENA_REGISTRY_REPOSITORY"] == "registry.example/team/scorer"
    assert updates["LAB_ARENA_DAILY_CUTOFF_UTC"] == "0"


def test_daily_cutoff_accepts_hour_six_and_rejects_out_of_range(tmp_path):
    parsed = MODULE.build_parser().parse_args(["--allowed-account", "493765492819", "--daily-cutoff-utc", "6"])
    assert parsed.daily_cutoff_utc == 6
    parsed.prepare_runner = True
    parsed.apply = False
    parsed.ssh_key = tmp_path / "key"
    parsed.ssh_key.write_text("x")
    MODULE._validate_args(parsed)
    configured = args()
    configured.daily_cutoff_utc = 6
    assert MODULE.gateway_nonsecret_updates(configured)["LAB_ARENA_DAILY_CUTOFF_UTC"] == "6"
    parsed.daily_cutoff_utc = 24
    with pytest.raises(MODULE.ConfigurationError, match="between 0 and 23"):
        MODULE._validate_args(parsed)


@pytest.mark.parametrize("value,expected", [
    ("2026-09-13T00:00:00Z", "2026-09-13T00:00:00+00:00"),
    ("2026-09-13T00:00:00+05:30", "2026-09-13T00:00:00+05:30"),
    ("", ""),
])
def test_benchmark_disclosure_timestamp_accepts_timezone_aware_or_empty(value, expected):
    assert MODULE._validate_benchmark_disclosure_from(value) == expected


@pytest.mark.parametrize("value", [
    "2026-09-13T00:00:00",
    "2026-09-13",
    "not-a-timestamp",
    "2026-09-13T00:00:00Z\n",
    "2026-09-13T00:00:00Z\r",
    "2026-09-13T00:00:00Z\x00",
])
def test_benchmark_disclosure_timestamp_rejects_naive_or_malformed(value):
    with pytest.raises(MODULE.ConfigurationError, match="benchmark disclosure timestamp"):
        MODULE._validate_benchmark_disclosure_from(value)


@pytest.mark.parametrize("value,expected", [
    ("2026-09-13T00:00:00Z", "2026-09-13T00:00:00+00:00"),
    ("2026-09-13T00:00:00+05:30", "2026-09-13T00:00:00+05:30"),
    ("", ""),
])
def test_contacts_from_timestamp_accepts_timezone_aware_or_empty(value, expected):
    assert MODULE._validate_contacts_from(value) == expected


@pytest.mark.parametrize("value", [
    "2026-09-13T00:00:00",
    "2026-09-13",
    "not-a-timestamp",
    "2026-09-13T00:00:00Z\n",
    "2026-09-13T00:00:00Z\x00",
])
def test_contacts_from_timestamp_rejects_naive_or_malformed(value):
    with pytest.raises(MODULE.ConfigurationError, match="contact activation timestamp"):
        MODULE._validate_contacts_from(value)


def test_benchmark_disclosure_scope_updates_only_one_key(monkeypatch, tmp_path, capsys):
    key = tmp_path / "ssh.pem"
    key.write_text("fixture")
    calls = []
    monkeypatch.setattr(MODULE, "_configure_secret", lambda request, **_authority: calls.append((request["secret_id"], request)) or {"ok": True})
    assert MODULE.main([
        "--benchmark-disclosure-from", "2026-09-13T00:00:00Z", "--check",
        "--allowed-account", "493765492819", "--ssh-key", str(key),
    ]) == 0
    assert len(calls) == 1
    request = calls[0][1]
    assert calls[0][0] == MODULE.GATEWAY_SECRET
    assert request["role"] == "benchmark_disclosure_only"
    assert request["updates"] == {"LAB_ARENA_BENCHMARK_DISCLOSURE_FROM": "2026-09-13T00:00:00+00:00"}
    assert request["aliases"] == {}
    assert "service_key" not in request
    assert request["apply"] is False
    assert json.loads(capsys.readouterr().out)["ok"] is True


def test_benchmark_disclosure_scope_requires_no_other_scope():
    with pytest.raises(SystemExit):
        MODULE.build_parser().parse_args([
            "--benchmark-disclosure-from", "2026-09-13T00:00:00Z",
            "--scorer-image-only", "--allowed-account", "493765492819",
        ])


def test_openrouter_concurrency_scope_targets_only_gateway(monkeypatch, tmp_path, capsys):
    key = tmp_path / "ssh.pem"
    key.write_text("fixture")
    calls = []
    monkeypatch.setattr(MODULE, "_configure_secret", lambda request, **_authority: calls.append((request["secret_id"], request)) or {"ok": True})
    assert MODULE.main([
        "--openrouter-max-concurrency", "200", "--check",
        "--allowed-account", "493765492819", "--ssh-key", str(key),
    ]) == 0
    assert calls == [(MODULE.GATEWAY_SECRET, {
        "secret_id": MODULE.GATEWAY_SECRET,
        "allowed_accounts": ["493765492819"],
        "apply": False, "role": "openrouter_concurrency_only", "aliases": {},
        "updates": {"LAB_ARENA_OPENROUTER_MAX_CONCURRENCY": "200"},
    })]
    assert json.loads(capsys.readouterr().out)["ok"] is True


@pytest.mark.parametrize("options", [
    ["--openrouter-max-concurrency", "0"],
    ["--openrouter-max-concurrency", "201"],
    ["--openrouter-max-concurrency", "4.0"],
    ["--openrouter-max-concurrency", "4", "--scorer-image-only"],
])
def test_openrouter_concurrency_cli_rejects_invalid_or_mixed_scope(options):
    with pytest.raises(SystemExit):
        MODULE.build_parser().parse_args(options + ["--allowed-account", "493765492819"])


def test_openrouter_concurrency_apply_requires_existing_authorization(monkeypatch, tmp_path, capsys):
    key = tmp_path / "ssh.pem"
    key.write_text("fixture")
    monkeypatch.delenv(MODULE.AUTH_ENV, raising=False)
    monkeypatch.setattr(MODULE, "_configure_secret", lambda *a: pytest.fail("unauthorized remote call"))
    assert MODULE.main([
        "--openrouter-max-concurrency", "4", "--apply",
        "--allowed-account", "493765492819", "--ssh-key", str(key),
    ]) == 2
    assert MODULE.AUTH_ENV in capsys.readouterr().err


def test_contacts_scopes_are_mutually_exclusive():
    with pytest.raises(SystemExit):
        MODULE.build_parser().parse_args([
            "--contacts-from", "2026-09-13T00:00:00Z",
            "--contacts-generation", "enabled", "--allowed-account", "493765492819",
        ])
    with pytest.raises(SystemExit):
        MODULE.build_parser().parse_args([
            "--contacts-from", "2026-09-13T00:00:00Z",
            "--benchmark-disclosure-from", "2026-09-13T00:00:00Z",
            "--allowed-account", "493765492819",
        ])


@pytest.mark.parametrize("option,role,updates", [
    (["--signal-judgment-from", "2026-10-20T00:00:00Z"], "signal_judgment_from_only",
     {"LAB_ARENA_SIGNAL_JUDGMENT_FROM": "2026-10-20T00:00:00+00:00"}),
    (["--signal-judgment-from", ""], "signal_judgment_from_only",
     {"LAB_ARENA_SIGNAL_JUDGMENT_FROM": ""}),
    (
        ["--company-judgment-from", "2026-10-19T00:00:00Z"],
        "company_judgment_from_only",
        {"LAB_ARENA_COMPANY_JUDGMENT_FROM": "2026-10-19T00:00:00+00:00"},
    ),
    (
        ["--company-judgment-from", ""],
        "company_judgment_from_only",
        {"LAB_ARENA_COMPANY_JUDGMENT_FROM": ""},
    ),
    (
        ["--company-quality-from", "2026-09-13T00:00:00Z"],
        "company_quality_from_only",
        {"LAB_ARENA_COMPANY_QUALITY_FROM": "2026-09-13T00:00:00+00:00"},
    ),
    (
        ["--company-quality-from", ""],
        "company_quality_from_only",
        {"LAB_ARENA_COMPANY_QUALITY_FROM": ""},
    ),
    (
        ["--intent-details-from", "2026-09-15T00:00:00Z"],
        "intent_details_from_only",
        {"LAB_ARENA_INTENT_DETAILS_FROM": "2026-09-15T00:00:00+00:00"},
    ),
    (
        ["--intent-details-from", ""],
        "intent_details_from_only",
        {"LAB_ARENA_INTENT_DETAILS_FROM": ""},
    ),
    (
        ["--reasoning-capture-from", "2026-10-21T00:00:00Z",
         "--reasoning-baseline-source-sha256", "sha256:" + "a" * 64,
         "--reasoning-baseline-source-url", PINNED_BASELINE_URL],
        "reasoning_capture_from_only",
        {"LAB_ARENA_REASONING_CAPTURE_FROM": "2026-10-21T00:00:00+00:00",
         "LAB_ARENA_REASONING_BASELINE_SOURCE_SHA256": "sha256:" + "a" * 64,
         "LAB_ARENA_REASONING_BASELINE_SOURCE_URL": PINNED_BASELINE_URL},
    ),
    (
        ["--reasoning-capture-from", ""],
        "reasoning_capture_from_only",
        {"LAB_ARENA_REASONING_CAPTURE_FROM": ""},
    ),
    (
        ["--contacts-from", "2026-09-13T00:00:00Z"],
        "contacts_from_only",
        {"LAB_ARENA_CONTACTS_FROM": "2026-09-13T00:00:00+00:00"},
    ),
    (
        ["--contacts-from", ""],
        "contacts_from_only",
        {"LAB_ARENA_CONTACTS_FROM": ""},
    ),
    (
        ["--contacts-generation", "enabled"],
        "contacts_generation_only",
        {"LAB_ARENA_CONTACTS_GENERATION_ENABLED": "true"},
    ),
    (
        ["--contacts-generation", "disabled"],
        "contacts_generation_only",
        {"LAB_ARENA_CONTACTS_GENERATION_ENABLED": "false"},
    ),
])
def test_contacts_scope_updates_only_one_key(monkeypatch, tmp_path, capsys, option, role, updates):
    key = tmp_path / "ssh.pem"
    key.write_text("fixture")
    calls = []
    monkeypatch.setattr(MODULE, "_configure_secret", lambda request, **_authority: calls.append((request["secret_id"], request)) or {"ok": True})
    assert MODULE.main(option + ["--check", "--allowed-account", "493765492819", "--ssh-key", str(key)]) == 0
    assert len(calls) == 1
    request = calls[0][1]
    assert request["role"] == role
    assert request["updates"] == updates
    assert request["aliases"] == {}
    assert "service_key" not in request
    assert request["apply"] is False
    assert json.loads(capsys.readouterr().out)["ok"] is True


def test_scorer_image_only_requires_a_digest_pinned_registry_reference(tmp_path):
    key = tmp_path / "key"
    key.write_text("fixture")
    valid = "registry.example/team/scorer:v2@sha256:" + "a" * 64
    parsed = MODULE.build_parser().parse_args([
        "--scorer-image-only", "--scorer-image", valid,
        "--allowed-account", "493765492819", "--ssh-key", str(key),
    ])
    MODULE._validate_args(parsed)
    for image in (
        "registry.example/team/scorer:v2",
        "registry.example/team/scorer@sha256:short",
        "scorer@sha256:" + "a" * 64,
        "registry.example/@sha256:" + "a" * 64,
    ):
        parsed.scorer_image = image
        with pytest.raises(MODULE.ConfigurationError, match="scorer image"):
            MODULE._validate_args(parsed)


def test_scorer_image_only_scope_is_mutually_exclusive():
    with pytest.raises(SystemExit):
        MODULE.build_parser().parse_args([
            "--scorer-image-only", "--testnet-proxy", "enabled",
            "--allowed-account", "493765492819",
        ])


def test_scorer_image_only_check_updates_only_the_scorer_image(monkeypatch, tmp_path, capsys):
    key = tmp_path / "key"
    key.write_text("fixture")
    image = "registry.example/team/scorer@sha256:" + "b" * 64
    calls = []
    monkeypatch.setattr(MODULE, "_read_fd", lambda fd: pytest.fail("must not read service key"))
    monkeypatch.setattr(MODULE, "_configure_secret", lambda request, **_authority: calls.append((request["secret_id"], request)) or {"ok": True})
    assert MODULE.main([
        "--scorer-image-only", "--scorer-image", image, "--check",
        "--allowed-account", "493765492819", "--ssh-key", str(key),
    ]) == 0
    assert len(calls) == 1
    assert calls[0][0] == MODULE.GATEWAY_SECRET
    assert calls[0][1]["role"] == "scorer_image_only"
    assert calls[0][1]["updates"] == {"LAB_ARENA_SCORER_IMAGE": image}
    assert calls[0][1]["aliases"] == {}
    assert calls[0][1]["apply"] is False
    assert json.loads(capsys.readouterr().out)["ok"] is True


def test_scorer_image_only_apply_keeps_authorization_gate_and_scope(monkeypatch, tmp_path):
    key = tmp_path / "key"
    key.write_text("fixture")
    image = "registry.example/team/scorer@sha256:" + "c" * 64
    monkeypatch.delenv(MODULE.AUTH_ENV, raising=False)
    monkeypatch.setattr(MODULE, "_configure_secret", lambda *args: pytest.fail("unauthorized remote call"))
    assert MODULE.main([
        "--scorer-image-only", "--scorer-image", image, "--apply",
        "--allowed-account", "493765492819", "--ssh-key", str(key),
    ]) == 2


def test_scorer_image_only_apply_sends_exactly_one_target(monkeypatch, tmp_path):
    key = tmp_path / "key"
    key.write_text("fixture")
    image = "registry.example/team/scorer@sha256:" + "d" * 64
    calls = []
    monkeypatch.setenv(MODULE.AUTH_ENV, "1")
    monkeypatch.setattr(MODULE, "_configure_secret", lambda request, **_authority: calls.append((request["secret_id"], request)) or {"ok": True, "applied": True})
    assert MODULE.main([
        "--scorer-image-only", "--scorer-image", image, "--apply",
        "--allowed-account", "493765492819", "--ssh-key", str(key),
    ]) == 0
    assert len(calls) == 1
    assert calls[0][1]["apply"] is True
    assert set(calls[0][1]["updates"]) == {"LAB_ARENA_SCORER_IMAGE"}


def test_validator_uses_protected_hotkey_and_persistent_arena_state():
    updates = MODULE.validator_updates(args())
    assert not any("WALLET" in name or "HOTKEY_NAME" in name for name in updates)
    assert updates["LAB_ARENA_VALIDATOR_STATE_DIR"] == "/var/lib/leadpoet/arena-validator"
    assert updates["LAB_ARENA_SIGNING_KEY_HASH"] == "sha256:" + "a" * 64


@pytest.mark.parametrize("missing", [
    "OPENROUTER_API_KEY", "SCRAPINGDOG_API_KEY", "DEEPLINE_API_KEY",
    "SUPABASE_URL",
])
def test_gateway_configuration_rejects_missing_existing_values(missing):
    values = existing()
    values[missing] = ""
    with pytest.raises(MODULE.ConfigurationError, match="required existing value"):
        MODULE.gateway_updates(values, args(), service_key())


def test_gateway_configuration_rejects_malformed_service_key():
    with pytest.raises(MODULE.ConfigurationError, match="service key is malformed"):
        MODULE.gateway_updates(existing(), args(), "not-a-scoped-key")


def test_document_merge_preserves_unrelated_json_and_dotenv_content():
    encoded, kind = MODULE.update_document('{"KEEP":"same","LAB_ARENA_MODE":"off"}', {"LAB_ARENA_MODE": "live"})
    assert kind == "json"
    assert json.loads(encoded) == {"KEEP": "same", "LAB_ARENA_MODE": "live"}

    encoded, kind = MODULE.update_document("# keep me\nexport KEEP='same value'\nLAB_ARENA_MODE=off\n", {"LAB_ARENA_MODE": "live"})
    assert kind == "dotenv"
    assert "# keep me" in encoded
    assert "export KEEP='same value'" in encoded
    assert "export LAB_ARENA_MODE=live" in encoded


def test_secret_configuration_never_starts_ssh_or_aws_subprocess(monkeypatch, tmp_path, capsys):
    from scripts import production_secret_operator
    client = _MemorySecrets("export KEEP=same\n")
    monkeypatch.setattr(production_secret_operator, "secret_operator_client",
                        lambda **kwargs: (client, "493765492819"))
    monkeypatch.setattr(MODULE.subprocess, "run", lambda *a, **k: pytest.fail("secret subprocess"))
    result = MODULE._configure_secret({
        "secret_id": MODULE.GATEWAY_SECRET, "allowed_accounts": ["493765492819"],
        "apply": True, "role": "testnet_proxy", "aliases": {},
        "updates": {"LAB_ARENA_TESTNET_ENABLED": "true"},
    })
    assert result["applied"] is True
    assert "KEEP=same" in client.state["versions"][client.state["current"]]
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("selection,expected", [("enabled", "true"), ("disabled", "false")])
def test_testnet_proxy_configuration_changes_only_the_route(monkeypatch, tmp_path, selection, expected):
    key = tmp_path / "key"
    key.write_text("fixture")
    requests_seen = []

    def ssh(request, **_authority):
        requests_seen.append(request)
        return {"ok": True, "applied": request["apply"]}

    monkeypatch.setattr(MODULE, "_configure_secret", ssh)
    assert MODULE.main([
        "--testnet-proxy", selection, "--allowed-account", "493765492819",
        "--ssh-key", str(key), "--check",
    ]) == 0
    assert len(requests_seen) == 1
    assert requests_seen[0]["updates"] == {"LAB_ARENA_TESTNET_ENABLED": expected}
    assert requests_seen[0]["aliases"] == {}
    assert requests_seen[0]["apply"] is False
    assert "service_key" not in requests_seen[0]


def test_testnet_proxy_apply_keeps_the_existing_authorization_gate(monkeypatch, tmp_path):
    key = tmp_path / "key"
    key.write_text("fixture")
    monkeypatch.delenv(MODULE.AUTH_ENV, raising=False)
    monkeypatch.setattr(MODULE, "_configure_secret", lambda *args: pytest.fail("unauthorized remote call"))
    assert MODULE.main([
        "--testnet-proxy", "enabled", "--allowed-account", "493765492819",
        "--ssh-key", str(key), "--apply",
    ]) == 2


def test_testnet_proxy_scope_cannot_be_mixed_with_credential_configuration():
    with pytest.raises(SystemExit):
        MODULE.build_parser().parse_args([
            "--testnet-proxy", "enabled", "--miner-credentials-only",
            "--allowed-account", "493765492819",
        ])


@pytest.mark.parametrize("encoded", [False, True])
def test_testnet_proxy_remote_apply_preserves_mainnet_configuration(tmp_path, encoded):
    values = {"LAB_ARENA_MODE": "live", "LAB_ARENA_CREDENTIAL_KMS_KEY_ID": "keep-key",
              "KEEP": "same", "LAB_ARENA_TESTNET_ENABLED": "false"}
    raw = json.dumps(values) if encoded else "\n".join(k + "=" + v for k, v in values.items())
    updated = _run_request_with_fake_client(tmp_path, raw, request_override={
        "role": "testnet_proxy", "updates": {"LAB_ARENA_TESTNET_ENABLED": "true"},
        "aliases": {},
    })
    if encoded:
        assert json.loads(updated) == dict(values, LAB_ARENA_TESTNET_ENABLED="true")
    else:
        assert "LAB_ARENA_MODE=live" in updated
        assert "LAB_ARENA_CREDENTIAL_KMS_KEY_ID=keep-key" in updated
        assert "KEEP=same" in updated
        assert "export LAB_ARENA_TESTNET_ENABLED=true" in updated


def test_runner_wallet_dry_run_does_not_generate_and_apply_is_shell_quoted(monkeypatch, tmp_path):
    seen = []

    def run(command, **kwargs):
        seen.append(command)
        return argparse.Namespace(returncode=0, stdout='{"ok":true,"exists":false,"created":false}', stderr="")

    monkeypatch.setattr(MODULE.subprocess, "run", run)
    result = MODULE._prepare_runner_wallet("host", tmp_path / "key", apply=False)
    assert result == {"ok": True, "exists": False, "created": False}
    parsed = shlex.split(seen[0][-1])
    assert parsed == ["sudo", "/home/ec2-user/venv311/bin/python3", "-c", MODULE._RUNNER_WALLET_REMOTE, "0"]
    assert 'if not exists and not bool(int(sys.argv[1]))' in MODULE._RUNNER_WALLET_REMOTE
    assert "generate_mnemonic" in MODULE._RUNNER_WALLET_REMOTE
    assert '"ss58_address": address' in MODULE._RUNNER_WALLET_REMOTE
    assert "redirect_stdout(sink)" in MODULE._RUNNER_WALLET_REMOTE


class _MemorySecrets:
    def __init__(self, raw):
        self.state = {"current": "initial", "versions": {"initial": raw}}
        self.puts = []
        self.reads = 0

    def get_secret_value(self, **kwargs):
        self.reads += 1
        version = kwargs.get("VersionId", self.state["current"])
        return {"VersionId": version, "SecretString": self.state["versions"][version]}

    def put_secret_value(self, **kwargs):
        self.puts.append(kwargs)
        version = kwargs["ClientRequestToken"]
        self.state["versions"][version] = kwargs["SecretString"]
        assert kwargs["VersionStages"] == ["AWSCURRENT"]
        self.state["current"] = version
        return {"VersionId": version}


def _run_request_with_fake_client(tmp_path, raw, *, expect_success=True, return_state=False, request_override=None):
    client = _MemorySecrets(raw)
    request = {
        "secret_id": MODULE.GATEWAY_SECRET,
        "allowed_accounts": ["493765492819"],
        "apply": True,
        "role": "gateway",
        "updates": {"LAB_ARENA_MODE": "live"},
        "service_key": "sb_secret_scoped-test",
        "aliases": {
            "OPENROUTER_API_KEY": "LAB_ARENA_OPENROUTER_API_KEY",
            "SCRAPINGDOG_API_KEY": "LAB_ARENA_SCRAPINGDOG_API_KEY",
            "DEEPLINE_API_KEY": "LAB_ARENA_DEEPLINE_API_KEY",
            "SUPABASE_URL": "LAB_ARENA_SUPABASE_URL",
        },
    }
    if request_override:
        request.update(request_override)
    try:
        result = MODULE._configure_secret_request(request, client=client, account="493765492819")
    except MODULE.ConfigurationError as exc:
        assert not expect_success
        assert client.puts == []
        assert client.state == {"current": "initial", "versions": {"initial": raw}}
        return {"ok": False, "code": str(exc)}
    assert expect_success
    if return_state:
        return result, client.state
    return client.state["versions"][client.state["current"]]


def _ranked_harness_request(*, apply=True, updates=None, **overrides):
    request = {
        "secret_id": MODULE.GATEWAY_SECRET,
        "allowed_accounts": ["493765492819"],
        "apply": apply,
        "role": "ranked_harness_only",
        "aliases": {},
        "updates": {MODULE.RANKED_HARNESS_KEY: MODULE.RANKED_HARNESS_PATH},
    }
    if updates is not None:
        request["updates"] = updates
    request.update(overrides)
    return request


@pytest.mark.parametrize("encoded", [False, True])
@pytest.mark.parametrize("apply", [False, True])
def test_operator_ranked_harness_preserves_unrelated_values(encoded, apply):
    source = {
        "KEEP": "fixture-sensitive-value",
        "LAB_ARENA_MODE": "live",
        MODULE.RANKED_HARNESS_KEY: "/old/pinned/harness",
    }
    raw = (json.dumps(source, separators=(",", ":")) if encoded else
           "".join(f"export {key}={entry}\n" for key, entry in source.items()))
    client = _MemorySecrets(raw)
    result = MODULE._configure_secret_request(
        _ranked_harness_request(apply=apply), client=client, account="493765492819"
    )
    assert result["changed_keys"] == [MODULE.RANKED_HARNESS_KEY]
    assert result["applied"] is apply
    assert client.state["versions"]["initial"] == raw
    if not apply:
        assert client.puts == [] and client.state["current"] == "initial"
        return
    assert len(client.puts) == 1
    updated = client.state["versions"][client.state["current"]]
    expected = {**source, MODULE.RANKED_HARNESS_KEY: MODULE.RANKED_HARNESS_PATH}
    if encoded:
        assert json.loads(updated) == expected
    else:
        assert updated == "".join(f"export {key}={entry}\n" for key, entry in expected.items())
    assert "fixture-sensitive-value" not in json.dumps(result)


@pytest.mark.parametrize("override, expected", [
    ({"secret_id": MODULE.VALIDATOR_SECRET}, "ranked_harness_scope_invalid"),
    ({"updates": {"WRONG_KEY": MODULE.RANKED_HARNESS_PATH}}, "ranked_harness_scope_invalid"),
    ({"updates": {MODULE.RANKED_HARNESS_KEY: "/tmp/not-pinned"}}, "ranked_harness_path_invalid"),
    ({"updates": {MODULE.RANKED_HARNESS_KEY: MODULE.RANKED_HARNESS_PATH, "KEEP": "changed"}}, "ranked_harness_scope_invalid"),
    ({"aliases": {"SOURCE": MODULE.RANKED_HARNESS_KEY}}, "ranked_harness_scope_invalid"),
    ({"service_key": "sb_secret_forbidden"}, "ranked_harness_scope_invalid"),
    ({"role": "gateway"}, "ranked_harness_scope_invalid"),
    ({"role": "gateway", "updates": {"LAB_ARENA_MODE": "live"},
      "aliases": {"KEEP": MODULE.RANKED_HARNESS_KEY}, "service_key": "sb_secret_fixture"},
     "ranked_harness_scope_invalid"),
])
def test_operator_ranked_harness_rejects_scope_expansion_without_write(override, expected):
    raw = json.dumps({"KEEP": "same"})
    client = _MemorySecrets(raw)
    with pytest.raises(MODULE.ConfigurationError, match=expected):
        MODULE._configure_secret_request(
            _ranked_harness_request(**override), client=client, account="493765492819"
        )
    assert client.puts == []
    assert client.state == {"current": "initial", "versions": {"initial": raw}}


def test_operator_rejects_unknown_secret_role_without_write():
    raw = json.dumps({"KEEP": "same"})
    client = _MemorySecrets(raw)
    with pytest.raises(MODULE.ConfigurationError, match="secret_role_invalid"):
        MODULE._configure_secret_request(
            _ranked_harness_request(role="unknown", updates={"UNRESTRICTED": "value"}),
            client=client,
            account="493765492819",
        )
    assert client.puts == []


def test_ranked_harness_cli_routes_only_pinned_gateway_key(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(
        MODULE,
        "_configure_secret",
        lambda request, **authority: calls.append((request, authority)) or {"ok": True},
    )
    assert MODULE.main([
        "--ranked-harness", "--check", "--allowed-account", "493765492819",
        "--aws-profile", "fixture-profile",
    ]) == 0
    assert calls == [({
        "secret_id": MODULE.GATEWAY_SECRET,
        "allowed_accounts": ["493765492819"],
        "apply": False,
        "role": "ranked_harness_only",
        "aliases": {},
        "updates": {MODULE.RANKED_HARNESS_KEY: MODULE.RANKED_HARNESS_PATH},
    }, {"profile": "fixture-profile"})]
    assert json.loads(capsys.readouterr().out)["ok"] is True


def test_ranked_harness_apply_keeps_authorization_gate(monkeypatch, capsys):
    monkeypatch.delenv(MODULE.AUTH_ENV, raising=False)
    monkeypatch.setattr(MODULE, "_configure_secret", lambda *args, **kwargs: pytest.fail("unauthorized remote call"))
    assert MODULE.main([
        "--ranked-harness", "--apply", "--allowed-account", "493765492819",
    ]) == 2
    assert MODULE.AUTH_ENV in capsys.readouterr().err


def test_ranked_harness_scope_is_mutually_exclusive():
    with pytest.raises(SystemExit):
        MODULE.build_parser().parse_args([
            "--ranked-harness", "--collection-mode", "pilot",
            "--allowed-account", "493765492819",
        ])


def test_operator_fake_aws_preserves_space_values_and_identical_unrelated_duplicates(tmp_path):
    raw = "SSH_CLIENT=10.0.0.1 123 22\nREPEAT=same\nREPEAT=same\nOPENROUTER_API_KEY=or\nSCRAPINGDOG_API_KEY=sd\nDEEPLINE_API_KEY=deep\nSUPABASE_URL=https://db.example\nSUPABASE_ANON_KEY=anon\n"
    updated = _run_request_with_fake_client(tmp_path, raw)
    assert "SSH_CLIENT=10.0.0.1 123 22\n" in updated
    assert updated.count("REPEAT=same\n") == 2
    assert "export LAB_ARENA_OPENROUTER_API_KEY=or\n" in updated


def test_operator_fake_aws_preserves_json_alias_source_keys(tmp_path):
    source = {"OPENROUTER_API_KEY": "or", "SCRAPINGDOG_API_KEY": "sd", "DEEPLINE_API_KEY": "deep", "SUPABASE_URL": "https://db.example", "SUPABASE_ANON_KEY": "anon", "KEEP": "same"}
    updated = json.loads(_run_request_with_fake_client(tmp_path, json.dumps(source, separators=(",", ":"))))
    assert updated["OPENROUTER_API_KEY"] == "or"
    assert updated["LAB_ARENA_OPENROUTER_API_KEY"] == "or"
    assert updated["KEEP"] == "same"


def test_operator_fake_aws_rejects_duplicate_target_key(tmp_path):
    raw = "LAB_ARENA_MODE=off\nLAB_ARENA_MODE=off\nOPENROUTER_API_KEY=or\nSCRAPINGDOG_API_KEY=sd\nDEEPLINE_API_KEY=deep\nSUPABASE_URL=https://db.example\nSUPABASE_ANON_KEY=anon\n"
    result = _run_request_with_fake_client(tmp_path, raw, expect_success=False)
    assert result == {"ok": False, "code": "target_key_duplicate"}


def test_operator_fake_aws_noops_when_current_document_already_matches(tmp_path):
    source = {
        "OPENROUTER_API_KEY": "or", "SCRAPINGDOG_API_KEY": "sd",
        "DEEPLINE_API_KEY": "deep", "SUPABASE_URL": "https://db.example",
        "SUPABASE_ANON_KEY": "anon", "LAB_ARENA_MODE": "live",
        "LAB_ARENA_OPENROUTER_API_KEY": "or", "LAB_ARENA_SCRAPINGDOG_API_KEY": "sd",
        "LAB_ARENA_DEEPLINE_API_KEY": "deep", "LAB_ARENA_SUPABASE_URL": "https://db.example",
        "LAB_ARENA_SERVICE_KEY": "sb_secret_scoped-test",
    }
    raw = json.dumps(source, separators=(",", ":"))
    result, state = _run_request_with_fake_client(tmp_path, raw, return_state=True)
    assert result["unchanged"] is True
    assert state == {"current": "initial", "versions": {"initial": raw}}


def test_operator_scorer_image_scope_updates_only_the_scorer_key(tmp_path):
    source = {"KEEP": "same", "LAB_ARENA_MODE": "live", "LAB_ARENA_SCORER_IMAGE": "old"}
    updated = json.loads(_run_request_with_fake_client(
        tmp_path, json.dumps(source), request_override={
            "role": "scorer_image_only", "updates": {
                "LAB_ARENA_SCORER_IMAGE": "registry.example/team/scorer@sha256:" + "e" * 64,
            }, "aliases": {}, "service_key": "",
        }
    ))
    assert updated["LAB_ARENA_SCORER_IMAGE"].endswith("e" * 64)
    assert updated["KEEP"] == "same"
    assert updated["LAB_ARENA_MODE"] == "live"


def test_operator_scorer_image_scope_rejects_unrelated_targets(tmp_path):
    result = _run_request_with_fake_client(
        tmp_path, json.dumps({"KEEP": "same"}), expect_success=False,
        request_override={
            "role": "scorer_image_only", "updates": {
                "LAB_ARENA_SCORER_IMAGE": "new", "KEEP": "must-not-change",
            }, "aliases": {}, "service_key": "",
        }
    )
    assert result == {"ok": False, "code": "scorer_image_scope_invalid"}


@pytest.mark.parametrize("encoded", [False, True])
@pytest.mark.parametrize("apply", [False, True])
def test_operator_openrouter_concurrency_preserves_secret_and_reports_only_metadata(tmp_path, encoded, apply):
    source = {"KEEP": "fixture-sensitive-value", "LAB_ARENA_REWARDS_ENABLED": "true",
              "LAB_ARENA_MODE": "live", "LAB_ARENA_OPENROUTER_MAX_CONCURRENCY": "2"}
    raw = json.dumps(source, separators=(",", ":")) if encoded else "".join(f"export {k}={v}\n" for k, v in source.items())
    result, state = _run_request_with_fake_client(tmp_path, raw, return_state=True, request_override={
        "role": "openrouter_concurrency_only", "aliases": {}, "service_key": "",
        "apply": apply, "updates": {"LAB_ARENA_OPENROUTER_MAX_CONCURRENCY": "200"},
    })
    assert result["changed_keys"] == ["LAB_ARENA_OPENROUTER_MAX_CONCURRENCY"]
    assert result["applied"] is apply
    assert "fixture-sensitive-value" not in json.dumps(result)
    assert state["versions"]["initial"] == raw
    updated = state["versions"][state["current"]]
    if not apply:
        assert state["current"] == "initial" and len(state["versions"]) == 1
    elif encoded:
        assert json.loads(updated) == {**source, "LAB_ARENA_OPENROUTER_MAX_CONCURRENCY": "200"}
    else:
        assert updated == raw.replace("MAX_CONCURRENCY=2", "MAX_CONCURRENCY=200")


@pytest.mark.parametrize("value", ["0", "201", "4.0", "04", "4\n", "", 4, True])
def test_operator_openrouter_concurrency_rejects_invalid_values_without_write(tmp_path, value):
    result = _run_request_with_fake_client(tmp_path, '{}', expect_success=False, request_override={
        "role": "openrouter_concurrency_only", "aliases": {}, "service_key": "",
        "updates": {"LAB_ARENA_OPENROUTER_MAX_CONCURRENCY": value},
    })
    assert result == {"ok": False, "code": "openrouter_concurrency_invalid"}


@pytest.mark.parametrize("extra", [
    {"secret_id": MODULE.VALIDATOR_SECRET},
    {"aliases": {"OPENROUTER_API_KEY": "LAB_ARENA_OPENROUTER_API_KEY"}},
    {"service_key": "sb_secret_fixture"},
    {"updates": {"LAB_ARENA_OPENROUTER_MAX_CONCURRENCY": "4", "LAB_ARENA_REWARDS_ENABLED": "false"}},
])
def test_operator_openrouter_concurrency_rejects_scope_expansion(tmp_path, extra):
    result = _run_request_with_fake_client(tmp_path, '{}', expect_success=False, request_override={
        "role": "openrouter_concurrency_only", "aliases": {}, "service_key": "",
        "updates": {"LAB_ARENA_OPENROUTER_MAX_CONCURRENCY": "4"}, **extra,
    })
    assert result == {"ok": False, "code": "openrouter_concurrency_scope_invalid"}


def test_operator_openrouter_concurrency_noops_without_new_version(tmp_path):
    raw = '{"KEEP":"same","LAB_ARENA_OPENROUTER_MAX_CONCURRENCY":"4"}'
    result, state = _run_request_with_fake_client(tmp_path, raw, return_state=True, request_override={
        "role": "openrouter_concurrency_only", "aliases": {}, "service_key": "",
        "updates": {"LAB_ARENA_OPENROUTER_MAX_CONCURRENCY": "4"},
    })
    assert result["unchanged"] is True and result["applied"] is False
    assert state == {"current": "initial", "versions": {"initial": raw}}


def test_operator_benchmark_disclosure_scope_updates_only_target(tmp_path):
    source = {
        "KEEP": "same",
        "LAB_ARENA_MODE": "live",
        "LAB_ARENA_BENCHMARK_DISCLOSURE_FROM": "old",
    }
    updated = json.loads(_run_request_with_fake_client(
        tmp_path, json.dumps(source), request_override={
            "role": "benchmark_disclosure_only",
            "updates": {
                "LAB_ARENA_BENCHMARK_DISCLOSURE_FROM": "2026-09-13T00:00:00Z",
            },
            "aliases": {},
            "service_key": "",
        }
    ))
    assert updated == {
        "KEEP": "same",
        "LAB_ARENA_MODE": "live",
        "LAB_ARENA_BENCHMARK_DISCLOSURE_FROM": "2026-09-13T00:00:00+00:00",
    }


@pytest.mark.parametrize("request_override", [
    {
        "updates": {
            "LAB_ARENA_BENCHMARK_DISCLOSURE_FROM": "2026-09-13T00:00:00Z",
            "KEEP": "must-not-change",
        },
        "aliases": {},
        "service_key": "",
    },
    {
        "updates": {"LAB_ARENA_BENCHMARK_DISCLOSURE_FROM": "2026-09-13T00:00:00Z"},
        "aliases": {"SOURCE": "TARGET"},
        "service_key": "",
    },
    {
        "updates": {"LAB_ARENA_BENCHMARK_DISCLOSURE_FROM": "2026-09-13T00:00:00Z"},
        "aliases": {},
        "service_key": "sb_secret_forbidden",
    },
])
def test_operator_benchmark_disclosure_scope_rejects_extra_fields(tmp_path, request_override):
    result = _run_request_with_fake_client(
        tmp_path,
        json.dumps({"KEEP": "same"}),
        expect_success=False,
        request_override={"role": "benchmark_disclosure_only", **request_override},
    )
    assert result == {"ok": False, "code": "benchmark_disclosure_scope_invalid"}


@pytest.mark.parametrize("value", [
    "2026-09-13T00:00:00",
    "2026-09-13T00:00:00Z\n",
    "not-a-timestamp",
])
def test_operator_benchmark_disclosure_scope_rejects_invalid_timestamp(tmp_path, value):
    result = _run_request_with_fake_client(
        tmp_path,
        json.dumps({"KEEP": "same"}),
        expect_success=False,
        request_override={
            "role": "benchmark_disclosure_only",
            "updates": {"LAB_ARENA_BENCHMARK_DISCLOSURE_FROM": value},
            "aliases": {},
            "service_key": "",
        },
    )
    assert result == {"ok": False, "code": "benchmark_disclosure_timestamp_invalid"}


def test_operator_contacts_from_scope_updates_only_target_and_uses_cas(tmp_path):
    source = {
        "KEEP": "same",
        "LAB_ARENA_MODE": "live",
        "LAB_ARENA_CONTACTS_FROM": "old",
    }
    result, state = _run_request_with_fake_client(
        tmp_path,
        json.dumps(source),
        return_state=True,
        request_override={
            "role": "contacts_from_only",
            "updates": {"LAB_ARENA_CONTACTS_FROM": "2026-09-13T00:00:00Z"},
            "aliases": {},
            "service_key": "",
        },
    )
    assert result["changed_keys"] == ["LAB_ARENA_CONTACTS_FROM"]
    assert result["before_version"] == "initial"
    assert result["applied"] is True
    assert state["current"] != "initial"
    updated = json.loads(state["versions"][state["current"]])
    assert updated == {
        "KEEP": "same",
        "LAB_ARENA_MODE": "live",
        "LAB_ARENA_CONTACTS_FROM": "2026-09-13T00:00:00+00:00",
    }


@pytest.mark.parametrize("selection,expected", [("enabled", "true"), ("disabled", "false")])
def test_operator_contacts_generation_scope_preserves_unrelated_values(tmp_path, selection, expected):
    updated = json.loads(_run_request_with_fake_client(
        tmp_path,
        json.dumps({"KEEP": "same", "LAB_ARENA_MODE": "live"}),
        request_override={
            "role": "contacts_generation_only",
            "updates": {"LAB_ARENA_CONTACTS_GENERATION_ENABLED": expected},
            "aliases": {},
            "service_key": "",
        },
    ))
    assert updated == {
        "KEEP": "same",
        "LAB_ARENA_MODE": "live",
        "LAB_ARENA_CONTACTS_GENERATION_ENABLED": expected,
    }


@pytest.mark.parametrize("encoded", [False, True])
@pytest.mark.parametrize("apply", [False, True])
@pytest.mark.parametrize("value", ["true", "false"])
def test_operator_weekly_slot_decay_preserves_every_other_env_key(encoded, apply, value):
    source = {
        "KEEP": "fixture-sensitive-value", "LAB_ARENA_MODE": "live",
        "LAB_ARENA_REWARDS_ENABLED": "true", "LAB_ARENA_CONTACTS_GENERATION_ENABLED": "false",
        "LAB_ARENA_WEEKLY_SLOT_DECAY_ENABLED": "false" if value == "true" else "true",
    }
    raw = (json.dumps(source, separators=(",", ":")) if encoded else
           "".join(f"export {key}={entry}\n" for key, entry in source.items()))
    client = _MemorySecrets(raw)
    result = MODULE._configure_secret_request({
        "secret_id": MODULE.GATEWAY_SECRET, "allowed_accounts": ["493765492819"],
        "apply": apply, "role": "weekly_slot_decay_only", "aliases": {},
        "updates": {"LAB_ARENA_WEEKLY_SLOT_DECAY_ENABLED": value},
    }, client=client, account="493765492819")
    assert result["changed_keys"] == ["LAB_ARENA_WEEKLY_SLOT_DECAY_ENABLED"]
    assert result["applied"] is apply
    assert "fixture-sensitive-value" not in json.dumps(result)
    assert client.state["versions"]["initial"] == raw
    if not apply:
        assert client.puts == [] and client.state["current"] == "initial"
    else:
        assert len(client.puts) == 1
        updated = client.state["versions"][client.state["current"]]
        expected = {**source, "LAB_ARENA_WEEKLY_SLOT_DECAY_ENABLED": value}
        if encoded:
            assert json.loads(updated) == expected
        else:
            assert updated == "".join(f"export {key}={entry}\n" for key, entry in expected.items())


@pytest.mark.parametrize("extra", [
    {"secret_id": MODULE.VALIDATOR_SECRET},
    {"role": "gateway"},
    {"role": "validator"},
    {"role": "contacts_generation_only"},
    {"role": "unknown"},
    {"aliases": {"SOURCE": "TARGET"}},
    {"service_key": "sb_secret_fixture"},
    {"updates": {}},
    {"updates": {"WRONG_KEY": "true"}},
    {"updates": {"LAB_ARENA_WEEKLY_SLOT_DECAY_ENABLED": "true", "KEEP": "changed"}},
    {"role": "gateway", "updates": {"LAB_ARENA_MODE": "live"},
     "aliases": {"KEEP": "LAB_ARENA_WEEKLY_SLOT_DECAY_ENABLED"},
     "service_key": "sb_secret_fixture"},
])
def test_operator_weekly_slot_decay_rejects_wrong_secret_key_or_role(extra):
    client = _MemorySecrets('{"KEEP":"same"}')
    request = {
        "secret_id": MODULE.GATEWAY_SECRET, "allowed_accounts": ["493765492819"],
        "apply": True, "role": "weekly_slot_decay_only", "aliases": {},
        "updates": {"LAB_ARENA_WEEKLY_SLOT_DECAY_ENABLED": "true"}, **extra,
    }
    with pytest.raises(MODULE.ConfigurationError, match="weekly_slot_decay_scope_invalid"):
        MODULE._configure_secret_request(request, client=client, account="493765492819")
    assert client.puts == []
    assert client.state == {"current": "initial", "versions": {"initial": '{"KEEP":"same"}'}}


@pytest.mark.parametrize("value", [True, False, 1, None, {}, "TRUE", "1", "enabled", "true\n", ""])
def test_operator_weekly_slot_decay_rejects_non_boolean_strings(value):
    client = _MemorySecrets('{}')
    with pytest.raises(MODULE.ConfigurationError, match="weekly_slot_decay_invalid"):
        MODULE._configure_secret_request({
            "secret_id": MODULE.GATEWAY_SECRET, "allowed_accounts": ["493765492819"],
            "apply": True, "role": "weekly_slot_decay_only", "aliases": {},
            "updates": {"LAB_ARENA_WEEKLY_SLOT_DECAY_ENABLED": value},
        }, client=client, account="493765492819")
    assert client.puts == []


@pytest.mark.parametrize("selection,value", [("enabled", "true"), ("disabled", "false")])
@pytest.mark.parametrize("apply", [False, True])
def test_weekly_slot_decay_cli_routes_only_the_gateway_key(monkeypatch, capsys, selection, value, apply):
    monkeypatch.setenv(MODULE.AUTH_ENV, "1")
    calls = []
    monkeypatch.setattr(MODULE, "_configure_secret", lambda request, **authority: calls.append((request, authority)) or {"ok": True})
    assert MODULE.main([
        "--weekly-slot-decay", selection, "--apply" if apply else "--check",
        "--allowed-account", "493765492819", "--aws-profile", "fixture-profile",
    ]) == 0
    assert calls == [({
        "secret_id": MODULE.GATEWAY_SECRET, "allowed_accounts": ["493765492819"],
        "apply": apply, "role": "weekly_slot_decay_only", "aliases": {},
        "updates": {"LAB_ARENA_WEEKLY_SLOT_DECAY_ENABLED": value},
    }, {"profile": "fixture-profile"})]
    assert json.loads(capsys.readouterr().out)["ok"] is True


@pytest.mark.parametrize("options", [
    ["--weekly-slot-decay", "true"],
    ["--weekly-slot-decay", "enabled", "--contacts-generation", "enabled"],
    ["--weekly-slot-decay", "disabled", "--scorer-image-only"],
])
def test_weekly_slot_decay_cli_rejects_invalid_or_mixed_scope(options):
    with pytest.raises(SystemExit):
        MODULE.build_parser().parse_args(options + ["--allowed-account", "493765492819"])


def test_weekly_slot_decay_apply_requires_existing_authorization(monkeypatch, capsys):
    monkeypatch.delenv(MODULE.AUTH_ENV, raising=False)
    monkeypatch.setattr(MODULE, "_configure_secret", lambda *a, **k: pytest.fail("unauthorized remote call"))
    assert MODULE.main([
        "--weekly-slot-decay", "enabled", "--apply", "--allowed-account", "493765492819",
    ]) == 2
    assert MODULE.AUTH_ENV in capsys.readouterr().err


@pytest.mark.parametrize("role,updates,extra", [
    (
        "contacts_from_only",
        {"LAB_ARENA_CONTACTS_FROM": "2026-09-13T00:00:00Z", "KEEP": "must-not-change"},
        {"aliases": {}, "service_key": ""},
    ),
    (
        "contacts_from_only",
        {"LAB_ARENA_CONTACTS_FROM": "2026-09-13T00:00:00Z"},
        {"aliases": {"SOURCE": "TARGET"}, "service_key": ""},
    ),
    (
        "contacts_generation_only",
        {"LAB_ARENA_CONTACTS_GENERATION_ENABLED": "true", "KEEP": "must-not-change"},
        {"aliases": {}, "service_key": ""},
    ),
    (
        "contacts_generation_only",
        {"LAB_ARENA_CONTACTS_GENERATION_ENABLED": "true"},
        {"aliases": {}, "service_key": "sb_secret_forbidden"},
    ),
])
def test_operator_contacts_scopes_reject_extra_fields(tmp_path, role, updates, extra):
    result = _run_request_with_fake_client(
        tmp_path,
        json.dumps({"KEEP": "same"}),
        expect_success=False,
        request_override={"role": role, "updates": updates, **extra},
    )
    assert result == {
        "ok": False,
        "code": "contacts_from_scope_invalid" if role == "contacts_from_only" else "contacts_generation_scope_invalid",
    }


@pytest.mark.parametrize("value", [
    "2026-09-13T00:00:00",
    "2026-09-13T00:00:00Z\n",
    "not-a-timestamp",
])
def test_operator_contacts_from_scope_rejects_invalid_timestamp(tmp_path, value):
    result = _run_request_with_fake_client(
        tmp_path,
        json.dumps({"KEEP": "same"}),
        expect_success=False,
        request_override={
            "role": "contacts_from_only",
            "updates": {"LAB_ARENA_CONTACTS_FROM": value},
            "aliases": {},
            "service_key": "",
        },
    )
    assert result == {"ok": False, "code": "contacts_from_timestamp_invalid"}


def test_prepare_runner_is_standalone_and_does_not_read_or_write_config(monkeypatch, tmp_path, capsys):
    key = tmp_path / "ssh.pem"
    key.write_text("test")
    monkeypatch.setenv(MODULE.AUTH_ENV, "1")
    monkeypatch.setattr(MODULE, "_check_remote_account", lambda *a, **k: {"ok": True, "account": "493765492819"})
    monkeypatch.setattr(MODULE, "_prepare_runner_wallet", lambda *a, **k: {"ok": True, "created": True, "ss58_address": "public"})
    monkeypatch.setattr(MODULE, "_read_fd", lambda fd: pytest.fail("must not read service key"))
    monkeypatch.setattr(MODULE, "_configure_secret", lambda *a, **k: pytest.fail("must not access env secrets"))
    result = MODULE.main([
        "--prepare-runner", "--apply", "--allowed-account", "493765492819",
        "--ssh-key", str(key),
    ])
    assert result == 0
    output = json.loads(capsys.readouterr().out)
    assert output["runner_wallet"]["ss58_address"] == "public"


def test_service_uses_configured_registry_client_for_scorer():
    source = (Path(__file__).resolve().parents[1] / "lab_arena" / "wiring.py").read_text()
    scorer_block = source[source.index("# The trusted scorer"):source.index("defaults = RoundDefaults")]
    assert "registry = registry_client_from_environment()" in scorer_block
    assert "registry = images.RegistryClient()" not in scorer_block


def test_miner_credentials_scope_changes_only_requested_kms_key(tmp_path):
    source = {"LAB_ARENA_CREDENTIAL_KMS_KEY_ID": "alias/existing-key",
              "LAB_ARENA_MODE": "live", "LAB_ARENA_DAILY_CUTOFF_UTC": "6",
              "LAB_ARENA_SERVICE_KEY": "sb_secret_unchanged"}
    updated = json.loads(_run_request_with_fake_client(
        tmp_path, json.dumps(source), request_override={
            "role": "miner_credentials", "updates": {"LAB_ARENA_CREDENTIAL_KMS_KEY_ID": "alias/new-key"}, "service_key": "",
            "aliases": {},
        }))
    assert updated == dict(source, LAB_ARENA_CREDENTIAL_KMS_KEY_ID="alias/new-key")


def test_miner_credentials_scope_does_not_require_service_key_or_touch_validator(monkeypatch, tmp_path, capsys):
    key = tmp_path / "ssh.pem"
    key.write_text("test")
    calls = []
    monkeypatch.setattr(MODULE, "_read_fd", lambda fd: pytest.fail("must not read service key"))
    monkeypatch.setattr(MODULE, "_configure_secret", lambda request, **_authority: calls.append((request["secret_id"], request)) or {"ok": True})
    assert MODULE.main(["--miner-credentials-only", "--check", "--allowed-account", "493765492819", "--ssh-key", str(key)]) == 0
    assert len(calls) == 1 and calls[0][0] == MODULE.GATEWAY_SECRET
    assert calls[0][1]["updates"] == {} and calls[0][1]["apply"] is False
    assert calls[0][1]["aliases"] == {}
    assert json.loads(capsys.readouterr().out)["ok"] is True


def test_miner_credentials_can_be_disabled_without_changing_other_configuration(monkeypatch, tmp_path):
    key = tmp_path / "ssh.pem"
    key.write_text("test")
    calls = []
    monkeypatch.setattr(MODULE, "_configure_secret", lambda request, **_authority: calls.append(request) or {"ok": True})
    assert MODULE.main(["--miner-credentials-only", "--miner-credential-kms-key-id", "", "--check", "--allowed-account", "493765492819", "--ssh-key", str(key)]) == 0
    assert calls[0]["updates"] == {"LAB_ARENA_CREDENTIAL_KMS_KEY_ID": ""}
    assert calls[0]["aliases"] == {}


@pytest.mark.parametrize("value", ["2026-09-13T00:00:00Z", ""])
def test_operator_company_quality_activation_preserves_other_settings(tmp_path, value):
    initial = {"KEEP": "same", "LAB_ARENA_CONTACTS_FROM": "2026-09-12T00:00:00Z", "LAB_ARENA_MODE": "live"}
    updated = json.loads(_run_request_with_fake_client(
        tmp_path, json.dumps(initial), request_override={
            "role": "company_quality_from_only",
            "updates": {"LAB_ARENA_COMPANY_QUALITY_FROM": value},
            "aliases": {}, "service_key": "",
        },
    ))
    assert updated == {**initial, "LAB_ARENA_COMPANY_QUALITY_FROM": value.replace("Z", "+00:00")}


@pytest.mark.parametrize("value", ["2026-10-19T00:00:00Z", ""])
def test_operator_company_cache_activation_preserves_grading_and_image(tmp_path, value):
    initial = {
        "KEEP": "same", "LAB_ARENA_COMPANY_QUALITY_FROM": "",
        "LAB_ARENA_SCORER_IMAGE": "keep-image", "LAB_ARENA_MODE": "live",
    }
    updated = json.loads(_run_request_with_fake_client(
        tmp_path, json.dumps(initial), request_override={
            "role": "company_judgment_from_only",
            "updates": {"LAB_ARENA_COMPANY_JUDGMENT_FROM": value},
            "aliases": {}, "service_key": "",
        },
    ))
    assert updated == {**initial, "LAB_ARENA_COMPANY_JUDGMENT_FROM": value.replace("Z", "+00:00")}


@pytest.mark.parametrize("overrides,expected", [
    ({"updates": {"LAB_ARENA_COMPANY_JUDGMENT_FROM": "2026-10-19T00:00:00"}}, "company_judgment_from_timestamp_invalid"),
    ({"updates": {"LAB_ARENA_COMPANY_JUDGMENT_FROM": "2026-10-19T00:00:00Z", "KEEP": "changed"}}, "company_judgment_from_scope_invalid"),
    ({"secret_id": "leadpoet/prod/validator/env"}, "company_judgment_from_scope_invalid"),
])
def test_operator_company_cache_activation_rejects_invalid_scope(tmp_path, overrides, expected):
    request = {
        "role": "company_judgment_from_only",
        "updates": {"LAB_ARENA_COMPANY_JUDGMENT_FROM": "2026-10-19T00:00:00Z"},
        "aliases": {}, "service_key": "", **overrides,
    }
    result = _run_request_with_fake_client(
        tmp_path, json.dumps({"KEEP": "same"}), expect_success=False,
        request_override=request,
    )
    assert result == {"ok": False, "code": expected}


def test_company_cache_activation_cannot_change_quality_at_same_time():
    with pytest.raises(SystemExit):
        MODULE.build_parser().parse_args([
            "--company-judgment-from", "2026-10-19T00:00:00Z",
            "--company-quality-from", "2026-10-19T00:00:00Z",
            "--allowed-account", "493765492819",
        ])


@pytest.mark.parametrize("value", ["2026-09-15T00:00:00Z", ""])
def test_operator_intent_details_activation_preserves_other_settings(tmp_path, value):
    initial = {
        "KEEP": "same",
        "LAB_ARENA_CONTACTS_FROM": "2026-09-12T00:00:00Z",
        "LAB_ARENA_MODE": "live",
    }
    updated = json.loads(_run_request_with_fake_client(
        tmp_path, json.dumps(initial), request_override={
            "role": "intent_details_from_only",
            "updates": {"LAB_ARENA_INTENT_DETAILS_FROM": value},
            "aliases": {}, "service_key": "",
        },
    ))
    assert updated == {
        **initial,
        "LAB_ARENA_INTENT_DETAILS_FROM": value.replace("Z", "+00:00"),
    }


@pytest.mark.parametrize("updates,expected", [
    ({"LAB_ARENA_COMPANY_QUALITY_FROM": "2026-09-13T00:00:00"}, "company_quality_from_timestamp_invalid"),
    ({"LAB_ARENA_COMPANY_QUALITY_FROM": "2026-09-13T00:00:00Z", "KEEP": "changed"}, "company_quality_from_scope_invalid"),
])
def test_operator_company_quality_activation_rejects_bad_scope_or_timestamp(tmp_path, updates, expected):
    result = _run_request_with_fake_client(
        tmp_path, json.dumps({"KEEP": "same"}), expect_success=False,
        request_override={"role": "company_quality_from_only", "updates": updates, "aliases": {}, "service_key": ""},
    )
    assert result == {"ok": False, "code": expected}


@pytest.mark.parametrize("updates,expected", [
    ({"LAB_ARENA_INTENT_DETAILS_FROM": "2026-09-15T00:00:00"}, "intent_details_from_timestamp_invalid"),
    ({"LAB_ARENA_INTENT_DETAILS_FROM": "2026-09-15T00:00:00Z", "KEEP": "changed"}, "intent_details_from_scope_invalid"),
])
def test_operator_intent_details_activation_rejects_bad_scope_or_timestamp(tmp_path, updates, expected):
    result = _run_request_with_fake_client(
        tmp_path, json.dumps({"KEEP": "same"}), expect_success=False,
        request_override={"role": "intent_details_from_only", "updates": updates, "aliases": {}, "service_key": ""},
    )
    assert result == {"ok": False, "code": expected}


@pytest.mark.parametrize("value", ["2026-10-21T00:00:00Z", ""])
def test_operator_reasoning_capture_activation_preserves_other_settings(tmp_path, value):
    initial = {"KEEP": "same", "LAB_ARENA_INTENT_DETAILS_FROM": "2026-09-15T00:00:00+00:00",
               "LAB_ARENA_SCORER_IMAGE": "keep-image", "LAB_ARENA_MODE": "live"}
    updated = json.loads(_run_request_with_fake_client(
        tmp_path, json.dumps(initial), request_override={
            "role": "reasoning_capture_from_only",
            "updates": {"LAB_ARENA_REASONING_CAPTURE_FROM": value,
                        **({"LAB_ARENA_REASONING_BASELINE_SOURCE_SHA256": "sha256:" + "a" * 64,
                            "LAB_ARENA_REASONING_BASELINE_SOURCE_URL": PINNED_BASELINE_URL}
                           if value else {})},
            "aliases": {}, "service_key": "",
        },
    ))
    assert updated == {**initial, "LAB_ARENA_REASONING_CAPTURE_FROM": value.replace("Z", "+00:00"),
                       "LAB_ARENA_REASONING_BASELINE_SOURCE_SHA256":
                       "sha256:" + "a" * 64 if value else "",
                       "LAB_ARENA_REASONING_BASELINE_SOURCE_URL": PINNED_BASELINE_URL if value else ""}


@pytest.mark.parametrize("updates,expected", [
    ({"LAB_ARENA_REASONING_CAPTURE_FROM": "2026-10-21T00:00:00",
      "LAB_ARENA_REASONING_BASELINE_SOURCE_SHA256": "sha256:" + "a" * 64,
      "LAB_ARENA_REASONING_BASELINE_SOURCE_URL": PINNED_BASELINE_URL},
     "reasoning_capture_from_timestamp_invalid"),
    ({"LAB_ARENA_REASONING_CAPTURE_FROM": "2026-10-21T00:00:00Z", "KEEP": "changed"},
     "reasoning_capture_from_scope_invalid"),
    ({"LAB_ARENA_REASONING_CAPTURE_FROM": "2026-10-21T00:00:00Z",
      "LAB_ARENA_REASONING_BASELINE_SOURCE_SHA256": "sha256:" + "a" * 64,
      "LAB_ARENA_REASONING_BASELINE_SOURCE_URL": "https://example.org/archive/" + "b" * 40 + ".tar.gz"},
     "reasoning_baseline_source_url_invalid"),
])
def test_operator_reasoning_capture_activation_rejects_bad_scope_or_timestamp(tmp_path, updates, expected):
    result = _run_request_with_fake_client(
        tmp_path, json.dumps({"KEEP": "same"}), expect_success=False,
        request_override={"role": "reasoning_capture_from_only", "updates": updates, "aliases": {}, "service_key": ""},
    )
    assert result == {"ok": False, "code": expected}


def test_reasoning_activation_requires_tested_baseline_digest():
    args = MODULE.build_parser().parse_args([
        "--allowed-account", "493765492819", "--reasoning-capture-from", "2026-10-21T00:00:00Z",
    ])
    with pytest.raises(MODULE.ConfigurationError, match="tested baseline source sha256"):
        MODULE._validate_args(args)


def test_reasoning_activation_requires_pinned_baseline_url():
    args = MODULE.build_parser().parse_args([
        "--allowed-account", "493765492819", "--reasoning-capture-from", "2026-10-21T00:00:00Z",
        "--reasoning-baseline-source-sha256", "sha256:" + "a" * 64,
    ])
    with pytest.raises(MODULE.ConfigurationError, match="pinned baseline source URL"):
        MODULE._validate_args(args)


@pytest.mark.parametrize("value", ["2026-10-19T00:00:00Z", ""])
def test_operator_signal_cache_activation_preserves_grading_and_image(tmp_path, value):
    initial = {
        "KEEP": "same", "LAB_ARENA_COMPANY_QUALITY_FROM": "",
        "LAB_ARENA_SCORER_IMAGE": "keep-image", "LAB_ARENA_MODE": "live",
    }
    updated = json.loads(_run_request_with_fake_client(
        tmp_path, json.dumps(initial), request_override={
            "role": "signal_judgment_from_only",
            "updates": {"LAB_ARENA_SIGNAL_JUDGMENT_FROM": value},
            "aliases": {}, "service_key": "",
        },
    ))
    assert updated == {**initial, "LAB_ARENA_SIGNAL_JUDGMENT_FROM": value.replace("Z", "+00:00")}


@pytest.mark.parametrize("overrides,expected", [
    ({"updates": {"LAB_ARENA_SIGNAL_JUDGMENT_FROM": "2026-10-19T00:00:00"}}, "signal_judgment_from_timestamp_invalid"),
    ({"updates": {"LAB_ARENA_SIGNAL_JUDGMENT_FROM": "2026-10-19T00:00:00Z", "KEEP": "changed"}}, "signal_judgment_from_scope_invalid"),
    ({"secret_id": "leadpoet/prod/validator/env"}, "signal_judgment_from_scope_invalid"),
])
def test_operator_signal_cache_activation_rejects_invalid_scope(tmp_path, overrides, expected):
    request = {
        "role": "signal_judgment_from_only",
        "updates": {"LAB_ARENA_SIGNAL_JUDGMENT_FROM": "2026-10-19T00:00:00Z"},
        "aliases": {}, "service_key": "", **overrides,
    }
    result = _run_request_with_fake_client(
        tmp_path, json.dumps({"KEEP": "same"}), expect_success=False,
        request_override=request,
    )
    assert result == {"ok": False, "code": expected}


def test_signal_cache_activation_cannot_change_quality_at_same_time():
    with pytest.raises(SystemExit):
        MODULE.build_parser().parse_args([
            "--signal-judgment-from", "2026-10-19T00:00:00Z",
            "--company-quality-from", "2026-10-19T00:00:00Z",
            "--allowed-account", "493765492819",
        ])


def _testnet_request():
    return {
        "secret_id": MODULE.GATEWAY_SECRET,
        "allowed_accounts": ["493765492819"], "apply": True,
        "role": "testnet_proxy", "aliases": {},
        "updates": {"LAB_ARENA_TESTNET_ENABLED": "true"},
    }


@pytest.mark.parametrize("changed", ["VersionId", "SecretString"])
def test_operator_prewrite_race_keeps_concurrent_state_without_a_write(changed):
    client = _MemorySecrets("export KEEP=same\n")
    get = client.get_secret_value
    def raced(**kwargs):
        value = get(**kwargs)
        if client.reads == 2:
            value[changed] = "concurrent"
        return value
    client.get_secret_value = raced
    with pytest.raises(MODULE.ConfigurationError, match="version_race"):
        MODULE._configure_secret_request(_testnet_request(), client=client, account="493765492819")
    assert client.puts == []


@pytest.mark.parametrize("changed", ["VersionId", "SecretString"])
def test_operator_postwrite_mismatch_is_reported_without_another_write(changed):
    client = _MemorySecrets("export KEEP=same\n")
    get = client.get_secret_value
    def corrupt(**kwargs):
        value = get(**kwargs)
        if client.reads == 3:
            value[changed] = "unexpected"
        return value
    client.get_secret_value = corrupt
    with pytest.raises(MODULE.ConfigurationError, match="post_apply_mismatch"):
        MODULE._configure_secret_request(_testnet_request(), client=client, account="493765492819")
    assert len(client.puts) == 1


def test_operator_account_and_secret_scope_are_checked_before_read():
    client = _MemorySecrets("export KEEP=same\n")
    with pytest.raises(MODULE.ConfigurationError, match="account_not_allowed"):
        MODULE._configure_secret_request(_testnet_request(), client=client, account="187445349696")
    request = dict(_testnet_request(), secret_id="unrelated/secret")
    with pytest.raises(MODULE.ConfigurationError, match="secret_scope_invalid"):
        MODULE._configure_secret_request(request, client=client, account="493765492819")
    assert client.reads == 0 and client.puts == []


def test_secret_cli_uses_temporary_operator_without_ssh_key_or_subprocess(monkeypatch, tmp_path, capsys):
    from scripts import production_secret_operator
    seen = []
    client = _MemorySecrets("export KEEP=same\n")
    monkeypatch.setattr(production_secret_operator, "secret_operator_client",
                        lambda **kwargs: seen.append(kwargs) or (client, "493765492819"))
    monkeypatch.setattr(MODULE.subprocess, "run", lambda *a, **k: pytest.fail("secret subprocess"))
    monkeypatch.setenv(MODULE.AUTH_ENV, "1")
    assert MODULE.main([
        "--testnet-proxy", "enabled", "--apply", "--allowed-account", "493765492819",
        "--aws-profile", "leadpoet-lab", "--ssh-key", str(tmp_path / "does-not-exist"),
    ]) == 0
    assert seen == [{"profile": "leadpoet-lab"}]
    assert len(client.puts) == 1
    assert "KEEP" not in capsys.readouterr().out


@pytest.mark.parametrize("failure", ["preflight", "apply"])
def test_full_configuration_preserves_both_preflights_and_partial_apply(monkeypatch, capsys, failure):
    calls = []
    monkeypatch.setenv(MODULE.AUTH_ENV, "1")
    monkeypatch.setattr(MODULE, "_read_fd", lambda fd: service_key())
    def configure(request, **kwargs):
        calls.append((request["secret_id"], request["apply"]))
        if request["secret_id"] == MODULE.VALIDATOR_SECRET and request["apply"] == (failure == "apply"):
            raise MODULE.ConfigurationError("aws_command_failed")
        return {"ok": True, "applied": request["apply"]}
    monkeypatch.setattr(MODULE, "_configure_secret", configure)
    assert MODULE.main([
        "--apply", "--allowed-account", "493765492819", "--service-key-fd", "99",
        "--bucket", "arena-bucket", "--scorer-image", "registry.example/scorer@sha256:" + "a" * 64,
        "--runner-hotkey", "runner", "--baseline-hotkey", "baseline",
        "--chain-endpoint", "wss://chain.example", "--api-base-url", "https://gateway.example",
        "--arena-signing-key-hash", "sha256:" + "b" * 64,
    ]) == 2
    assert calls[:2] == [(MODULE.GATEWAY_SECRET, False), (MODULE.VALIDATOR_SECRET, False)]
    if failure == "preflight":
        assert len(calls) == 2
    else:
        assert calls[2:] == [(MODULE.GATEWAY_SECRET, True), (MODULE.VALIDATOR_SECRET, True)]
    output = capsys.readouterr()
    assert service_key() not in output.out + output.err
    if failure == "apply":
        assert "apply failed after 1 target(s)" in output.err

def test_collection_enrollment_mode_changes_only_gateway_setting(monkeypatch):
    requests = []
    monkeypatch.setattr(MODULE, "_configure_secret", lambda request, **_: requests.append(request) or {"ok": True})
    assert MODULE.main(["--collection-mode", "pilot", "--check", "--allowed-account", "493765492819"]) == 0
    assert len(requests) == 1 and requests[0]["secret_id"] == MODULE.GATEWAY_SECRET
    assert requests[0]["updates"] == {"LAB_ARENA_COLLECTION_MODE": "pilot"}
    assert requests[0]["role"] == "collection_mode_only" and not requests[0]["apply"]


def test_collection_mode_survives_native_sidecar_env_loader(tmp_path, monkeypatch):
    from scripts.run_lab_arena_service import load_scoped_environment
    from lab_arena.collection_intake import mode_from_environment
    import os
    path=tmp_path/"gateway-env"
    path.write_text(json.dumps({"LAB_ARENA_COLLECTION_MODE":"pilot","UNRELATED_SECRET":"fixture"}))
    monkeypatch.delenv("LAB_ARENA_COLLECTION_MODE",raising=False)
    monkeypatch.delenv("UNRELATED_SECRET",raising=False)
    load_scoped_environment(path)
    assert mode_from_environment()=="pilot"
    assert "UNRELATED_SECRET" not in os.environ


STANDING_TOKEN = "f" * 64


@pytest.mark.parametrize("encoded", [False, True])
@pytest.mark.parametrize("apply", [False, True])
@pytest.mark.parametrize("updates", [
    {"LAB_ARENA_STANDING_VAULT": "1", "LEAD_ORDER_VAULT_CALLER_TOKEN": STANDING_TOKEN},
    {"LAB_ARENA_STANDING_VAULT": "0"},
    {"LAB_ARENA_STANDING_VAULT": "1", "LEAD_ORDER_VAULT_CALLER_TOKEN": STANDING_TOKEN,
     "LEADPOET_TOOL_REGISTRY_DIR": "/var/lib/leadpoet/tool-registry"},
])
def test_operator_standing_vault_preserves_every_other_env_key(encoded, apply, updates):
    source = {"KEEP": "fixture-sensitive-value", "LAB_ARENA_MODE": "live", "LAB_ARENA_COLLECTION_MODE": "live"}
    raw = (json.dumps(source, separators=(",", ":")) if encoded else
           "".join(f"export {key}={entry}\n" for key, entry in source.items()))
    client = _MemorySecrets(raw)
    result = MODULE._configure_secret_request({
        "secret_id": MODULE.GATEWAY_SECRET, "allowed_accounts": ["493765492819"],
        "apply": apply, "role": "standing_vault_only", "aliases": {}, "updates": dict(updates),
    }, client=client, account="493765492819")
    assert result["changed_keys"] == sorted(updates)
    assert result["applied"] is apply
    assert STANDING_TOKEN not in json.dumps(result) and "fixture-sensitive-value" not in json.dumps(result)
    assert client.state["versions"]["initial"] == raw
    if not apply:
        assert client.puts == [] and client.state["current"] == "initial"
        return
    assert len(client.puts) == 1
    updated = client.state["versions"][client.state["current"]]
    expected = {**source, **updates}
    if encoded:
        assert json.loads(updated) == expected
    else:
        assert updated == "".join(f"export {key}={entry}\n" for key, entry in expected.items())


@pytest.mark.parametrize("extra", [
    {"secret_id": MODULE.VALIDATOR_SECRET},
    {"role": "gateway"},
    {"role": "contacts_generation_only"},
    {"role": "unknown"},
    {"aliases": {"SOURCE": "TARGET"}},
    {"service_key": "sb_secret_fixture"},
    {"updates": {}},
    {"updates": {"LAB_ARENA_STANDING_VAULT": "1"}},
    {"updates": {"LAB_ARENA_STANDING_VAULT": "1", "LEAD_ORDER_VAULT_CALLER_TOKEN": STANDING_TOKEN,
                 "LEADPOET_TOOL_REGISTRY_DIR": "/tmp/untrusted"}},
    {"updates": {"LAB_ARENA_STANDING_VAULT": "0", "LEADPOET_TOOL_REGISTRY_DIR": "/var/lib/leadpoet/tool-registry"}},
    {"updates": {"LAB_ARENA_STANDING_VAULT": "true", "LEAD_ORDER_VAULT_CALLER_TOKEN": STANDING_TOKEN}},
    {"updates": {"LAB_ARENA_STANDING_VAULT": "0", "LEAD_ORDER_VAULT_CALLER_TOKEN": STANDING_TOKEN}},
    {"updates": {"LAB_ARENA_STANDING_VAULT": "1", "LEAD_ORDER_VAULT_CALLER_TOKEN": "short"}},
    {"updates": {"LAB_ARENA_STANDING_VAULT": "1", "LEAD_ORDER_VAULT_CALLER_TOKEN": "f" * 63 + "\n"}},
    {"updates": {"LAB_ARENA_STANDING_VAULT": "1", "LEAD_ORDER_VAULT_CALLER_TOKEN": "f" * 60 + " x y"}},
    {"updates": {"LAB_ARENA_STANDING_VAULT": "1", "LEAD_ORDER_VAULT_CALLER_TOKEN": STANDING_TOKEN, "KEEP": "changed"}},
    {"role": "gateway", "updates": {"LAB_ARENA_MODE": "live"},
     "aliases": {"KEEP": "LEAD_ORDER_VAULT_CALLER_TOKEN"}, "service_key": "sb_secret_fixture"},
    {"role": "collection_mode_only", "updates": {"LAB_ARENA_COLLECTION_MODE": "live", "LAB_ARENA_STANDING_VAULT": "1"}},
])
def test_operator_standing_vault_rejects_scope_expansion_without_write(extra):
    client = _MemorySecrets('{"KEEP":"same"}')
    request = {
        "secret_id": MODULE.GATEWAY_SECRET, "allowed_accounts": ["493765492819"],
        "apply": True, "role": "standing_vault_only", "aliases": {},
        "updates": {"LAB_ARENA_STANDING_VAULT": "1", "LEAD_ORDER_VAULT_CALLER_TOKEN": STANDING_TOKEN}, **extra,
    }
    with pytest.raises(MODULE.ConfigurationError, match="standing_vault_scope_invalid"):
        MODULE._configure_secret_request(request, client=client, account="493765492819")
    assert client.puts == []
    assert client.state == {"current": "initial", "versions": {"initial": '{"KEEP":"same"}'}}


@pytest.mark.parametrize("apply", [False, True])
@pytest.mark.parametrize("registry", [False, True])
def test_standing_vault_cli_reads_token_only_from_fd(monkeypatch, capsys, apply, registry):
    monkeypatch.setenv(MODULE.AUTH_ENV, "1")
    calls = []
    monkeypatch.setattr(MODULE, "_configure_secret", lambda request, **authority: calls.append((request, authority)) or {"ok": True})
    read, write = os.pipe()
    os.write(write, (STANDING_TOKEN + "\n").encode())
    os.close(write)
    try:
        assert MODULE.main([
            "--standing-vault", "enabled", "--vault-caller-token-fd", str(read),
            *(["--tool-registry"] if registry else []),
            "--apply" if apply else "--check", "--allowed-account", "493765492819", "--aws-profile", "fixture-profile",
        ]) == 0
    finally:
        os.close(read)
    assert calls == [({
        "secret_id": MODULE.GATEWAY_SECRET, "allowed_accounts": ["493765492819"],
        "apply": apply, "role": "standing_vault_only", "aliases": {},
        "updates": {"LAB_ARENA_STANDING_VAULT": "1", "LEAD_ORDER_VAULT_CALLER_TOKEN": STANDING_TOKEN,
                    **({"LEADPOET_TOOL_REGISTRY_DIR": "/var/lib/leadpoet/tool-registry"} if registry else {})},
    }, {"profile": "fixture-profile"})]
    assert STANDING_TOKEN not in capsys.readouterr().out


def test_standing_vault_cli_disable_sends_only_the_flag(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(MODULE, "_configure_secret", lambda request, **authority: calls.append(request) or {"ok": True})
    assert MODULE.main(["--standing-vault", "disabled", "--allowed-account", "493765492819"]) == 0
    assert calls[0]["updates"] == {"LAB_ARENA_STANDING_VAULT": "0"}
    assert calls[0]["role"] == "standing_vault_only" and calls[0]["apply"] is False


@pytest.mark.parametrize("options", [
    ["--standing-vault", "enabled"],
    ["--standing-vault", "disabled", "--vault-caller-token-fd", "0"],
    ["--standing-vault", "disabled", "--tool-registry"],
    ["--weekly-slot-decay", "enabled", "--vault-caller-token-fd", "0"],
])
def test_standing_vault_cli_rejects_conflicting_options(monkeypatch, capsys, options):
    monkeypatch.setattr(MODULE, "_configure_secret", lambda *a, **k: pytest.fail("unexpected remote call"))
    assert MODULE.main(options + ["--allowed-account", "493765492819"]) == 2
    expected = "--tool-registry" if "--tool-registry" in options else "--vault-caller-token-fd"
    assert expected in capsys.readouterr().err


@pytest.mark.parametrize("options", [
    ["--standing-vault", "on"],
    ["--standing-vault", "enabled", "--weekly-slot-decay", "enabled"],
    ["--standing-vault", "disabled", "--collection-mode", "live"],
])
def test_standing_vault_cli_rejects_invalid_or_mixed_scope(options):
    with pytest.raises(SystemExit):
        MODULE.build_parser().parse_args(options + ["--allowed-account", "493765492819"])


def test_standing_vault_apply_requires_existing_authorization(monkeypatch, capsys):
    monkeypatch.delenv(MODULE.AUTH_ENV, raising=False)
    monkeypatch.setattr(MODULE, "_configure_secret", lambda *a, **k: pytest.fail("unauthorized remote call"))
    assert MODULE.main(["--standing-vault", "disabled", "--apply", "--allowed-account", "493765492819"]) == 2
    assert MODULE.AUTH_ENV in capsys.readouterr().err


def _p_panel_harness_request(**overrides):
    request = {
        "secret_id": MODULE.GATEWAY_SECRET,
        "allowed_accounts": ["493765492819"],
        "apply": True,
        "role": "p_panel_harness_only",
        "aliases": {},
        "updates": {MODULE.P_PANEL_HARNESS_KEY: MODULE.P_PANEL_HARNESS_PATH},
    }
    request.update(overrides)
    return request


def test_p_panel_harness_path_is_the_worker_install_of_the_pinned_commit():
    from lab_arena import p_panel_cases
    paid = "/home/ec2-user/.local/share/leadpoet/collection/pilot/paid/"
    assert MODULE.P_PANEL_HARNESS_KEY == p_panel_cases.HARNESS_ENV
    assert MODULE.P_PANEL_HARNESS_PATH == str(p_panel_cases.harness_root(paid + "experiment-inputs"))


def test_operator_p_panel_harness_writes_only_its_key():
    raw = json.dumps({"KEEP": "fixture-sensitive-value"})
    client = _MemorySecrets(raw)
    result = MODULE._configure_secret_request(_p_panel_harness_request(), client=client, account="493765492819")
    assert result["changed_keys"] == [MODULE.P_PANEL_HARNESS_KEY] and result["applied"] is True
    updated = json.loads(client.state["versions"][client.state["current"]])
    assert updated == {"KEEP": "fixture-sensitive-value", MODULE.P_PANEL_HARNESS_KEY: MODULE.P_PANEL_HARNESS_PATH}


@pytest.mark.parametrize("override, expected", [
    ({"secret_id": MODULE.VALIDATOR_SECRET}, "p_panel_harness_scope_invalid"),
    ({"updates": {MODULE.P_PANEL_HARNESS_KEY: "/tmp/not-pinned"}}, "p_panel_harness_path_invalid"),
    ({"updates": {MODULE.P_PANEL_HARNESS_KEY: MODULE.P_PANEL_HARNESS_PATH, "KEEP": "changed"}},
     "p_panel_harness_scope_invalid"),
    ({"aliases": {"SOURCE": MODULE.P_PANEL_HARNESS_KEY}}, "p_panel_harness_scope_invalid"),
    ({"service_key": "sb_secret_forbidden"}, "p_panel_harness_scope_invalid"),
    ({"role": "gateway"}, "p_panel_harness_scope_invalid"),
    ({"role": "ranked_harness_only"}, "ranked_harness_scope_invalid"),
    ({"role": "ranked_harness_only", "updates": {MODULE.RANKED_HARNESS_KEY: MODULE.RANKED_HARNESS_PATH,
                                                 MODULE.P_PANEL_HARNESS_KEY: MODULE.P_PANEL_HARNESS_PATH}},
     "ranked_harness_scope_invalid"),
])
def test_operator_p_panel_harness_rejects_scope_expansion_without_write(override, expected):
    raw = json.dumps({"KEEP": "same"})
    client = _MemorySecrets(raw)
    with pytest.raises(MODULE.ConfigurationError, match=expected):
        MODULE._configure_secret_request(_p_panel_harness_request(**override), client=client, account="493765492819")
    assert client.puts == []


def test_p_panel_harness_cli_routes_only_pinned_gateway_key(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(MODULE, "_configure_secret",
                        lambda request, **authority: calls.append((request, authority)) or {"ok": True})
    assert MODULE.main(["--p-panel-harness", "--check", "--allowed-account", "493765492819",
                        "--aws-profile", "fixture-profile"]) == 0
    assert calls == [(_p_panel_harness_request(apply=False), {"profile": "fixture-profile"})]
    with pytest.raises(SystemExit):
        MODULE.build_parser().parse_args(["--p-panel-harness", "--ranked-harness",
                                          "--allowed-account", "493765492819"])
