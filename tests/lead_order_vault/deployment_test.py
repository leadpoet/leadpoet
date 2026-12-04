"""Activation binds the measured build, its boot TLS session, and both KMS-issued keys."""
import hashlib
import json
from pathlib import Path
import subprocess

import pytest

from lead_order_vault import trust
from scripts import deploy_lead_order_vault as cli
from tests.lead_order_vault.vault_test import APP_ID, COMPOSE_HASH, DEPLOYMENT, KMS_ROOT, _compressed


DIGEST = "sha256:" + "ab" * 32
OS = "bb" * 32
SPKI = "cd" * 32
CA = "04" * 65


def _compose(path):
    yaml = cli.DEFAULT_COMPOSE_FILE.read_text().replace("sha256:" + "0" * 64, DIGEST)
    doc = dict(manifest_version=3, runner="docker-compose", docker_compose_file=yaml,
               kms_enabled=True, key_provider="kms", key_provider_id=CA,
               allowed_envs=["LEAD_ORDER_VAULT_CALLER_TOKEN"], public_logs=False,
               public_sysinfo=False)
    path.write_text(json.dumps(doc))
    return doc


def test_compose_hash_uses_the_exact_phala_envelope(tmp_path):
    path = tmp_path / "app.json"
    doc = _compose(path)
    result = cli.compute_compose_hash(path, image_digest=DIGEST)
    assert result["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert result["sha256"] != hashlib.sha256(doc["docker_compose_file"].encode()).hexdigest()
    path.write_text(json.dumps(doc, indent=2) + "\n")
    assert cli.compute_compose_hash(path, image_digest=DIGEST)["sha256"] != result["sha256"]


@pytest.mark.parametrize("change", [
    dict(pre_launch_script="unexpected"), dict(init_script=["unreviewed"]),
    dict(allowed_envs=["UNREVIEWED"]), dict(public_logs=True), dict(kms_enabled=False),
    dict(docker_compose_file="unreviewed"), dict(runner="bash"), dict(unknown_hook=True),
])
def test_compose_requires_reviewed_vault_workload(tmp_path, change):
    path = tmp_path / "app.json"
    path.write_text(json.dumps({**_compose(path), **change}))
    with pytest.raises(ValueError):
        cli.compute_compose_hash(path, image_digest=DIGEST)


@pytest.mark.parametrize("script", [None, "", cli.NOOP_PRE_LAUNCH_SCRIPT])
def test_compose_accepts_only_an_empty_or_reviewed_noop_pre_launch_script(tmp_path, script):
    path = tmp_path / "app.json"
    doc = _compose(path)
    if script is not None:
        doc["pre_launch_script"] = script
    path.write_text(json.dumps(doc))
    assert cli.compute_compose_hash(path, image_digest=DIGEST)["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("script", [
    cli.NOOP_PRE_LAUNCH_SCRIPT + "jq -r .ssh_authorized_keys /dstack/user_config >> /home/root/.ssh/authorized_keys\n",
    cli.NOOP_PRE_LAUNCH_SCRIPT.rstrip("\n"), "#!/bin/bash\necho 'Running Phala Cloud Pre-Launch Script v0.0.21'\n",
])
def test_compose_refuses_any_other_pre_launch_script(tmp_path, script):
    path = tmp_path / "app.json"
    path.write_text(json.dumps({**_compose(path), "pre_launch_script": script}))
    with pytest.raises(ValueError):
        cli.compute_compose_hash(path, image_digest=DIGEST)


def test_offline_is_preview_only(tmp_path):
    f = tmp_path / "deployment.json"
    f.write_text(json.dumps(dict.fromkeys(trust._DEPLOYMENT_FIELDS)))
    before = f.read_bytes()
    out = cli.activate_deployment(url=DEPLOYMENT["url"], app_id=APP_ID.hex(),
        kms_contract=DEPLOYMENT["kms_contract"], kms_root_public_key=_compressed(KMS_ROOT).hex(),
        output_path=f, verify_live=False)
    assert out["active"] is False and out["verified_live"] is False
    assert f.read_bytes() == before
    assert cli.deployment_status(f)["status"] == "unconfigured"
    with pytest.raises(ValueError, match="configured"):
        cli.deployment_status(f, verify_live=True)


def _verified_report(pins, identity):
    from lead_order_vault.envelope import boot_report_data
    return {"is_valid": True, "details": {
        "tee_variant": "dstack-tdx", "tcb_status": "UpToDate", "report_data": boot_report_data(identity),
        "quote_verified": True, "os_image_hash_verified": True, "event_log_verified": True,
        "app_info": {"app_id": pins["app_id"], "compose_hash": pins["compose_hash"], "os_image_hash": trust.PRODUCTION_OS},
        "key_provider": {"name": "kms", "id": pins["kms_ca_public_key"]},
    }}


@pytest.mark.parametrize("where,field,value", [
    ("root", "is_valid", False), ("details", "quote_verified", False),
    ("details", "report_data", "00" * 64), ("details", "tcb_status", "OutOfDate"),
    ("details", "os_image_is_dev", True), ("details", "tee_variant", "dstack-amd-sev-snp"), ("details", "event_log_verified", False),
    ("app_info", "compose_hash", "55" * 32), ("app_info", "app_id", "33" * 20),
    ("app_info", "os_image_hash", "ee" * 32), ("details", "os_image_hash_verified", False),
    ("key_provider", "id", "wrong"), ("key_provider", "name", "local"),
])
def test_boot_measurement_and_endpoint_binding(where, field, value):
    pins = dict(DEPLOYMENT, compose_hash=COMPOSE_HASH, kms_ca_public_key=CA)
    identity = {"compose_hash": COMPOSE_HASH, "tls": {"document": {"spki_sha256": SPKI}}}
    result = _verified_report(pins, identity)
    trust.require_boot_report(pins, identity, result)
    obj = {"root": result, "details": result["details"], **result["details"]}[where]
    obj[field] = value
    with pytest.raises(trust.TrustError):
        trust.require_boot_report(pins, identity, result)


def test_live_activation_and_status_use_existing_trust_flow(tmp_path, monkeypatch):
    from tests.lead_order_vault.vault_test import (
        _base, _identity, _serving, ENCRYPTION, RECEIPTS, TOKEN)
    from lead_order_vault.vault import Vault, make_handler, tls_server_context

    app = tmp_path / "app.json"
    _compose(app)
    compose = hashlib.sha256(app.read_bytes()).hexdigest()
    tls = tls_server_context()
    reports = []
    def attest(data):
        reports.append(data)
        return {"attestation": "aabb"}

    vault = Vault(encryption_key=ENCRYPTION, receipts_key=RECEIPTS, caller_token=TOKEN, tls_spki_sha256=tls[1],
                  identity=_identity(compose_hash=compose), attest=attest)
    pins = dict(DEPLOYMENT, compose_hash=compose, kms_ca_public_key=CA)
    def verify(command, **kwargs):
        # Only Intel hardware and the external verifier process are substituted.
        assert command[:2] == ["dstack-verifier", "--verify"]
        assert json.loads(Path(command[2]).read_text()) == {"quote": None, "attestation": "aabb"}
        assert kwargs["timeout"] > 0
        verified = _verified_report(pins, vault.identity())
        assert reports == [verified["details"]["report_data"]]
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(verified))
    monkeypatch.setattr(trust.shutil, "which", lambda name: name)
    monkeypatch.setattr(trust.subprocess, "run", verify)
    dest = tmp_path / "deployment.json"
    with _serving(make_handler(vault), tls) as (_, url):
        args = dict(url=url, app_id=APP_ID.hex(), kms_contract=cli.BASE_KMS, app_compose=app,
                    image_digest=DIGEST, output_path=dest)
        _base(monkeypatch, kms=cli.BASE_KMS, compose_hash=compose, epoch=0, approved=False)
        with pytest.raises(trust.TrustError):
            cli.activate_deployment(**args)
        assert not dest.exists()
        _base(monkeypatch, kms=cli.BASE_KMS, compose_hash=compose, epoch=0)
        out = cli.activate_deployment(**args)
        assert out["verified_live"] is True and out["app_owner"] == "0x" + "99" * 20
        saved = trust.load_deployment(dest)
        assert saved["verified_tls_spki_sha256"] == tls[1] and saved["compose_hash"] == compose
        assert cli.deployment_status(dest)["status"] == "configured"
        assert cli.deployment_status(dest, verify_live=True)["app_owner"] == out["app_owner"]
        assert trust.connect(saved)[0]["boot_id"] == vault.boot_id



def test_runtime_refuses_if_the_base_ca_changes(monkeypatch):
    from tests.lead_order_vault.vault_test import _base, _identity
    _base(monkeypatch)
    with pytest.raises(trust.TrustError, match="kms_ca_mismatch"):
        trust.on_chain(dict(DEPLOYMENT, kms_ca_public_key="11" * 65), _identity(compose_hash=COMPOSE_HASH), "rpc")
