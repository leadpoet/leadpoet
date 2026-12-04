"""A reviewed next build is trusted on boot, after the same full verification, and nothing else is."""
import json
import ssl

import pytest

from lead_order_vault import envelope as env, trust
from lead_order_vault.vault import Vault, make_handler, tls_server_context
from scripts import deploy_lead_order_vault as cli
from tests.lead_order_vault.deployment_test import CA, DIGEST, _compose, _verified_report
from tests.lead_order_vault.vault_test import (
    COMPOSE_HASH, DEPLOYMENT, ENCRYPTION, RECEIPTS, TOKEN, FakeProvider, _base, _boot_deployment, _check_receipt,
    _identity, _send, _serving, _tls_vault)

NEXT = "9a" * 32
OTHER = "5b" * 32


def _pins(**changes):
    pins = dict(DEPLOYMENT, compose_hash=COMPOSE_HASH, os_image_hash=trust.PRODUCTION_OS, kms_ca_public_key=CA,
                verified_tls_spki_sha256="cd" * 32, kms_contract=trust.chain.BASE_KMS, chain="base")
    pins.update(changes)
    return pins


def _written(tmp_path, deployment):
    path = tmp_path / "deployment.json"
    path.write_text(json.dumps(deployment))
    return path


# f2db0ce let a gateway permit alone authorize Decision Models spend on a miner's
# sealed key (fixed by the Decision Models refusal in 0228f11). Never trust it.
UNCAPPED_DECISIONMODELS_BUILD = "8d8ada6bd006c392cc29dd84ecf87cc0678e3b5a8f3bdb4dcdb6be4f0201e1d0"


def test_the_shipped_deployment_loads_and_never_trusts_the_uncapped_build():
    deployment = trust.load_deployment()
    assert deployment["compose_hash"] in trust.reviewed_compose_hashes(deployment)
    assert UNCAPPED_DECISIONMODELS_BUILD not in trust.reviewed_compose_hashes(deployment)


def test_a_deployment_without_next_builds_trusts_only_its_active_build(tmp_path):
    deployment = trust.load_deployment(_written(tmp_path, _pins()))
    assert trust.reviewed_compose_hashes(deployment) == {COMPOSE_HASH}
    assert trust.reviewed_compose_hashes(trust.load_deployment(_written(tmp_path, _pins(next_compose_hashes=[NEXT])))) \
        == {COMPOSE_HASH, NEXT}


@pytest.mark.parametrize("following", [
    None, NEXT, [NEXT, NEXT], [COMPOSE_HASH], ["0x" + NEXT], [NEXT.upper()], [NEXT[:-2]], [1],
    ["%02x" % n * 32 for n in range(5)], [{}], [["a"]],
])
def test_a_malformed_next_build_list_is_refused(tmp_path, following):
    with pytest.raises(trust.TrustError, match="next_compose_hashes"):
        trust.load_deployment(_written(tmp_path, _pins(next_compose_hashes=following)))


def test_boot_report_accepts_a_measured_next_build_only_when_the_vault_reports_it():
    pins = _pins(next_compose_hashes=[NEXT])
    identity = {"compose_hash": NEXT}
    trust.require_boot_report(pins, identity, _verified_report(dict(pins, compose_hash=NEXT), identity))
    # The measured build must be the one the vault's signed identity names.
    claimed = {"compose_hash": COMPOSE_HASH}
    with pytest.raises(trust.TrustError):
        trust.require_boot_report(pins, claimed, _verified_report(dict(pins, compose_hash=NEXT), claimed))
    # A build nobody listed stays refused even when the vault names it truthfully.
    unlisted = {"compose_hash": OTHER}
    with pytest.raises(trust.TrustError):
        trust.require_boot_report(pins, unlisted, _verified_report(dict(pins, compose_hash=OTHER), unlisted))


def _restarted_vault(compose):
    context, spki = tls_server_context()
    vault = Vault(encryption_key=ENCRYPTION, receipts_key=RECEIPTS, identity=_identity(compose_hash=compose),
                  caller_token=TOKEN, tls_spki_sha256=spki, upstream=FakeProvider())
    return vault, (context, spki)


@pytest.mark.parametrize("listed", [True, False])
def test_vault_client_follows_an_update_to_a_reviewed_next_build(monkeypatch, listed):
    from lab_arena.lead_orders.vault_client import VaultClient, VaultTransport, VaultTransportError

    first, tls = _tls_vault()
    with _serving(make_handler(first), tls) as (server, url):
        port = server.server_address[1]
        deployment = dict(_boot_deployment(url, tls[1]), **({"next_compose_hashes": [NEXT]} if listed else {}))
        transport = VaultTransport(VaultClient(deployment, TOKEN))
        _base(monkeypatch)
        assert _check_receipt(_send(transport).vault_receipt)["key_sequence"] == 1
    # The update: same address, a new boot of the next build, approved on Base.
    updated, tls = _restarted_vault(NEXT)
    _base(monkeypatch, compose_hash=NEXT)
    verified = []
    def verify_boot(deployment, identity, pem):
        # Only the Intel quote check is substituted; the measured report is checked for real.
        assert env.spki_sha256(ssl.PEM_cert_to_DER_cert(pem)) == tls[1]
        trust.require_boot_report(deployment, identity, _verified_report(dict(deployment, compose_hash=NEXT), identity))
        verified.append(identity["boot_id"])
    monkeypatch.setattr(trust, "verify_boot", verify_boot)
    with _serving(make_handler(updated), tls, port=port):
        if listed:
            assert _check_receipt(_send(transport).vault_receipt)["boot_id"] == updated.boot_id
            assert verified == [updated.boot_id]
        else:
            with pytest.raises(VaultTransportError) as refused:
                _send(transport)
            assert str(refused.value) == "vault_unverified" and refused.value.forwarded is False
            assert verified == []


def test_a_listed_next_build_still_needs_base_approval(monkeypatch):
    vault, tls = _restarted_vault(NEXT)
    monkeypatch.setattr(trust, "verify_boot", lambda *args: None)
    _base(monkeypatch, compose_hash=NEXT, approved=False)
    with _serving(make_handler(vault), tls) as (_, url):
        deployment = dict(_boot_deployment(url, "ef" * 32), next_compose_hashes=[NEXT])
        identity, _ = trust.connect(deployment)
        with pytest.raises(trust.TrustError, match="compose_hash_not_approved"):
            trust.on_chain(deployment, identity, "rpc")


@pytest.mark.parametrize("compose,verified", [(COMPOSE_HASH, False), (NEXT, True)])
def test_the_pinned_tls_key_skips_boot_verification_only_for_the_active_build(monkeypatch, compose, verified):
    # Not reachable with a real vault, which makes a new TLS key on every boot;
    # the pinned key still never vouches for a build it was not verified with.
    vault, tls = _restarted_vault(compose)
    calls = []
    monkeypatch.setattr(trust, "verify_boot", lambda *args: calls.append(args[1]["compose_hash"]))
    with _serving(make_handler(vault), tls) as (_, url):
        trust.connect(dict(_boot_deployment(url, tls[1]), next_compose_hashes=[NEXT]))
    assert calls == ([compose] if verified else [])


def _staged(tmp_path, **pins):
    app = tmp_path / "app.json"
    _compose(app)
    return app, _written(tmp_path, _pins(**pins))


def test_stage_next_lists_a_checked_build_once(tmp_path):
    app, path = _staged(tmp_path)
    measured = cli.compute_compose_hash(app, image_digest=DIGEST)["sha256"]
    for _ in range(2):
        out = cli.stage_next(app_compose=app, image_digest=DIGEST, output_path=path)
        assert out["next_compose_hashes"] == [measured]
    assert trust.reviewed_compose_hashes(trust.load_deployment(path)) == {COMPOSE_HASH, measured}


@pytest.mark.parametrize("pins,message", [
    ({"kms_ca_public_key": "05" * 65}, "different KMS"),
    ({"next_compose_hashes": ["%02x" % n * 32 for n in range(1, 5)]}, "too many"),
])
def test_stage_next_refuses_without_writing(tmp_path, pins, message):
    app, path = _staged(tmp_path, **pins)
    before = path.read_bytes()
    with pytest.raises(cli.DeploymentConfigError, match=message):
        cli.stage_next(app_compose=app, image_digest=DIGEST, output_path=path)
    assert path.read_bytes() == before


def test_stage_next_refuses_the_active_build_and_unreviewed_workloads(tmp_path):
    app, path = _staged(tmp_path)
    active = cli.compute_compose_hash(app, image_digest=DIGEST)["sha256"]
    path.write_text(json.dumps(_pins(compose_hash=active)))
    with pytest.raises(cli.DeploymentConfigError, match="already the active build"):
        cli.stage_next(app_compose=app, image_digest=DIGEST, output_path=path)
    document = json.loads(app.read_text())
    app.write_text(json.dumps(dict(document, public_logs=True)))
    with pytest.raises(cli.DeploymentConfigError, match="differs from the reviewed vault workload"):
        cli.stage_next(app_compose=app, image_digest=DIGEST, output_path=path)
