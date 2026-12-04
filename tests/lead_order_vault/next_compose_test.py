"""A reviewed next build is trusted on boot, after the same full verification, and nothing else is."""
import json
import ssl

import pytest

from lead_order_vault import envelope as env, trust
from lead_order_vault.vault import Vault, make_handler, tls_server_context
from tests.lead_order_vault.deployment_test import CA, _verified_report
from tests.lead_order_vault.vault_test import (
    COMPOSE_HASH, DEPLOYMENT, ENCRYPTION, RECEIPTS, TOKEN, FakeProvider, _base, _boot_deployment, _check_receipt,
    _identity, _send, _serving, _tls_vault)

NEXT = "9a" * 32
OTHER = "5b" * 32


def _pins(**changes):
    return dict(DEPLOYMENT, compose_hash=COMPOSE_HASH, os_image_hash=trust.PRODUCTION_OS, kms_ca_public_key=CA,
                verified_tls_spki_sha256="cd" * 32, kms_contract=trust.chain.BASE_KMS, chain="base", **changes)


def _written(tmp_path, deployment):
    path = tmp_path / "deployment.json"
    path.write_text(json.dumps(deployment))
    return path


def test_the_shipped_deployment_loads_with_its_reviewed_next_builds():
    deployment = trust.load_deployment()
    assert deployment["compose_hash"] in trust.reviewed_compose_hashes(deployment)
    assert trust.reviewed_compose_hashes(deployment) >= set(deployment.get("next_compose_hashes", []))


def test_a_deployment_without_next_builds_trusts_only_its_active_build(tmp_path):
    deployment = trust.load_deployment(_written(tmp_path, _pins()))
    assert trust.reviewed_compose_hashes(deployment) == {COMPOSE_HASH}
    assert trust.reviewed_compose_hashes(trust.load_deployment(_written(tmp_path, _pins(next_compose_hashes=[NEXT])))) \
        == {COMPOSE_HASH, NEXT}


@pytest.mark.parametrize("following", [
    None, NEXT, [NEXT, NEXT], [COMPOSE_HASH], ["0x" + NEXT], [NEXT.upper()], [NEXT[:-2]], [1],
    ["%02x" % n * 32 for n in range(5)],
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
