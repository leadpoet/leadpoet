"""Offline assignment identity checks using fictional chain snapshots."""

import pytest
from bittensor_wallet import Keypair

from lab_arena.signing import LocalSigner
from tools.miner_training import access, sponsor
from tools.miner_training.screen import canonical
from test_miner_champion_records import assignment


@pytest.fixture
def authorities():
    issuer, reviewer = LocalSigner.generate(), LocalSigner.generate()

    def pin(signer):
        return dict(der=signer.public_key_der.hex(), hash=signer.public_key_hash)

    return issuer, {sponsor.LEASE_HASH: pin(issuer), sponsor.RETURN_HASH: pin(reviewer)}


@pytest.mark.parametrize("owners", [
    ("Bob", "Eve", "Frank", "Ferdie"),  # First owner's coldkey is the second miner's hotkey.
    ("Dave", "Alice", "Frank", "Ferdie"),  # Second owner's coldkey is the first miner's hotkey.
])
def test_distinct_miners_cannot_share_hotkey_and_coldkey(authorities, owners):
    issuer, trust = authorities
    head = canonical("fictional assignment")
    doc = assignment(issuer, "discovery", head, owners=owners)
    offers = [{"sealed": {"hotkey": Keypair.create_from_uri("//" + name).ss58_address}}
              for name in ("Alice", "Bob")]
    with pytest.raises(ValueError, match="overlapping miner identities"):
        access.verify(doc, trust, "discovery", head, offers)


def test_distinct_and_self_owned_miner_identities_are_allowed(authorities):
    issuer, trust = authorities
    head = canonical("fictional assignment")
    doc = assignment(issuer, "discovery", head, owners=("Alice", "Eve", "Frank", "Ferdie"))
    offers = [{"sealed": {"hotkey": Keypair.create_from_uri("//" + name).ss58_address}}
              for name in ("Alice", "Bob")]
    result = access.verify(doc, trust, "discovery", head, offers)
    assert len(result["owners"]) == 2
