import json
from pathlib import Path

import pytest
from scalecodec.base import RuntimeConfigurationObject, ScaleBytes
from scalecodec.type_registry import load_type_registry_preset

from leadpoet_canonical.hotkey_authority_v2 import (
    HotkeyAuthorityV2Error,
    chain_signing_profiles,
    encode_commit_timelocked_call,
    encode_signed_extrinsic_v2,
    encode_weight_signature_payload,
    select_chain_signing_profile,
)


PROFILE_PATH = Path(__file__).parents[1] / "lab_arena/chain_signing_profile_v2.json"
GENESIS = "2f0555cc76fc2840a25a6ea3b9637146806f1f44b090c175ffde2a7e5ab36c03"
BLOCK_HASH = "0" * 64


def _profile():
    return json.loads(PROFILE_PATH.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("spec", "transaction_version"),
    [(494, 2), (495, 2), (497, 2), (498, 2), (499, 2), (501, 3)],
)
def test_measured_finney_runtime_uses_mechanism_call_and_measured_transaction_version(
    spec, transaction_version
):
    profile = select_chain_signing_profile(
        _profile(),
        runtime_version={"specVersion": spec, "transactionVersion": transaction_version},
        genesis_hash=GENESIS,
    )
    assert profile["spec_version"] == spec
    assert profile["transaction_version"] == transaction_version
    assert profile["extrinsic_period"] == 32
    assert profile["commit_call_index"] == "0776"

    call = encode_commit_timelocked_call(
        profile=profile,
        netuid=71,
        commitment=bytes.fromhex("11" * 32),
        reveal_round=123456,
    )
    assert call == bytes.fromhex("077647000080" + "11" * 32 + "40e20100000000000400")

    preimage, _ = encode_weight_signature_payload(
        profile=profile,
        call_bytes=call,
        era_current=9572067,
        nonce=0,
        block_hash=BLOCK_HASH,
    )
    expected = b"".join((
        call,
        bytes.fromhex("3400"),  # Period 32, current block 9572067.
        b"\x00",  # Nonce.
        b"\x00",  # Zero transaction tip.
        b"\x00",  # Disabled metadata hash.
        spec.to_bytes(4, "little"),
        transaction_version.to_bytes(4, "little"),
        bytes.fromhex(GENESIS),
        bytes.fromhex(BLOCK_HASH),
        b"\x00",  # No metadata hash.
    ))
    assert preimage == expected


@pytest.mark.parametrize("name", [
    "subtensor_events_spec498_block9639045.json",
    "subtensor_events_spec499_block9680442.json",
    "subtensor_events_spec501_block9694116.json",
    "subtensor_events_spec507_block9730836.json",
    "subtensor_events_spec508_block9738764.json",
    "subtensor_events_spec509_block9750636.json",
    "subtensor_events_spec600_block9752076.json",
    "subtensor_events_spec601_block9774036.json",
    "subtensor_events_spec602_block9781236.json",
    "subtensor_events_spec603_block9816876.json",
    "subtensor_events_spec604_block9830556.json",
    "subtensor_events_spec606_block9834156.json",
    "subtensor_events_spec607_block9836442.json",
    "subtensor_events_spec608_block9844605.json",
])
def test_measured_runtime_weight_commit_matches_finalized_metadata(name):
    fixture = Path(__file__).parent / "fixtures" / name
    observed = json.loads(fixture.read_bytes())
    profile = select_chain_signing_profile(
        _profile(), runtime_version=observed["runtime_version"], genesis_hash=observed["genesis_hash"],
    )
    config = RuntimeConfigurationObject()
    config.update_type_registry(load_type_registry_preset("core"))
    metadata = config.create_scale_object("MetadataVersioned", data=ScaleBytes(observed["metadata_hex"]))
    metadata.decode()
    config.add_portable_registry(metadata)
    commitment = bytes(range(32))
    call = config.create_scale_object("Call", metadata=metadata).encode({
        "call_module": "SubtensorModule",
        "call_function": "commit_timelocked_mechanism_weights",
        "call_args": {
            "netuid": 71, "mecid": 0, "commit": "0x" + commitment.hex(),
            "reveal_round": 123456, "commit_reveal_version": 4,
        },
    })
    assert bytes(call.data) == encode_commit_timelocked_call(
        profile=profile, netuid=71, commitment=commitment, reveal_round=123456,
    )


def test_finney_runtime_493_keeps_its_measured_transaction_version():
    profile = select_chain_signing_profile(
        _profile(),
        runtime_version={"specVersion": 493, "transactionVersion": 1},
        genesis_hash=GENESIS,
    )
    assert profile["transaction_version"] == 1
    assert profile["extrinsic_period"] == 32
    assert profile["commit_call_index"] == "0776"


@pytest.mark.parametrize(
    ("spec", "transaction_version"),
    [(494, 3), (498, 3), (499, 3), (501, 2), (501, 4)],
)
def test_measured_runtime_rejects_unmeasured_transaction_version(spec, transaction_version):
    with pytest.raises(HotkeyAuthorityV2Error, match="transactionVersion differs"):
        select_chain_signing_profile(
            _profile(),
            runtime_version={"specVersion": spec, "transactionVersion": transaction_version},
            genesis_hash=GENESIS,
        )


@pytest.mark.parametrize(
    ("spec", "transaction_version"),
    [(496, 2), (500, 2), (502, 3), (512, 3)],
)
def test_unlisted_runtime_inherits_the_nearest_earlier_measured_profile(
    spec, transaction_version
):
    profile = select_chain_signing_profile(
        _profile(),
        runtime_version={"specVersion": spec, "transactionVersion": transaction_version},
        genesis_hash=GENESIS,
    )
    assert profile["spec_version"] == spec
    assert profile["transaction_version"] == transaction_version
    assert profile["commit_call_index"] == "0776"
    assert set(profile) == set(chain_signing_profiles(_profile())[0])


@pytest.mark.parametrize(
    ("spec", "transaction_version"),
    [(496, 1), (500, 1), (500, 3), (502, 2), (512, 4)],
)
def test_unlisted_runtime_rejects_a_changed_transaction_version(spec, transaction_version):
    with pytest.raises(HotkeyAuthorityV2Error, match="transactionVersion differs"):
        select_chain_signing_profile(
            _profile(),
            runtime_version={"specVersion": spec, "transactionVersion": transaction_version},
            genesis_hash=GENESIS,
        )


COMMITS_501 = Path(__file__).parent / "fixtures" / "chain_signing_spec501_commits.json"


@pytest.mark.parametrize("index", [0, 1])
def test_runtime_501_profile_reproduces_finalized_signed_weight_commits(index):
    """Rebuild finalized runtime 501 weight commits signed by other validators.

    Runtime 501 added the empty CheckPqBinding signed extension and moved to
    transaction version 3. The extension adds no extrinsic or signed bytes, so
    the encoded extrinsic is unchanged and only the signed transaction version
    differs. The sr25519 check proves the chain accepted that payload.
    """

    observed = json.loads(COMMITS_501.read_bytes())
    sample = observed["samples"][index]
    profile = select_chain_signing_profile(
        _profile(),
        runtime_version={
            "specVersion": sample["spec_version"],
            "transactionVersion": sample["transaction_version"],
        },
        genesis_hash=observed["genesis_hash"],
    )
    assert (sample["spec_version"], profile["transaction_version"]) == (501, 3)
    assert (sample["mecid"], sample["commit_reveal_version"]) == (0, 4)
    call = encode_commit_timelocked_call(
        profile=profile,
        netuid=sample["netuid"],
        commitment=bytes.fromhex(sample["commit_hex"]),
        reveal_round=sample["reveal_round"],
    )
    extrinsic = encode_signed_extrinsic_v2(
        hotkey_public_key_hex=sample["signer_public_key_hex"],
        signature_hex=sample["signature_hex"],
        era_period=sample["era_period"],
        era_current=sample["era_birth_block_number"],
        nonce=sample["nonce"],
        call_data_hex=call.hex(),
    )
    assert "0x" + extrinsic.hex() == sample["extrinsic_hex"]

    sr25519 = pytest.importorskip("sr25519")
    signature = bytes.fromhex(sample["signature_hex"])
    public_key = bytes.fromhex(sample["signer_public_key_hex"])

    def signed_message(candidate):
        return encode_weight_signature_payload(
            profile={**candidate, "extrinsic_period": sample["era_period"]},
            call_bytes=call,
            era_current=sample["era_birth_block_number"],
            nonce=sample["nonce"],
            block_hash=sample["era_birth_block_hash"].removeprefix("0x"),
        )[1]

    assert sr25519.verify(signature, signed_message(profile), public_key)
    assert not sr25519.verify(
        signature, signed_message({**profile, "transaction_version": 2}), public_key
    )


def test_unlisted_runtime_between_older_profiles_keeps_transaction_version_one():
    profile = select_chain_signing_profile(
        _profile(),
        runtime_version={"specVersion": 470, "transactionVersion": 1},
        genesis_hash=GENESIS,
    )
    assert profile["transaction_version"] == 1


def test_chain_signing_profile_expands_transaction_version_overrides():
    profiles = {item["spec_version"]: item for item in chain_signing_profiles(_profile())}
    assert profiles[437]["transaction_version"] == 1
    assert profiles[438]["transaction_version"] == 1
    assert profiles[437]["extrinsic_period"] == 32
    assert profiles[438]["extrinsic_period"] == 32
    assert profiles[494]["transaction_version"] == 2
    assert profiles[494]["extrinsic_period"] == 32
    assert profiles[499]["transaction_version"] == 2
    assert profiles[501]["transaction_version"] == 3


def test_transaction_version_override_must_name_supported_spec_version():
    profile = _profile()
    profile["transaction_version_overrides"] = {"493": 2}
    with pytest.raises(HotkeyAuthorityV2Error, match="transaction version overrides"):
        chain_signing_profiles(profile)


def test_transaction_version_override_keys_are_validated_before_sorting():
    profile = _profile()
    profile["transaction_version_overrides"] = {"494": 2, 494: 2}
    with pytest.raises(HotkeyAuthorityV2Error, match="transaction version overrides"):
        chain_signing_profiles(profile)


def test_extrinsic_period_must_be_a_power_of_two():
    profile = _profile()
    profile["extrinsic_period"] = 30
    with pytest.raises(HotkeyAuthorityV2Error, match="power of two"):
        chain_signing_profiles(profile)
