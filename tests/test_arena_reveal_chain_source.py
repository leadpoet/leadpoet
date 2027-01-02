"""Direct historical-chain tests for the protected Arena reveal proof."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from leadpoet_canonical.chain_source_v2 import (
    ChainSourceV2Error,
    last_update_storage_key,
    system_event_count_storage_key,
    system_events_storage_key,
    timelocked_weight_commits_storage_key,
    weights_storage_key,
    ss58_encode_account_id,
)
from lab_arena import chain_source as module
from lab_arena.chain_source import (
    ValidatorChainSourceV2,
    ValidatorChainSourceV2Error,
)

NETUID = 71
EPOCH = 101
VALIDATOR_UID = 1
VALIDATOR_ACCOUNT = bytes.fromhex("31" * 32)
RECIPIENT_A_ACCOUNT = bytes.fromhex("41" * 32)
RECIPIENT_B_ACCOUNT = bytes.fromhex("42" * 32)
RECIPIENT_A = ss58_encode_account_id(RECIPIENT_A_ACCOUNT)
RECIPIENT_B = ss58_encode_account_id(RECIPIENT_B_ACCOUNT)
VALIDATOR_HOTKEY = ss58_encode_account_id(VALIDATOR_ACCOUNT)
COMMITMENT = b"arena-commitment"
ROUND = 998_877
WEIGHTS = [(0, 12_345), (2, 54_321)]
SPEC464_FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "subtensor_events_spec464_block9088963.json"
)
SPEC466_FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "subtensor_events_spec466_block9091482.json"
)
SPEC467_FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "subtensor_events_spec467_block9095804.json"
)
SPEC468_FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "subtensor_events_spec468_block9117768.json"
)
SPEC469_FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "subtensor_events_spec469_block9128207.json"
)
SPEC470_FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "subtensor_events_spec470_block9141889.json"
)
SPEC472_FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "subtensor_events_spec472_block9198408.json"
)
SPEC475_FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "subtensor_events_spec475_block9234048.json"
)
SPEC477_FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "subtensor_events_spec477_block9267887.json"
)
SPEC478_FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "subtensor_events_spec478_block9277245.json"
)
SPEC479_FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "subtensor_events_spec479_block9286245.json"
)

SPEC482_FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "subtensor_events_spec482_block9334846.json"
)

SPEC483_FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "subtensor_events_spec483_block9342766.json"
)
SPEC484_FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "subtensor_events_spec484_block9348526.json"
)
SPEC486_FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "subtensor_events_spec486_block9369766.json"
)
SPEC488_FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "subtensor_events_spec488_block9443929.json"
)
SPEC490_FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "subtensor_events_spec490_block9478485.json"
)

SPEC491_FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "subtensor_events_spec491_block9523485.json"
)


def _compact(value: int) -> bytes:
    assert 0 <= value < (1 << 30)
    if value < 64:
        return bytes((value << 2,))
    if value < (1 << 14):
        return ((value << 2) | 1).to_bytes(2, "little")
    return ((value << 2) | 2).to_bytes(4, "little")


def _commits(present: bool) -> str:
    if not present:
        return "0x00"
    raw = bytearray(b"\x04")
    raw.extend(VALIDATOR_ACCOUNT)
    raw.extend((900).to_bytes(8, "little"))
    raw.extend(_compact(len(COMMITMENT)))
    raw.extend(COMMITMENT)
    raw.extend(ROUND.to_bytes(8, "little"))
    return "0x" + raw.hex()


def _weights() -> str:
    raw = bytearray(_compact(len(WEIGHTS)))
    for uid, weight in WEIGHTS:
        raw.extend(uid.to_bytes(2, "little"))
        raw.extend(weight.to_bytes(2, "little"))
    return "0x" + raw.hex()


def _last_update(block: int) -> str:
    values = [0, block, 0]
    return "0x" + (_compact(len(values)) + b"".join(
        value.to_bytes(8, "little") for value in values
    )).hex()


def _metagraph(block: int, *, recycle_uid: bool) -> str:
    # Production SelectiveMetagraph SCALE shape, reduced to three hotkeys.
    accounts = [RECIPIENT_A_ACCOUNT, VALIDATOR_ACCOUNT, RECIPIENT_B_ACCOUNT]
    if recycle_uid:
        accounts[2] = bytes.fromhex("43" * 32)
    raw = bytearray((1,))
    raw.extend(_compact(NETUID))
    raw.extend(b"\x00" * 4)
    raw.extend(b"\x01" + bytes.fromhex("44" * 32))
    raw.extend(b"\x00")
    raw.extend(b"\x01" + _compact(block))
    raw.extend(b"\x00" * 44)
    raw.extend(b"\x01" + _compact(len(accounts)))
    raw.extend(b"".join(accounts))
    raw.extend(b"\x00" * 24)
    return "0x" + raw.hex()


def _metagraph_with_accounts(block: int, accounts) -> str:
    raw = bytearray((1,))
    raw.extend(_compact(NETUID))
    raw.extend(b"\x00" * 4)
    raw.extend(b"\x01" + bytes.fromhex("44" * 32))
    raw.extend(b"\x00")
    raw.extend(b"\x01" + _compact(block))
    raw.extend(b"\x00" * 44)
    raw.extend(b"\x01" + _compact(len(accounts)))
    raw.extend(b"".join(accounts))
    raw.extend(b"\x00" * 24)
    return "0x" + raw.hex()


def _weights_for(values) -> str:
    raw = bytearray(_compact(len(values)))
    for uid, weight in values:
        raw.extend(int(uid).to_bytes(2, "little"))
        raw.extend(int(weight).to_bytes(2, "little"))
    return "0x" + raw.hex()


def _last_update_for(size: int, validator_uid: int, block: int) -> str:
    values = [0] * size
    values[validator_uid] = int(block)
    return "0x" + (
        _compact(len(values))
        + b"".join(value.to_bytes(8, "little") for value in values)
    ).hex()


def _commit_for(account: bytes, *, present: bool) -> str:
    if not present:
        return "0x00"
    raw = bytearray(b"\x04")
    raw.extend(account)
    raw.extend((900).to_bytes(8, "little"))
    raw.extend(_compact(len(COMMITMENT)))
    raw.extend(COMMITMENT)
    raw.extend(ROUND.to_bytes(8, "little"))
    return "0x" + raw.hex()


class ArchiveFixture:
    def __init__(self, *, reveal_block: int = 105, event_success: bool = True,
                 recycle_uid: bool = False,
                 last_update_block: int = 100,
                 inclusion_last_update_block: int = 100,
                 runtime_spec_version: int = 455,
                 drand_last_round=ROUND, drand_after_round=None) -> None:
        self.reveal_block = reveal_block
        self.drand_last_round = drand_last_round
        self.drand_after_round = drand_after_round
        self.drand_reads = []
        self.event_success = event_success
        self.recycle_uid = recycle_uid
        self.last_update_block = last_update_block
        self.inclusion_last_update_block = inclusion_last_update_block
        self.runtime_spec_version = runtime_spec_version
        self.hashes = {
            block: hashlib.sha256(("block:%d" % block).encode()).hexdigest()
            for block in range(90, 131)
        }

    def block_for_hash(self, value: str) -> int:
        digest = value[2:] if value.startswith("0x") else value
        return next(block for block, observed in self.hashes.items() if observed == digest)

    def result(self, method, params):
        if method == "chain_getBlockHash":
            return "0x" + self.hashes[int(params[0])]
        if method == "state_getRuntimeVersion":
            return {
                "specVersion": self.runtime_spec_version,
                "transactionVersion": 1,
            }
        if method == "state_getMetadata":
            return "0x0102"
        if method == "state_getStorageHash":
            return "0x" + "55" * 32
        if method == "state_call":
            block = self.block_for_hash(params[2])
            return _metagraph(block, recycle_uid=self.recycle_uid)
        assert method == "state_getStorage"
        key, digest = params
        block = self.block_for_hash(digest)
        if key == timelocked_weight_commits_storage_key(
                netuid=NETUID, subnet_epoch_index=EPOCH):
            return _commits(block < self.reveal_block)
        if key == weights_storage_key(netuid=NETUID, validator_uid=VALIDATOR_UID):
            return _weights()
        if key == last_update_storage_key(netuid=NETUID):
            return _last_update(
                self.inclusion_last_update_block
                if block == 100 else self.last_update_block
            )
        if key == system_events_storage_key():
            return "0x01" if self.event_success else "0x00"
        if key == system_event_count_storage_key():
            return "0x01000000" if self.event_success else "0x00000000"
        if key == module.DRAND_LAST_STORED_ROUND_STORAGE_KEY:
            self.drand_reads.append(block)
            value = self.drand_last_round
            if block >= self.reveal_block and self.drand_after_round is not None:
                value = self.drand_after_round
            if value is None:
                return None
            return "0x" + int(value).to_bytes(8, "little").hex()
        raise AssertionError("unexpected storage key %s" % key)


class MeasuredArchiveFixture:
    def __init__(self, fixture_path: Path, spec_version: int) -> None:
        self.fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
        self.runtime_spec_version = spec_version
        # Queue, commitment and surrounding headers in this harness are synthetic;
        # only the measured runtime and transition event bytes are archive data.
        self.inclusion_block = int(self.fixture.get(
            "inclusion_block", self.fixture["block_number"] - 3))
        self.reveal_block = int(self.fixture["block_number"])
        self.validator_uid = int(self.fixture["expected"]["uid"])
        self.validator_account = bytes.fromhex(
            self.fixture["expected"]["account_id_hex"]
        )
        account_count = max(self.validator_uid + 1, 4)
        self.accounts = [
            hashlib.sha256(
                ("spec%d-account:%d" % (spec_version, uid)).encode()
            ).digest()
            for uid in range(account_count)
        ]
        self.accounts[self.validator_uid] = self.validator_account
        recipient_uids = [
            uid for uid in range(account_count) if uid != self.validator_uid
        ][:2]
        self.weights = [(recipient_uids[0], 12_345), (recipient_uids[1], 54_321)]
        self.hashes = {
            block: hashlib.sha256(
                ("spec%d-block:%d" % (spec_version, block)).encode()
            ).hexdigest()
            for block in range(self.inclusion_block, self.reveal_block + 1)
        }
        self.hashes[self.reveal_block - 1] = self.fixture["parent_hash"]
        self.hashes[self.reveal_block] = self.fixture["block_hash"].removeprefix("0x")
        self.calls = []

    def block_for_hash(self, value: str) -> int:
        digest = value.removeprefix("0x")
        return next(block for block, observed in self.hashes.items() if observed == digest)

    def result(self, method, params):
        self.calls.append((method, list(params)))
        if method == "chain_getBlockHash":
            return "0x" + self.hashes[int(params[0])]
        if method == "state_getRuntimeVersion":
            return {
                "specVersion": self.runtime_spec_version,
                "transactionVersion": self.fixture.get("runtime_version", {}).get("transactionVersion", 1),
            }
        if method == "state_getMetadata":
            return self.fixture["metadata_hex"]
        if method == "state_getStorageHash":
            return self.fixture["runtime_code_storage_hash"]
        block = self.block_for_hash(params[-1])
        if method == "state_call":
            return _metagraph_with_accounts(block, self.accounts)
        assert method == "state_getStorage"
        key = params[0]
        if key == timelocked_weight_commits_storage_key(
            netuid=NETUID, subnet_epoch_index=EPOCH
        ):
            return _commit_for(
                self.validator_account, present=block < self.reveal_block
            )
        if key == weights_storage_key(
            netuid=NETUID, validator_uid=self.validator_uid
        ):
            return _weights_for(self.weights)
        if key == last_update_storage_key(netuid=NETUID):
            return _last_update_for(
                len(self.accounts), self.validator_uid, self.inclusion_block
            )
        if key == system_events_storage_key():
            return self.fixture["system_events"]
        if key == system_event_count_storage_key():
            return self.fixture["system_event_count"]
        raise AssertionError("unexpected storage key %s" % key)


def _source(monkeypatch, fixture: ArchiveFixture, *, finalized_head: int = 130):
    source = ValidatorChainSourceV2(
        rpc_call=lambda **_: None, archive_rpc_call=lambda **_: None,
        epoch_authority_supplier=lambda: None,
    )
    source._call = lambda **kwargs: (
        "0x" + fixture.hashes[finalized_head]
        if kwargs["method"] == "chain_getFinalizedHead"
        else {"number": hex(finalized_head), "stateRoot": "0x" + "11" * 32,
              "extrinsicsRoot": "0x" + "22" * 32,
              "parentHash": "0x" + fixture.hashes[finalized_head - 1],
              "digest": {"logs": []}}
    )
    source._archive_call = lambda **kwargs: fixture.result(
        kwargs["method"], kwargs["params"]
    )
    # Metadata/profile decoding has its own production-fixture suite. These
    # tests retain the event-presence boundary while focusing on archive search.
    monkeypatch.setattr(module, "decode_runtime_metadata_commitment", lambda _: {})
    selected_profile_specs = []

    def load_profile(**kwargs):
        selected_profile_specs.append(kwargs["spec_version"])
        return {}

    monkeypatch.setattr(module, "load_subtensor_events_profile_v2", load_profile)
    monkeypatch.setattr(module, "validate_subtensor_events_profile_v2", lambda *_, **__: {})

    def prove(events, **_kwargs):
        if events != b"\x01":
            raise ValidatorChainSourceV2Error("successful initialization reveal event is absent")
        return {"event": "TimelockedWeightsRevealed"}

    monkeypatch.setattr(module, "prove_timelocked_weights_reveal_v2", prove)
    source._selected_profile_specs = selected_profile_specs
    return source


def _prove(source, **extra):
    return source.prove_timelocked_reveal_transition(**extra,
        netuid=NETUID, validator_hotkey=VALIDATOR_HOTKEY,
        hotkey_public_key_hex=VALIDATOR_ACCOUNT.hex(),
        subnet_epoch_index=EPOCH, commitment_hex=COMMITMENT.hex(),
        reveal_round=ROUND, inclusion_block=100, reveal_deadline_block=110,
        expected_weights=WEIGHTS,
        expected_recipient_uid_hotkeys=[
            {"uid": 0, "hotkey": RECIPIENT_A},
            {"uid": 2, "hotkey": RECIPIENT_B},
        ],
        chain_profile={"genesis_hash": "11" * 32},
    )


def _measured_source(fixture: MeasuredArchiveFixture):
    source = ValidatorChainSourceV2(
        rpc_call=lambda **_: None,
        archive_rpc_call=lambda **_: None,
        epoch_authority_supplier=lambda: None,
    )
    source._call = lambda **kwargs: (
        "0x" + fixture.hashes[fixture.reveal_block]
        if kwargs["method"] == "chain_getFinalizedHead"
        else {
            "number": hex(fixture.reveal_block),
            "stateRoot": "0x" + "11" * 32,
            "extrinsicsRoot": "0x" + "22" * 32,
            "parentHash": "0x" + fixture.hashes[fixture.reveal_block - 1],
            "digest": {"logs": []},
        }
    )
    source._archive_call = lambda **kwargs: fixture.result(
        kwargs["method"], kwargs["params"]
    )
    return source


def test_finalized_block_hashes_are_reused_only_within_one_proof(monkeypatch):
    fixture = ArchiveFixture()
    source = _source(monkeypatch, fixture)
    read = source._archive_call
    heights = []

    def counted(**kwargs):
        if kwargs["method"] == "chain_getBlockHash":
            heights.append(kwargs["params"][0])
        return read(**kwargs)

    source._archive_call = counted
    result = _prove(source)
    assert result["reveal_block"] == 105
    assert {100, 104, 105} <= set(heights)
    assert len(heights) == len(set(heights))

    # A new proof must read and validate its own archive response.
    fixture.hashes[100] = "invalid"
    with pytest.raises(ChainSourceV2Error, match="reveal proof block hash"):
        _prove(source)
    assert heights.count(100) == 2


def test_historical_reveal_succeeds_after_latest_head_passed_deadline(monkeypatch):
    source = _source(monkeypatch, ArchiveFixture(), finalized_head=130)
    result = _prove(source)
    assert result["reveal_block"] == 105
    assert result["weights"] == WEIGHTS
    assert result["event_witness"] == {"event": "TimelockedWeightsRevealed"}
    assert source._selected_profile_specs == [455]


@pytest.mark.parametrize(
    ("fixture_path", "spec_version"),
    [
        (SPEC464_FIXTURE, 464),
        (SPEC466_FIXTURE, 466),
        (SPEC467_FIXTURE, 467),
        (SPEC468_FIXTURE, 468),
        (SPEC469_FIXTURE, 469),
        (SPEC470_FIXTURE, 470),
        (SPEC472_FIXTURE, 472),
        (SPEC475_FIXTURE, 475),
        (SPEC477_FIXTURE, 477),
        (SPEC478_FIXTURE, 478),
        (SPEC479_FIXTURE, 479),
        (SPEC482_FIXTURE, 482),
        (SPEC483_FIXTURE, 483),
        (SPEC484_FIXTURE, 484),
        (SPEC486_FIXTURE, 486),
        (SPEC488_FIXTURE, 488),
        (SPEC490_FIXTURE, 490),
        (SPEC491_FIXTURE, 491),
        (Path(__file__).resolve().parent / "fixtures" / "subtensor_events_spec492_block9547602.json", 492),
        (Path(__file__).resolve().parent / "fixtures" / "subtensor_events_spec492_block9547606.json", 492),
        (Path(__file__).resolve().parent / "fixtures" / "subtensor_events_spec492_block9547962.json", 492),
        (Path(__file__).resolve().parent / "fixtures" / "subtensor_events_spec493_block9549764.json", 493),
        (Path(__file__).resolve().parent / "fixtures" / "subtensor_events_spec493_block9549766.json", 493),
        (Path(__file__).resolve().parent / "fixtures" / "subtensor_events_spec494_block9573884.json", 494),
        (Path(__file__).resolve().parent / "fixtures" / "subtensor_events_spec494_block9573886.json", 494),
        (Path(__file__).resolve().parent / "fixtures" / "subtensor_events_spec495_block9578566.json", 495),
        (Path(__file__).resolve().parent / "fixtures" / "subtensor_events_spec497_block9587206.json", 497),
        (Path(__file__).resolve().parent / "fixtures" / "subtensor_events_spec498_block9639045.json", 498),
        (Path(__file__).resolve().parent / "fixtures" / "subtensor_events_spec499_block9680442.json", 499),
        (Path(__file__).resolve().parent / "fixtures" / "subtensor_events_spec501_block9694116.json", 501),
        (Path(__file__).resolve().parent / "fixtures" / "subtensor_events_spec502_block9695556.json", 502),
        (Path(__file__).resolve().parent / "fixtures" / "subtensor_events_spec506_block9729756.json", 506),
        (Path(__file__).resolve().parent / "fixtures" / "subtensor_events_spec507_block9730836.json", 507),
        (Path(__file__).resolve().parent / "fixtures" / "subtensor_events_spec508_block9738764.json", 508),
        (Path(__file__).resolve().parent / "fixtures" / "subtensor_events_spec509_block9750636.json", 509),
        (Path(__file__).resolve().parent / "fixtures" / "subtensor_events_spec600_block9752076.json", 600),
        (Path(__file__).resolve().parent / "fixtures" / "subtensor_events_spec601_block9774036.json", 601),
        (Path(__file__).resolve().parent / "fixtures" / "subtensor_events_spec602_block9781236.json", 602),
        (Path(__file__).resolve().parent / "fixtures" / "subtensor_events_spec603_block9816876.json", 603),
        (Path(__file__).resolve().parent / "fixtures" / "subtensor_events_spec604_block9830556.json", 604),
        (Path(__file__).resolve().parent / "fixtures" / "subtensor_events_spec607_block9836442.json", 607),
        (Path(__file__).resolve().parent / "fixtures" / "subtensor_events_spec608_block9844605.json", 608),
    ],
)
def test_exact_parent_runtime_and_transition_events_prove_reveal(
    fixture_path, spec_version
):
    fixture = MeasuredArchiveFixture(fixture_path, spec_version)
    source = _measured_source(fixture)
    validator_hotkey = ss58_encode_account_id(fixture.validator_account)
    result = source.prove_timelocked_reveal_transition(
        netuid=NETUID,
        validator_hotkey=validator_hotkey,
        hotkey_public_key_hex=fixture.validator_account.hex(),
        subnet_epoch_index=EPOCH,
        commitment_hex=COMMITMENT.hex(),
        reveal_round=ROUND,
        inclusion_block=fixture.inclusion_block,
        reveal_deadline_block=fixture.reveal_block + 10,
        expected_weights=fixture.weights,
        expected_recipient_uid_hotkeys=[
            {"uid": uid, "hotkey": ss58_encode_account_id(fixture.accounts[uid])}
            for uid, _weight in fixture.weights
        ],
        chain_profile={
            "genesis_hash": "2f0555cc76fc2840a25a6ea3b9637146806f1f44b090c175ffde2a7e5ab36c03"
        },
    )

    parent_hash = "0x" + fixture.hashes[fixture.reveal_block - 1]
    transition_hash = "0x" + fixture.hashes[fixture.reveal_block]
    assert result["reveal_block"] == fixture.reveal_block
    assert result["validator_uid"] == fixture.validator_uid
    assert result["event_witness"]["netuid"] == NETUID
    assert result["event_witness"]["uid"] == fixture.validator_uid
    assert ("state_getRuntimeVersion", [parent_hash]) in fixture.calls
    assert ("state_getMetadata", [parent_hash]) in fixture.calls
    assert ("state_getStorageHash", [module.RUNTIME_CODE_STORAGE_KEY, parent_hash]) in fixture.calls
    assert ("state_getStorage", [system_events_storage_key(), transition_hash]) in fixture.calls
    assert (
        "state_getStorage",
        [system_event_count_storage_key(), transition_hash],
    ) in fixture.calls


@pytest.mark.parametrize(("fixture_path", "spec_version"), [(SPEC475_FIXTURE, 475), (SPEC477_FIXTURE, 477), (SPEC478_FIXTURE, 478), (SPEC479_FIXTURE, 479), (SPEC482_FIXTURE, 482), (SPEC484_FIXTURE, 484), (SPEC486_FIXTURE, 486), (SPEC488_FIXTURE, 488)])
@pytest.mark.parametrize("control", ["exact", "wrong_vector", "wrong_owner"])
def test_measured_chain_source_binds_published_vector_and_recipient(fixture_path, spec_version, control):
    fixture = MeasuredArchiveFixture(fixture_path, spec_version)
    measured = fixture.fixture
    fixture.accounts = [
        hashlib.sha256(("spec%d-control:%d" % (spec_version, uid)).encode()).digest()
        for uid in range(measured["last_update_count"])
    ]
    for uid, account_hex in measured["recipient_account_ids"].items():
        fixture.accounts[int(uid)] = bytes.fromhex(account_hex)
    assert fixture.accounts[fixture.validator_uid] == fixture.validator_account
    fixture.weights = [tuple(pair) for pair in measured["expected_weights"]]
    source = _measured_source(fixture)
    original_result = fixture.result

    def exact_last_update(method, params):
        if method == "state_getStorage" and params[0] == last_update_storage_key(netuid=NETUID):
            fixture.calls.append((method, list(params)))
            block = fixture.block_for_hash(params[1])
            return _last_update_for(
                measured["last_update_count"], fixture.validator_uid,
                measured["inclusion_last_update"] if block == fixture.inclusion_block
                else measured["transition_last_update"],
            )
        return original_result(method, params)

    fixture.result = exact_last_update
    expected_weights = list(fixture.weights)
    recipients = [dict(value) for value in measured["recipient_uid_hotkeys"]]
    if control == "wrong_vector":
        expected_weights[1] = (expected_weights[1][0], expected_weights[1][1] - 1)
    elif control == "wrong_owner":
        recipients[1]["hotkey"] = RECIPIENT_B

    def prove():
        return source.prove_timelocked_reveal_transition(
            netuid=NETUID,
            validator_hotkey=ss58_encode_account_id(fixture.validator_account),
            hotkey_public_key_hex=fixture.validator_account.hex(),
            subnet_epoch_index=EPOCH,
            commitment_hex=COMMITMENT.hex(), reveal_round=ROUND,
            inclusion_block=fixture.inclusion_block,
            reveal_deadline_block=fixture.reveal_block + 10,
            expected_weights=expected_weights,
            expected_recipient_uid_hotkeys=recipients,
            chain_profile={
                "genesis_hash": "2f0555cc76fc2840a25a6ea3b9637146806f1f44b090c175ffde2a7e5ab36c03"
            },
        )

    if control != "exact":
        message = "revealed weights differ" if control == "wrong_vector" else "UID ownership changed"
        with pytest.raises(ValidatorChainSourceV2Error, match=message):
            prove()
        return
    result = prove()
    expected = {
        475: ([(0, 65535), (122, 28086)], 9234048, 9234041, 72),
        477: ([(0, 65535), (15, 6939), (210, 4626)], 9267887, 9267881, 54),
        478: ([(0, 65535), (15, 3295), (210, 4393)], 9277245, 9276881, 27),
        479: ([(0, 65535), (15, 3295), (229, 4393)], 9286245, 9286242, 25),
        482: ([(0, 65535), (102, 5617), (247, 22469)], 9334846, 9334845, 39),
        484: ([(0, 65535), (247, 11565)], 9348526, 9348526, 41),
        486: ([(0, 65535), (153, 11565)], 9369766, 9369763, 44),
        488: ([(0, 65535), (88, 65535)], 9443929, 9443923, 66),
    }[spec_version]
    assert result["weights"] == expected[0]
    assert result["reveal_block"] == expected[1]
    assert result["last_update"] == expected[2]
    assert result["event_witness"]["account_id_hex"] == measured["expected"]["account_id_hex"]
    assert result["event_witness"]["reveal_record_index"] == expected[3]


@pytest.mark.parametrize("spec_version", [456, 457, 458, 459, 464, 466, 467, 468, 469, 470, 472, 475, 477, 478, 479])
def test_historical_reveal_selects_observed_runtime_profile(
    monkeypatch, spec_version
):
    source = _source(
        monkeypatch, ArchiveFixture(runtime_spec_version=spec_version)
    )
    _prove(source)
    assert source._selected_profile_specs == [spec_version]


def test_removed_commit_without_successful_reveal_event_fails(monkeypatch):
    source = _source(monkeypatch, ArchiveFixture(event_success=False))
    with pytest.raises(ValidatorChainSourceV2Error, match="reveal event"):
        _prove(source)


def test_drand_stall_removal_is_classified_as_reveal_expired(monkeypatch):
    fixture = ArchiveFixture(event_success=False, drand_last_round=ROUND - 1)
    source = _source(monkeypatch, fixture)
    proof = _prove(source, classify_reveal_expired=True)
    assert proof["status"] == "reveal_expired"
    assert proof["expired_block"] == 105
    assert proof["drand_last_stored_round"] == ROUND - 1
    assert proof["reveal_round"] == ROUND
    assert proof["validator_uid"] == VALIDATOR_UID
    # Both the parent state and the transition block lack the round.
    assert fixture.drand_reads == [104, 105]


def test_drand_stall_with_differing_weights_is_reveal_expired(monkeypatch):
    fixture = ArchiveFixture(event_success=False, drand_last_round=ROUND - 1)
    source = _source(monkeypatch, fixture)
    monkeypatch.setattr(module, "decode_weights_storage", lambda *_a, **_k: [(0, 1)])
    proof = _prove(source, classify_reveal_expired=True)
    assert proof["status"] == "reveal_expired"


def test_missing_reveal_event_with_drand_pulse_still_fails(monkeypatch):
    source = _source(monkeypatch, ArchiveFixture(event_success=False))
    with pytest.raises(ValidatorChainSourceV2Error, match="reveal event"):
        _prove(source, classify_reveal_expired=True)


def test_equal_drand_round_keeps_strict_failure(monkeypatch):
    source = _source(
        monkeypatch, ArchiveFixture(event_success=False, drand_last_round=ROUND))
    with pytest.raises(ValidatorChainSourceV2Error, match="reveal event"):
        _prove(source, classify_reveal_expired=True)


def test_round_stored_during_transition_block_keeps_strict_failure(monkeypatch):
    source = _source(monkeypatch, ArchiveFixture(
        event_success=False, drand_last_round=ROUND - 1, drand_after_round=ROUND))
    with pytest.raises(ValidatorChainSourceV2Error, match="reveal event"):
        _prove(source, classify_reveal_expired=True)


def test_missing_drand_round_fails_closed(monkeypatch):
    source = _source(
        monkeypatch, ArchiveFixture(event_success=False, drand_last_round=None))
    with pytest.raises(ValidatorChainSourceV2Error, match="drand last stored round"):
        _prove(source, classify_reveal_expired=True)


def test_strict_callers_never_read_drand(monkeypatch):
    fixture = ArchiveFixture(event_success=False, drand_last_round=ROUND - 1)
    source = _source(monkeypatch, fixture)
    with pytest.raises(ValidatorChainSourceV2Error, match="reveal event"):
        _prove(source)
    assert fixture.drand_reads == []


def test_successful_reveal_is_unchanged_by_classification(monkeypatch):
    fixture = ArchiveFixture(drand_last_round=ROUND - 1)
    source = _source(monkeypatch, fixture)
    proof = _prove(source, classify_reveal_expired=True)
    assert "status" not in proof
    assert proof["reveal_block"] == 105
    assert fixture.drand_reads == []


def test_rewarded_uid_recycling_at_reveal_fails(monkeypatch):
    source = _source(monkeypatch, ArchiveFixture(recycle_uid=True))
    with pytest.raises(ValidatorChainSourceV2Error, match="UID ownership changed"):
        _prove(source)


def test_reveal_allows_last_update_advanced_by_another_commit(monkeypatch):
    source = _source(
        monkeypatch, ArchiveFixture(last_update_block=104)
    )
    assert _prove(source)["last_update"] == 104


def test_reveal_rejects_unbound_inclusion_last_update(monkeypatch):
    source = _source(
        monkeypatch, ArchiveFixture(inclusion_last_update_block=99)
    )
    with pytest.raises(
        ValidatorChainSourceV2Error,
        match="does not bind the Arena commitment inclusion",
    ):
        _prove(source)


@pytest.mark.parametrize("last_update_block", [99, 106])
def test_reveal_rejects_last_update_outside_commit_reveal_interval(
    monkeypatch, last_update_block
):
    source = _source(
        monkeypatch, ArchiveFixture(last_update_block=last_update_block)
    )
    with pytest.raises(
        ValidatorChainSourceV2Error,
        match="outside the proved commit-reveal interval",
    ):
        _prove(source)
