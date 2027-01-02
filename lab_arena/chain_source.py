"""Finalized Bittensor state verification for the local Arena validator."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from functools import cache
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

from leadpoet_canonical.attested_v2 import sha256_json
from leadpoet_canonical.chain_source_v2 import (
    _twox128,
    CHAIN_MAX_FINALIZATION_SCAN_BLOCKS,
    CHAIN_RPC_METHOD,
    CHAIN_SUBTENSOR_MAX_TEMPO,
    ChainSourceV2Error,
    decode_timestamp_now_storage,
    decode_runtime_metadata_commitment,
    decode_timelocked_weight_commits,
    decode_selective_metagraph_result,
    encode_selective_metagraph_params,
    normalize_raw_hash,
    parse_finalized_block_extrinsics,
    parse_finalized_header,
    parse_runtime_version,
    decode_subnet_epoch_storage,
    reveal_period_epochs_storage_key,
    decode_reveal_period_epochs_storage,
    decode_system_account_nonce,
    decode_last_update_storage,
    decode_weights_storage,
    subnet_epoch_storage_key,
    system_account_storage_key,
    system_event_count_storage_key,
    system_events_storage_key,
    last_update_storage_key,
    weights_storage_key,
    timestamp_now_storage_key,
    timelocked_weight_commits_storage_key,
)
from leadpoet_canonical.hotkey_authority_v2 import signed_extrinsic_hash_v2
from leadpoet_canonical.subtensor_events_v2 import (
    RUNTIME_CODE_STORAGE_KEY,
    SubtensorEventsV2Error,
    load_subtensor_events_profile_v2,
    prove_timelocked_weights_reveal_v2,
    prove_timelocked_weights_queue_reveal_v2,
    supports_timelocked_queue_reveal_v2,
    validate_subtensor_events_profile_v2,
)
from lab_arena.weight_read_diagnostics import chain_read, note_rpc_failure


FINALIZATION_RPC_PACING_SECONDS = 1.05


# Methods for which an archive node that has not imported a block answers
# null instead of an error.
_ARCHIVE_UNKNOWN_BLOCK_METHODS = frozenset(
    {"chain_getBlockHash", "chain_getHeader", "chain_getBlock"}
)


_JSON_RPC_ERROR_MESSAGE = "chain RPC returned an authenticated error"


def _is_json_rpc_error(exc: BaseException) -> bool:
    """True when the node answered with a JSON-RPC error object."""

    seen = 0
    current: Optional[BaseException] = exc
    while current is not None and seen < 8:
        if isinstance(current, ChainSourceV2Error) and str(current) == _JSON_RPC_ERROR_MESSAGE:
            return True
        current = current.__cause__
        seen += 1
    return False


# ``Drand.LastStoredRound`` is the highest drand pulse the chain holds.
DRAND_LAST_STORED_ROUND_STORAGE_KEY = "0x" + (
    _twox128(b"Drand") + _twox128(b"LastStoredRound")
).hex()


def decode_drand_last_stored_round(value: Any) -> int:
    if not isinstance(value, str) or not value.startswith("0x") or len(value) != 18:
        raise ValidatorChainSourceV2Error("drand last stored round is absent or invalid")
    return int.from_bytes(bytes.fromhex(value[2:]), "little")


class ValidatorChainSourceV2Error(RuntimeError):
    """The validator could not authenticate a complete chain snapshot."""


class FinalizedExtrinsicAbsent(ValidatorChainSourceV2Error):
    """Both the live and archive reads completed the entire authorized byte scan."""

    def __init__(self, first_block: int, last_block: int, last_block_hash: str):
        super().__init__("no authorized weight extrinsic was found in finalized blocks")
        self.first_block = first_block
        self.last_block = last_block
        self.last_block_hash = last_block_hash


def validate_rewarded_uid_ownership(
    hotkeys: Sequence[str], bindings: Sequence[Mapping[str, Any]]
) -> None:
    """Require every signed rewarded UID to retain its finalized owner."""
    normalized = {int(item["uid"]): str(item["hotkey"]) for item in bindings}
    if len(normalized) != len(bindings):
        raise ValidatorChainSourceV2Error("signed recipient UID bindings are not unique")
    for uid, expected_hotkey in normalized.items():
        if uid < 0 or uid >= len(hotkeys) or hotkeys[uid] != expected_hotkey:
            raise ValidatorChainSourceV2Error(
                "rewarded UID ownership changed before reveal"
            )


def _chain_timestamp(timestamp_ms: int) -> str:
    value = datetime.fromtimestamp(int(timestamp_ms) / 1000.0, tz=timezone.utc)
    return value.strftime("%Y-%m-%dT%H:%M:%SZ")


class ValidatorChainSourceV2:
    @chain_read("finalized_head")
    def read_finalized_head(self) -> Dict[str, Any]:
        finalized = self._call(method='chain_getFinalizedHead', params=[], request_id=1)
        block_hash = normalize_raw_hash(finalized, "finalized head")
        header = self._call(method='chain_getHeader', params=['0x' + block_hash], request_id=2)
        parsed = parse_finalized_header(header)
        return {"block": int(parsed["block"]), "block_hash": block_hash}

    def __init__(
        self,
        *,
        rpc_call: Callable[..., Any],
        archive_rpc_call: Optional[Callable[..., Any]] = None,
        finalization_sleep: Callable[[float], None] = time.sleep,
        epoch_authority_supplier: Optional[
            Callable[[], Optional[Mapping[str, Any]]]
        ] = None,
    ) -> None:
        if not callable(rpc_call):
            raise ValidatorChainSourceV2Error("chain RPC adapter is required")
        if archive_rpc_call is not None and not callable(archive_rpc_call):
            raise ValidatorChainSourceV2Error("archive RPC adapter is invalid")
        self._rpc_call = rpc_call
        self._archive_rpc_call = archive_rpc_call
        self._finalization_sleep = finalization_sleep
        if epoch_authority_supplier is None:
            raise ValidatorChainSourceV2Error(
                "official SN71 epoch authority supplier is unavailable"
            )
        self._epoch_authority_supplier = epoch_authority_supplier

    @chain_read("signing_runtime")
    def read_chain_signing_runtime(
        self,
        *,
        runtime_block_hash: str,
        max_block_drift: int,
    ) -> Dict[str, Any]:
        """Read one canonical finalized runtime through the configured host RPC."""

        requested_hash = normalize_raw_hash(
            runtime_block_hash, "runtime block hash"
        )
        normalized_drift = int(max_block_drift)
        if not 1 <= normalized_drift <= 1024:
            raise ValidatorChainSourceV2Error(
                "runtime block drift policy is invalid"
            )
        request_id = 1

        def invoke(method: str, params: Sequence[Any]) -> Any:
            nonlocal request_id
            result = self._call(method=method, params=params, request_id=request_id)
            request_id += 1
            return result

        finalized_hash = normalize_raw_hash(
            invoke('chain_getFinalizedHead', []),
            "finalized head",
        )
        finalized_header = parse_finalized_header(
            invoke('chain_getHeader', ['0x' + finalized_hash])
        )
        requested_header = parse_finalized_header(
            invoke('chain_getHeader', ['0x' + requested_hash])
        )
        finalized_block = int(finalized_header["block"])
        runtime_block = int(requested_header["block"])
        if (
            runtime_block > finalized_block
            or finalized_block - runtime_block > normalized_drift
        ):
            raise ValidatorChainSourceV2Error(
                "runtime block is not within the finalized signing window"
            )
        canonical_hash = normalize_raw_hash(
            invoke('chain_getBlockHash', [runtime_block]),
            "canonical runtime block hash",
        )
        if canonical_hash != requested_hash:
            raise ValidatorChainSourceV2Error(
                "runtime block is not canonical at its exact height"
            )
        try:
            version = parse_runtime_version(
                invoke('state_getRuntimeVersion', ['0x' + requested_hash])
            )
        except ChainSourceV2Error as exc:
            raise ValidatorChainSourceV2Error(
                "runtime version response is invalid"
            ) from exc
        genesis_hash = normalize_raw_hash(
            invoke('chain_getBlockHash', [0]),
            "genesis block hash",
        )
        return {
            "runtime_block": runtime_block,
            "runtime_block_hash": requested_hash,
            "finalized_block": finalized_block,
            "finalized_block_hash": finalized_hash,
            "spec_version": version["spec_version"],
            "transaction_version": version["transaction_version"],
            "genesis_hash": genesis_hash,
        }

    @chain_read("account_nonce")
    def read_finalized_account_nonce(
        self, *, account_public_key_hex: str, finalized_block_hash: str, archive: bool = False
    ) -> int:
        """Read nonce from authenticated System.Account at one finalized hash."""

        try:
            account = bytes.fromhex(str(account_public_key_hex or ""))
        except ValueError as exc:
            raise ValidatorChainSourceV2Error("account public key is invalid") from exc
        target = normalize_raw_hash(finalized_block_hash, "finalized block hash")
        if archive and self._archive_rpc_call is None:
            raise ValidatorChainSourceV2Error("archived account nonce is unavailable")
        call = self._archive_call if archive else self._call
        result = call(method='state_getStorage', params=[system_account_storage_key(account), '0x' + target], request_id=1)
        try:
            return decode_system_account_nonce(result)
        except ChainSourceV2Error as exc:
            raise ValidatorChainSourceV2Error("finalized account nonce is invalid") from exc

    @chain_read("canonical_block_hash")
    def read_canonical_block_hash(self, *, block: int) -> str:
        result = self._call(method='chain_getBlockHash', params=[int(block)], request_id=1)
        return normalize_raw_hash(result, "canonical block hash")


    def _muse_graph(self, number: int, digest: str, *, root: Optional[str] = None):
        """Read only from the trusted transports, at the canonical hash of this finalized height."""
        digest = normalize_raw_hash(digest, "Muse block")
        if self.read_canonical_block_hash(block=number) != digest:
            raise ValidatorChainSourceV2Error("Muse block is not canonical")
        h = "0x" + digest
        header = parse_finalized_header(self._archive_call(method="chain_getHeader", params=[h], request_id=1))
        if header["block"] != number or (root is not None and header["state_root"] != root):
            raise ValidatorChainSourceV2Error("Muse header or state root changed")
        meta = decode_selective_metagraph_result(self._archive_call(
            method="state_call", params=[CHAIN_RPC_METHOD, encode_selective_metagraph_params(netuid=71), h],
            request_id=2))
        if meta["netuid"] != 71 or meta["block"] != number or len(set(meta["hotkeys"])) != len(meta["hotkeys"]):
            raise ValidatorChainSourceV2Error("Muse metagraph differs")
        return header, meta

    def _muse_storage(self, key: str, digest: str):
        return self._archive_call(method="state_getStorage", params=[key, digest], request_id=3)

    def _muse_recipient(self, award, burn, meta, digest):
        """Bind the registered hotkey, its actual owner and its permit at the same finalized block."""
        from hashlib import blake2b
        from leadpoet_canonical.chain_source_v2 import _compact_decode, _twox128, ss58_encode_account_id

        def field(name, suffix):
            key = "0x" + (_twox128(b"SubtensorModule") + _twox128(name) + suffix).hex()
            raw = self._muse_storage(key, digest)
            if not isinstance(raw, str) or not raw.startswith("0x"):
                raise ValidatorChainSourceV2Error("missing Muse identity evidence")
            return bytes.fromhex(raw[2:])

        subnet = (71).to_bytes(2, "little")
        uid = award["uid"]
        hotkeys = meta["hotkeys"]
        if not 0 < uid < len(hotkeys) or meta["owner_hotkey"] != burn or burn not in hotkeys:
            raise ValidatorChainSourceV2Error("Muse owner registry mismatch")
        raw = field(b"Keys", subnet + uid.to_bytes(2, "little"))
        if ss58_encode_account_id(raw) != award["hotkey"] or hotkeys[uid] != award["hotkey"]:
            raise ValidatorChainSourceV2Error("Muse UID changed")
        holder = field(b"Owner", blake2b(raw, digest_size=16).digest() + raw)
        permits = field(b"ValidatorPermit", subnet)
        size, start = _compact_decode(permits, 0)
        if (ss58_encode_account_id(holder) != award["owner"] or holder == field(b"SubnetOwner", subnet)
                or size != len(hotkeys) or len(permits) != start + size
                or any(x > 1 for x in permits[start:]) or permits[start + uid]):
            raise ValidatorChainSourceV2Error("Muse owner or permit changed")

    def check_muse_signing_head(self, state, snapshot, runtime):
        """A long reveal check must not let a subsequent UID or owner change pass."""
        digest = "0x" + normalize_raw_hash(runtime["finalized_block_hash"], "Muse signing head")
        _, live = self._muse_graph(runtime["finalized_block"], digest)
        if live["hotkeys"] != snapshot["metagraph"]["hotkeys"]:
            raise ValidatorChainSourceV2Error("registry changed before Muse signing")
        self._muse_recipient(state["muse_award"], state["burn_hotkey"], live, digest)

    def verify_muse_admission(self, state, snapshot, matured, prior, receipt):
        """Independently check Q-2 payment, Q-1 reveals and Q registration before a Q vote."""
        from leadpoet_canonical.muse_rewards import award_valuation

        award = state["muse_award"]
        if receipt["block_hash"] != award_valuation(award, state)["block_hash"]:
            raise ValidatorChainSourceV2Error("Muse award anchor differs")
        boundary, h, live, head = self.verify_muse_history(state, snapshot, matured, prior, receipt)
        self._muse_recipient(award, state["burn_hotkey"], boundary, h)
        self._muse_recipient(award, state["burn_hotkey"], live, head)

    def verify_muse_history(self, state, snapshot, matured, prior, receipt):
        """Prove previous votes and actual payment, including when no winner is active."""
        from leadpoet_canonical.arena_weights import derive_arena_weights
        from leadpoet_canonical.chain_source_v2 import ss58_encode_account_id
        from leadpoet_canonical.muse_rewards import MANAGED_HOTKEYS
        from lab_arena.collection_distributions import validate_matured_receipt

        start = state["valid_from_block"]
        here = snapshot["header"]["block"]
        authority = snapshot["epoch_authority"]
        if (authority["last_epoch_block"] != start or authority["next_epoch_block"] != state["valid_until_block"] + 1
                or not start <= here <= state["valid_until_block"]):
            raise ValidatorChainSourceV2Error("Muse epoch window differs")
        h = receipt["block_hash"]
        head = "0x" + normalize_raw_hash(snapshot["finalized_block_hash"], "Muse head")
        first, boundary = self._muse_graph(start, h)
        _, live = self._muse_graph(here, head, root=snapshot["header"]["state_root"])
        if live != snapshot["metagraph"]:
            raise ValidatorChainSourceV2Error("Muse finalized registry changed")
        parent_hash = "0x" + first["parent_hash"]
        _, parent = self._muse_graph(start - 1, parent_hash)
        if receipt["block_hash"] != h or receipt["parent_hash"] != parent_hash:
            raise ValidatorChainSourceV2Error("Muse settlement block differs")
        self._check_muse_event(receipt, parent["hotkeys"], boundary["hotkeys"])
        if "muse_award" in matured:
            self._muse_recipient(matured["muse_award"], state["burn_hotkey"], parent, parent_hash)
            self._muse_recipient(matured["muse_award"], state["burn_hotkey"], boundary, h)

        def observed(meta, block):
            return {key: decode_weights_storage(self._muse_storage(
                weights_storage_key(netuid=71, validator_uid=meta["hotkeys"].index(key)), block))
                    for key in MANAGED_HOTKEYS}

        for registry, block in ((parent, parent_hash), (boundary, h)):
            validate_matured_receipt(receipt, matured=matured, prior=prior, hotkeys=registry["hotkeys"],
                                      validators=MANAGED_HOTKEYS, observed_weights=observed(registry, block))
        expected = derive_arena_weights(prior, parent["hotkeys"])
        weights = list(zip(expected["sparse_uids"], expected["sparse_weights_u16"]))
        bindings = [{"uid": uid, "hotkey": parent["hotkeys"][uid]} for uid, _ in weights]
        validate_rewarded_uid_ownership(live["hotkeys"], bindings)
        if "muse_award" in prior:
            self._muse_recipient(prior["muse_award"], state["burn_hotkey"], live, head)
        index = authority["subnet_epoch_index"] - 1
        queued = decode_timelocked_weight_commits(self._muse_storage(
            timelocked_weight_commits_storage_key(netuid=71, subnet_epoch_index=index), parent_hash))
        for validator, actual in observed(live, head).items():
            hits = [item for item in queued
                    if ss58_encode_account_id(bytes.fromhex(item["hotkey_public_key"])) == validator
                    and prior["valid_from_block"] <= item["submitted_at"] < start]
            if len(hits) != 1 or sorted(actual) != weights:
                raise ValidatorChainSourceV2Error("missing or stale managed Muse allocation")
            item = hits[0]
            proof = self.prove_timelocked_reveal_transition(
                netuid=71, validator_hotkey=validator, hotkey_public_key_hex=item["hotkey_public_key"],
                subnet_epoch_index=index, commitment_hex=item["commitment_hex"], reveal_round=item["reveal_round"],
                inclusion_block=item["submitted_at"], reveal_deadline_block=here, expected_weights=weights,
                expected_recipient_uid_hotkeys=bindings, chain_profile={"genesis_hash": state["genesis_hash"]})
            if not proof or not start <= proof["reveal_block"] <= here:
                raise ValidatorChainSourceV2Error("managed Muse reveal is unproved")
        return boundary, h, live, head

    def _check_muse_event(self, receipt, before, after):
        from leadpoet_canonical.subtensor_events_v2 import decode_system_events_v2

        runtime = self._archive_call(method="state_getRuntimeVersion", params=[receipt["parent_hash"]], request_id=4)
        profile = load_subtensor_events_profile_v2(spec_version=runtime["specVersion"])
        def raw(k):
            value = self._muse_storage(k, receipt["block_hash"])
            if not isinstance(value, str) or not value.startswith("0x"):
                raise ValidatorChainSourceV2Error("missing Muse event evidence")
            return bytes.fromhex(value[2:])

        events = decode_system_events_v2(raw(system_events_storage_key()), profile=profile,
                                         event_count_raw=raw(system_event_count_storage_key()))
        matches = [(i, e) for i, e in enumerate(events) if e.get("runtime_event") == "SubtensorModule"
                   and e.get("pallet_event") == "IncentiveAlphaEmittedToMiners" and e["fields"][0] % 4096 == 71]
        primary = [(i, e) for i, e in matches if e["fields"][0] == 71]
        if (len(primary) != 1 or primary[0][0] != receipt["event_index"]
                or primary[0][1]["phase"] != "Initialization"
                or any(any(e["fields"][1]) for _, e in matches if e["fields"][0] != 71)):
            raise ValidatorChainSourceV2Error("ambiguous Muse miner event")
        values = primary[0][1]["fields"][1]
        if len(values) not in (len(before), len(after)):
            raise ValidatorChainSourceV2Error("Muse miner registry size differs")
        paid = {}
        for uid, amount in enumerate(values):
            if amount:
                if uid >= min(len(before), len(after)) or before[uid] != after[uid]:
                    raise ValidatorChainSourceV2Error("ambiguous Muse payee")
                paid[after[uid]] = amount
        if paid != receipt["miner_emissions_rao"]:
            raise ValidatorChainSourceV2Error("Muse payment differs from finalized event")

    @chain_read("confirm_reveal")
    def prove_timelocked_reveal_transition(
        self, *, netuid: int, validator_hotkey: str,
        hotkey_public_key_hex: str, subnet_epoch_index: int,
        commitment_hex: str, reveal_round: int, inclusion_block: int,
        reveal_deadline_block: int, expected_weights: Sequence[Tuple[int, int]],
        expected_recipient_uid_hotkeys: Sequence[Mapping[str, Any]],
        chain_profile: Mapping[str, Any],
        classify_reveal_expired: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Prove the first present-to-absent commit transition and its weights.

        With ``classify_reveal_expired`` the weight confirm path may receive a
        ``status: reveal_expired`` record instead of an error when drand never
        delivered the reveal round. Other callers keep the strict proof.

        The storage transition is read at exact finalized historical blocks.
        LastUpdate records each timelocked commit and is deliberately not
        changed when commit-reveal applies the weights. Bind it to this commit
        at its inclusion block; a later valid commit may advance it before this
        commitment is revealed.
        """

        if self._archive_rpc_call is None:
            raise ValidatorChainSourceV2Error("archive RPC is required for Arena reveal proof")
        head = self.read_finalized_head()
        start = int(inclusion_block)
        end = min(int(reveal_deadline_block), int(head["block"]))
        if end <= start:
            return None
        request_id = 1
        def archive(method: str, params: Sequence[Any]) -> Any:
            nonlocal request_id
            result = self._archive_call(method=method, params=list(params), request_id=request_id)
            request_id += 1
            return result

        commit_key = timelocked_weight_commits_storage_key(
            netuid=int(netuid), subnet_epoch_index=int(subnet_epoch_index)
        )

        # The search only visits finalized heights. Bind subsequent storage
        # and event checks to the same verified hashes for this proof alone.
        @cache
        def block_hash(number: int) -> str:
            return normalize_raw_hash(
                archive('chain_getBlockHash', [int(number)]),
                "reveal proof block hash",
            )

        def is_present(number: int) -> bool:
            digest = block_hash(number)
            commits = decode_timelocked_weight_commits(archive('state_getStorage', [commit_key, '0x' + digest]))
            return any(
                item["hotkey_public_key"] == str(hotkey_public_key_hex)
                and item["commitment_hex"] == str(commitment_hex)
                and int(item["reveal_round"]) == int(reveal_round)
                for item in commits
            )

        if not is_present(start):
            raise ValidatorChainSourceV2Error("Arena commitment is absent at inclusion block")
        inclusion_digest = block_hash(start)
        inclusion_metagraph = decode_selective_metagraph_result(archive('state_call', [CHAIN_RPC_METHOD, encode_selective_metagraph_params(netuid=int(netuid)), '0x' + inclusion_digest]))
        inclusion_matches = [
            uid for uid, hotkey in enumerate(inclusion_metagraph["hotkeys"])
            if hotkey == validator_hotkey
        ]
        if len(inclusion_matches) != 1:
            raise ValidatorChainSourceV2Error(
                "validator hotkey has no unique UID at commitment inclusion"
            )
        inclusion_uid = inclusion_matches[0]
        inclusion_updates = list(decode_last_update_storage(archive('state_getStorage', [last_update_storage_key(netuid=int(netuid)), '0x' + inclusion_digest])))
        if (inclusion_uid >= len(inclusion_updates)
                or int(inclusion_updates[inclusion_uid]) != start):
            raise ValidatorChainSourceV2Error(
                "LastUpdate does not bind the Arena commitment inclusion"
            )
        if is_present(end):
            return None
        low, high = start, end
        while high - low > 1:
            middle = (low + high) // 2
            if is_present(middle):
                low = middle
            else:
                high = middle
        transition = high
        digest = block_hash(transition)
        metagraph = decode_selective_metagraph_result(archive('state_call', [CHAIN_RPC_METHOD, encode_selective_metagraph_params(netuid=int(netuid)), '0x' + digest]))
        matches = [uid for uid, hotkey in enumerate(metagraph["hotkeys"]) if hotkey == validator_hotkey]
        if len(matches) != 1:
            raise ValidatorChainSourceV2Error("validator hotkey has no unique UID at reveal transition")
        uid = matches[0]
        if uid != inclusion_uid:
            raise ValidatorChainSourceV2Error(
                "validator UID changed between commitment and reveal"
            )
        validate_rewarded_uid_ownership(
            metagraph["hotkeys"], expected_recipient_uid_hotkeys
        )
        weights = list(decode_weights_storage(archive('state_getStorage', [weights_storage_key(netuid=int(netuid), validator_uid=uid), '0x' + digest])))
        updates = list(decode_last_update_storage(archive('state_getStorage', [last_update_storage_key(netuid=int(netuid)), '0x' + digest])))
        if (uid >= len(updates)
                or not int(inclusion_block) <= int(updates[uid]) <= transition):
            raise ValidatorChainSourceV2Error(
                "LastUpdate is outside the proved commit-reveal interval"
            )
        def reveal_expired(cause: Exception) -> Dict[str, Any]:
            """Classify a queue removal that could not have revealed.

            Subtensor reveals a commitment in block initialization, before the
            block body can store a new drand pulse. If the parent state holds
            no pulse for the reveal round, this commitment cannot have been
            applied. It is gone from the queue, so it can never be applied.
            Any other failure stays a failure.
            """
            if not classify_reveal_expired:
                raise cause
            parent = block_hash(transition - 1)
            last_round = decode_drand_last_stored_round(archive(
                'state_getStorage', [DRAND_LAST_STORED_ROUND_STORAGE_KEY, '0x' + parent]))
            # Stored rounds only grow, so a round still missing after the
            # transition block was missing whatever the hook order.
            after_round = decode_drand_last_stored_round(archive(
                'state_getStorage', [DRAND_LAST_STORED_ROUND_STORAGE_KEY, '0x' + digest]))
            if max(last_round, after_round) >= int(reveal_round):
                raise cause
            return {
                "status": "reveal_expired", "expired_block": transition,
                "expired_block_hash": digest, "validator_uid": uid,
                "drand_last_stored_round": last_round,
                "drand_last_stored_round_after": after_round,
                "reveal_round": int(reveal_round),
                "transition_hash": sha256_json({
                    "commitment_hex": str(commitment_hex), "present_at": low,
                    "absent_at": transition, "parent_block_hash": parent,
                    "drand_last_stored_round": last_round,
                    "drand_last_stored_round_after": after_round,
                    "reveal_round": int(reveal_round),
                }),
            }

        if weights != [(int(uid_), int(weight)) for uid_, weight in expected_weights]:
            return reveal_expired(ValidatorChainSourceV2Error(
                "revealed weights differ at commit transition"))

        # A queue entry is removed even when automatic decryption or weight
        # application fails. Therefore disappearance alone is not a reveal
        # proof. Require the runtime's exact successful initialization event.
        pre_transition_hash = block_hash(transition - 1)
        runtime = parse_runtime_version(archive('state_getRuntimeVersion', ['0x' + pre_transition_hash]))
        metadata_value = archive('state_getMetadata', ['0x' + pre_transition_hash])
        if not isinstance(metadata_value, str) or not metadata_value.startswith("0x"):
            raise ValidatorChainSourceV2Error("reveal runtime metadata is absent")
        metadata_raw = bytes.fromhex(metadata_value[2:])
        decode_runtime_metadata_commitment(metadata_value)
        runtime_code_hash = normalize_raw_hash(archive('state_getStorageHash', [RUNTIME_CODE_STORAGE_KEY, '0x' + pre_transition_hash]), "reveal runtime code hash")
        event_profile = validate_subtensor_events_profile_v2(
            load_subtensor_events_profile_v2(
                spec_version=int(runtime["spec_version"])
            ),
            genesis_hash=str(chain_profile["genesis_hash"]),
            spec_version=int(runtime["spec_version"]),
            transaction_version=int(runtime["transaction_version"]),
            metadata_raw=metadata_raw,
            runtime_code_hash="0x" + runtime_code_hash,
        )
        events_value = archive('state_getStorage', [system_events_storage_key(), '0x' + digest])
        event_count_value = archive('state_getStorage', [system_event_count_storage_key(), '0x' + digest])
        if (not isinstance(events_value, str) or not events_value.startswith("0x")
                or not isinstance(event_count_value, str)
                or not event_count_value.startswith("0x")):
            raise ValidatorChainSourceV2Error("reveal event storage is absent")
        before_queue = None
        multiple_account_entries = False
        if supports_timelocked_queue_reveal_v2(event_profile):
            before_queue = archive('state_getStorage', [commit_key, '0x' + pre_transition_hash])
            multiple_account_entries = sum(
                item["hotkey_public_key"] == str(hotkey_public_key_hex)
                for item in decode_timelocked_weight_commits(before_queue)
            ) > 1
        if not multiple_account_entries:
            try:
                event_witness = prove_timelocked_weights_reveal_v2(
                    bytes.fromhex(events_value[2:]), profile=event_profile,
                    event_count_raw=bytes.fromhex(event_count_value[2:]),
                    expected_netuid=int(netuid), expected_uid=int(uid),
                    expected_account_id_hex=str(hotkey_public_key_hex),
                )
            except (SubtensorEventsV2Error, ValidatorChainSourceV2Error) as exc:
                return reveal_expired(exc)
        else:
            # Inspect the queue before selecting an event. A failed target and
            # another successful commitment can otherwise leave a misleading
            # unique event pair. Never fall through on multi-entry ambiguity.
            after_queue = archive('state_getStorage', [commit_key, '0x' + digest])
            parent_header = archive('chain_getHeader', ['0x' + pre_transition_hash])
            transition_header = archive('chain_getHeader', ['0x' + digest])
            parent_metagraph = decode_selective_metagraph_result(archive('state_call', [
                CHAIN_RPC_METHOD, encode_selective_metagraph_params(netuid=int(netuid)),
                '0x' + pre_transition_hash]))
            scheduler = {
                name: decode_subnet_epoch_storage(archive('state_getStorage', [
                    subnet_epoch_storage_key(storage_name=name, netuid=int(netuid)),
                    '0x' + pre_transition_hash]), storage_name=name)
                for name in ('SubnetEpochIndex', 'LastEpochBlock', 'Tempo',
                             'PendingEpochAt', 'BlocksSinceLastStep')
            }
            period_override = decode_reveal_period_epochs_storage(archive('state_getStorage', [
                reveal_period_epochs_storage_key(netuid=int(netuid)), '0x' + pre_transition_hash]))
            try:
                event_witness = prove_timelocked_weights_queue_reveal_v2(
                    bytes.fromhex(events_value[2:]), profile=event_profile,
                    event_count_raw=bytes.fromhex(event_count_value[2:]),
                    expected_netuid=int(netuid), expected_uid=int(uid),
                    expected_account_id_hex=str(hotkey_public_key_hex),
                    expected_commitment_hex=str(commitment_hex),
                    expected_reveal_round=int(reveal_round), expected_submitted_at=int(inclusion_block),
                    subnet_epoch_index=int(subnet_epoch_index),
                    queue_before_raw=before_queue, queue_after_raw=after_queue,
                    parent_block_hash='0x' + pre_transition_hash, transition_block_hash='0x' + digest,
                    parent_header=parent_header, transition_header=transition_header,
                    parent_metagraph=parent_metagraph, transition_metagraph=metagraph,
                    scheduler=scheduler, reveal_period_override=period_override,
                )
            except (SubtensorEventsV2Error, ValidatorChainSourceV2Error) as exc:
                return reveal_expired(exc)
        return {
            "reveal_block": transition, "reveal_block_hash": digest,
            "validator_uid": uid, "last_update": int(updates[uid]),
            "weights": weights, "event_witness": event_witness,
            "transition_hash": sha256_json({
                "commitment_hex": str(commitment_hex), "present_at": low,
                "absent_at": transition, "weights": [list(item) for item in weights],
                "last_update": int(updates[uid]),
                "event_witness": event_witness,
                "recipient_uid_hotkeys": list(expected_recipient_uid_hotkeys),
            }),
        }

    def _read_stateful_epoch_authority(
        self,
        *,
        configuration: Mapping[str, Any],
        finalized_hash: str,
        header: Mapping[str, Any],
        netuid: int,
        settlement_epoch_id: int,

        request_id_start: int,


        historical_snapshot: bool = False,
    ) -> Dict[str, Any]:
        if not isinstance(configuration, Mapping) or set(configuration) != {
            "mode",
            "cutover_manifest",
        }:
            raise ValidatorChainSourceV2Error(
                "measured epoch authority configuration is invalid"
            )
        if configuration.get("mode") != "stateful_v1":
            raise ValidatorChainSourceV2Error("measured epoch mode is invalid")
        cutover = configuration.get("cutover_manifest")
        cutover_fields = {
            "schema_version",
            "epoch_scheme",
            "network_genesis_hash",
            "netuid",
            "cutover_block",
            "cutover_block_hash",
            "first_subnet_epoch_index",
            "first_settlement_epoch_id",
            "last_legacy_epoch_id",
            "mapping_hash",
        }
        if not isinstance(cutover, Mapping) or set(cutover) != cutover_fields:
            raise ValidatorChainSourceV2Error("measured epoch cutover is absent")
        if (
            cutover.get("schema_version") != "leadpoet.subnet_epoch_cutover.v1"
            or cutover.get("epoch_scheme") != "bittensor.subnet_epoch_index.v1"
        ):
            raise ValidatorChainSourceV2Error("measured epoch cutover schema is invalid")
        for field in (
            "netuid",
            "cutover_block",
            "first_subnet_epoch_index",
            "first_settlement_epoch_id",
            "last_legacy_epoch_id",
        ):
            if (
                not isinstance(cutover.get(field), int)
                or isinstance(cutover.get(field), bool)
                or int(cutover[field]) < 0
            ):
                raise ValidatorChainSourceV2Error(
                    "measured epoch cutover %s is invalid" % field
                )
        try:
            normalize_raw_hash(cutover["network_genesis_hash"], "network genesis")
            normalize_raw_hash(cutover["cutover_block_hash"], "cutover block hash")
        except ChainSourceV2Error as exc:
            raise ValidatorChainSourceV2Error(
                "measured epoch cutover hash is invalid"
            ) from exc
        cutover_body = {
            field: cutover[field]
            for field in (
                "schema_version",
                "epoch_scheme",
                "network_genesis_hash",
                "netuid",
                "cutover_block",
                "cutover_block_hash",
                "first_subnet_epoch_index",
                "first_settlement_epoch_id",
                "last_legacy_epoch_id",
            )
        }
        if (
            int(cutover["first_settlement_epoch_id"])
            != int(cutover["last_legacy_epoch_id"]) + 1
            or str(cutover.get("mapping_hash") or "").lower()
            != sha256_json(cutover_body)
        ):
            raise ValidatorChainSourceV2Error("measured epoch cutover mapping is invalid")
        if int(cutover.get("netuid", -1)) != int(netuid):
            raise ValidatorChainSourceV2Error("measured epoch cutover netuid differs")
        request_id = int(request_id_start)

        def invoke(
            adapter: Callable[..., Dict[str, Any]],
            method: str,
            params: Sequence[Any],

        ) -> Any:
            nonlocal request_id
            result = adapter(method=method, params=params, request_id=request_id)
            request_id += 1
            return result

        def live_call(method: str, params: Sequence[Any]) -> Any:
            return invoke(self._call, method, params)

        def archive_call(
            method: str,
            params: Sequence[Any],

        ) -> Any:
            return invoke(self._archive_call, method, params)

        genesis_hash = normalize_raw_hash(
            archive_call('chain_getBlockHash', [0]),
            "genesis block hash",
        )
        cutover_block = int(cutover["cutover_block"])
        observed_cutover_hash = normalize_raw_hash(
            archive_call('chain_getBlockHash', [cutover_block]),
            "cutover block hash",
        )
        if "0x" + genesis_hash != str(cutover["network_genesis_hash"]):
            raise ValidatorChainSourceV2Error("chain genesis differs from cutover")
        if "0x" + observed_cutover_hash != str(cutover["cutover_block_hash"]):
            raise ValidatorChainSourceV2Error("chain cutover block hash differs")
        if cutover_block <= 0:
            raise ValidatorChainSourceV2Error(
                "measured cutover block has no predecessor"
            )
        cutover_header = parse_finalized_header(
            archive_call('chain_getHeader', ['0x' + observed_cutover_hash])
        )
        if int(cutover_header["block"]) != cutover_block:
            raise ValidatorChainSourceV2Error(
                "chain cutover header block differs"
            )
        cutover_index_key = subnet_epoch_storage_key(
            storage_name="SubnetEpochIndex",
            netuid=int(netuid),
        )
        cutover_index = decode_subnet_epoch_storage(
            archive_call('state_getStorage', [cutover_index_key, '0x' + observed_cutover_hash]),
            storage_name="SubnetEpochIndex",
        )
        predecessor_hash = normalize_raw_hash(
            archive_call('chain_getBlockHash', [cutover_block - 1]),
            "cutover predecessor block hash",
        )
        predecessor_index = decode_subnet_epoch_storage(
            archive_call('state_getStorage', [cutover_index_key, '0x' + predecessor_hash]),
            storage_name="SubnetEpochIndex",
        )
        if (
            cutover_index != int(cutover["first_subnet_epoch_index"])
            or predecessor_index + 1 != cutover_index
        ):
            raise ValidatorChainSourceV2Error(
                "measured cutover is not an official epoch transition"
            )

        snapshot_call = archive_call if historical_snapshot else live_call
        decoded = {}
        for storage_name in (
            "Tempo",
            "LastEpochBlock",
            "PendingEpochAt",
            "SubnetEpochIndex",
            "BlocksSinceLastStep",
        ):
            storage_value = snapshot_call(
                "state_getStorage",
                [
                    subnet_epoch_storage_key(
                        storage_name=storage_name,
                        netuid=int(netuid),
                    ),
                    "0x" + finalized_hash,
                ],
            )
            decoded[storage_name] = decode_subnet_epoch_storage(
                storage_value,
                storage_name=storage_name,
            )
        current_observed_at = _chain_timestamp(
            decode_timestamp_now_storage(
                snapshot_call(
                    "state_getStorage",
                    [timestamp_now_storage_key(), "0x" + finalized_hash],
                )
            )
        )

        current_block = int(header["block"])
        tempo = int(decoded["Tempo"])
        last_epoch_block = int(decoded["LastEpochBlock"])
        pending_epoch_at = int(decoded["PendingEpochAt"])
        subnet_epoch_index = int(decoded["SubnetEpochIndex"])
        blocks_since_last_step = int(decoded["BlocksSinceLastStep"])
        if tempo <= 0 or last_epoch_block > current_block:
            raise ValidatorChainSourceV2Error("finalized epoch schedule is invalid")
        first_index = int(cutover["first_subnet_epoch_index"])
        if subnet_epoch_index < first_index:
            raise ValidatorChainSourceV2Error(
                "finalized epoch state predates measured cutover"
            )
        mapped_epoch = int(cutover["first_settlement_epoch_id"]) + (
            subnet_epoch_index - first_index
        )
        if mapped_epoch != int(settlement_epoch_id):
            raise ValidatorChainSourceV2Error(
                "finalized subnet epoch differs from requested settlement epoch"
            )
        if current_block < cutover_block:
            raise ValidatorChainSourceV2Error("finalized block predates cutover")
        automatic_next = last_epoch_block + tempo
        if blocks_since_last_step > CHAIN_SUBTENSOR_MAX_TEMPO:
            next_epoch_block = current_block
        else:
            safety_next = current_block + (
                CHAIN_SUBTENSOR_MAX_TEMPO + 1 - blocks_since_last_step
            )
            next_epoch_block = (
                min(automatic_next, pending_epoch_at, safety_next)
                if pending_epoch_at > 0
                else min(automatic_next, safety_next)
            )
        epoch_ref = sha256_json(
            {
                "epoch_scheme": cutover["epoch_scheme"],
                "network_genesis_hash": cutover["network_genesis_hash"],
                "netuid": int(netuid),
                "subnet_epoch_index": subnet_epoch_index,
            }
        )

        def boundary_call(
            method: str,
            params: Sequence[Any],

        ) -> Any:
            nonlocal request_id
            result = self._archive_call(method=method, params=params, request_id=request_id)
            request_id += 1
            return result

        index_key = subnet_epoch_storage_key(
            storage_name="SubnetEpochIndex",
            netuid=int(netuid),
        )
        probed = {}

        def probe_index(
            block_number: int,
            known_hash: Optional[str] = None,
            *,
            live: bool = False,
        ) -> Any:
            normalized_block = int(block_number)
            cached = probed.get(normalized_block)
            if cached is not None:
                return cached
            index_call = live_call if live else boundary_call
            block_hash = known_hash or normalize_raw_hash(
                boundary_call('chain_getBlockHash', [normalized_block]),
                "subnet epoch search block hash",
            )
            observed_index = decode_subnet_epoch_storage(
            index_call(
                "state_getStorage",
                [index_key, "0x" + block_hash],
            ),
                storage_name="SubnetEpochIndex",
            )
            probed[normalized_block] = (block_hash, observed_index)
            return probed[normalized_block]

        _current_hash, current_index_for_search = probe_index(
            current_block,
            finalized_hash,
            live=not historical_snapshot,
        )
        if current_index_for_search != subnet_epoch_index:
            raise ValidatorChainSourceV2Error(
                "finalized subnet epoch changed during boundary search"
            )
        if subnet_epoch_index == first_index:
            boundary_block = cutover_block
            boundary_hash, boundary_index = probe_index(
                boundary_block,
                observed_cutover_hash,
            )
            if boundary_index != subnet_epoch_index:
                raise ValidatorChainSourceV2Error(
                    "cutover boundary subnet epoch index differs"
                )
        else:
            high = current_block
            step = 1
            low = None
            # The official scheduler records the boundary as LastEpochBlock.
            # Probe it first so the search touches two blocks instead of a
            # wide range; the transition checks below still decide.
            if cutover_block < last_epoch_block <= current_block:
                _hint_hash, hint_index = probe_index(last_epoch_block)
                if hint_index == subnet_epoch_index:
                    _before_hash, before_index = probe_index(last_epoch_block - 1)
                    if before_index + 1 == subnet_epoch_index:
                        high = last_epoch_block
                        low = last_epoch_block - 1
            while low is None:
                candidate = max(cutover_block, current_block - step)
                _candidate_hash, candidate_index = probe_index(candidate)
                if candidate_index > subnet_epoch_index:
                    raise ValidatorChainSourceV2Error(
                        "historical subnet epoch index is not monotonic"
                    )
                if candidate_index < subnet_epoch_index:
                    low = candidate
                    break
                high = candidate
                if candidate == cutover_block:
                    raise ValidatorChainSourceV2Error(
                        "subnet epoch boundary does not follow cutover"
                    )
                step *= 2
            while high - low > 1:
                midpoint = low + (high - low) // 2
                _midpoint_hash, midpoint_index = probe_index(midpoint)
                if midpoint_index > subnet_epoch_index:
                    raise ValidatorChainSourceV2Error(
                        "historical subnet epoch index is not monotonic"
                    )
                if midpoint_index < subnet_epoch_index:
                    low = midpoint
                else:
                    high = midpoint
            boundary_block = high
            boundary_hash, boundary_index = probe_index(boundary_block)
            _predecessor_hash, predecessor_index = probe_index(boundary_block - 1)
            if (
                boundary_index != subnet_epoch_index
                or predecessor_index + 1 != subnet_epoch_index
            ):
                raise ValidatorChainSourceV2Error(
                    "subnet epoch boundary transition is invalid"
                )
        boundary_header = parse_finalized_header(
            boundary_call('chain_getHeader', ['0x' + boundary_hash])
        )
        if int(boundary_header["block"]) != boundary_block:
            raise ValidatorChainSourceV2Error(
                "subnet epoch boundary header block differs"
            )
        boundary_decoded = {}
        for storage_name in (
            "Tempo",
            "LastEpochBlock",
            "PendingEpochAt",
            "SubnetEpochIndex",
            "BlocksSinceLastStep",
        ):
            boundary_decoded[storage_name] = decode_subnet_epoch_storage(
                boundary_call('state_getStorage', [subnet_epoch_storage_key(storage_name=storage_name, netuid=int(netuid)), '0x' + boundary_hash]),
                storage_name=storage_name,
            )
        boundary_observed_at = _chain_timestamp(
            decode_timestamp_now_storage(
                boundary_call('state_getStorage', [timestamp_now_storage_key(), '0x' + boundary_hash])
            )
        )
        boundary_tempo = int(boundary_decoded["Tempo"])
        boundary_last_epoch_block = int(boundary_decoded["LastEpochBlock"])
        boundary_pending_epoch_at = int(boundary_decoded["PendingEpochAt"])
        boundary_subnet_epoch_index = int(boundary_decoded["SubnetEpochIndex"])
        boundary_blocks_since_last_step = int(
            boundary_decoded["BlocksSinceLastStep"]
        )
        if (
            boundary_tempo <= 0
            or boundary_last_epoch_block != boundary_block
            or boundary_subnet_epoch_index != subnet_epoch_index
        ):
            raise ValidatorChainSourceV2Error(
                "historical subnet epoch boundary state differs"
            )
        boundary_next_epoch_block = boundary_last_epoch_block + boundary_tempo
        if boundary_blocks_since_last_step > CHAIN_SUBTENSOR_MAX_TEMPO:
            boundary_next_epoch_block = boundary_block
        else:
            boundary_safety_next = boundary_block + (
                CHAIN_SUBTENSOR_MAX_TEMPO
                + 1
                - boundary_blocks_since_last_step
            )
            boundary_next_epoch_block = (
                min(
                    boundary_next_epoch_block,
                    boundary_pending_epoch_at,
                    boundary_safety_next,
                )
                if boundary_pending_epoch_at > 0
                else min(boundary_next_epoch_block, boundary_safety_next)
            )
        boundary_snapshot = {
            "schema_version": "leadpoet.subnet_epoch_snapshot.v1",
            "epoch_scheme": cutover["epoch_scheme"],
            "network_genesis_hash": cutover["network_genesis_hash"],
            "netuid": int(netuid),
            "head_kind": "finalized",
            "block_hash": "0x" + boundary_hash,
            "current_block": boundary_last_epoch_block,
            "last_epoch_block": boundary_last_epoch_block,
            "pending_epoch_at": boundary_pending_epoch_at,
            "subnet_epoch_index": boundary_subnet_epoch_index,
            "tempo": boundary_tempo,
            "blocks_since_last_step": boundary_blocks_since_last_step,
            "observed_at": boundary_observed_at,
            "epoch_id": boundary_subnet_epoch_index,
            "epoch_ref": epoch_ref,
            "epoch_block": 0,
            "next_epoch_block": boundary_next_epoch_block,
            "blocks_remaining": max(
                0,
                boundary_next_epoch_block - boundary_last_epoch_block,
            ),
            "settlement_epoch_id": mapped_epoch,
            "cutover_mapping_hash": cutover["mapping_hash"],
        }
        return {
            "authority": {
                "schema_version": "leadpoet.subnet_epoch_snapshot.v1",
                "epoch_scheme": cutover["epoch_scheme"],
                "network_genesis_hash": cutover["network_genesis_hash"],
                "netuid": int(netuid),
                "head_kind": "finalized",
                "block_hash": "0x" + finalized_hash,
                "current_block": current_block,
                "last_epoch_block": last_epoch_block,
                "pending_epoch_at": pending_epoch_at,
                "subnet_epoch_index": subnet_epoch_index,
                "tempo": tempo,
                "blocks_since_last_step": blocks_since_last_step,
                "observed_at": current_observed_at,
                "epoch_id": subnet_epoch_index,
                "epoch_block": current_block - last_epoch_block,
                "next_epoch_block": next_epoch_block,
                "blocks_remaining": max(0, next_epoch_block - current_block),
                "epoch_ref": epoch_ref,
                "settlement_epoch_id": mapped_epoch,
                "cutover_mapping_hash": cutover["mapping_hash"],
            },
            "boundary_snapshot": boundary_snapshot,
            "next_request_id": request_id,
        }


    @chain_read("snapshot")
    def read_finalized_snapshot(self, *, netuid: int, epoch_id: int) -> Dict[str, Any]:
        finalized = self._call(method='chain_getFinalizedHead', params=[], request_id=1)
        finalized_hash = normalize_raw_hash(finalized, "finalized head")

        header_result = self._call(method='chain_getHeader', params=['0x' + finalized_hash], request_id=2)
        header = parse_finalized_header(header_result)
        epoch_configuration = self._epoch_authority_supplier()
        epoch_authority = None
        epoch_boundary = None
        next_request_id = 3
        historical_snapshot = False
        metagraph_call = self._call
        if epoch_configuration is None:
            raise ValidatorChainSourceV2Error(
                "official SN71 epoch authority is unavailable"
            )

        # Weight publication starts near the end of an epoch. The finalized
        # head can move into the next official epoch while gateway evidence is
        # being assembled. Select the just-finished epoch's final block from
        # authenticated state instead of binding the old settlement to a new
        # epoch head.
        cutover = epoch_configuration.get("cutover_manifest")
        if (
            isinstance(epoch_configuration, Mapping)
            and epoch_configuration.get("mode") == "stateful_v1"
            and isinstance(cutover, Mapping)
        ):
            cutover_body_fields = (
                "schema_version",
                "epoch_scheme",
                "network_genesis_hash",
                "netuid",
                "cutover_block",
                "cutover_block_hash",
                "first_subnet_epoch_index",
                "first_settlement_epoch_id",
                "last_legacy_epoch_id",
            )
            try:
                cutover_body = {
                    field: cutover[field] for field in cutover_body_fields
                }
                mapping_valid = (
                    set(cutover) == set(cutover_body_fields) | {"mapping_hash"}
                    and cutover.get("schema_version")
                    == "leadpoet.subnet_epoch_cutover.v1"
                    and cutover.get("epoch_scheme")
                    == "bittensor.subnet_epoch_index.v1"
                    and int(cutover["netuid"]) == int(netuid)
                    and str(cutover.get("mapping_hash") or "").lower()
                    == sha256_json(cutover_body)
                )
            except (KeyError, TypeError, ValueError):
                mapping_valid = False
            if mapping_valid:
                if self._archive_rpc_call is None:
                    raise ValidatorChainSourceV2Error(
                        "archive RPC adapter is required for historical epoch state"
                    )
                def selector_call(
                    storage_name: str,
                    request_id: int,
                ) -> int:
                    result = self._call(method='state_getStorage', params=[subnet_epoch_storage_key(storage_name=storage_name, netuid=int(netuid)), '0x' + finalized_hash], request_id=request_id)
                    return decode_subnet_epoch_storage(
                        result, storage_name=storage_name
                    )

                finalized_index = selector_call("SubnetEpochIndex", 3)
                finalized_last_epoch_block = selector_call("LastEpochBlock", 4)
                finalized_settlement_epoch = int(
                    cutover["first_settlement_epoch_id"]
                ) + (
                    finalized_index - int(cutover["first_subnet_epoch_index"])
                )
                next_request_id = 5
                if finalized_settlement_epoch == int(epoch_id) + 1:
                    target_block = int(finalized_last_epoch_block) - 1
                    if target_block < int(cutover["cutover_block"]):
                        raise ValidatorChainSourceV2Error(
                            "requested settlement epoch has no finalized predecessor"
                        )
                    target_hash_result = self._archive_call(method='chain_getBlockHash', params=[target_block], request_id=5)
                    finalized_hash = normalize_raw_hash(
                        target_hash_result,
                        "settlement predecessor block hash",
                    )
                    target_header_result = self._archive_call(method='chain_getHeader', params=['0x' + finalized_hash], request_id=6)
                    header = parse_finalized_header(target_header_result)
                    if int(header["block"]) != target_block:
                        raise ValidatorChainSourceV2Error(
                            "settlement predecessor header differs"
                        )
                    historical_snapshot = True
                    metagraph_call = self._archive_call
                    next_request_id = 7
                elif finalized_settlement_epoch != int(epoch_id):
                    raise ValidatorChainSourceV2Error(
                        "requested settlement epoch is not current or just finalized"
                    )
        stateful = self._read_stateful_epoch_authority(configuration=epoch_configuration, finalized_hash=finalized_hash, header=header, netuid=int(netuid), settlement_epoch_id=int(epoch_id), request_id_start=next_request_id, historical_snapshot=historical_snapshot)
        epoch_authority = stateful["authority"]
        epoch_boundary = stateful["boundary_snapshot"]
        next_request_id = int(stateful["next_request_id"])

        metagraph_result = metagraph_call(method='state_call', params=[CHAIN_RPC_METHOD, encode_selective_metagraph_params(netuid=int(netuid)), '0x' + finalized_hash], request_id=next_request_id)
        metagraph = decode_selective_metagraph_result(metagraph_result)
        if int(metagraph["netuid"]) != int(netuid):
            raise ValidatorChainSourceV2Error("chain metagraph netuid differs")
        if int(metagraph["block"]) != int(header["block"]):
            raise ValidatorChainSourceV2Error("metagraph and finalized block differ")
        return {
            "finalized_block_hash": finalized_hash,
            "header": header,
            "metagraph": metagraph,
            "epoch_authority": epoch_authority,
            "epoch_boundary": epoch_boundary,
        }

    @chain_read("confirm_inclusion")
    def find_finalized_extrinsic_inclusion(
        self,
        *,
        expected_extrinsics: Mapping[str, str],
        expected_commitments: Mapping[str, Mapping[str, Any]],
        minimum_block: int,
        maximum_block: int,
    ) -> Dict[str, Any]:
        """Find one exact signer-built extrinsic in authenticated finalized blocks."""

        if not isinstance(expected_extrinsics, Mapping) or not expected_extrinsics:
            raise ValidatorChainSourceV2Error("expected extrinsic set is empty")
        if (
            not isinstance(expected_commitments, Mapping)
            or set(expected_commitments) != set(expected_extrinsics)
        ):
            raise ValidatorChainSourceV2Error(
                "expected commitment set differs from extrinsics"
            )
        normalized = {}
        for expected_hash, encoded in expected_extrinsics.items():
            hash_text = str(expected_hash or "").lower()
            encoded_text = str(encoded or "").lower()
            if hash_text.startswith("0x") and len(hash_text) == 66:
                pass
            else:
                raise ValidatorChainSourceV2Error("expected extrinsic hash is invalid")
            try:
                raw = bytes.fromhex(encoded_text)
            except ValueError as exc:
                raise ValidatorChainSourceV2Error(
                    "expected extrinsic bytes are invalid"
                ) from exc
            if signed_extrinsic_hash_v2(raw) != hash_text:
                raise ValidatorChainSourceV2Error(
                    "expected extrinsic hash differs from bytes"
                )
            normalized[hash_text] = raw.hex()

        start = int(minimum_block)
        requested_end = int(maximum_block)
        if start < 0 or requested_end < start:
            raise ValidatorChainSourceV2Error("finalization scan range is invalid")
        rpc_started = False

        def finalization_call(
            *,
            adapter: Optional[Callable[..., Dict[str, Any]]] = None,
            **kwargs: Any,
        ) -> Dict[str, Any]:
            nonlocal rpc_started
            if rpc_started:
                self._finalization_sleep(FINALIZATION_RPC_PACING_SECONDS)
            result = (adapter or self._call)(**kwargs)
            rpc_started = True
            return result

        finalized = finalization_call(method='chain_getFinalizedHead', params=[], request_id=1)
        finalized_hash = normalize_raw_hash(finalized, "finalized head")
        header_result = finalization_call(method='chain_getHeader', params=['0x' + finalized_hash], request_id=2)
        finalized_header = parse_finalized_header(header_result)
        end = min(requested_end, int(finalized_header["block"]))
        if end < start:
            raise ValidatorChainSourceV2Error(
                "authorized extrinsic range is not finalized"
            )
        if end - start + 1 > CHAIN_MAX_FINALIZATION_SCAN_BLOCKS:
            raise ValidatorChainSourceV2Error(
                "finalization scan exceeds measured policy"
            )

        request_id = 3
        # Weight submissions normally land near the end of their mortal era.
        # Scan newest-first so the proof completes before the epoch rolls.
        for block_number in range(end, start - 1, -1):
            block_hash_result = finalization_call(method='chain_getBlockHash', params=[block_number], request_id=request_id)
            request_id += 1
            block_hash = normalize_raw_hash(
                block_hash_result, "finalized block hash"
            )
            if block_number == end:
                last_block_hash = block_hash
            block_result = finalization_call(method='chain_getBlock', params=['0x' + block_hash], request_id=request_id)
            request_id += 1
            block = parse_finalized_block_extrinsics(
                block_result, expected_block=block_number
            )
            candidate_extrinsics = block["extrinsics"]
            has_expected_extrinsic = any(
                normalized.get(
                    signed_extrinsic_hash_v2(bytes.fromhex(extrinsic_hex))
                )
                == extrinsic_hex
                for extrinsic_hex in candidate_extrinsics
            )
            if not has_expected_extrinsic and self._archive_rpc_call is not None:
                # The live endpoint anchors finality and the canonical block
                # hash. If its load-balanced block-body read is incomplete,
                # independently read that exact immutable hash from the
                # measured archive. Require identical headers before accepting
                # any archive bytes, then retain the existing exact-extrinsic
                # and state-transition checks below.
                archive_block_result = finalization_call(adapter=self._archive_call, method='chain_getBlock', params=['0x' + block_hash], request_id=request_id)
                request_id += 1
                archive_block = parse_finalized_block_extrinsics(
                    archive_block_result, expected_block=block_number
                )
                if archive_block["header"] != block["header"]:
                    raise ValidatorChainSourceV2Error(
                        "live and archive finalized block headers differ"
                    )
                candidate_extrinsics = archive_block["extrinsics"]
            for extrinsic_hex in candidate_extrinsics:
                extrinsic_hash = signed_extrinsic_hash_v2(
                    bytes.fromhex(extrinsic_hex)
                )
                if normalized.get(extrinsic_hash) == extrinsic_hex:
                    expected_commitment = expected_commitments.get(extrinsic_hash)
                    if not isinstance(expected_commitment, Mapping) or set(
                        expected_commitment
                    ) != {
                        "netuid",
                        "subnet_epoch_index",
                        "hotkey_public_key",
                        "commitment_hex",
                        "reveal_round",
                    }:
                        raise ValidatorChainSourceV2Error(
                            "expected commitment fields are invalid"
                        )
                    # Live nodes may discard exact historical state immediately
                    # after finalization. Keep the live node's canonical block
                    # hash and exact extrinsic above, but obtain the state
                    # transition at that exact hash from the measured archive.
                    state_call = (
                        self._archive_call
                        if self._archive_rpc_call is not None
                        else self._call
                    )
                    storage_result = finalization_call(adapter=state_call, method='state_getStorage', params=[timelocked_weight_commits_storage_key(netuid=int(expected_commitment['netuid']), subnet_epoch_index=int(expected_commitment['subnet_epoch_index'])), '0x' + block_hash], request_id=request_id)
                    commits = decode_timelocked_weight_commits(
                        storage_result
                    )
                    matched_commits = [
                        item
                        for item in commits
                        if item["hotkey_public_key"]
                        == str(expected_commitment["hotkey_public_key"])
                        and item["commitment_hex"]
                        == str(expected_commitment["commitment_hex"])
                        and int(item["reveal_round"])
                        == int(expected_commitment["reveal_round"])
                        and int(item["submitted_at"]) <= block_number
                    ]
                    if len(matched_commits) != 1:
                        raise ValidatorChainSourceV2Error(
                            "finalized extrinsic did not produce the expected chain state"
                        )
                    return {
                        "extrinsic_hash": extrinsic_hash,
                        "extrinsic_hex": extrinsic_hex,
                        "finalized_block": block_number,
                        "finalized_block_hash": block_hash,
                        "finalized_head": finalized_header,
                        "state_transition_hash": sha256_json(matched_commits[0]),
                    }
        if end == requested_end and self._archive_rpc_call is not None:
            raise FinalizedExtrinsicAbsent(start, end, last_block_hash)
        raise ValidatorChainSourceV2Error(
            "no authorized weight extrinsic was found in finalized blocks"
        )

    def _call(self, **kwargs: Any) -> Any:
        try:
            return self._rpc_call(**kwargs)
        except Exception as exc:
            try:
                note_rpc_failure(exc, "live", kwargs.get("method"))
            except Exception:
                pass  # A diagnostic failure must not replace the chain error.
            raise

    def _archive_call(self, **kwargs: Any) -> Any:
        if self._archive_rpc_call is None:
            raise ValidatorChainSourceV2Error(
                "archive RPC adapter is required for historical epoch state"
            )
        try:
            result = self._archive_rpc_call(**kwargs)
        except Exception as exc:
            try:
                note_rpc_failure(exc, "archive", kwargs.get("method"))
            except Exception:
                pass
            if not _is_json_rpc_error(exc):
                raise
            archive_error: Optional[Exception] = exc
        else:
            if (
                result is not None
                or kwargs.get("method") not in _ARCHIVE_UNKNOWN_BLOCK_METHODS
            ):
                return result
            archive_error = None
        # The official archive is load-balanced across nodes at different
        # heights, and after Finney runtime 501 some trailed the live
        # finalized head by hundreds of blocks. A block such a node has not
        # imported reads as null or as a JSON-RPC (unknown block) error;
        # transport failures still fail here. Read the same
        # exact call from the live node, which keeps recent state. Every
        # caller still checks the hashes, headers and state it receives; if
        # the live node also lacks the block, the read fails as before.
        try:
            return self._call(**kwargs)
        except Exception as live_error:
            if archive_error is not None:
                raise live_error from archive_error
            raise
