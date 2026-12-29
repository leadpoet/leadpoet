"""Independent, one-epoch authorization of a Muse award on Finney 71.

Only the reviewed trust root below can authorize a receipt. A gateway signature
is also required on the enclosing state. Admission checks the referenced public
evidence, prior payments and validator transitions before publishing that state.
The award digest excludes signature bytes, so re-signing is not a new receipt.
"""
from __future__ import annotations

import base64
import re
from typing import Any, Mapping, Optional, Sequence

from leadpoet_canonical.arena_weights import (
    ArenaWeightError, U16_MAX, WEIGHT_STATE_V2, _collection_basis, _hotkey,
    _integer, _require, _validate_emission_valuation,
)
from leadpoet_canonical.lab_arena_rewards import public_key_hash, sha256_json


# A protected release after independent replay pins one exact technical result.
# Historical pins stay available for replay. Never roll a payment term forward.
REVIEWED_RESULTS = ()
TERM_EPOCHS = 140

# An unapproved, retired or unstaffed term cannot delay ordinary issuance.
# A signed packet must also arrive before either independent cutoff.
REVIEW_BLOCKS = 45
REVIEW_SECONDS = 540


def review_open(elapsed_blocks, elapsed_seconds):
    return (type(elapsed_blocks) is int and type(elapsed_seconds) is int
            and 0 <= elapsed_blocks < REVIEW_BLOCKS and 0 <= elapsed_seconds < REVIEW_SECONDS)

RESULT_FIELDS = ("round_id", "uid", "hotkey", "owner", "score_sha256", "confirmation_sha256",
                 "evidence_sha256", "eligibility_sha256")


def tenure(award):
    entries = [v for v in REVIEWED_RESULTS if v["first_epoch"] <= award["epoch"] < v["end_epoch"]]
    _require(len(entries) == 1, "missing, overlapping or expired Muse tenure")
    item = entries[0]
    _require(type(item["first_epoch"]) is int and type(item["end_epoch"]) is int and
             0 < item["first_epoch"] < item["end_epoch"] <= item["first_epoch"] + TERM_EPOCHS,
             "invalid Muse tenure window")
    _require(all(award[k] == item["result"][k] for k in RESULT_FIELDS), "unreviewed Muse result")
    _require(re.fullmatch("[0-9a-f]{64}", item["release_sha256"]) and
             _integer(item["reserve_floor_microusd"], "reserve floor") > 0 and
             award["reserve_microusd"] >= item["reserve_floor_microusd"], "insufficient protected reserve")
    return item


AWARD_SCHEMA = "leadpoet.muse.award.v1"
# Empty until an independent review approves a distinct, attested P-256 key.
REVIEWER_PUBLIC_KEY_DER = None  # type: Optional[bytes]
_FINNEY = "2f0555cc76fc2840a25a6ea3b9637146806f1f44b090c175ffde2a7e5ab36c03"
_PROOFS = {"score_sha256", "confirmation_sha256", "evidence_sha256", "eligibility_sha256",
           "settlement_sha256", "transition_sha256", "basis_sha256"}
_FIELDS = _PROOFS | {"schema_version", "epoch", "genesis_hash", "valid_from_block", "valid_until_block",
                     "round_id", "uid", "owner", "hotkey", "prior_state_hash", "reserve_microusd",
                     "amount_microusd", "reviewer_key_hash", "signature_b64"}


def basis_hash(reward_basis: Mapping[str, Any], burn_hotkey: str,
               tool_market: Optional[Mapping[str, Any]] = None) -> str:
    return sha256_json({"reward_basis": reward_basis, "burn_hotkey": burn_hotkey,
                        "tool_market": tool_market}).split(":", 1)[1]


def award_id(award: Mapping[str, Any]) -> str:
    return sha256_json({k: v for k, v in award.items() if k != "signature_b64"}).split(":", 1)[1]


def award_message(award: Mapping[str, Any]) -> bytes:
    return ("leadpoet.muse.award.v1:finney:71:" + award_id(award)).encode("ascii")


def award_valuation(award: Mapping[str, Any], state: Mapping[str, Any]) -> Mapping[str, Any]:
    return state["reward_basis"]["valuation"] or state.get("tool_market", {}).get("valuation") or award["valuation"]


def _review(award: Mapping[str, Any], signing_hash: str) -> None:
    der = REVIEWER_PUBLIC_KEY_DER
    _require(bool(der), "Muse reviewer is not configured")
    _require(award["reviewer_key_hash"] == public_key_hash(der) != signing_hash,
             "Muse requires the pinned independent reviewer")
    try:
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import ec
        key = serialization.load_der_public_key(der)
        _require(isinstance(key, ec.EllipticCurvePublicKey) and isinstance(key.curve, ec.SECP256R1),
                 "invalid Muse reviewer key")
        signature = base64.b64decode(award["signature_b64"], validate=True)
        key.verify(signature, award_message(award), ec.ECDSA(hashes.SHA256()))
    except Exception as exc:
        raise ArenaWeightError("Muse reviewer signature is invalid") from exc


def validate_award(award: Mapping[str, Any], state: Mapping[str, Any], *,
                   at_block: Optional[int] = None) -> None:
    """Verify the receipt independently of the gateway. Use at_block on live admission."""
    _require(state.get("schema_version") == WEIGHT_STATE_V2 and _collection_basis(state)
             and (state.get("network"), state.get("netuid"), state.get("genesis_hash")) == ("finney", 71, _FINNEY),
             "Muse requires a Finney 71 collection state")
    basis = state["reward_basis"]
    extra = set() if basis["job_count"] or "tool_market" in state else {"valuation"}
    _require(type(award) is dict and set(award) == _FIELDS | extra and state.get("muse_award") == award,
             "Muse award fields differ")
    _require(award["schema_version"] == AWARD_SCHEMA and award["genesis_hash"] == _FINNEY,
             "Muse award schema or chain differs")
    for name in ("epoch", "valid_from_block", "valid_until_block"):
        _require(_integer(award[name], name) == state[name], "Muse award epoch or validity differs")
    start = award["valid_from_block"]
    _require(award["valid_until_block"] == start + 359, "Muse award requires exactly one epoch")
    if at_block is not None:
        _require(start <= _integer(at_block, "at_block") <= award["valid_until_block"], "Muse award is not current")
    _require(type(award["round_id"]) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", award["round_id"]),
             "invalid Muse round")
    for name in _PROOFS | {"prior_state_hash"}:
        text = award[name]
        prefix = "sha256:" if name == "prior_state_hash" else ""
        _require(type(text) is str and re.fullmatch(prefix + "[0-9a-f]{64}", text)
                 and text != prefix + "0" * 64, "invalid Muse proof " + name)
    burn = state["burn_hotkey"]
    _require(award["basis_sha256"] == basis_hash(basis, burn, state.get("tool_market")), "Muse funding basis differs")
    key = award["hotkey"]
    _require(_integer(award["uid"], "Muse UID", U16_MAX) > 0, "Muse UID must be positive")
    for name in ("hotkey", "owner"):
        _require(type(award[name]) is str and _hotkey(award[name], name) != burn, "invalid Muse recipient")
    quotes = basis["quotes_microusd"]
    suppliers = state.get("tool_market", {}).get("allocations_microusd", {})
    _require(key not in quotes and key not in suppliers, "Muse recipient overlaps a protected payment")
    v = award_valuation(award, state)
    _validate_emission_valuation(v, start)
    budget = v["emission_microusd"]
    reserve = _integer(award["reserve_microusd"], "Muse reserve")
    amount = _integer(award["amount_microusd"], "Muse amount")
    _require(reserve > 0 and amount * U16_MAX >= budget, "Muse reserve or allocation below floor")
    _require(amount + reserve + sum(quotes.values()) + sum(suppliers.values()) == budget,
             "Muse award must equal the protected residual")
    _review(award, state["signature"]["public_key_hash"])
    tenure(award)


def validate_muse_recipient(award: Mapping[str, Any], hotkeys: Sequence[str], coldkeys: Sequence[str],
                            permits: Sequence[bool], burn_hotkey: str) -> None:
    """Recheck the UID and owner using finalized chain data, never caller claims."""
    uid = _integer(award["uid"], "Muse UID", U16_MAX)
    _require(0 < uid < len(hotkeys) == len(coldkeys) == len(permits) and burn_hotkey in hotkeys
             and hotkeys[uid] == award["hotkey"] != burn_hotkey and permits[uid] is False
             and coldkeys[uid] == award["owner"] != coldkeys[hotkeys.index(burn_hotkey)],
             "Muse recipient is no longer eligible")


def validate_muse_owner(state: Mapping[str, Any], graph: Any, *, at_block: Optional[int] = None) -> None:
    """Check a finalized snapshot pinned at the award valuation boundary."""
    if "muse_award" not in state:
        _require(state.get("schema_version") != WEIGHT_STATE_V2, "missing Muse award")
        return
    award = state["muse_award"]
    validate_award(award, state, at_block=at_block)
    v = award_valuation(award, state)
    _require(graph.netuid == 71 and graph.block_number == v["block"] and graph.block_hash == v["block_hash"],
             "Muse owner snapshot differs")
    validate_muse_recipient(award, graph.hotkeys, graph.coldkeys, graph.validator_permit, state["burn_hotkey"])


def public_receipt(receipt):
    """Only public chain allocations and state commitments. No opaque fields."""
    expected = {"epoch","boundary","event_index","block_hash","parent_hash","state_hash","burn_hotkey",
                "total_miner_rao","ambiguous_recipient_uids","miner_emissions_rao","other_mechanism_miner_rao"}
    _require(type(receipt) is dict and set(receipt)==expected, "unknown settlement fields")
    for k in ("epoch","boundary","event_index","total_miner_rao"):
        _integer(receipt[k], k)
    for k in ("parent_hash","block_hash","state_hash"):
        prefix = "sha256:" if k=="state_hash" else "0x"
        _require(type(receipt[k]) is str and re.fullmatch(prefix+"[a-f0-9]{64}",receipt[k]), "invalid digest")
    _hotkey(receipt["burn_hotkey"],"burn")
    _require(receipt["ambiguous_recipient_uids"] == [], "ambiguous settlement")
    paid=receipt["miner_emissions_rao"]
    _require(type(paid) is dict and 0<len(paid)<=65536, "missing recipients")
    for key,amount in paid.items():
        _hotkey(key,"recipient")
        _require(_integer(amount,"emission")>0, "zero receipt")
    _require(sum(paid.values()) == receipt["total_miner_rao"], "unbalanced receipt")
    others=receipt["other_mechanism_miner_rao"]
    _require(type(others) is dict and all(type(k) is str and re.fullmatch("[0-9]{1,5}",k) and
             type(v) is int and v==0 for k,v in others.items()), "other allocation")
    return receipt


def settlement_hash(receipt: Mapping[str, Any]) -> str:
    """Digest the complete boundary receipt, not a caller's summary."""
    return sha256_json(receipt).split(":", 1)[1]


def transition_hash(prior_state_hash: str, previous_epoch: int, managed: Sequence[str],
                    settlement_sha256: str) -> str:
    """Bind a proved transition. The hash alone does not prove any vote."""
    _require(len(managed) == len(set(managed)) == 3, "three distinct managed validators required")
    return sha256_json({
        "prior_state_hash": prior_state_hash, "previous_epoch": previous_epoch,
        "managed": sorted(managed), "matched": True, "settlement_sha256": settlement_sha256,
    }).split(":", 1)[1]


MANAGED_HOTKEYS = (
    "5FNVgRnrxMibhcBGEAaajGrYjsaCn441a5HuGUBUNnxEBLo9",
    "5GeEtY7Ars1FbSKhueoffzLHrYgw3rxn7eF6egicCbWmNs71",
    "5Chnr6Y72gdfTFdoZnsCvkndKpMk8jAtt9JAYKaNG3LmU4BW",
)
