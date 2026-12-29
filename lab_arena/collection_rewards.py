"""Fixed run quotes settle once in the next epoch. No balance carries forward."""

from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
import json
import logging
import time
import urllib.request

from lab_arena import weight_state
from leadpoet_canonical.arena_weights import (
    COLLECTION_BASIS_SCHEMA,
    TOOL_MARKET_SCHEMA,
    validate_tool_market,
    validate_accepted_weight_state,
    verify_accepted_weight_state_signature,
)


def tao_usd(now: int) -> tuple[int, int]:
    """Read fresh price and provider timestamp. Never authorize from an old static price."""
    url = (
        "https://api.coingecko.com/api/v3/simple/price?ids=bittensor&vs_currencies=usd"
        "&include_last_updated_at=true&precision=full"
    )
    with urllib.request.urlopen(url, timeout=6) as response:
        data = response.read(4097)
    if len(data) > 4096:
        raise ValueError("oversized TAO/USD quote")
    quote = json.loads(data, parse_float=Decimal)["bittensor"]
    price, updated = quote["usd"], quote["last_updated_at"]
    if type(price) not in (int, Decimal) or not 0 < price < 10**8:
        raise ValueError("invalid TAO/USD price")
    if type(updated) is not int or not 0 <= now - updated <= 900:
        raise ValueError("stale TAO/USD price")
    return int(price * 10**6), updated


class _EmptyFinalizedEvents(ValueError):
    """The endpoint returned an exactly empty event list for a finalized block."""


def _epoch_alpha_values(chain, block_hash):
    events = chain.client.get_events(block_hash)
    if type(events) is list and not events:
        raise _EmptyFinalizedEvents("finalized miner emission is unavailable")
    distributions = [
        event["event"]["attributes"]["emissions"]
        for event in events
        if event["event"]["module_id"] == "SubtensorModule"
        and event["event"]["event_id"] == "IncentiveAlphaEmittedToMiners"
        and event["event"]["attributes"]["netuid"] == chain.config.netuid
    ]
    if (
        len(distributions) != 1
        or not isinstance(distributions[0], list)
        or not distributions[0]
    ):
        raise ValueError("finalized miner emission is unavailable")
    if not all(type(x) is int and x >= 0 for x in distributions[0]):
        raise ValueError("invalid miner emission")
    alpha = sum(distributions[0])
    price = chain.client.runtime_call(
        api="SwapRuntimeApi",
        method="current_alpha_price",
        params=[chain.config.netuid],
        block_hash=block_hash,
    )
    price = getattr(price, "value", price)
    if type(price) is not int or price <= 0:
        raise ValueError("invalid finalized alpha/TAO price")
    return alpha, price


def emission_valuation(
    chain, start_block: int, *, now=time.time, price_source=tao_usd
) -> dict:
    """Value the exact finalized SN71 epoch boundary, including on delayed issuance."""
    from async_substrate_interface.errors import SubstrateRequestException

    block_hash = chain.finalized_block_hash(start_block)
    try:
        alpha, price = _epoch_alpha_values(chain, block_hash)
    except (_EmptyFinalizedEvents, SubstrateRequestException) as exc:
        if isinstance(exc, SubstrateRequestException) and "state already discarded" not in str(exc).lower():
            raise
        if (chain.config.network_name, chain.config.netuid) != ("finney", 71):
            raise
        from dataclasses import replace
        from Leadpoet.utils.subnet_epoch import OFFICIAL_BITTENSOR_ARCHIVE_ENDPOINT
        from lab_arena import chain as chain_module

        config = replace(chain.config, endpoint=OFFICIAL_BITTENSOR_ARCHIVE_ENDPOINT)
        archive = chain_module.ArenaChain(config, chain_module.connect_substrate(config))
        try:
            if archive.finalized_block_hash(start_block) != block_hash:
                raise ValueError("archive finalized block differs from primary")
            alpha, price = _epoch_alpha_values(archive, block_hash)
        finally:
            archive.close()
    observed = int(now())
    usd, updated = price_source(observed)
    return {
        "block": start_block,
        "block_hash": block_hash,
        "miner_alpha_rao": alpha,
        "tao_rao_per_alpha": price,
        "tao_price_microusd": usd,
        "price_updated_at": updated,
        "observed_at": observed,
        "emission_microusd": alpha * price * usd // 10**18,
    }


def existing_collection_state(row, *, epoch, genesis_hash, signer):
    state = validate_accepted_weight_state(row["state_doc"])
    verify_accepted_weight_state_signature(
        state,
        public_key_der=signer.public_key_der,
        expected_public_key_hash=signer.public_key_hash,
    )
    if (
        state["network"],
        state["netuid"],
        state["epoch"],
        state["genesis_hash"],
        state["reward_basis"]["schema_version"],
    ) != ("finney", 71, epoch, genesis_hash, COLLECTION_BASIS_SCHEMA) or row[
        "state_hash"
    ] != state[
        "state_hash"
    ]:
        raise ValueError("accepted collection state differs from requested scope")
    return state


class EpochNotCurrent(ValueError):
    """A collection state was asked for an epoch the chain is no longer settling.

    This is the ordinary epoch-boundary race a validator hits once per tempo, not
    a fault: the legacy reward path answers it with
    ``accepted_weight_epoch_not_current`` (409), and the collection path must too.
    """


def _supplier_targets(market_store, chain, scope, basis, burn_hotkey, valuation_source):
    """Use the same finalized epoch valuation after reserving every collection quote."""
    market = market_store()
    epoch = scope["epoch"]
    if not market.has_unallocated(epoch=epoch):
        return None
    valuation = basis["valuation"] or valuation_source(scope["valid_from_block"])
    emission = valuation["emission_microusd"]
    residual = emission - sum(basis["quotes_microusd"].values())
    if residual <= 0:
        return None
    graph = chain.metagraph(finalized=True)
    if graph.netuid != 71 or not scope["valid_from_block"] <= graph.block_number <= scope["valid_until_block"]:
        raise ValueError("supplier eligibility snapshot outside finalized epoch")
    hotkeys = [key for key in graph.hotkeys if key != burn_hotkey]
    targets = market.epoch_allocations(epoch=epoch, emission_microusd=emission,
                                       cap_microusd=residual, eligible_hotkeys=hotkeys)
    if not targets:
        return None
    if not set(targets).issubset(hotkeys):
        raise ValueError("unregistered supplier in tool market targets")
    doc = dict(schema_version=TOOL_MARKET_SCHEMA, epoch=epoch, emission_microusd=emission,
               allocations_microusd=targets)
    if not basis["job_count"]:
        doc["valuation"] = valuation
    validate_tool_market(doc, basis, epoch=epoch, start_block=scope["valid_from_block"], burn=burn_hotkey)
    return doc


def _muse_candidate(store, chain, signer, scope, basis, overlay, burn_hotkey, valuation_source):
    """Propose a reviewed supplement only. Never invent, delay or displace an ordinary quote."""
    from leadpoet_canonical import muse_rewards as reward
    from leadpoet_canonical.arena_weights import ArenaWeightError

    epoch = scope["epoch"]
    if not reward.REVIEWER_PUBLIC_KEY_DER or not any(
        w["first_epoch"] <= epoch < w["end_epoch"] for w in reward.REVIEWED_RESULTS
    ):
        return None
    posted = store.glimmer_epoch_evidence(epoch)
    if not posted:
        return None
    award = posted["award"]
    approved = reward.tenure(award)
    if (approved["first_epoch"] != posted["first_epoch"]
            or approved["release_sha256"] != posted["release_sha256"] or epoch != award["epoch"]):
        raise ArenaWeightError("unapproved Muse term")
    genesis = scope["genesis_hash"].removeprefix("0x").lower()
    prior = existing_collection_state(store.get_weight_state("finney", 71, epoch-1),
                                      epoch=epoch-1, genesis_hash=genesis, signer=signer)
    settled = reward.public_receipt(posted["settlement"])
    anchor = scope["valid_from_block"]
    if (settled["boundary"] != anchor or settled["state_hash"] != prior["state_hash"]
            or award["prior_state_hash"] != prior["state_hash"]
            or reward.settlement_hash(settled) != award["settlement_sha256"]
            or reward.transition_hash(prior["state_hash"], epoch-1, reward.MANAGED_HOTKEYS,
                                      award["settlement_sha256"]) != award["transition_sha256"]):
        raise ArenaWeightError("unreconciled prior receipt")
    # No precomputed award can set the local emission or price. A stale or different
    # price, registry, liability or quote set retains the original signed path.
    live_value = basis["valuation"] or (overlay or {}).get("valuation") or valuation_source(anchor)
    value = posted["valuation"] if basis["valuation"] or overlay else award["valuation"]
    if (type(value) is not dict or type(live_value) is not dict or value.keys() != live_value.keys()
            or any(live_value[k] != value[k] for k in live_value if k != "observed_at")
            or not 0 <= live_value["observed_at"] - value["observed_at"] <= 900):
        raise ArenaWeightError("Muse valuation does not match independently observed price")
    # Bind the reviewed observation time without ever changing a price or payer.
    # Never mutate the original V1 fallback when the guarded publication fails.
    if basis["valuation"]:
        basis = dict(basis, valuation=value)
    elif overlay:
        overlay = dict(overlay, valuation=value)
    current = chain.metagraph(finalized=True, refresh=True)
    pinned = chain.metagraph_at(anchor)
    state = dict(schema_version=reward.WEIGHT_STATE_V2, network="finney", genesis_hash=genesis,
                 netuid=71, epoch=epoch, valid_from_block=anchor, valid_until_block=scope["valid_until_block"],
                 reward_basis=basis, burn_hotkey=burn_hotkey, muse_award=award,
                 signature={"public_key_hash": signer.public_key_hash})
    if overlay:
        state["tool_market"]=overlay
    reward.validate_muse_owner(state, pinned, at_block=current.block_number)
    reward.validate_muse_recipient(award, current.hotkeys, current.coldkeys, current.validator_permit, burn_hotkey)
    return award, current.hotkeys, basis, overlay


def _review_window(store, chain, scope, valuation_source):
    """Give a staffed review one bounded interval, never an open-ended signing hold."""
    from leadpoet_canonical import muse_rewards as reward

    epoch = scope["epoch"]
    if not reward.REVIEWER_PUBLIC_KEY_DER:
        return "ordinary"
    terms = [t for t in reward.REVIEWED_RESULTS if t["first_epoch"] <= epoch < t["end_epoch"]]
    if len(terms) != 1:
        return "ordinary"
    start = scope["valid_from_block"]
    phase = store.muse_review_phase(epoch, terms[0]["release_sha256"],
                                    reward.public_key_hash(reward.REVIEWER_PUBLIC_KEY_DER))
    # Read the packet last. A commit between phase and packet must not lose a grant.
    posted = store.glimmer_epoch_evidence(epoch)
    if not posted and phase not in ("pricing", "proving"):
        return "ordinary"
    if not reward.review_open(*chain.muse_boundary_age(start)):
        return "ordinary"
    if posted:
        return "posted"
    if phase == "proving":
        return "waiting"
    if phase != "pricing":
        return "ordinary"
    # The ordinary workers normally register this boundary on first claim.
    # An idle pool has no such claim. Never create a research request for it.
    if store.prepare_muse_capacity(epoch, valuation_source(start)):
        return "waiting"
    return "ordinary"


def epoch_state(store, chain, signer, *, epoch, burn_hotkey, valuation_source, market_store=None):
    """Read the accepted state, or freeze completed work and issue its first signed state."""
    scope = chain.accepted_weight_epoch_scope()
    genesis = scope["genesis_hash"].removeprefix("0x").lower()
    existing = store.get_weight_state("finney", 71, epoch)
    if existing:
        return existing_collection_state(
            existing, epoch=epoch, genesis_hash=genesis, signer=signer
        )
    if scope["epoch"] != epoch:
        raise EpochNotCurrent("cannot issue a collection state outside its epoch")
    try:
        review = _review_window(store, chain, scope, valuation_source)
    except Exception as exc:
        logging.getLogger(__name__).warning("Muse review unavailable at %s (%s)", epoch, type(exc).__name__)
        review = "ordinary"
    if review == "waiting":
        # Existing state_unavailable path. No signature or slot is consumed.
        return None
    basis = store.collection_reward_quotes(epoch)
    if basis["job_count"]:
        basis["valuation"] = valuation_source(scope["valid_from_block"])
    else:
        basis["valuation"] = None
    # The DB serializes publication with acceptance. A raced snapshot is retried
    # using the immutable first winner, never by creating a second obligation.
    overlay = None
    cleared = market_store is not None
    if market_store is not None:
        try:
            overlay = _supplier_targets(market_store, chain, scope, basis, burn_hotkey, valuation_source)
        except Exception as exc:
            cleared = False
            # The lab can still sign its normal state. Unscheduled debt stays owed.
            logging.getLogger(__name__).warning("Tool market allocation deferred for epoch %s (%s)",
                                                epoch, type(exc).__name__)

    def build(targets, award=None, quoted=None):
        return weight_state.build_accepted_weight_state(
            signer, network="finney", genesis_hash=genesis, netuid=71, epoch=epoch,
            valid_from_block=scope["valid_from_block"], valid_until_block=scope["valid_until_block"],
            reward_basis=quoted if quoted is not None else basis, burn_hotkey=burn_hotkey, tool_market=targets,
            **({"muse_award": award} if award is not None else {}),
            issued_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )

    from lab_arena.store import ArenaStoreError

    state = None
    # In a deployment without supplier allocation the publish trigger still
    # requires the complete supplier ledger to be empty, including pending calls.
    if review == "posted" and (cleared or market_store is None):
        try:
            candidate = _muse_candidate(store, chain, signer, scope, basis, overlay, burn_hotkey, valuation_source)
            if candidate is not None:
                from leadpoet_canonical.arena_weights import derive_arena_weights
                proposal = build(candidate[3], candidate[0], candidate[2])
                derive_arena_weights(proposal, candidate[1])
                from leadpoet_canonical.muse_rewards import review_open
                if review_open(*chain.muse_boundary_age(scope["valid_from_block"])):
                    state = proposal
        except Exception as exc:  # A failed optional award cannot block the ordinary obligations.
            logging.getLogger(__name__).warning("Muse award withheld for epoch %s (%s)", epoch, type(exc).__name__)
    if state is None:
        state = build(overlay)
    try:
        stored = store.publish_weight_state("finney", 71, epoch, state["state_hash"], state)
    except ArenaStoreError:
        previous = store.get_weight_state("finney", 71, epoch)
        if previous:
            return existing_collection_state(previous, epoch=epoch, genesis_hash=genesis, signer=signer)
        if "muse_award" in state:
            # Re-submit ordinary obligations only after checking for a lost acknowledgement.
            logging.getLogger(__name__).warning("Muse publication conflict at epoch %s", epoch)
            state = build(overlay)
            try:
                stored = store.publish_weight_state("finney", 71, epoch, state["state_hash"], state)
                return existing_collection_state({"state_doc": stored["state"], "state_hash": stored["state_hash"]},
                                                 epoch=epoch, genesis_hash=genesis, signer=signer)
            except ArenaStoreError:
                previous = store.get_weight_state("finney", 71, epoch)
                if previous:
                    return existing_collection_state(previous, epoch=epoch, genesis_hash=genesis, signer=signer)
                if overlay is None:
                    raise
        if overlay is None:
            raise
        # A raced supplier settlement can invalidate the quoted market debt.
        # No state exists. The ordinary published-once DB function rechecks the
        # collection rows, and pays no supplier twice even if a writer raced us.
        logging.getLogger(__name__).warning("Publishing collection-only state after supplier snapshot conflict")
        state = build(None)
        stored = store.publish_weight_state("finney", 71, epoch, state["state_hash"], state)
    return existing_collection_state(
        {"state_doc": stored["state"], "state_hash": stored["state_hash"]},
        epoch=epoch,
        genesis_hash=genesis,
        signer=signer,
    )
