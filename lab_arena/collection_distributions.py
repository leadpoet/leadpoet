"""Verify the finalized miner distribution for an epoch that used collection weights."""

from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
from contextlib import ExitStack, closing, contextmanager
from tempfile import NamedTemporaryFile

from Leadpoet.utils.subnet_epoch import OFFICIAL_BITTENSOR_ARCHIVE_ENDPOINT, read_subnet_epoch_snapshot
from lab_arena import chain, signing
from lab_arena.local_weight_signer import HttpsJsonRpcTransport
from lab_arena.store import ArenaStore
from leadpoet_canonical.production_parity_boundary_v2 import PRODUCTION_CHAIN_HOST
from leadpoet_canonical.arena_weights import (
    COLLECTION_BASIS_SCHEMA, compare_weights_hash, derive_arena_weights, verify_accepted_weight_state_signature,
)
from leadpoet_canonical.chain_source_v2 import (
    CHAIN_RPC_METHOD, decode_selective_metagraph_result, decode_weights_storage,
    encode_selective_metagraph_params, weights_storage_key,
)


def registry_at(rpc, number, block_hash):
    meta = rpc.call(method="state_call", params=[CHAIN_RPC_METHOD, encode_selective_metagraph_params(netuid=71), block_hash],
                    request_id=1)
    registry = decode_selective_metagraph_result(meta)
    hotkeys = registry["hotkeys"]
    if registry["netuid"] != 71 or registry["block"] != number or not hotkeys or len(set(hotkeys)) != len(hotkeys):
        raise ValueError("invalid finalized SN71 recipient registry")
    return hotkeys


def stored_vectors(rpc, block_hash, hotkeys, validators):
    """Read each registered validator's weight vector at one finalized block."""
    vectors = {}
    for name, hotkey in validators.items():
        if hotkey in hotkeys:
            storage = weights_storage_key(netuid=71, validator_uid=hotkeys.index(hotkey))
            raw = rpc.call(method="state_getStorage", params=[storage, block_hash], request_id=2)
            vectors[name] = decode_weights_storage(raw)
    return vectors


def validator_vectors(rpc, block_hash, hotkeys, epoch, expected, validators):
    vectors = stored_vectors(rpc, block_hash, hotkeys, validators)
    return {name: "unregistered" if name not in vectors
            else "matches" if compare_weights_hash(71, epoch, vectors[name]) == expected else "differs"
            for name in validators}


def miner_events(events, registry_lengths):
    distributions = {}
    for index, record in enumerate(events):
        event = record["event"]
        if (event["module_id"], event["event_id"]) != ("SubtensorModule", "IncentiveAlphaEmittedToMiners"):
            continue
        storage_netuid = event["attributes"]["netuid"]
        if type(storage_netuid) is not int or not 0 <= storage_netuid < 2**16:
            raise ValueError("invalid miner distribution network")
        if storage_netuid % 4096 != 71:
            continue
        mechanism = storage_netuid // 4096
        values = event["attributes"]["emissions"]
        if (record.get("phase") != "Initialization" or mechanism in distributions or not isinstance(values, list)
                or len(values) not in registry_lengths or any(type(v) is not int or not 0 <= v < 2**64 for v in values)):
            raise ValueError("ambiguous or invalid SN71 miner emission event")
        distributions[mechanism] = index, values
    if 0 not in distributions:
        raise ValueError("missing SN71 miner emission event")
    return distributions


def validate_matured_receipt(receipt, *, matured, prior, hotkeys, validators, observed_weights):
    """The event closing Q-1 pays Q-2. Reject stale allocations, even if they sum to the same total.

    Both input states must already be authenticated. observed_weights are the
    actual vectors at the payment boundary, without the later Q-1 reveals.
    """
    from leadpoet_canonical.muse_rewards import MANAGED_HOTKEYS

    if (receipt["epoch"] != prior["epoch"] or receipt["state_hash"] != prior["state_hash"]
            or receipt["boundary"] != prior["valid_until_block"] + 1
            or prior["epoch"] != matured["epoch"] + 1
            or prior["valid_from_block"] != matured["valid_until_block"] + 1
            or receipt["burn_hotkey"] != prior["burn_hotkey"] or prior["burn_hotkey"] != matured["burn_hotkey"]
            or receipt["ambiguous_recipient_uids"] or any(receipt["other_mechanism_miner_rao"].values())):
        raise ValueError("wrong Muse settlement boundary or ambiguous distribution")
    if set(validators) != set(MANAGED_HOTKEYS) or set(observed_weights) != set(MANAGED_HOTKEYS):
        raise ValueError("incomplete managed settlement evidence")
    expected = derive_arena_weights(matured, hotkeys)
    for weights in observed_weights.values():
        if compare_weights_hash(71, matured["epoch"], weights) != expected["weights_hash"]:
            raise ValueError("stale managed allocation at settlement")
    paid = receipt["miner_emissions_rao"]
    entitled = {hotkeys[i] for i in expected["sparse_uids"]}
    required = set(matured["reward_basis"]["quotes_microusd"])
    required.update(matured.get("tool_market", {}).get("allocations_microusd", {}))
    if "muse_award" in matured:
        required.add(matured["muse_award"]["hotkey"])
    if (set(paid) != entitled or not required <= set(paid)
            or any(type(v) is not int or v <= 0 for v in paid.values())
            or sum(paid.values()) != receipt["total_miner_rao"]):
        raise ValueError("unreconciled or unexpected Muse settlement recipients")


def receipt_at(graph, rpc, db, signer, cutover, boundary, epoch, validators):
    """Read the parent and the boundary to bind identities, signed weights, and actual miner alpha."""
    parent_hash, block_hash = (graph.finalized_block_hash(n) for n in (boundary - 1, boundary))
    parent, closed = (read_subnet_epoch_snapshot(graph.epoch_subtensor(), netuid=71, block_hash=h)
                      for h in (parent_hash, block_hash))
    if (parent.settlement_epoch_id(cutover) != epoch or closed.settlement_epoch_id(cutover) != epoch + 1
            or closed.last_epoch_block != boundary or parent.current_block != boundary - 1 or closed.current_block != boundary):
        raise ValueError("block does not close the requested settlement epoch")
    store = ArenaStore(db)
    first = store.collection_reward_start_epoch()
    if first is None or epoch < first:
        raise ValueError("epoch predates the retirement of champion rewards")
    state = store.get_weight_state("finney", 71, epoch)["state_doc"]
    predecessor = store.get_weight_state("finney", 71, first - 1)["state_doc"]
    for doc, expected_epoch in ((state, epoch), (predecessor, first - 1)):
        verify_accepted_weight_state_signature(doc, public_key_der=signer.public_key_der,
                                               expected_public_key_hash=signer.public_key_hash)
        if (doc["network"], doc["netuid"], doc["epoch"], doc["genesis_hash"]) != (
                "finney", 71, expected_epoch, parent.network_genesis_hash.removeprefix("0x")):
            raise ValueError("signed distribution state belongs to another epoch")
    basis = state["reward_basis"]
    issued_at = datetime.fromisoformat(state["issued_at"].replace("Z", "+00:00"))
    parent_time = datetime.fromisoformat(parent.observed_at.replace("Z", "+00:00"))
    if (not state["valid_from_block"] <= boundary - 1 <= state["valid_until_block"]
            or issued_at > parent_time
            or basis["schema_version"] != COLLECTION_BASIS_SCHEMA or state["burn_hotkey"] != predecessor["burn_hotkey"]):
        raise ValueError("inapplicable signed collection state")
    ledger = db.rpc("collection_reward_quotes_v1", {"p_epoch": epoch})
    if ledger != {k: v for k, v in basis.items() if k != "valuation"}:
        raise ValueError("closed signed quotes differ from accepted jobs")
    parent_keys = registry_at(rpc, boundary - 1, parent_hash)
    keys = registry_at(rpc, boundary, block_hash)
    expected = derive_arena_weights(state, parent_keys)
    checks = {where: validator_vectors(rpc, h, registry, epoch, expected["weights_hash"], validators)
              for where, h, registry in (("parent", parent_hash, parent_keys), ("boundary", block_hash, keys))}
    events = miner_events(graph.client.get_events(block_hash), {len(parent_keys), len(keys)})
    event_index, amounts = events[0]
    # Registrations at the boundary must not misattribute an emission. Keep
    # ambiguous UIDs and both identities for review, then continue next epoch.
    common = min(len(parent_keys), len(keys))
    actual = {keys[i]: amount for i, amount in enumerate(amounts)
              if amount and i < common and keys[i] == parent_keys[i]}
    ambiguous = [{"uid": i, "parent_hotkey": parent_keys[i] if i < len(parent_keys) else None,
                  "boundary_hotkey": keys[i] if i < len(keys) else None, "rao": amount}
                 for i, amount in enumerate(amounts) if amount and (i >= common or keys[i] != parent_keys[i])]
    target = {parent_keys[i]: w for i, w in zip(expected["sparse_uids"], expected["sparse_weights_u16"])}
    quotes = basis["quotes_microusd"]
    burn = state["burn_hotkey"]
    other_mechanisms = {str(m): sum(values) for m, (_, values) in events.items() if m}
    every_vector_matches = all(v == "matches" for side in checks.values() for v in side.values())
    recipients_match = (bool(actual) and not ambiguous and set(actual) == set(target) and set(quotes) <= set(actual)
                        and not any(other_mechanisms.values()) and expected["champion_share_ppb"] == 0)
    supplier_targets = state.get("tool_market", {}).get("allocations_microusd", {})
    if supplier_targets:
        recipients_match = recipients_match and supplier_targets.keys() <= actual.keys()
    elif not quotes:
        recipients_match = (recipients_match and actual.keys() == {burn} and target == {burn: 65535}
                            and basis["job_count"] == 0 and basis["job_set_sha256"] == sha256(b"").hexdigest())
    result = "inspect"
    if every_vector_matches and recipients_match:
        if quotes:
            result = "collection_recipients_observed"
        elif supplier_targets:
            result = "supplier_recipients_observed"
        else:
            result = "burn_only"
    # A matching vector at this boundary may have carried over from an
    # older award. Q's commitment cannot establish a payment until Q+2.
    pending = {}
    if "muse_award" in state:
        from leadpoet_canonical.muse_rewards import award_id
        pending = {"muse_award_id": award_id(state["muse_award"]), "muse_quote_epoch": epoch}
        result = "inspect"
    # Include the raw totals even if a UID cannot be attributed to a hotkey.
    return {**pending, "epoch": epoch, "boundary": boundary, "parent_hash": parent_hash, "block_hash": block_hash,
            "total_miner_rao": sum(amounts), "ambiguous_recipient_uids": ambiguous,
            "state_hash": state["state_hash"], "closed_at": closed.observed_at, "event_index": event_index,
            "job_count": basis["job_count"], "job_set_sha256": basis["job_set_sha256"], "quotes_microusd": quotes,
            **({"supplier_targets_microusd": supplier_targets} if supplier_targets else {}),
            "burn_hotkey": burn, "expected_weights_u16": target, "validators": checks,
            "miner_emissions_rao": actual, "other_mechanism_miner_rao": other_mechanisms, "result": result}


def persist_receipt(directory, epoch, receipt):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / f"{epoch}.json"
    data = (json.dumps(receipt, sort_keys=True, separators=(",", ":")) + "\n").encode()
    with NamedTemporaryFile(dir=directory, delete=False) as stream:
        scratch = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            try:
                os.link(scratch, path)
            except FileExistsError:
                if path.read_bytes() != data:
                    raise ValueError("closed distribution receipt changed")
        finally:
            scratch.unlink()
    return sha256(data).hexdigest()


def _graph(endpoint):
    config = chain.ArenaChainConfig(endpoint, 71, "finney", 20)
    return chain.ArenaChain(config, chain.connect_substrate(config))


def _live_endpoint(env):
    endpoint = env.get("LAB_ARENA_CHAIN_ENDPOINT")
    if endpoint not in (f"wss://{PRODUCTION_CHAIN_HOST}", f"wss://{PRODUCTION_CHAIN_HOST}:443"):
        raise ValueError("recent settlement requires the official live chain")
    return endpoint


@contextmanager
def receipt_reader(env, db, signer, cutover, closing_epoch, boundary):
    """Prefer the archive. Bind a retained live boundary to the signed successor valuation."""
    from lab_arena.collection_rewards import existing_collection_state

    with ExitStack() as stack:
        endpoint = OFFICIAL_BITTENSOR_ARCHIVE_ENDPOINT
        try:
            graph = stack.enter_context(closing(_graph(endpoint)))
            common = graph.finalized_head()
        except chain.ArenaChainError:
            common = None
        if common is None or common.number < boundary:
            endpoint = _live_endpoint(env)
            graph = stack.enter_context(closing(_graph(endpoint)))
            live = graph.finalized_head()
            if common is not None and graph.finalized_block_hash(common.number, head=live) != common.hash:
                raise ValueError("settlement sources disagree on the finalized chain")
            block_hash = graph.finalized_block_hash(boundary, head=live)
            following = ArenaStore(db).get_weight_state("finney", 71, closing_epoch + 1)
            if not following:
                raise ValueError("signed live settlement boundary is unavailable")
            state = existing_collection_state(following, epoch=closing_epoch + 1, signer=signer,
                                              genesis_hash=cutover.network_genesis_hash.removeprefix("0x"))
            basis = state["reward_basis"]
            valuation = basis["valuation"]
            if state["valid_from_block"] != boundary:
                raise ValueError("live settlement boundary differs from signed state")
            if valuation is None:
                # No USD valuation is signed for an empty quote. Its signed boundary and the
                # archive-confirmed prefix still bind the live scheduler's transition.
                if (common is None or basis["job_count"] != 0 or basis["quotes_microusd"] != {}
                        or basis["job_set_sha256"] != sha256(b"").hexdigest()):
                    raise ValueError("live settlement boundary pending archive or signed valuation")
            elif (valuation["block"], valuation["block_hash"]) != (boundary, block_hash):
                raise ValueError("live settlement boundary differs from signed valuation")
        rpc = stack.enter_context(closing(HttpsJsonRpcTransport(endpoint, timeout_seconds=20)))
        yield graph, rpc


def verify_saved_observation(directory, previous):
    from scripts.collection_review import read_file
    epoch = previous["epoch"]
    raw = read_file(directory / "distributions" / f"{epoch}.json", maximum=4 << 20)
    if sha256(raw).hexdigest() != previous["receipt_sha256"]:
        raise ValueError("stored closed distribution differs")
    saved = json.loads(raw)
    if saved["epoch"] != epoch or saved["boundary"] != previous["boundary"]:
        raise ValueError("stored closed distribution differs")
    return previous


def observe(env, db, directory, previous, weights, validators):
    """Record at most one closed epoch per poll, including catch-up after a missed poll."""
    cutover = chain.load_arena_cutover(env)
    store = ArenaStore(db)
    first = weights["weight_start_epoch"] if weights and "weight_start_epoch" in weights else store.collection_reward_start_epoch()
    if first is None:
        if previous.get("epoch") is not None:
            raise ValueError("recorded retirement epoch is unavailable")
        return {"result": "before_retirement"}
    if weights:
        latest = (weights["live_epoch"] if "live_last_epoch_block" in weights else weights["epoch"]) - 1
        latest_boundary = weights.get("live_last_epoch_block", weights["last_epoch_block"])
    else:
        try:
            with closing(_graph(_live_endpoint(env))) as graph:
                latest_snapshot = chain.finalized_epoch_snapshot(graph)
        except (chain.ArenaChainError, ValueError):
            with closing(_graph(OFFICIAL_BITTENSOR_ARCHIVE_ENDPOINT)) as archive:
                latest_snapshot = chain.finalized_epoch_snapshot(archive)
        latest = latest_snapshot.settlement_epoch_id(cutover) - 1
        latest_boundary = latest_snapshot.last_epoch_block
    if latest < first:
        return {"result": "before_retirement"}

    receipt_dir = directory / "distributions"
    last = previous.get("epoch")
    if last is not None and latest < last:
        raise ValueError("finalized settlement epoch moved backwards")
    if latest == last:
        if previous["boundary"] != latest_boundary:
            raise ValueError("stored closed distribution differs")
        return verify_saved_observation(directory, previous)

    epoch = latest if last is None else last + 1
    boundary = latest_boundary
    if epoch < latest:
        # The following signed state supplies a candidate boundary. receipt_at
        # verifies both adjacent subnet epochs independently on the selected finalized chain.
        following = store.get_weight_state("finney", 71, epoch + 1)
        if not following:
            raise ValueError("missing following signed epoch during catch-up")
        boundary = following["state_doc"]["valid_from_block"]
    signer = signing.KmsSigner(env["LAB_ARENA_SIGNING_KEY_ID"], region_name="us-east-1")
    with receipt_reader(env, db, signer, cutover, epoch, boundary) as (graph, rpc):
        receipt = receipt_at(graph, rpc, db, signer, cutover, boundary, epoch, validators)
    digest = persist_receipt(receipt_dir, epoch, receipt)
    return {"epoch": epoch, "boundary": boundary, "result": receipt["result"], "receipt_sha256": digest,
            "epochs_to_catch_up": latest - epoch}
