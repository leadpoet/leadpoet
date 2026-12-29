"""Reconcile a signed collection quote with the emissions after its timelocked reveals."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from hashlib import sha256
import json
import time

from Leadpoet.utils.subnet_epoch import OFFICIAL_BITTENSOR_ARCHIVE_ENDPOINT
from lab_arena import chain, collection_distributions as distributions, signing
from lab_arena.local_weight_signer import (
    HostValidatorChainSource,
    HttpsJsonRpcTransport,
)
from lab_arena.store import ArenaStore
from lab_arena.collection_contributors import MAX_INSPECTED_WEIGHT_LAG
from leadpoet_canonical.arena_weights import compare_weights_hash, derive_arena_weights
from leadpoet_canonical.chain_source_v2 import (
    decode_timelocked_weight_commits,
    ss58_encode_account_id,
    timelocked_weight_commits_storage_key,
)


RESOLUTION_SCHEMA = "leadpoet.collection.settlement_resolution.v1"
RESOLUTION_DIRECTORY = "settlement-resolutions"
COLLECTION_PAID = "collection_recipients_observed"
MUSE_PAID = "muse_recipients_observed"
SUPPLIER_PAID = "supplier_recipients_observed"
OBSERVED = (COLLECTION_PAID, MUSE_PAID, SUPPLIER_PAID)


def measured_amounts(quotes, target, actual, total, valuation):
    """Keep the ledger amount, rounded target share and actual chain transfer distinct."""
    denominator = sum(target.values())
    return {
        key: {
            "quoted_microusd": fee,
            "actual_rao": actual.get(key, 0),
            "actual_microusd_at_signed_price": (
                actual.get(key, 0)
                * valuation["tao_rao_per_alpha"]
                * valuation["tao_price_microusd"]
                // 10**18
            ),
            "reference_target_rao": total * target.get(key, 0) // denominator,
        }
        for key, fee in quotes.items()
    }


def match_reveals(rpc, cutover, state, quoted, paid, validators):
    index = cutover.subnet_epoch_index(quoted["epoch"])
    queue_key = timelocked_weight_commits_storage_key(
        netuid=71, subnet_epoch_index=index
    )
    queued = decode_timelocked_weight_commits(
        rpc.call(
            method="state_getStorage",
            params=[queue_key, quoted["parent_hash"]],
            request_id=71,
        )
    )
    registry = distributions.registry_at(
        rpc, quoted["boundary"] - 1, quoted["parent_hash"]
    )
    weights = sorted(
        (registry.index(hk), w) for hk, w in quoted["expected_weights_u16"].items()
    )
    recipients = [{"uid": uid, "hotkey": registry[uid]} for uid, _ in weights]
    host = HostValidatorChainSource(
        live_transport=rpc,
        archive_transport=rpc,
        cutover_manifest=cutover.to_dict(),
        finalization_sleep=time.sleep,
    )

    def verify_validator(hotkey):
        hits = [
            c
            for c in queued
            if ss58_encode_account_id(bytes.fromhex(c["hotkey_public_key"])) == hotkey
            and state["valid_from_block"] <= c["submitted_at"] < quoted["boundary"]
        ]
        if len(hits) != 1:
            return None
        commit = hits[0]
        proof = host.prove_timelocked_reveal_transition(
            netuid=71,
            validator_hotkey=hotkey,
            hotkey_public_key_hex=commit["hotkey_public_key"],
            subnet_epoch_index=index,
            commitment_hex=commit["commitment_hex"],
            reveal_round=commit["reveal_round"],
            inclusion_block=commit["submitted_at"],
            reveal_deadline_block=paid["boundary"] - 1,
            expected_weights=weights,
            expected_recipient_uid_hotkeys=recipients,
            chain_profile={"genesis_hash": state["genesis_hash"]},
        )
        if proof and quoted["boundary"] <= proof["reveal_block"] < paid["boundary"]:
            return {
                "commit_block": commit["submitted_at"],
                "reveal_block": proof["reveal_block"],
                "reveal_block_hash": proof["reveal_block_hash"],
                "transition_hash": proof["transition_hash"],
            }
        return None

    # Each proof has its own RPC request sequence and reads finalized blocks only.
    with ThreadPoolExecutor(max_workers=3) as pool:
        proofs = pool.map(verify_validator, validators.values())
        return {name: proof for name, proof in zip(validators, proofs) if proof}


def _muse_identity(award, burn, graph, number, block_hash):
    """Do not credit a recycled UID, changed owner or validator at either side of payment."""
    from leadpoet_canonical.muse_rewards import validate_muse_recipient
    from leadpoet_canonical.arena_weights import ArenaWeightError

    snapshot = graph.metagraph_at(number)
    if snapshot.netuid != 71 or snapshot.block_number != number or snapshot.block_hash != block_hash:
        raise ValueError("wrong finalized Muse owner block")
    try:
        validate_muse_recipient(award, snapshot.hotkeys, snapshot.coldkeys, snapshot.validator_permit, burn)
    except ArenaWeightError:
        return False
    return True


def payment_receipt(
    graph, rpc, db, signer, cutover, quote_epoch, source_block, paid_block, validators, *, quote_reader=None
):
    quote_graph, quote_rpc = quote_reader or (graph, rpc)
    quoted = distributions.receipt_at(
        quote_graph, quote_rpc, db, signer, cutover, source_block, quote_epoch, validators
    )
    paid = distributions.receipt_at(
        graph, rpc, db, signer, cutover, paid_block, quote_epoch + 1, validators
    )
    quotes = quoted["quotes_microusd"]
    state = ArenaStore(db).get_weight_state("finney", 71, quote_epoch)["state_doc"]
    if state["state_hash"] != quoted["state_hash"]:
        raise ValueError("verified quote state changed")
    award = state.get("muse_award")
    suppliers = state.get("tool_market", {})
    supplier_targets = suppliers.get("allocations_microusd", {})
    if not (quotes or award or supplier_targets):
        raise ValueError("no funded quotes in requested epoch")
    valuation = state["reward_basis"]["valuation"] or suppliers.get("valuation")
    if award:
        from leadpoet_canonical.muse_rewards import MANAGED_HOTKEYS, award_id, award_valuation
        valuation = award_valuation(award, state)
        if (quoted.get("muse_quote_epoch") != quote_epoch or quoted.get("muse_award_id") != award_id(award)
                or award["epoch"] != quote_epoch or source_block != award["valid_until_block"] + 1
                or paid_block <= source_block):
            raise ValueError("Muse quote or settlement boundary differs")
        if set(validators.values()) != set(MANAGED_HOTKEYS) or len(validators) != len(MANAGED_HOTKEYS):
            raise ValueError("missing managed Muse validator")
    target = quoted["expected_weights_u16"]
    origin = distributions.registry_at(quote_rpc, source_block - 1, quoted["parent_hash"])
    weights = sorted((origin.index(h), w) for h, w in target.items())
    digest = compare_weights_hash(71, quote_epoch, weights)
    checks = {}
    same_owners = True
    if award:
        for number, block_hash in ((valuation["block"], valuation["block_hash"]),
                                   (source_block - 1, quoted["parent_hash"]), (source_block, quoted["block_hash"])):
            same_owners &= _muse_identity(award, state["burn_hotkey"], quote_graph, number, block_hash)
    for side, number, block_hash in (
        ("parent", paid_block - 1, paid["parent_hash"]),
        ("boundary", paid_block, paid["block_hash"]),
    ):
        keys = distributions.registry_at(rpc, number, block_hash)
        same_owners &= all(
            uid < len(keys) and keys[uid] == origin[uid] for uid, _ in weights
        )
        if award:
            same_owners &= _muse_identity(award, state["burn_hotkey"], graph, number, block_hash)
        checks[side] = distributions.validator_vectors(
            rpc, block_hash, keys, quote_epoch, digest, validators
        )
    actual = paid["miner_emissions_rao"]
    matched = (
        same_owners
        and not paid["ambiguous_recipient_uids"]
        and set(actual) == set(target)
        and set(quotes) <= set(actual)
        and set(supplier_targets) <= set(actual)
        and (not award or award["hotkey"] in actual)
        and all(type(v) is int and v > 0 for v in actual.values())
        and sum(actual.values()) == paid["total_miner_rao"]
        and all(set(side) == set(validators) for side in checks.values())
        and not any(paid["other_mechanism_miner_rao"].values())
        and all(v == "matches" for side in checks.values() for v in side.values())
    )
    reveals = (
        match_reveals(quote_rpc, cutover, state, quoted, paid, validators) if matched else {}
    )
    amounts = measured_amounts(
        quotes,
        target,
        actual,
        paid["total_miner_rao"],
        valuation,
    )
    verified = matched and set(reveals) == set(validators)
    result = COLLECTION_PAID if quotes else MUSE_PAID if award else SUPPLIER_PAID
    muse = {}
    if award:
        key = award["hotkey"]
        amount = measured_amounts({key: award["amount_microusd"]}, target, actual,
                                  paid["total_miner_rao"], valuation)[key]
        if not verified:
            amount.update(actual_rao=None, actual_microusd_at_signed_price=None, reference_target_rao=None)
        muse = dict(muse_quote_epoch=quote_epoch, muse_award_id=award_id(award),
                    muse_payment=dict(hotkey=key, uid=award["uid"], **amount))
    shared = quotes.keys() & supplier_targets.keys()
    for key in shared:
        # The chain records exactly one total per UID. Keep that gross total in
        # miner_emissions_rao, outside the collection-only payment fields.
        amounts[key].update(actual_rao=None, actual_microusd_at_signed_price=None, reference_target_rao=None)
    return {
        # The Q+2 event pays Q. Any award in the Q+1 document is still pending.
        **{k: v for k, v in paid.items() if k not in ("supplier_targets_microusd", "muse_award_id", "muse_quote_epoch")},
        **muse,
        **({"supplier_targets_microusd": supplier_targets} if supplier_targets else {}),
        "schema": "leadpoet.collection.revealed_payment.v1",
        "quote_epoch": quote_epoch,
        "distribution_epoch": paid["epoch"],
        "distribution_state_hash": paid["state_hash"],
        "state_hash": quoted["state_hash"],
        "quote_boundary": source_block,
        "quote_block_hash": quoted["block_hash"],
        "signed_valuation": valuation,
        "job_count": quoted["job_count"],
        "job_set_sha256": quoted["job_set_sha256"],
        "quotes_microusd": quotes,
        "expected_weights_u16": target,
        "validators": checks,
        "validator_reveals": reveals,
        "amounts": amounts,
        "result": result if verified else "inspect",
    }


def verify_closed_payment(env, db, quote, distribution, validators):
    signer = signing.KmsSigner(env["LAB_ARENA_SIGNING_KEY_ID"], region_name="us-east-1")
    cutover = chain.load_arena_cutover(env)
    with distributions.receipt_reader(env, db, signer, cutover, quote["epoch"] + 1, distribution["boundary"]) as (graph, rpc):
        args = (graph, rpc, db, signer, cutover, quote["epoch"], quote["boundary"], distribution["boundary"], validators)
        if graph.config.endpoint == OFFICIAL_BITTENSOR_ARCHIVE_ENDPOINT:
            return payment_receipt(*args)
        # The archive can cover the previous epoch and reveals before it imports the payout block.
        with distributions.receipt_reader(env, db, signer, cutover, quote["epoch"], quote["boundary"]) as source:
            receipt = payment_receipt(*args, quote_reader=source)
        # Never freeze an inconclusive live read as a permanent inspection.
        if receipt["result"] not in OBSERVED:
            raise ValueError("complete finalized settlement proof pending archive")
        return receipt


def _verify_empty_quote(env, db, quote, signer):
    """An unsigned cached count cannot close an epoch on behalf of funded jobs."""
    from lab_arena.collection_rewards import existing_collection_state

    epoch = quote["epoch"]
    row = ArenaStore(db).get_weight_state("finney", 71, epoch)
    if not row:
        raise ValueError("signed settlement state missing")
    cutover = chain.load_arena_cutover(env)
    state = existing_collection_state(row, epoch=epoch, signer=signer,
                                      genesis_hash=cutover.network_genesis_hash.removeprefix("0x"))
    basis = state["reward_basis"]
    ledger = db.rpc("collection_reward_quotes_v1", {"p_epoch": epoch})
    if quote.get("state_hash") != state["state_hash"] or ledger != {k:v for k,v in basis.items() if k!="valuation"}:
        raise ValueError("settlement quote differs from signed state or original jobs")
    # A verified nonempty basis takes the ordinary full payment-verification path.
    if basis["job_count"] == 0 and basis["job_set_sha256"] != sha256(b"").hexdigest():
        raise ValueError("empty signed job-set digest differs")
    return basis["job_count"] == 0 and "muse_award" not in state and "tool_market" not in state


def _read_original_settlement(directory, epoch):
    from scripts.collection_review import read_file

    receipt = json.loads(read_file(directory / "settlements" / f"{epoch}.json", maximum=4 << 20))
    if (not isinstance(receipt, dict) or receipt.get("schema") != "leadpoet.collection.revealed_payment.v1"
            or receipt.get("quote_epoch") != epoch or receipt.get("distribution_epoch") != epoch + 1
            or receipt.get("result") not in (*OBSERVED, "inspect")):
        raise ValueError("stored settlement is not bound to its epoch")
    return receipt


def _retain_inspection(progress, receipt):
    if receipt["result"] != "inspect":
        return

    def include(field):
        progress[field] = sorted(set(progress.get(field, ())) | {receipt["quote_epoch"]})

    # Handle both the original receipt on recovery and the summary on a new tick.
    # Collection vector attribution cannot independently close an award review.
    collection = receipt.get("quoted_microusd") or receipt.get("quotes_microusd")
    if "muse_payment" in receipt:
        include("muse_inspection_epochs")
        if not collection:
            return
    if receipt.get("supplier_only") or (not collection and receipt.get("supplier_targets_microusd")):
        include("supplier_inspection_epochs")
        return
    include("inspection_epochs")


def _audit_history(directory, progress, first_paid_epoch, through):
    """On upgrade, check old immutable files newest first. Verify missing ones through the native path."""
    if "inspection_epochs" in progress and "inspection_backfill_next" not in progress:
        return
    progress.setdefault("inspection_epochs", [])
    queue = list(progress.get("repair_epochs", []))
    highest = progress.get("inspection_backfill_next", through)
    stop = max(first_paid_epoch - 1, highest - 16)
    for epoch in range(highest, stop, -1):
        try:
            _retain_inspection(progress, _read_original_settlement(directory, epoch))
        except (OSError, ValueError, RecursionError):
            if epoch not in queue:
                queue.append(epoch)
    if queue:
        progress["repair_epochs"] = queue
    if stop >= first_paid_epoch:
        progress["inspection_backfill_next"] = stop
    else:
        progress.pop("inspection_backfill_next", None)


def _settle_epoch(env, db, directory, epoch, validators, signing_key):
    path = directory / "distributions"
    quote = json.loads((path / f"{epoch}.json").read_bytes())
    if (quote["epoch"] != epoch or type(quote["job_count"]) is not int or quote["job_count"] < 0):
        raise ValueError("invalid settlement quote epoch or job count")
    if not quote["job_count"] and _verify_empty_quote(env, db, quote, signing_key()):
        return None
    distribution = json.loads((path / f"{epoch+1}.json").read_bytes())
    if distribution["epoch"] != epoch + 1:
        raise ValueError("incorrect distribution epoch receipt")
    receipt = verify_closed_payment(env, db, quote, distribution, validators)
    if (receipt["result"] not in (*OBSERVED, "inspect")
            or receipt["quote_epoch"] != epoch or receipt["distribution_epoch"] != epoch + 1):
        raise ValueError("unexpected settlement proof result or epoch")
    digest = distributions.persist_receipt(directory / "settlements", epoch, receipt)
    shared = receipt["quotes_microusd"].keys() & receipt.get("supplier_targets_microusd", {}).keys()
    verified = receipt["result"] == "collection_recipients_observed" and not shared
    return {
        "quote_epoch": epoch, "distribution_epoch": epoch + 1, "result": receipt["result"],
        "quoted_microusd": sum(receipt["quotes_microusd"].values()),
        "actual_rao": sum(a["actual_rao"] for a in receipt["amounts"].values()) if verified else None,
        "reference_target_rao": sum(a["reference_target_rao"] for a in receipt["amounts"].values()) if verified else None,
        "receipt_sha256": digest,
        **({"boundary": receipt["boundary"], "block_hash": receipt["block_hash"],
            "muse_award_id": receipt["muse_award_id"], "muse_payment": receipt["muse_payment"]}
           if "muse_payment" in receipt else {}),
        **({"supplier_only": True} if not receipt["quotes_microusd"] and receipt.get("supplier_targets_microusd")
           and "muse_payment" not in receipt else {}),
    }


def _attributable(receipt, epoch):
    """Only a complete, unambiguous, single-mechanism inspection can be attributed later."""
    try:
        quotes, emissions = receipt["quotes_microusd"], receipt["miner_emissions_rao"]
        return (bool(quotes) and receipt["schema"] == "leadpoet.collection.revealed_payment.v1"
                and receipt["result"] == "inspect"
                and receipt["quote_epoch"] == epoch and receipt["distribution_epoch"] == epoch + 1
                and not receipt["ambiguous_recipient_uids"] and not any(receipt["other_mechanism_miner_rao"].values())
                and not quotes.keys() & receipt.get("supplier_targets_microusd", {}).keys()
                and all(type(value) is int and value >= 0 for value in emissions.values())
                and sum(emissions.values()) == receipt["total_miner_rao"]
                and all(receipt["amounts"][key]["actual_rao"] == emissions.get(key, 0) for key in quotes)
                and type(receipt["boundary"]) is int
                and all(isinstance(receipt[key], str) for key in ("state_hash", "parent_hash", "block_hash")))
    except (KeyError, TypeError, AttributeError):
        return False


def resolve_inspection(rpc, store, signer, genesis, receipt, digest, validators):
    """Name the signed collection states whose finalized vectors produced an inspected payment.

    Returns None when a vector, recipient or emission cannot be attributed. The result is
    deterministic, so a retry after a lost cursor produces identical bytes.
    """
    from lab_arena.collection_rewards import existing_collection_state

    epoch = receipt["quote_epoch"]
    if not _attributable(receipt, epoch):
        return None
    quotes = receipt["quotes_microusd"]
    emissions = receipt["miner_emissions_rao"]
    states = {}
    for number in range(epoch - MAX_INSPECTED_WEIGHT_LAG, epoch + 1):
        row = store.get_weight_state("finney", 71, number)
        try:
            if row:
                states[number] = existing_collection_state(row, epoch=number, genesis_hash=genesis, signer=signer)
        except ValueError:
            # An earlier legacy or unverifiable state cannot explain a vector. Store and KMS
            # outages are not ValueErrors and still retry.
            if number == epoch:
                raise
    if (states.get(epoch) or {}).get("state_hash") != receipt["state_hash"]:
        raise ValueError("verified quote state changed")
    applied, explained = {}, set()
    for side, number, block_hash in (("parent", receipt["boundary"] - 1, receipt["parent_hash"]),
                                     ("boundary", receipt["boundary"], receipt["block_hash"])):
        keys = distributions.registry_at(rpc, number, block_hash)
        derived = {}
        for e, state in states.items():
            try:
                derived[e] = derive_arena_weights(state, keys)
            except ValueError:
                if e == epoch:
                    raise
        vectors = distributions.stored_vectors(rpc, block_hash, keys, validators)
        applied[side] = {}
        for name in validators:
            hits = [e for e, weights in derived.items()
                    if name in vectors and compare_weights_hash(71, e, vectors[name]) == weights["weights_hash"]]
            if not hits:
                return None
            # Matches under two epoch salts mean identical sparse vectors, so record the latest.
            applied[side][name] = max(hits)
            explained |= {keys[uid] for uid in derived[max(hits)]["sparse_uids"]}
    used = sorted({e for side in applied.values() for e in side.values()})
    supplier = set().union(*(states[e].get("tool_market", {}).get("allocations_microusd", {}) for e in used))
    if not emissions.keys() <= explained or quotes.keys() & supplier:
        return None
    return {
        "schema": RESOLUTION_SCHEMA, "result": "signed_collection_weights_observed",
        "quote_epoch": epoch, "distribution_epoch": epoch + 1, "settlement_sha256": digest,
        "state_hash": receipt["state_hash"], "boundary": receipt["boundary"],
        "parent_hash": receipt["parent_hash"], "block_hash": receipt["block_hash"],
        "applied_weight_states": {str(e): states[e]["state_hash"] for e in used},
        "validators": applied,
    }


def _published_resolution(directory, epoch, digest):
    """Recognize a resolution already linked for these exact receipt bytes."""
    from lab_arena.collection_contributors import READ_ERRORS, _resolution

    try:
        return _resolution(directory / RESOLUTION_DIRECTORY / f"{epoch}.json", epoch)[0] == digest
    except READ_ERRORS:
        return False


def _resolve_next(env, db, directory, progress, validators, signing_key):
    """Close inspected epochs from finalized vectors. One archive read per tick; receipts stay unchanged."""
    from scripts.collection_review import read_file

    if (progress.get("unmatched_inspection_epochs")
            and progress.get("unmatched_weight_lookback", 2) < MAX_INSPECTED_WEIGHT_LAG):
        # A negative result from the shorter search is no longer conclusive.
        progress.pop("unmatched_inspection_epochs")
    closed = set(progress.get("resolved_inspection_epochs", [])) | set(progress.get("unmatched_inspection_epochs", []))
    pending = [e for e in progress.get("inspection_epochs", []) if e not in closed]
    failed = (progress.get("resolution_error") or {}).get("epoch")
    # Rotate past the last failure so one unavailable epoch cannot block the others.
    later = [e for e in pending if failed is not None and e > failed]
    for epoch in later + [e for e in pending if e not in later]:
        try:
            original = read_file(directory / "settlements" / f"{epoch}.json", maximum=4 << 20)
            digest = sha256(original).hexdigest()
            receipt = json.loads(original)
            attributable = _attributable(receipt, epoch)
            # A lost cursor recognizes its own published file without another archive read.
            published = attributable and _published_resolution(directory, epoch, digest)
            resolution = published or None
            if attributable and not published:
                genesis = chain.load_arena_cutover(env).network_genesis_hash.removeprefix("0x")
                with closing(HttpsJsonRpcTransport(OFFICIAL_BITTENSOR_ARCHIVE_ENDPOINT, timeout_seconds=20)) as rpc:
                    resolution = resolve_inspection(rpc, ArenaStore(db), signing_key(), genesis, receipt,
                                                    digest, validators)
                if resolution is not None:
                    distributions.persist_receipt(directory / RESOLUTION_DIRECTORY, epoch, resolution)
        except Exception as exc:
            progress["resolution_error"] = {"epoch": epoch, "error": type(exc).__name__}
            return
        if failed == epoch:
            progress.pop("resolution_error", None)
        if not resolution:
            progress["unmatched_weight_lookback"] = MAX_INSPECTED_WEIGHT_LAG
        key = "resolved_inspection_epochs" if resolution else "unmatched_inspection_epochs"
        progress[key] = sorted(set(progress.get(key, [])) | {epoch})
        if attributable and not published:
            return


def _record_payment(progress, payment):
    _retain_inspection(progress, payment)
    epoch = payment["quote_epoch"]
    if "muse_payment" in payment and epoch >= (progress.get("last_muse") or {}).get("quote_epoch", -1):
        progress["last_muse"] = {**{k: payment[k] for k in (
            "quote_epoch", "distribution_epoch", "result", "boundary", "block_hash", "muse_award_id", "receipt_sha256"
        )}, **payment["muse_payment"]}
    if payment.get("supplier_only") and epoch >= (progress.get("last_supplier") or {}).get("quote_epoch", -1):
        progress["last_supplier"] = payment
    if payment.get("quoted_microusd") and epoch >= (progress.get("last_paid") or {}).get("quote_epoch", -1):
        progress["last_paid"] = payment


def observe(env, db, directory, previous, closed_epoch, first_paid_epoch, validators):
    """Walk closed epochs and repair an older gap when this tick's native proof budget is free."""
    if not first_paid_epoch or closed_epoch is None:
        return previous
    progress = dict(previous)
    through = progress.setdefault("through", first_paid_epoch - 1)
    _audit_history(directory, progress, first_paid_epoch, through)
    signer = None

    def signing_key():
        nonlocal signer
        if signer is None:
            signer = signing.KmsSigner(env["LAB_ARENA_SIGNING_KEY_ID"], region_name="us-east-1")
        return signer

    # Bound authoritative state/ledger reads when catching up through empty epochs.
    for epoch in range(through + 1, min(closed_epoch, through + 17)):
        payment = _settle_epoch(env, db, directory, epoch, validators, signing_key)
        progress["through"] = epoch
        if payment is not None:
            _record_payment(progress, payment)
            return progress

    queue = list(progress.get("repair_epochs", []))
    proved = False
    if queue:
        epoch = queue.pop(0)
        try:
            try:
                existing = _read_original_settlement(directory, epoch)
            except FileNotFoundError:
                # Keep a full payment proof and a resolution in separate ticks. A missing source fails locally.
                proved = (directory / "distributions" / f"{epoch}.json").is_file()
                payment = _settle_epoch(env, db, directory, epoch, validators, signing_key)
                if payment is not None:
                    _record_payment(progress, payment)
            else:
                _retain_inspection(progress, existing)
        except Exception as exc:
            # Archive/storage outages keep this exact epoch pending. Rotate it so another
            # missing receipt can recover. An existing file is never replaced.
            queue.append(epoch)
            progress["repair_error"] = {"epoch": epoch, "error": type(exc).__name__}
        else:
            if (progress.get("repair_error") or {}).get("epoch") == epoch:
                progress.pop("repair_error", None)
        if queue:
            progress["repair_epochs"] = queue
        else:
            progress.pop("repair_epochs", None)
    if not proved:
        _resolve_next(env, db, directory, progress, validators, signing_key)
    return progress
