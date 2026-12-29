"""Read collection counters, finalized validator weights and closed-epoch miner emissions."""

import argparse
import fcntl
from collections import Counter
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import signal
import time
import tempfile

from lab_arena import collection_distributions, collection_settlement
from scripts import collection_export_index as export_index
from scripts.lab_arena_restart_claim_guard import _read_scoped_environment

# Migration 773 caps collection quotes at 90% of miner emissions; the rest burns.
EMISSION_LIMIT = 0.9
LOW_USE_EPOCHS = 3
LOW_USE_SHARE = 0.25
# Both alerts ask for an owner decision, not a refill at any price. Emission may fund only
# decision-changing work; more draws on the 200 V3 case patterns do not count, and unused emission
# burns (Poet-26B preregistration, collection item 4; owner decision of 2026-12-09).
NO_PADDING = "fund only decision-changing work, never more repeats of the 200 V3 patterns; otherwise let it burn"
LOW_USE_ALERT = ("collection used under 25% of its 90% emission limit for 3 finalized epochs; "
                 + NO_PADDING)
# Approved auto-refill windows (875/878) need owner review before they run out.
RESERVE_HOURS = 24
RESERVE_ALERT = "approved queue windows cover under 24 hours of starts; " + NO_PADDING
# One billing account paying for nearly everything is safe only while another account has
# recently shown funds. Idle keys are never polled: a balance is read at enrollment and while
# a live worker holds the key, so only a renewed grant can refresh an idle backup.
FUNDING_MIN_STARTS = 100
FUNDING_TOP_PERCENT = 90
FUNDING_BACKUP_MINUTES = 24 * 60
# The most money held at once in the busiest week through 2026-12-26 was $24.90.
FUNDING_BACKUP_ROOM = 25_000_000
# Signal text is also the key in the last saved observation. Normalize the
# previous label so an upgrade alone cannot announce a recovery or new alert.
_PRIOR_FUNDING_ALERT = ("one provider account paid for at least 90% of the last day's starts and no backup account "
                        "showed at least $25 in 24 hours; idle keys are never polled, so ask a second funder to "
                        "renew a grant (enrollment checks its balance)")
FUNDING_ALERT = ("one account funded at least 90% of starts with a known payer in the last day. "
                 "No eligible backup showed at least $25 in miner provider credit in that time. "
                 "Idle keys are never polled. Ask a second funder to renew a grant (enrollment checks its balance)")
# Escalate before the approved queue runs dry. Project exhaustion from the startable supply at the
# faster of the current pace and the peak of the last six hours, so a stalled queue cannot look
# like a long runway. These ask an owner to act; they never approve windows or change spend.
RUNWAY_HISTORY_HOURS = 6
RUNWAY_SAMPLE_MINUTES = 10
EMPTY_PREVIEW = "no approved supply left for new starts; check the next reviewed window"
RUNWAY_STAGES = (
    ("exhausted", 0, "approved supply below one worker wave; inspect remaining slots and recent starts"),
    ("under_4h", 4, "approved queue runs out within 4 hours at the recent peak pace; escalate to LAB COORDINATOR"),
    ("under_12h", 12, "approved queue runs out within 12 hours at the recent peak pace; SUBNET desk: apply the next window"),
)
# A bounded snapshot directory holds under 10 GB. Without cleanup it grows about 1.4 GB an hour.
RETENTION_BYTES = 40 << 30
INDEX_SIZE_ALERT = "largest private export index reached 75% of its verified size limit"
RETENTION_ALERT = ("private export snapshots use over 40 GB; "
                   "check leadpoet-collection-snapshot-retention.service before the gateway disk fills")

VALIDATORS = {
    "primary": "5FNVgRnrxMibhcBGEAaajGrYjsaCn441a5HuGUBUNnxEBLo9",
    "rizzo": "5GeEtY7Ars1FbSKhueoffzLHrYgw3rxn7eF6egicCbWmNs71",
    "yuma": "5Chnr6Y72gdfTFdoZnsCvkndKpMk8jAtt9JAYKaNG3LmU4BW",
}


def pending_reveals(rpc, store, signing_key, cutover, snapshot, current, hotkeys, matches):
    """A new encrypted commitment can coexist with the preceding epoch's revealed weights."""
    from leadpoet_canonical.arena_weights import derive_arena_weights, verify_accepted_weight_state_signature
    from leadpoet_canonical.chain_source_v2 import (
        decode_timelocked_weight_commits, ss58_encode_account_id, timelocked_weight_commits_storage_key,
    )

    epoch = current["epoch"]
    previous = store.get_weight_state("finney", 71, epoch - 1)
    if not previous:
        return matches
    previous = previous["state_doc"]
    verify_accepted_weight_state_signature(previous, public_key_der=signing_key.public_key_der,
                                           expected_public_key_hash=signing_key.public_key_hash)
    if (previous["epoch"] != epoch - 1 or previous["valid_until_block"] + 1 != current["valid_from_block"]
            or not current["valid_from_block"] <= snapshot.current_block <= current["valid_until_block"]
            or any(previous[k] != current[k] for k in ("network", "netuid", "genesis_hash", "burn_hotkey"))):
        raise ValueError("preceding signed state does not cover the prior epoch")
    number = previous["valid_until_block"]
    parent = rpc.call(method="chain_getBlockHash", params=[number], request_id=3)
    old_registry = collection_distributions.registry_at(rpc, number, parent)
    expected = derive_arena_weights(previous, old_registry)
    if (expected["champion_share_ppb"] != 0 or
            any(i >= len(hotkeys) or hotkeys[i] != old_registry[i] for i in expected["sparse_uids"])):
        return matches
    applied = collection_distributions.validator_vectors(
        rpc, snapshot.block_hash, hotkeys, epoch - 1, expected["weights_hash"], VALIDATORS)
    key = timelocked_weight_commits_storage_key(netuid=71, subnet_epoch_index=cutover.subnet_epoch_index(epoch))
    queue = decode_timelocked_weight_commits(rpc.call(method="state_getStorage", params=[key, snapshot.block_hash],
                                                      request_id=4))
    committed = Counter(ss58_encode_account_id(bytes.fromhex(entry["hotkey_public_key"])) for entry in queue
                        if current["valid_from_block"] <= entry["submitted_at"] <= snapshot.current_block)
    result = dict(matches)
    for name, status in matches.items():
        if status == "differs" and applied[name] == "matches" and committed[VALIDATORS[name]] == 1:
            result[name] = "pending_reveal"
    return result


def shared_finalized_snapshot(reader, rpc):
    """Bind both sources to the same finalized block before reading its validator weights."""
    from contextlib import closing
    from lab_arena import chain
    from Leadpoet.utils.subnet_epoch import OFFICIAL_BITTENSOR_ARCHIVE_ENDPOINT, read_subnet_epoch_snapshot

    live = chain.finalized_epoch_snapshot(reader)
    archive_hash = chain.normalize_block_hash(rpc.call(method="chain_getFinalizedHead", params=[], request_id=5))
    if archive_hash == live.block_hash:
        return live, live, live.current_block
    header = rpc.call(method="chain_getHeader", params=[archive_hash], request_id=6)
    archive_height = int(header["number"], 16)
    if archive_height < live.current_block:
        if reader.finalized_block_hash(archive_height) != archive_hash:
            raise ValueError("sources disagree on finalized hash")
        # The live node can prove the header after it has pruned that block's state.
        config = chain.ArenaChainConfig(OFFICIAL_BITTENSOR_ARCHIVE_ENDPOINT, 71, "finney", 15)
        with closing(chain.ArenaChain(config, chain.connect_substrate(config))) as archive:
            snap = read_subnet_epoch_snapshot(archive.epoch_subtensor(), netuid=71, block_hash=archive_hash)
        if snap.current_block != archive_height or snap.block_hash != archive_hash:
            raise ValueError("scheduler returned a different finalized block")
        return snap, live, archive_height
    at_live = (archive_hash if archive_height == live.current_block else
               rpc.call(method="chain_getBlockHash", params=[live.current_block], request_id=7))
    if chain.normalize_block_hash(at_live) != live.block_hash:
        raise ValueError("sources disagree on finalized hash")
    return live, live, archive_height


def validator_snapshot(env, db):
    from contextlib import closing
    from lab_arena import chain
    from lab_arena.local_weight_signer import HttpsJsonRpcTransport
    from Leadpoet.utils.subnet_epoch import OFFICIAL_BITTENSOR_ARCHIVE_ENDPOINT

    config = chain.ArenaChainConfig(env["LAB_ARENA_CHAIN_ENDPOINT"], 71, "finney", 15)
    cutover = chain.load_arena_cutover(env)
    with closing(HttpsJsonRpcTransport(OFFICIAL_BITTENSOR_ARCHIVE_ENDPOINT, timeout_seconds=15)) as rpc:
        with closing(chain.ArenaChain(config, chain.connect_substrate(config))) as reader:
            snap, live, archive_height = shared_finalized_snapshot(reader, rpc)
        result = _signed_validator_snapshot(env, db, rpc, cutover, snap)
        result.update(live_finalized_block=live.current_block, archive_finalized_block=archive_height,
                      live_epoch=live.settlement_epoch_id(cutover), live_last_epoch_block=live.last_epoch_block)
        return result


def _signed_validator_snapshot(env, db, rpc, cutover, snap):
    from lab_arena import signing
    from lab_arena.store import ArenaStore
    from leadpoet_canonical.arena_weights import (
        COLLECTION_BASIS_SCHEMA, derive_arena_weights, verify_accepted_weight_state_signature,
    )

    epoch = snap.settlement_epoch_id(cutover)
    store = ArenaStore(db)
    weight_start = store.collection_reward_start_epoch()
    state = store.get_weight_state("finney", 71, epoch)
    if not state:
        return {"block": snap.current_block, "epoch": epoch, "last_epoch_block": snap.last_epoch_block, "weight_start_epoch": weight_start, "signed_state": False}
    key = signing.KmsSigner(env["LAB_ARENA_SIGNING_KEY_ID"], region_name="us-east-1")
    doc = state["state_doc"]
    verify_accepted_weight_state_signature(doc, public_key_der=key.public_key_der, expected_public_key_hash=key.public_key_hash)
    scope = ("finney", 71, snap.network_genesis_hash.removeprefix("0x"))
    if (doc["network"], doc["netuid"], doc["genesis_hash"]) != scope or doc["epoch"] != epoch:
        raise ValueError("signed state does not belong to this finalized epoch")
    block = snap.block_hash
    hotkeys = collection_distributions.registry_at(rpc, snap.current_block, block)
    expected = derive_arena_weights(doc, hotkeys)
    matches = collection_distributions.validator_vectors(rpc, block, hotkeys, epoch, expected["weights_hash"], VALIDATORS)
    basis = doc["reward_basis"]
    if (basis["schema_version"] == COLLECTION_BASIS_SCHEMA and weight_start is not None
            and epoch > weight_start and "differs" in matches.values()):
        matches = pending_reveals(rpc, store, key, cutover, snap, doc, hotkeys, matches)
    proof = {"basis_schema": basis["schema_version"], "quoted_jobs_match": None, "unweighted_funders": None}
    if "muse_share_ppb" in expected:
        from leadpoet_canonical.muse_rewards import award_id
        proof.update(muse_ppb=expected["muse_share_ppb"], muse_award_id=award_id(doc["muse_award"]),
                     muse_target_microusd=doc["muse_award"]["amount_microusd"], muse_due_epoch=epoch + 2)
    if "collection_share_ppb" in expected:
        quotes = db.rpc("collection_reward_quotes_v1", {"p_epoch": epoch})
        proof["quoted_jobs_match"] = {k: v for k, v in basis.items() if k != "valuation"} == quotes
        weighted = {hotkeys[i] for i in expected["sparse_uids"]}
        proof["unweighted_funders"] = len(set(quotes["quotes_microusd"]) - weighted)
        if weight_start is not None and epoch >= weight_start and basis["job_count"] == 0:
            prior = store.get_weight_state("finney", 71, weight_start - 1)
            proof["signed_burn_only"] = False
            if prior:
                previous = prior["state_doc"]
                verify_accepted_weight_state_signature(previous, public_key_der=key.public_key_der,
                                                       expected_public_key_hash=key.public_key_hash)
                proof["signed_burn_only"] = (
                    previous["epoch"] == weight_start - 1
                    and (previous["network"], previous["netuid"], previous["genesis_hash"]) == scope
                    and doc["burn_hotkey"] == previous["burn_hotkey"] and weighted == {doc["burn_hotkey"]}
                    and expected["sparse_weights_u16"] == [65535] and expected["burned_residual_ppb"] == 1_000_000_000)
    return {"block": snap.current_block, "block_hash": block, "epoch": epoch, "last_epoch_block": snap.last_epoch_block, "weight_start_epoch": weight_start,
            "signed_state": True, **proof,
            "validators": matches, "champion_ppb": expected["champion_share_ppb"],
            "collection_ppb": expected.get("collection_share_ppb", 0), "burn_ppb": expected["burned_residual_ppb"]}


def worker_snapshot():
    timer = "leadpoet-collection-pilot.timer"
    service = "leadpoet-collection-pilot.service"
    states = {}
    for unit, fields in [(timer, ("ActiveState", "UnitFileState")), (service, ("ActiveState", "Result"))]:
        output = subprocess.check_output(["systemctl", "show", unit, *["-p" + k for k in fields]], text=True, timeout=10)
        states[unit] = dict(line.split("=", 1) for line in output.splitlines())
    logs = subprocess.check_output(["journalctl", "-u", service, "-u", "leadpoet-collection-shard@*.service",
                                    "--since", "20 min ago",
                                    "--no-pager", "-n", "300", "-o", "json"], text=True, timeout=10)
    arms = {}
    recent_failure = False
    for line in logs.splitlines():
        try:
            entry = json.loads(line)
            if entry.get("UNIT_RESULT") not in (None, "success") or entry.get("MESSAGE_ID") == "be02cf6855d2428ba40df7e9d022f03d":
                recent_failure = True
            row = json.loads(entry.get("MESSAGE", ""))
        except (TypeError, ValueError):
            continue
        if not isinstance(row, dict):
            continue
        status = row.get("status")
        if isinstance(row.get("batch"), str) and row["batch"].startswith("pool-"):
            if status in ("accepted", "rejected", "failed", "idle", "pool_unavailable"):
                arms["pool"] = status
        elif status in ("correction_held", "comparison_held"):
            arms[status.removesuffix("_held")] = "held"
        elif status in ("idle", "completed") and isinstance(row.get("batch"), str):
            arms["correction" if row["batch"].startswith("xp-") else "comparison"] = status
    timer_ok = states[timer] == {"ActiveState": "active", "UnitFileState": "enabled"}
    return {"timer_enabled_active": timer_ok, "worker": states[service]["ActiveState"],
            "result": states[service]["Result"], "recent_arms": arms, "unit_failed_recently": recent_failure}


_EDGE_TAIL_BYTES = 4096
_EDGE_REQUEST = re.compile(rb'\b(GET|POST) /arena/v1/collection/(terms|register|revoke|statement)(?:\?[^\s"]*)? HTTP/[\d.]+"\s+([1-5]\d\d)\b')


def edge_snapshot(directory, prior):
    """Keep bounded forward cursors. Public requests can include operator probes."""
    counts = dict(prior.get("http", {}))
    cursors = {}
    missing = 0
    gaps = prior.get("windows_with_gap", 0)
    for slot in (0, 1):
        name = f"arena-edge-slot{slot}.log"
        previous = prior.get("cursors", {}).get(name)
        try:
            stream = (directory / name).open("rb")
        except FileNotFoundError:
            if previous:
                cursors[name] = previous
                missing += 1
            continue
        with stream:
            st = os.fstat(stream.fileno())
            # The baseline begins at installation. Historical reads require a separate scope.
            offset = st.st_size if not previous else previous[1]
            rotated = previous and (previous[0] != st.st_ino or offset > st.st_size)
            # A truncated log can regrow past the old offset on the same inode.
            # Old two-field cursors gain a digest after their next complete line.
            if previous and not rotated and len(previous) == 4:
                length, digest = previous[2:]
                if type(length) is not int or not 0 < length <= min(offset, _EDGE_TAIL_BYTES):
                    raise ValueError("invalid edge cursor")
                stream.seek(offset - length)
                rotated = sha256(stream.read(length)).hexdigest() != digest
            if rotated or st.st_size - offset > 4 * 1024 * 1024:
                gaps += 1
                offset = max(0, st.st_size - 4 * 1024 * 1024)
            stream.seek(offset)
            chunk = stream.read(st.st_size - offset)
            complete = chunk.rfind(b"\n") + 1
            for verb, op, status in _EDGE_REQUEST.findall(chunk[:complete]):
                if (verb == b"GET") == (op == b"terms"):
                    key = b" ".join((verb, op, status)).decode("ascii")
                    counts[key] = counts.get(key, 0) + 1
            cursor = [st.st_ino, offset + complete]
            if complete:
                tail = chunk[max(0, complete - _EDGE_TAIL_BYTES):complete]
                cursor.extend([len(tail), sha256(tail).hexdigest()])
            elif previous and cursor == previous[:2] and not rotated:
                cursor = previous
            cursors[name] = cursor
    if len(cursors) == missing:
        raise FileNotFoundError("no edge log")
    return {"http": counts, "cursors": cursors, "windows_with_gap": gaps, "missing": missing}


def logging_policy_snapshot(db):
    policy = db.rpc("collection_logging_enforcement_status_v1", {})
    counts = ("open_hotkeys", "forfeited_jobs", "forfeited_microusd", "early_forfeits")
    if (not isinstance(policy, dict) or type(policy.get("enforcing")) is not bool
            or not isinstance(policy.get("enforce_from"), str)
            or any(type(policy.get(k)) is not int or policy[k] < 0 for k in counts)):
        raise ValueError("invalid logging enforcement readback")
    return policy


def reserve_snapshot(db):
    runway = db.rpc("collection_auto_refill_runway_v1", {})
    keys = ("windows", "draws", "ready", "starts_30m")
    if not isinstance(runway, dict) or set(runway) != set(keys) or any(
            type(runway[k]) is not int or runway[k] < 0 for k in keys):
        raise ValueError("invalid auto-refill runway readback")
    # Migration 878 counts all unissued rank-zero slots, including held
    # waves and retired routes. Keep that count distinct from worker previews.
    return {"windows": runway["windows"], "draws": runway["draws"],
            "unissued": runway["ready"], "starts_30m": runway["starts_30m"]}


def funding_snapshot(db):
    """How concentrated live funding is, and how fresh the best backup account is. Counts only."""
    funding = db.rpc("collection_funding_concentration_v1", {})
    counts = ("starts_24h", "unattributed_24h", "accounts_24h", "top_starts_24h", "backup_accounts")
    reading = ("backup_verified_minutes", "backup_room_microusd")
    if (not isinstance(funding, dict) or set(funding) != {*counts, *reading}
            or any(type(funding[k]) is not int or funding[k] < 0 for k in counts)
            or any(funding[k] is not None and (type(funding[k]) is not int or funding[k] < 0) for k in reading)
            or (funding[reading[0]] is None) != (funding[reading[1]] is None)
            or (not funding["backup_accounts"] and funding[reading[0]] is not None)
            or funding["top_starts_24h"] + funding["unattributed_24h"] > funding["starts_24h"]
            or bool(funding["accounts_24h"]) != bool(funding["top_starts_24h"])):
        raise ValueError("invalid funding concentration readback")
    return funding


def funding_concentrated(funding):
    """One account pays for nearly all attributed work and no other has a balance check within a day."""
    attributed = funding["starts_24h"] - funding["unattributed_24h"]
    age = funding["backup_verified_minutes"]
    return (funding["starts_24h"] >= FUNDING_MIN_STARTS and attributed > 0
            and funding["top_starts_24h"] * 100 >= attributed * FUNDING_TOP_PERCENT
            and (not funding["backup_accounts"] or age is None or age > FUNDING_BACKUP_MINUTES
                 or funding["backup_room_microusd"] < FUNDING_BACKUP_ROOM))


def dispatch_snapshot(db, *, selection=None):
    """Worker selection before native preview and admission. None means unrestricted."""
    from scripts.run_locked_collection import _pack_selection, _wave_width

    selected, filtered = selection if selection is not None else _pack_selection(db)
    return {"preview_batches": None if selected is None else len(selected),
            "filtered_batches": filtered,
            "wave_slot_ceiling": 0 if selected == set() else _wave_width(selected)}


def capacity_snapshot(db, selected, reserve):
    """Join the native release decision to the worker filter. Never claim or retry."""
    from lab_arena.collection_p_panel_worker import stage_batches
    from scripts.collection_queue_refill import target
    from scripts.run_locked_collection import _evaluation_waves

    report = db.rpc("collection_capacity_v1", {})
    if (not isinstance(report, dict) or type(report.get("fundable")) is not bool
            or any(not isinstance(report.get(k), list) for k in ("inventory", "hour", "held_failures"))
            or any(type(report.get(k)) is not int or report[k] < 0 for k in ("starts_5m", "lanes"))):
        raise ValueError("invalid capacity snapshot")
    stages, waves = stage_batches(), _evaluation_waves()
    failures = {(r["batch_id"], r["model"]): r for r in report["held_failures"]}
    totals = Counter()
    for row in report["inventory"]:
        batch, n = row["batch_id"], row["unissued"]
        if (any(type(row[k]) is not int or not 0 <= row[k] <= n
                for k in ("unissued", "candidates", "possible_overlap")) or not n):
            raise ValueError("invalid inventory counts")
        totals["unissued"] += n
        totals["possible_overlap"] += row["possible_overlap"]
        row["stage"] = stages.get(batch)
        row["preview_slots"] = 0
        if waves.get(batch) == 0:
            row["disposition"] = "retired"
            totals["retired"] += n
        elif row["reason"] == "unsettled_charge":
            row["disposition"] = "reconcile_receipts"
            totals["review"] += n
        elif row["reason"] == "probe_failed_review":
            proof = failures.get((batch, row["model"]))
            if not proof or proof["unresolved_calls"]:
                row["disposition"] = "reconcile_receipts"
            elif row["failure_kind"] == "http_429":
                row["disposition"] = "review_rate_limit"
            else:
                row["disposition"] = "review_dispatched_attempts"
            totals["review"] += n
        elif not report["fundable"]:
            row["disposition"] = "unfunded"
        elif not row["candidates"] or (selected is not None and batch not in selected):
            row["disposition"] = "held"
        else:
            row["disposition"] = "preview"
            row["preview_slots"] = row["candidates"]
            totals["preview"] += row["candidates"]
    for row in report["hour"]:
        row["stage"] = stages.get(row["batch_id"])
    report.update(unissued=totals["unissued"], possible_overlap=totals["possible_overlap"],
                  retired_slots=totals["retired"], review_slots=totals["review"],
                  preview_slots=totals["preview"])
    if reserve is not None:
        # Counts come from adjacent read-only snapshots. A batch can drain
        # between them. Cap the burst by the observed half-hour count.
        starts = reserve["starts_30m"]
        burst = min(starts, report["starts_5m"])
        goal = target(report["lanes"], starts, burst)
        rate = max(starts / 30, burst / 5)
        report.update(target_slots=goal, preview_shortfall=max(0, goal - totals["preview"]),
                      preview_minutes=round(totals["preview"] / rate, 2) if rate else None)
    return report


def queue_reserve(observed):
    """Use one observation for all supply alerts. A failed preview is not gross inventory."""
    reserve = observed.get("reserve")
    if reserve is None or {"reserve", "dispatch", "capacity"}.intersection(observed.get("read_errors", {})):
        return None
    capacity = observed.get("capacity") or {}
    if "preview_slots" in capacity:
        return dict(reserve, unissued=capacity["preview_slots"])
    if observed.get("dispatch", {}).get("preview_batches") == 0:
        return dict(reserve, unissued=0)
    # Legacy observations without a preview or read error only have a gross count.
    return reserve


def reserve_short(runway):
    """No approved window left, or what remains covers under a day at the last 30 minutes of starts."""
    if not runway["windows"]:
        return True
    starts = runway["starts_30m"]
    # Older saved snapshots used "ready" for the same gross count.
    unissued = runway["unissued"] if "unissued" in runway else runway["ready"]
    return bool(starts) and runway["draws"] + unissued < starts * 2 * RESERVE_HOURS


def runway_projection(data, previous, now):
    """Projected exhaustion of the approved queue, and the escalation stage it reached.

    Supply is approved draws not yet registered plus registered slots workers can start now
    (the capacity preview excludes retired, review and held slots; without it the gross
    unissued count is used). Demand is the faster of the current and the six-hour peak pace;
    after a longer stall the last nonzero peak stands in, so a dry queue never reads as idle.
    """
    previous = previous if isinstance(previous, dict) else {}
    cutoff = now.timestamp() - RUNWAY_HISTORY_HOURS * 3600
    history = []
    for sample in previous.get("history", []):
        if (isinstance(sample, list) and len(sample) == 2 and isinstance(sample[0], str)
                and type(sample[1]) is int and datetime.fromisoformat(sample[0]).timestamp() >= cutoff):
            history.append(sample)
    reserve = queue_reserve(data)
    if reserve is None:
        # Preserve the last complete projection without mixing ticks.
        return dict(previous or {"stage": "unknown"}, history=history, stale=True)
    capacity = data.get("capacity") if "preview_slots" in (data.get("capacity") or {}) else None
    startable = reserve.get("unissued", reserve.get("ready", 0))
    supply = reserve["draws"] + startable
    if not history or now.timestamp() - datetime.fromisoformat(history[-1][0]).timestamp() >= RUNWAY_SAMPLE_MINUTES * 60:
        history.append([now.isoformat(), reserve["starts_30m"]])
    peak = max(reserve["starts_30m"], max(x[1] for x in history)) or previous.get("peak_starts_30m", 0)
    pace = 2 * peak
    hours = round(supply / pace, 2) if pace else None
    # Fewer startable slots than one funded wave of lanes cannot keep miners busy.
    wave = capacity.get("lanes", 1) if capacity is not None else 1
    stage = "ok"
    if capacity is not None and capacity.get("fundable") is False:
        stage = "unfunded"  # No funded miner keys: a window would not help, so no window escalation.
    elif supply < wave:
        stage = "exhausted"
    elif hours is not None:
        stage = next((name for name, limit, _ in RUNWAY_STAGES[1:] if hours < limit), "ok")
    return {"stage": stage, "supply": supply, "supply_source": "preview" if capacity is not None else "gross",
            "pace_per_hour": pace, "peak_starts_30m": peak, "hours": hours,
            "exhaust_at": None if hours is None else datetime.fromtimestamp(
                now.timestamp() + hours * 3600, timezone.utc).isoformat(timespec="minutes"),
            "history": history}


def retention_snapshot(directory):
    """Count and size of the private export indexes; None where none were ever published."""
    snapshots = directory / "exports" / "snapshots"
    if not snapshots.is_dir():
        return None
    count = size = largest = 0
    with os.scandir(snapshots) as entries:
        for entry in entries:
            try:
                if entry.name.endswith(".json") and entry.is_file(follow_symlinks=False):
                    length = entry.stat(follow_symlinks=False).st_size
                    size += length
                    largest = max(largest, length)
                    count += 1
            except FileNotFoundError:  # Removed by the cleanup pass during this read.
                continue
    return {"indexes": count, "bytes": size, "largest_index_bytes": largest}


def observe_retention(directory, data):
    """Disk pressure and archive failures remain visible independently."""
    try:
        retention = retention_snapshot(directory)
        if retention is not None:
            data["retention"] = retention
    except Exception as exc:
        data["read_errors"]["retention"] = type(exc).__name__
    try:
        from scripts.collection_snapshot_retention import archive_status

        archives = archive_status(directory / "exports")
        if archives is not None:
            data["snapshot_archives"] = archives
    except Exception as exc:
        data["read_errors"]["snapshot_archives"] = type(exc).__name__
    try:
        from scripts.collection_snapshot_retention import training_source_status

        sources = training_source_status(directory)
        if sources is not None:
            data["training_sources"] = sources
    except Exception as exc:
        data["read_errors"]["training_sources"] = type(exc).__name__


def utilization_snapshot(directory):
    """Share of the emission limit used in the latest closed epochs, from the stored finalized receipts.

    Every closed epoch has a receipt, including burn-only epochs with no collection work."""
    receipts = directory / "distributions"
    epochs = sorted(int(p.stem) for p in receipts.glob("*.json") if p.stem.isdigit())[-LOW_USE_EPOCHS:]
    shares = {}
    for epoch in epochs:
        receipt = json.loads((receipts / f"{epoch}.json").read_text())
        weights = receipt["expected_weights_u16"]
        total = sum(weights.values())
        if total <= 0:
            raise ValueError("empty finalized miner vector")
        burned = weights.get(receipt["burn_hotkey"], 0)
        shares[str(epoch)] = round((total - burned) / total / EMISSION_LIMIT, 4)
    return {"epochs": shares}


TARGET_DROP = "collection signed target fell at least 50% against the prior UTC day; check eligible work"
PREVIEW_IDLE = "fundable preview persisted 15 minutes without starts in 30 minutes; inspect admission and governor"


def closed_target_days(rows, verify):
    """Two complete UTC days bracketed by consecutive signed states, newest first."""
    if not rows:
        raise ValueError("missing collection states")
    epoch = rows[0]["epoch"]
    times = []
    totals = Counter()
    counts = Counter()
    for index, row in enumerate(rows):
        doc = row["state_doc"]
        verify(doc)
        if (doc["network"] != "finney" or doc["netuid"] != 71 or doc["epoch"] != epoch - index
                or doc["epoch"] != row["epoch"]
                or doc["reward_basis"]["schema_version"] != "leadpoet.collection.fixed_run_quotes.v1"):
            raise ValueError("inconsistent signed collection history")
        issued = datetime.fromisoformat(doc["issued_at"].replace("Z", "+00:00"))
        if issued.tzinfo is None or (times and issued >= times[-1]):
            raise ValueError("unordered collection states")
        times.append(issued.astimezone(timezone.utc))
        day = times[-1].date()
        totals[day] += sum(doc["reward_basis"]["quotes_microusd"].values())
        counts[day] += 1
    last = times[0].date() - timedelta(days=1)
    before = last - timedelta(days=1)
    if times[-1].date() >= before or not counts[last] or not counts[before]:
        raise ValueError("incomplete signed collection days")
    return dict(utc_day=last.isoformat(), target_microusd=totals[last], previous_microusd=totals[before],
                epochs=counts[last], previous_epochs=counts[before])


def daily_targets(env, db, weights, previous):
    from lab_arena import signing
    from leadpoet_canonical.arena_weights import verify_accepted_weight_state_signature

    # A receipt closes later. Use the timestamp on the signed quote, including zero-work epochs.
    yesterday = datetime.now(timezone.utc).date() - timedelta(days=1)
    if previous and previous.get("utc_day") == yesterday.isoformat():
        return previous
    if not weights.get("signed_state"):
        return previous
    rows = db.select("lab_arena_accepted_weight_states", filters={"network": "finney", "netuid": 71},
                     order="epoch", descending=True, limit=72, columns="epoch,state_doc")
    if not rows or rows[0]["epoch"] != weights["epoch"]:
        raise ValueError("signed head changed during day read")
    key = signing.KmsSigner(env["LAB_ARENA_SIGNING_KEY_ID"], region_name="us-east-1")

    def verify(doc):
        verify_accepted_weight_state_signature(doc, public_key_der=key.public_key_der,
                                               expected_public_key_hash=key.public_key_hash)

    return closed_target_days(rows, verify)


def preview_idle(data, prior, now):
    capacity = data.get("capacity") or {}
    if queue_reserve(data) is None:
        # A known start ends a stall. An unread interval cannot establish a new one.
        if prior.get("alert") and not data.get("reserve", {}).get("starts_30m"):
            return dict(prior, stale=True)
        return {}
    if (not capacity.get("fundable") or not capacity.get("preview_slots")
            or data.get("reserve", {}).get("starts_30m") != 0):
        return {}
    since = prior.get("since", now.isoformat())
    return {"since": since, "alert": now - datetime.fromisoformat(since) >= timedelta(minutes=15)}


def notices(data, *, observed=None):
    """Milestones are monotone where possible. Keep idle polls and ordinary blocks quiet."""
    # Preserve counts through an outage, but never use a remembered payment
    # schedule to interpret a new signed weight state.
    observed = data if observed is None else observed
    paid_start = observed.get("collection", {}).get("first_epoch", observed.get("settlement_first_epoch"))
    signals = {}
    for name in ("collection", "worker", "weights", "edge", "distribution", "settlement"):
        if name not in data:
            signals[name + " read unavailable"] = 1
    collection = data.get("collection", {})
    for row in collection.get("enrollments", []):
        label = f"{row['mode']} {row['arm']}"
        signals[label + " enrolled"] = bool(row["registrations"])
        signals[label + " active enrollments"] = row["active"]
    for row in collection.get("work", []):
        label = f"{row['mode']} {row['arm']}"
        signals[label + " first assignment"] = bool(row["assigned"])
        signals[label + " first artifact; inspect stored evidence"] = bool(row["artifacts"])
        for name in ("expired", "failed", "rejected", "ready"):
            signals[label + " " + name + "; inspect job"] = row[name]
        if row["mode"] == "live":
            signals[label + " accepted; verify settlement"] = bool(row["accepted"])
    for row in collection.get("billing", []):
        label = f"{row['mode']} {row['arm']}"
        signals[label + " first billed execution"] = bool(row["funded_runs"])
        signals[label + " bills unresolved after two hours"] = row["unresolved"]
    signals["completed candidate packs; verify ordinary runs and controls for blind review"] = collection.get("completed_review_candidate_packs")
    signals["collection first_epoch"] = paid_start
    signals["research training exports awaiting successful retry"] = data.get("research_exports", {}).get("unresolved")
    for name in ("staged", "correction_quotes"):
        signals["collection " + name] = collection.get(name)
    recent = data.get("utilization", {}).get("epochs", {})
    signals[LOW_USE_ALERT] = len(recent) == LOW_USE_EPOCHS and all(v < LOW_USE_SHARE for v in recent.values())
    days = data.get("daily_targets")
    if days and days["previous_microusd"] > 0 and 2 * days["target_microusd"] <= days["previous_microusd"]:
        signals[TARGET_DROP] = days["utc_day"]
    if "reserve" in observed:
        # A gross upper bound can still prove a shortage, never a recovery.
        signals[RESERVE_ALERT] = reserve_short(queue_reserve(observed) or observed["reserve"])
    if "funding" in data:
        signals[FUNDING_ALERT] = funding_concentrated(data["funding"])
    signals["private export indexes awaiting successful backup"] = data.get("snapshot_archives", {}).get("errors")
    signals["unverified training download sources"] = data.get("training_sources", {}).get("invalid")
    if "retention" in data:
        signals[RETENTION_ALERT] = data["retention"]["bytes"] > RETENTION_BYTES
        signals[INDEX_SIZE_ALERT] = data["retention"].get("largest_index_bytes", 0) >= export_index.MAX_INDEX_BYTES * 3 // 4
    policy = data.get("logging_enforcement", {})
    if policy:
        signals["stored-prompt policy active"] = policy["enforcing"]
        signals["hotkeys with a confirmed stored prompt"] = policy["open_hotkeys"]
        signals["collection jobs forfeited"] = policy["forfeited_jobs"]
        signals["inspect early collection forfeitures"] = policy["early_forfeits"]
    edge = data.get("edge", {})
    signals["public request log windows with gaps"] = edge.get("windows_with_gap")
    signals["public request log temporarily unavailable"] = edge.get("missing")
    for name, count in edge.get("http", {}).items():
        if name.startswith("POST register ") and int(name[-3:]) >= 400:
            signals["public registration " + name[-3:] + " responses; check intake"] = count
    worker = data.get("worker")
    if worker:
        if not worker["timer_enabled_active"] or worker["result"] != "success" or worker["unit_failed_recently"]:
            signals["inspect pilot unit and timer"] = 1
        for arm in ("comparison", "correction"):
            recent = worker["recent_arms"].get(arm)
            if recent == "held":
                signals["inspect " + arm + " admission hold"] = 1
        if not worker["recent_arms"] and worker["worker"] not in ("activating", "active"):
            signals["no queue readback in 20 minutes"] = 1
    waiting = data.get("exports", {}).get("awaiting_registry_jobs", 0)
    if waiting:
        signals["collection jobs awaiting a compatible export reader"] = waiting
    weights = observed.get("weights")
    if weights:
        if weights.get("live_epoch") is not None and weights["live_epoch"] > weights["epoch"]:
            signals["archive validator readback is an earlier finalized epoch"] = 1
        if not weights["signed_state"]:
            signals["current signed state pending; inspect validator publication"] = 1
        for validator, state in weights.get("validators", {}).items():
            if state not in ("matches", "pending_reveal"):
                signals[validator + " finalized vector " + state] = 1
        signals["collection allocation is nonzero; verify recipients"] = bool(weights.get("collection_ppb"))
        weight_start = weights.get("weight_start_epoch") or paid_start
        signals["first collection-weight epoch"] = weight_start
        if weight_start is not None and weights["signed_state"] and weights["epoch"] >= weight_start:
            matches = weights.get("validators", {})
            valid_basis = (weights.get("basis_schema") == "leadpoet.collection.fixed_run_quotes.v1"
                           and weights.get("quoted_jobs_match") is True and weights.get("unweighted_funders") == 0
                           and weights.get("champion_ppb") == 0)
            verified = valid_basis and all(matches.get(name) == "matches" for name in VALIDATORS)
            if paid_start is None and "collection" not in observed:
                signals["collection payment schedule unavailable"] = 1
            elif paid_start is None or weights["epoch"] < paid_start:
                verified = verified and weights.get("signed_burn_only") is True
                signals["retired champion weights verified at the designated burn hotkey on all three validators"] = verified
                signals["inspect burn-only retirement weights"] = not verified
            else:
                signals["post-cutover collection basis and zero champion component verified on all three validators"] = verified
                pending = ("pending_reveal" in matches.values()
                           and all(matches.get(name) in ("pending_reveal", "matches") for name in VALIDATORS))
                signals["validator commitments pending reveal"] = pending
                signals["inspect post-cutover reward evidence"] = not (verified or valid_basis and pending)
    closed = data.get("distribution", {})
    settlement = (data.get("settlement") or {}).get("last_paid") or {}
    # A valid receipt can still fall short. Use ALPHA on both sides to isolate
    # allocation from price changes. Empty epochs retain the last paid quote.
    actual = settlement.get("actual_rao")
    reference = settlement.get("reference_target_rao")
    if (settlement.get("result") == "collection_recipients_observed"
            and type(actual) is int and type(reference) is int and reference > 0
            and 0 <= actual * 100 < reference * 95):
        signals["last paid quote below 95% of reference ALPHA (epoch)"] = settlement.get("quote_epoch")
    settled_here = (settlement.get("result") == "collection_recipients_observed"
                    and settlement.get("distribution_epoch") == closed.get("epoch"))
    progress = data.get("settlement") or {}
    muse = progress.get("last_muse") or {}
    supplier = progress.get("last_supplier") or {}
    observed_muse = muse.get("result") in ("muse_recipients_observed", "collection_recipients_observed")
    if observed_muse:
        signals["finalized Muse award observed (quote epoch)"] = muse["quote_epoch"]
        if (type(muse.get("actual_rao")) is int and type(muse.get("reference_target_rao")) is int
                and muse["actual_rao"] * 100 < muse["reference_target_rao"] * 95):
            signals["last Muse quote below 95% of reference ALPHA (epoch)"] = muse["quote_epoch"]
    elif muse:
        signals["Muse award requires inspection (quote epoch)"] = muse["quote_epoch"]
    signals["unreconciled supplier-only epochs"] = len(progress.get("supplier_inspection_epochs") or ())
    signals["unreconciled Muse award epochs"] = len(progress.get("muse_inspection_epochs") or ())
    other_paid = ((observed_muse and muse["distribution_epoch"] == closed.get("epoch"))
                  or (supplier.get("result") == "supplier_recipients_observed"
                      and supplier["distribution_epoch"] == closed.get("epoch")))
    signals["closed miner distribution requires inspection"] = closed.get("result") == "inspect" and not (
        settled_here or other_paid)
    if weights and type(weights.get("live_epoch")) is int and type(progress.get("through")) is int:
        signals["matured epochs awaiting finalized settlement readback"] = max(
            0, weights["live_epoch"] - 2 - progress["through"])
    # An inspected epoch stays open until the watcher names the signed states its vectors came from.
    resolved = set(progress.get("resolved_inspection_epochs") or [])
    inspections = [e for e in progress.get("inspection_epochs") or [] if e not in resolved]
    signals["historical collection settlement proof pending"] = bool(progress.get("repair_epochs"))
    signals["unreconciled paid collection distribution"] = bool(inspections) or (
        settlement.get("result") == "inspect" and settlement.get("quote_epoch") not in resolved)
    signals["collection quote epochs under review"] = len(inspections)
    signals["finalized miner distribution paid only the designated burn hotkey"] = closed.get("result") == "burn_only"
    signals["finalized collection recipients received miner emissions"] = settled_here or closed.get("result") == "collection_recipients_observed"
    signals["catching up on unobserved closed distributions"] = bool(closed.get("epochs_to_catch_up"))
    return {key: value for key, value in signals.items() if value}


def _write_snapshot(path, data):
    temporary = path.with_name("." + path.stem + ".new")
    with temporary.open("w") as stream:
        json.dump(data, stream, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def _capacity_detail(directory, data, now):
    # The desktop reads status.json in a single SSM response. Keep variable
    # length per-route diagnostics in a separate private atomic readback.
    capacity = data.get("capacity")
    if capacity is None and "panel_routes" not in data:
        return
    details = {"observed_at": now, "panel_routes": data.pop("panel_routes", None),
               "capacity": capacity}
    if capacity is not None:
        if type(capacity.get("preview_slots")) is not int or capacity["preview_slots"] < 0:
            raise ValueError("invalid preview slot count")
        summary = {k: v for k, v in capacity.items() if k not in ("hour", "inventory", "held_failures")}
        summary["hour"] = {k: sum(row[k] for row in capacity["hour"]) for k in (
            "accepted", "receipted", "failed", "rejected", "expired", "outstanding", "http429",
            "billed_microusd", "rewarded_microusd", "reserved_microusd", "pending_cap_microusd",
            "unresolved_calls")}
        summary["held_unresolved_calls"] = sum(row["unresolved_calls"] for row in capacity["held_failures"])
        data["capacity"] = summary
    if details["panel_routes"] is not None:
        data["panel_route_gaps"] = details["panel_routes"]["requested_model_gaps"]
    _write_snapshot(directory / "capacity.json", details)


def save(directory, data):
    directory.mkdir(mode=0o700, exist_ok=True)
    path = directory / "status.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    now = datetime.now(timezone.utc)
    data = dict(data, observed_at=now.isoformat())
    # Publish the detailed evidence before any signal relies on its summary.
    try:
        _capacity_detail(directory, data, data["observed_at"])
    except (OSError, KeyError, TypeError, ValueError) as exc:
        data.pop("capacity", None)
        data.pop("panel_routes", None)
        data.pop("panel_route_gaps", None)
        data.setdefault("read_errors", {})["capacity"] = type(exc).__name__
    # An unread source means unknown. Keep its last signals until it can be read again.
    previous_observations = previous.get("last_read", {})
    last_read = {name: data.get(name, previous_observations.get(name)) for name in ("collection", "worker", "weights", "edge", "distribution", "settlement")}
    for name in ("exports", "logging_enforcement", "utilization", "reserve", "funding", "retention", "daily_targets",
                 "snapshot_archives", "training_sources", "settled_usage_sweep", "research_exports"):
        if name in data or name in previous_observations or name in data.get("read_errors", {}):
            last_read[name] = data.get(name, previous_observations.get(name))
    # A retry of an interrupted backup cannot clear its warning until readback.
    archives = data.get("snapshot_archives", {})
    if archives.get("in_progress"):
        prior = previous_observations.get("snapshot_archives") or {}
        last_read["snapshot_archives"] = dict(archives, errors=max(archives["errors"], prior.get("errors", 0)))
    # A busy or out-of-budget export tick has no new index observation.
    research = data.get("research_exports", {})
    skipped_index = "skipped" in research and "unresolved" not in research
    if skipped_index:
        last_read["research_exports"] = previous_observations.get("research_exports")
    current = notices({name: value for name, value in last_read.items() if value is not None}, observed=data)
    previous_signals = previous.get("signals", {})
    if _PRIOR_FUNDING_ALERT in previous_signals:
        previous_signals[FUNDING_ALERT] = previous_signals.pop(_PRIOR_FUNDING_ALERT)
    if queue_reserve(data) is None and previous_signals.get(RESERVE_ALERT):
        current[RESERVE_ALERT] = True
    for source in ("dispatch", "capacity"):
        signal_name = source + " read unavailable"
        if source not in data and (source in data.get("read_errors", {}) or previous_signals.get(signal_name)):
            current[signal_name] = 1
    try:
        data["preview_idle"] = preview_idle(data, previous.get("preview_idle", {}), now)
        if data["preview_idle"].get("alert"):
            current[PREVIEW_IDLE] = True
    except (TypeError, ValueError, AttributeError) as exc:
        data.setdefault("read_errors", {})["preview_idle"] = type(exc).__name__
        current["preview idle read unavailable"] = True
    try:
        data["runway"] = runway_projection(data, previous.get("runway"), now)
    except Exception as exc:
        # Never let the advisory projection stop the status write; restart its history.
        data.setdefault("read_errors", {})["runway"] = type(exc).__name__
        prior = previous.get("runway") if isinstance(previous.get("runway"), dict) else {"stage": "unknown"}
        data["runway"] = dict(prior, history=[], stale=True)
    current.update({text: True for name, _, text in RUNWAY_STAGES if data["runway"].get("stage") == name})
    # The escalation stage includes partial waves. Only an empty supply precludes a new start.
    if data["runway"].get("stage") == "exhausted" and data["runway"].get("supply") == 0:
        current[EMPTY_PREVIEW] = True
    for name in last_read:
        if name not in data:
            current[name + " read unavailable"] = 1
    if skipped_index and previous_signals.get("research_exports read unavailable"):
        current["research_exports read unavailable"] = 1
    differences = sorted(k for k in current.keys() | previous_signals.keys() if current.get(k) != previous_signals.get(k))
    event = previous.get("event")
    changed = bool(differences) or not previous
    if changed:
        event = {"number": (event or {}).get("number", 0) + 1, "at": data["observed_at"],
                 "changes": {key: current.get(key, 0) for key in differences}}
    _write_snapshot(path, dict(data, last_read=last_read, signals=current, event=event))
    if changed:
        print(json.dumps(event), flush=True)


def export_window(state_directory, db, env, previous, window, max_groups):
    from functools import partial
    from lab_arena.collection_pointer_reads import THREADS, ProcessPointerReads
    from lab_arena.service import S3ObjectStore
    from scripts.collection_export_snapshots import EXPORT_READERS, ExportWindowExpired, observe

    def timed_out(*_):
        raise ExportWindowExpired("private export tick exceeded its time budget")

    prior_alarm = signal.signal(signal.SIGALRM, timed_out)
    try:
        start = time.monotonic()
        end = start + window
        # An unexpectedly long final case can finish just before the proof alarm.
        # Reserve time within the same deadline to persist the index and switch its pointer.
        proof_window = window - min(8, window // 4)
        signal.alarm(proof_window)

        def begin_publication():
            remaining = end - time.monotonic()
            if remaining <= 0:
                raise ExportWindowExpired("no time left to publish verified export")
            signal.setitimer(signal.ITIMER_REAL, remaining)

        bucket, prefix = env["LAB_ARENA_BUCKET"], env.get("LAB_ARENA_OBJECT_PREFIX", "")
        objects = S3ObjectStore(bucket, prefix=prefix, max_pool_connections=EXPORT_READERS)
        # Workers build the same store; their checks need no other secret or state.
        pointer_reads = ProcessPointerReads(partial(S3ObjectStore, bucket, prefix=prefix,
                                                    max_pool_connections=THREADS))
        return observe(state_directory.parent / "pilot", state_directory / "exports", db, objects,
                       previous, deadline=start + proof_window, max_groups=max_groups,
                       begin_publication=begin_publication, pointer_reads=pointer_reads)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prior_alarm)


def published_exports(directory):
    from scripts.collection_review import read_file

    progress = json.loads(read_file(directory / "export-progress.json", maximum=128 << 10))
    age = (datetime.now(timezone.utc) - datetime.fromisoformat(progress["observed_at"])).total_seconds()
    if not 0 <= age <= 600:
        raise ValueError("private export progress is stale")
    return progress["exports"]


def publish_exports(directory, db, env):
    from scripts.collection_review import read_file

    directory.mkdir(mode=0o700, exist_ok=True, parents=True)
    progress = directory / "export-progress.json"
    with (directory / ".export-progress.lock").open("a") as lock:
        # Serialize the saved cursor with its snapshot for manual recovery as well as timer runs.
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if progress.exists():
            previous = json.loads(read_file(progress, maximum=128 << 10))["exports"]
        elif (directory / "status.json").exists():
            # Keep the existing reader's independent new/retry positions at cutover.
            previous = json.loads(read_file(directory / "status.json")).get("last_read", {}).get("exports")
        else:
            previous = None
        result = export_window(directory, db, env, previous, 225, 250)
        with tempfile.NamedTemporaryFile(mode="w", dir=directory, delete=False) as stream:
            json.dump({"observed_at": datetime.now(timezone.utc).isoformat(), "exports": result}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(stream.name, progress)


def observe_payments(env, db, directory, previous, data):
    """Give an already-observed payment its own proof tick, even during distribution catch-up."""
    prior = previous.get("last_read", {})
    # A full participation rollup can time out. Read only the active paid cutover
    # in that case. Champion retirement and a staged launch can both precede it.
    if db is not None and "collection" not in data:
        try:
            schedule = db.rpc("collection_reward_schedule_v1", {})
            first = schedule.get("first_epoch")
            if "staged" not in schedule and type(first) is int and first > 0:
                data["settlement_first_epoch"] = first
        except Exception as exc:
            data["read_errors"]["settlement"] = type(exc).__name__
    have_schedule = "collection" in data or "settlement_first_epoch" in data
    try:
        if (previous.get("settlement_deferred") and db is not None and have_schedule
                and (prior.get("distribution") or {}).get("epoch") is not None):
            data["distribution"] = collection_distributions.verify_saved_observation(directory, prior["distribution"])
        elif db is not None:
            data["distribution"] = collection_distributions.observe(
                env, db, directory, prior.get("distribution") or {}, data.get("weights"), VALIDATORS)
        else:
            data["read_errors"]["distribution"] = "StoreUnavailable"
    except Exception as exc:
        data["read_errors"]["distribution"] = type(exc).__name__
        closed = (prior.get("distribution") or {}).get("epoch")
        through = (prior.get("settlement") or {}).get("through")
        if (not previous.get("settlement_deferred") and type(through) is int
                and type(closed) is int and through + 1 < closed):
            data["settlement_deferred"] = True
    try:
        if db is not None and "distribution" in data and have_schedule:
            closed = data["distribution"].get("epoch")
            previous_settlement = prior.get("settlement") or {}
            # Keep the two expensive archive proofs in separate timer invocations.
            if closed != (prior.get("distribution") or {}).get("epoch"):
                data["settlement"] = previous_settlement
                data["settlement_deferred"] = True
            else:
                data["settlement"] = collection_settlement.observe(
                    env, db, directory, previous_settlement, closed,
                    data.get("collection", {}).get("first_epoch", data.get("settlement_first_epoch")), VALIDATORS,
                )
    except Exception as exc:
        data["read_errors"]["settlement"] = type(exc).__name__


def main():
    from lab_arena.store import PostgrestTransport, safe_store_error_metadata

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment-file", type=Path, required=True)
    parser.add_argument("--state-directory", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--export-only", action="store_true", help="publish verified exports in the dedicated service")
    mode.add_argument("--published-exports", action="store_true", help="read the dedicated publisher’s last result")
    args = parser.parse_args()
    os.umask(0o077)
    started = time.monotonic()
    data = {"read_errors": {}}
    env = {}
    db = None
    try:
        env = _read_scoped_environment(args.environment_file)
        from lab_arena.collection_programs import configure_registry_reader
        configure_registry_reader(env)
        db = PostgrestTransport(env["LAB_ARENA_SUPABASE_URL"], service_key=env["LAB_ARENA_SERVICE_KEY"], timeout_seconds=15)
        if args.export_only:
            publish_exports(args.state_directory, db, env)
            return False
        data["collection"] = db.rpc("collection_participation_v1", {})
    except Exception as exc:
        if args.export_only:
            # This error surfaces in the service status; the timer retries using the last published cursor.
            detail = safe_store_error_metadata(getattr(exc, "store_error", None))
            print(json.dumps({"collection_export_error": type(exc).__name__, "store": detail}), flush=True)
            return True
        data["read_errors"]["collection"] = type(exc).__name__
    try:
        if db is None:
            data["read_errors"]["logging_enforcement"] = "StoreUnavailable"
        else:
            data["logging_enforcement"] = logging_policy_snapshot(db)
    except Exception as exc:
        data["read_errors"]["logging_enforcement"] = type(exc).__name__
    try:
        if db is None:
            data["read_errors"]["reserve"] = "StoreUnavailable"
        else:
            data["reserve"] = reserve_snapshot(db)
    except Exception as exc:
        data["read_errors"]["reserve"] = type(exc).__name__
    try:
        if db is None:
            data["read_errors"]["funding"] = "StoreUnavailable"
        else:
            data["funding"] = funding_snapshot(db)
    except Exception as exc:
        data["read_errors"]["funding"] = type(exc).__name__
    if db is None:
        data["read_errors"].update(dispatch="StoreUnavailable", capacity="StoreUnavailable")
    else:
        try:
            from scripts.run_locked_collection import _pack_selection
            selection = _pack_selection(db)
            data["dispatch"] = dispatch_snapshot(db, selection=selection)
        except Exception as exc:
            data["read_errors"]["dispatch"] = type(exc).__name__
        else:
            try:
                from lab_arena.collection_route_coverage import route_coverage
                data["panel_routes"] = route_coverage(selection[0])
            except Exception as exc:
                data["read_errors"]["panel_routes"] = type(exc).__name__
            try:
                data["capacity"] = capacity_snapshot(db, selection[0], data.get("reserve"))
            except Exception as exc:
                data["read_errors"]["capacity"] = type(exc).__name__
    try:
        # Pay settled usage that a finish-time credit deferred (migration 907).
        if db is None:
            data["read_errors"]["settled_usage_sweep"] = "StoreUnavailable"
        else:
            data["settled_usage_sweep"] = db.rpc("collection_credit_settled_usage_sweep_v1", {"p_limit": 20})
    except Exception as exc:
        data["read_errors"]["settled_usage_sweep"] = type(exc).__name__
    observe_retention(args.state_directory, data)
    prior = {}
    previous = {}
    try:
        status = args.state_directory / "status.json"
        previous = json.loads(status.read_text()) if status.exists() else {}
        prior = previous.get("last_read", {})
        data["edge"] = edge_snapshot(Path("/home/ec2-user/gateway"), prior.get("edge") or {})
    except Exception as exc:
        data["read_errors"]["edge"] = type(exc).__name__
    try:
        data["worker"] = worker_snapshot()
    except Exception as exc:
        data["read_errors"]["worker"] = type(exc).__name__
    try:
        if db is not None:
            data["weights"] = validator_snapshot(env, db)
        else:
            data["read_errors"]["weights"] = "StoreUnavailable"
    except Exception as exc:
        data["read_errors"]["weights"] = type(exc).__name__
    observe_payments(env, db, args.state_directory, previous, data)
    try:
        days = daily_targets(env, db, data.get("weights", {}), previous.get("daily_targets"))
        if days is not None:
            data["daily_targets"] = days
    except Exception as exc:
        data["read_errors"]["daily_targets"] = type(exc).__name__
    try:
        data["utilization"] = utilization_snapshot(args.state_directory)
    except Exception as exc:
        data["read_errors"]["utilization"] = type(exc).__name__
    private_root = args.state_directory.parent / "pilot"
    # Leave time for billing reconciliation in the same three-minute systemd unit.
    window = min(95, 120 - int(time.monotonic() - started))
    if args.published_exports or (db is not None and window > 0 and (private_root / "paid" / "batch.json").is_file()):
        try:
            if args.published_exports:
                data["exports"] = published_exports(args.state_directory)
            else:
                data["exports"] = export_window(args.state_directory, db, env, prior.get("exports"), window, 50)
        except Exception as exc:
            data["read_errors"]["exports"] = type(exc).__name__
            detail = safe_store_error_metadata(getattr(exc, "store_error", None))
            if detail:
                data["export_store_error"] = detail
                print(json.dumps({"collection_export_read_error": detail}), flush=True)
    try:
        # Export a finished, labelled research job to the research training datasets, last and
        # within the time this three-minute unit has left, so it never delays the steps above.
        if db is None:
            data["read_errors"]["research_exports"] = "StoreUnavailable"
        else:
            from scripts.collection_research_exports import tick as research_exports
            data["research_exports"] = research_exports(
                args.state_directory.parent, db, env, budget=min(60, 150 - int(time.monotonic() - started)))
    except Exception as exc:
        data["read_errors"]["research_exports"] = type(exc).__name__
    save(args.state_directory, data)
    # Archive or training publication retries must not skip billing reconciliation.
    advisory = {"settlement", "exports", "logging_enforcement", "utilization", "reserve", "funding", "dispatch",
                "panel_routes", "capacity", "runway", "daily_targets", "preview_idle",
                "retention", "snapshot_archives", "training_sources", "settled_usage_sweep", "research_exports"}
    if "settlement_first_epoch" in data and "settlement" in data:
        # Keep the collection alert visible without suppressing ExecStartPost billing.
        advisory.add("collection")
    return bool(data["read_errors"].keys() - advisory)


if __name__ == "__main__":
    raise SystemExit(main())
