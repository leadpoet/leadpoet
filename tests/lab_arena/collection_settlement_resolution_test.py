"""An inspected payment closes only when finalized validator vectors name earlier signed collection states."""

import json
from types import SimpleNamespace

import pytest

from lab_arena import collection_settlement as settlement, signing, weight_state
from lab_arena.collection_contributors import public_page, statement_payments
from leadpoet_canonical.arena_weights import COLLECTION_BASIS_SCHEMA, derive_arena_weights
from scripts.collection_participation_watch import VALIDATORS, notices

EPOCH = 63
BURN = VALIDATORS["primary"]
OLD, NEW, EXTRA = "5" + "M" * 47, "5" + "N" * 47, "5" + "P" * 47
KEYS = [BURN, OLD, NEW, EXTRA]
ENV = {"LAB_ARENA_SIGNING_KEY_ID": "fixture"}


@pytest.fixture
def chain(tmp_path, monkeypatch):
    signer = signing.LocalSigner.generate()
    genesis = settlement.chain.load_arena_cutover(ENV).network_genesis_hash.removeprefix("0x")
    valuation = {"block": 1000, "block_hash": "0x" + "a" * 64, "miner_alpha_rao": 10**10, "tao_rao_per_alpha": 10**9,
                 "tao_price_microusd": 100, "price_updated_at": 1, "observed_at": 1, "emission_microusd": 1000}

    def signed(epoch, quotes):
        basis = {"schema_version": COLLECTION_BASIS_SCHEMA, "source_epoch": epoch - 1, "job_count": len(quotes),
                 "job_set_sha256": str(epoch % 10) * 64, "quotes_microusd": quotes, "valuation": valuation}
        state = weight_state.build_accepted_weight_state(
            signer, network="finney", netuid=71, genesis_hash=genesis, epoch=epoch, valid_from_block=1000,
            valid_until_block=1359, reward_basis=basis, burn_hotkey=BURN, issued_at="2026-11-25T00:00:00Z",
            slot_eligibility=None)
        return {"state_hash": state["state_hash"], "state_doc": state}

    rows = {60: signed(60, {OLD: 450}), 61: signed(61, {OLD: 100}), 62: signed(62, {OLD: 300}), 63: signed(63, {OLD: 200, NEW: 150})}
    vector = {e: list(zip(*(derive_arena_weights(r["state_doc"], KEYS)[k] for k in ("sparse_uids", "sparse_weights_u16"))))
              for e, r in rows.items()}
    held = {name: 62 for name in VALIDATORS}  # Every validator still holds the earlier signed vector.
    calls = []

    def registry(rpc, number, block_hash):
        calls.append(number)
        if held.get("offline"):
            held.pop("offline")
            raise ConnectionError("archive")
        return list(KEYS)

    def stored(rpc, block_hash, hotkeys, validators):
        return {name: held[name] if isinstance(held[name], list) else vector[held[name]] for name in validators}

    monkeypatch.setattr(settlement, "ArenaStore", lambda db: SimpleNamespace(get_weight_state=lambda n, u, e: rows.get(e)))
    monkeypatch.setattr(settlement.signing, "KmsSigner", lambda *a, **kw: signer)
    monkeypatch.setattr(settlement, "HttpsJsonRpcTransport", lambda *a, **kw: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(settlement.distributions, "registry_at", registry)
    monkeypatch.setattr(settlement.distributions, "stored_vectors", stored)

    receipt = {"schema": "leadpoet.collection.revealed_payment.v1", "result": "inspect", "quote_epoch": EPOCH,
               "distribution_epoch": EPOCH + 1, "state_hash": rows[63]["state_hash"], "burn_hotkey": BURN,
               "quotes_microusd": {OLD: 200, NEW: 150}, "ambiguous_recipient_uids": [], "other_mechanism_miner_rao": {},
               "amounts": {OLD: {"quoted_microusd": 200, "actual_rao": 300, "actual_microusd_at_signed_price": 30},
                           NEW: {"quoted_microusd": 150, "actual_rao": 0, "actual_microusd_at_signed_price": 0}},
               "miner_emissions_rao": {BURN: 700, OLD: 300}, "total_miner_rao": 1000, "boundary": 9639756,
               "parent_hash": "0x" + "1" * 64, "block_hash": "0x" + "2" * 64, "event_index": 158,
               "closed_at": "2026-12-03T06:59:12Z", "validators": {}}
    (tmp_path / "settlements").mkdir()

    def write(**changes):
        path = tmp_path / "settlements" / f"{EPOCH}.json"
        path.write_text(json.dumps({**receipt, **changes}, sort_keys=True))
        path.chmod(0o600)
        return path.read_bytes()

    def status(progress):
        path = tmp_path / "status.json"
        path.write_text(json.dumps({"settlement": progress}))
        path.chmod(0o600)

    def tick(previous):
        return settlement.observe(ENV, None, tmp_path, previous, EPOCH + 2, EPOCH, VALIDATORS)

    def foreign(epoch):
        other = signing.LocalSigner.generate()
        state = weight_state.build_accepted_weight_state(
            other, network="finney", netuid=71, genesis_hash=genesis, epoch=epoch, valid_from_block=1000,
            valid_until_block=1359, reward_basis=rows[epoch]["state_doc"]["reward_basis"], burn_hotkey=BURN,
            issued_at="2026-11-25T00:00:00Z", slot_eligibility=None)
        return {"state_hash": state["state_hash"], "state_doc": state}

    return SimpleNamespace(rows=rows, held=held, calls=calls, write=write, tick=tick, status=status, foreign=foreign,
                           progress={"through": EPOCH + 1, "inspection_epochs": [EPOCH]},
                           resolution=tmp_path / "settlement-resolutions" / f"{EPOCH}.json", watch=tmp_path)


def payment(c, hotkey, quote):
    target = {"epoch": EPOCH, "state_hash": c.rows[63]["state_hash"], "quote_microusd": quote}
    return statement_payments([target], hotkey, c.watch)[0]["payment"]


def public(c):
    return public_page([dict(hotkey=OLD, joined_at=None, last_funded_at=None, funded_runs=1,
                             epochs={str(EPOCH): 200})], c.watch)["miners"][0]


def test_stale_signed_weights_settle_the_epoch_without_rewriting_its_receipt(chain):
    original = chain.write()
    chain.status(chain.progress)
    assert payment(chain, OLD, 200)["status"] == "under_review"
    assert notices({"settlement": chain.progress})["unreconciled paid collection distribution"]

    state = chain.tick(chain.progress)
    assert state["resolved_inspection_epochs"] == [EPOCH] and state["inspection_epochs"] == [EPOCH]
    assert (chain.watch / "settlements" / f"{EPOCH}.json").read_bytes() == original
    resolution = json.loads(chain.resolution.read_text())
    assert resolution["applied_weight_states"] == {"62": chain.rows[62]["state_hash"]}
    assert resolution["validators"]["boundary"] == {name: 62 for name in VALIDATORS}

    chain.status(state)
    old = payment(chain, OLD, 200)
    assert (old["status"], old["paid_alpha_rao"], old["marked_microusd_at_signed_price"]) == ("confirmed", "300", 30)
    assert old["applied_weight_epochs"] == [62] and old["block"] == 9639756 and old["event_index"] == 158
    assert (payment(chain, NEW, 150)["status"], payment(chain, NEW, 150)["paid_alpha_rao"]) == ("confirmed", "0")
    assert payment(chain, OLD, 199) == {"status": "unavailable"}
    assert (public(chain)["payout_status"], public(chain)["paid_alpha_rao"]) == ("confirmed", "300")
    assert "payout_reason" not in public(chain)
    signals = notices({"settlement": {**state, "last_paid": {"quote_epoch": EPOCH, "result": "inspect"}}})
    assert "unreconciled paid collection distribution" not in signals
    assert "collection quote epochs under review" not in signals

    reads = len(chain.calls)
    assert chain.tick(state) == state and len(chain.calls) == reads
    # A lost cursor recomputes the same bytes and keeps the published file.
    assert chain.tick(chain.progress)["resolved_inspection_epochs"] == [EPOCH]


def test_partial_lag_records_every_applied_state(chain):
    chain.write(miner_emissions_rao={BURN: 640, OLD: 210, NEW: 150},
                amounts={OLD: {"quoted_microusd": 200, "actual_rao": 210}, NEW: {"quoted_microusd": 150, "actual_rao": 150}})
    chain.held.update(primary=63, rizzo=63)
    state = chain.tick(chain.progress)
    resolution = json.loads(chain.resolution.read_text())
    assert state["resolved_inspection_epochs"] == [EPOCH]
    assert sorted(resolution["applied_weight_states"]) == ["62", "63"]
    assert resolution["validators"]["parent"] == {"primary": 63, "rizzo": 63, "yuma": 62}


@pytest.mark.parametrize("fault", ["unknown_vector", "unexplained_recipient", "other_mechanism", "ambiguous_uid",
                                   "state_outside_window"])
def test_unidentified_payments_stay_under_review(chain, fault):
    changes = {}
    if fault == "unknown_vector":
        chain.held["yuma"] = [(1, 65535)]
    if fault == "unexplained_recipient":
        changes = {"miner_emissions_rao": {BURN: 690, OLD: 300, EXTRA: 10}}
    if fault == "other_mechanism":
        changes = {"other_mechanism_miner_rao": {"1": 5}}
    if fault == "ambiguous_uid":
        changes = {"ambiguous_recipient_uids": [{"uid": 3, "rao": 1}]}
    if fault == "state_outside_window":
        chain.rows.pop(62)
    chain.write(**changes)
    state = chain.tick(chain.progress)
    assert state["unmatched_inspection_epochs"] == [EPOCH] and "resolved_inspection_epochs" not in state
    assert not chain.resolution.exists()
    chain.status(state)
    assert payment(chain, OLD, 200)["status"] == "under_review"
    assert notices({"settlement": state})["collection quote epochs under review"] == 1
    reads = len(chain.calls)
    assert chain.tick(state) == state and len(chain.calls) == reads


def test_archive_failure_retries_without_publishing(chain):
    chain.write()
    chain.held["offline"] = True
    state = chain.tick(chain.progress)
    assert state["resolution_error"] == {"epoch": EPOCH, "error": "ConnectionError"}
    assert not chain.resolution.exists() and "unmatched_inspection_epochs" not in state
    state = chain.tick(state)
    assert state["resolved_inspection_epochs"] == [EPOCH] and "resolution_error" not in state


def test_statement_ignores_a_resolution_for_other_receipt_bytes(chain):
    chain.write()
    chain.status(chain.tick(chain.progress))
    chain.write(closed_at="2026-12-03T07:00:00Z")
    settlement_reader = __import__("lab_arena.collection_contributors", fromlist=["_payment_receipt"])
    settlement_reader._payment_receipt.cache_clear()
    assert payment(chain, OLD, 200)["status"] == "under_review"
    assert public(chain)["payout_reason"] == "settlement_under_review"


def test_unverifiable_earlier_state_is_ignored_but_the_quote_state_is_required(chain):
    chain.write()
    chain.rows[61] = chain.foreign(61)  # Legacy or rotated-key state in the lookback window.
    assert chain.tick(chain.progress)["resolved_inspection_epochs"] == [EPOCH]
    chain.held.update(primary=61, rizzo=61, yuma=61)
    chain.resolution.unlink()
    assert chain.tick(chain.progress)["unmatched_inspection_epochs"] == [EPOCH]
    chain.rows[63] = chain.foreign(63)
    state = chain.tick(chain.progress)
    assert state["resolution_error"] == {"epoch": EPOCH, "error": "ArenaWeightError"}


def test_lost_cursor_recognizes_the_published_file_without_archive_reads(chain):
    chain.write()
    chain.tick(chain.progress)
    reads = len(chain.calls)
    chain.held["offline"] = True
    assert chain.tick(chain.progress)["resolved_inspection_epochs"] == [EPOCH] and len(chain.calls) == reads


def test_a_tick_that_runs_a_repair_proof_defers_resolution(chain, monkeypatch):
    chain.write()
    distributions = chain.watch / "distributions"
    distributions.mkdir()
    (distributions / "60.json").write_text(json.dumps({"epoch": 60, "job_count": 1, "boundary": 21600}))
    monkeypatch.setattr(settlement, "verify_closed_payment", lambda *a: (_ for _ in ()).throw(ConnectionError()))
    state = chain.tick({**chain.progress, "repair_epochs": [60]})
    assert state["repair_error"]["epoch"] == 60 and "resolved_inspection_epochs" not in state and not chain.calls
    (distributions / "60.json").unlink()  # A missing source fails locally and leaves room for resolution.
    assert chain.tick(state)["resolved_inspection_epochs"] == [EPOCH]


def test_three_epoch_stale_row_recovers_a_previously_unmatched_public_payment(chain):
    from hashlib import sha256

    original = chain.write()
    last = {"quote_epoch": EPOCH, "distribution_epoch": EPOCH + 1, "result": "inspect",
            "receipt_sha256": sha256(original).hexdigest()}
    prior = {**chain.progress, "unmatched_inspection_epochs": [EPOCH], "last_paid": last}
    chain.held.update(primary=EPOCH, rizzo=EPOCH, yuma=EPOCH - 3)
    chain.status(prior)
    assert public_page([], chain.watch)["latest_payout"]["status"] == "unavailable"
    state = chain.tick(prior)
    chain.status(state)
    assert payment(chain, OLD, 200)["applied_weight_epochs"] == [EPOCH - 3, EPOCH]
    assert (chain.watch / "settlements" / f"{EPOCH}.json").read_bytes() == original
    assert public_page([], chain.watch)["latest_payout"] == {
        "status": "confirmed", "epoch": EPOCH + 1, "closed_at": "2026-12-03T06:59:12Z",
        "shares": {OLD: 30.0, NEW: 0.0},
    }
    chain.status({**state, "last_paid": {**last, "receipt_sha256": "0" * 64}})
    assert public_page([], chain.watch)["latest_payout"]["status"] == "unavailable"
    reads = len(chain.calls)
    assert chain.tick(state) == state and len(chain.calls) == reads
