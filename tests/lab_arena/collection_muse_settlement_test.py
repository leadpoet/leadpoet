"""Offline Q+2 path with signed Q, mocked archive and no active follow-on award."""

from hashlib import sha256
import json
from types import SimpleNamespace

import pytest

from lab_arena import collection_settlement as settlement, weight_state
from leadpoet_canonical import arena_weights as weights, muse_rewards as muse
from scripts.collection_participation_watch import VALIDATORS, notices
from tests.lab_arena.collection_rewards_test import (
    BURN,
    EPOCH,
    MINER,
    SECOND,
    SIGNER,
    SCOPE,
    state,
    valuation,
)
from tests.test_muse_rewards import KEYS, OTHER, OWNER, WINNER, award, graph, market, reviewer  # noqa: F401


@pytest.fixture
def scenario(monkeypatch, reviewer):  # noqa: F811
    def make(*, mixed=False, supplier=False, ordinary=False):
        quotes = {MINER: 125_000} if mixed or ordinary else {}
        tools = market() if mixed or supplier else None
        basis = state(quotes)["reward_basis"]
        if not quotes:
            basis["job_set_sha256"] = sha256(b"").hexdigest()
            if tools:
                tools["valuation"] = valuation(50)
        grant = None
        if not (ordinary or supplier):
            grant = award(reviewer, quotes, tools, basis_sha256=muse.basis_hash(basis, BURN, tools))
        doc = weight_state.build_accepted_weight_state(
            SIGNER,
            **SCOPE,
            netuid=71,
            network="finney",
            burn_hotkey=BURN,
            reward_basis=basis,
            issued_at="2026-11-23T00:01:00Z",
            tool_market=tools,
            muse_award=grant,
        )
        vector = weights.derive_arena_weights(doc, KEYS)
        target = {KEYS[i]: v for i, v in zip(vector["sparse_uids"], vector["sparse_weights_u16"])}
        quoted = dict(
            epoch=EPOCH,
            state_hash=doc["state_hash"],
            job_count=len(quotes),
            boundary=410,
            job_set_sha256=basis["job_set_sha256"],
            parent_hash="p409",
            block_hash="h410",
            expected_weights_u16=target,
            quotes_microusd=quotes,
        )
        if grant:
            quoted.update(muse_award_id=muse.award_id(grant), muse_quote_epoch=EPOCH)
        paid = dict(
            epoch=EPOCH + 1,
            state_hash="next",
            boundary=770,
            parent_hash="p769",
            block_hash="h770",
            total_miner_rao=sum(target.values()),
            miner_emissions_rao=dict(target),
            ambiguous_recipient_uids=[],
            other_mechanism_miner_rao={},
            result="inspect",
        )
        sealed = {**basis}
        del sealed["valuation"]
        db = SimpleNamespace(
            get_weight_state=lambda *_: {"state_doc": doc, "state_hash": doc["state_hash"]},
            rpc=lambda *_: sealed,
        )
        monkeypatch.setattr(settlement, "ArenaStore", lambda _: db)
        monkeypatch.setattr(
            settlement.distributions, "receipt_at", lambda *args: quoted if args[-2] == EPOCH else paid
        )
        monkeypatch.setattr(settlement.distributions, "registry_at", lambda *args: list(KEYS))
        validators = dict.fromkeys(VALIDATORS, "matches")
        reveals = dict.fromkeys(VALIDATORS, {"reveal_block": 450})
        monkeypatch.setattr(settlement.distributions, "validator_vectors", lambda *args: dict(validators))
        monkeypatch.setattr(settlement, "match_reveals", lambda *args: dict(reveals))
        owners = [BURN, MINER, SECOND, OWNER]
        network = SimpleNamespace(
            metagraph_at=lambda h: graph(
                block_number=h,
                block_hash={409: "p409", 410: "h410", 769: "p769", 770: "h770"}.get(
                    h, valuation(50)["block_hash"]
                ),
                coldkeys=owners,
            )
        )
        run = lambda: settlement.payment_receipt(network, None, db, SIGNER, None, EPOCH, 410, 770, VALIDATORS)
        return SimpleNamespace(
            db=db,
            owners=owners,
            quote=quoted,
            paid=paid,
            run=run,
            validators=validators,
            reveals=reveals,
            grant=grant,
        )

    return make


@pytest.mark.parametrize("kind", ["muse", "supplier"])
def test_empty_quote_keeps_independent_payout(scenario, kind):
    sample = scenario(supplier=kind == "supplier")
    assert not settlement._verify_empty_quote({}, sample.db, sample.quote, SIGNER)
    result = sample.run()
    assert result["quotes_microusd"] == result["amounts"] == {}
    assert result["result"] == kind + "_recipients_observed"
    assert result["signed_valuation"] == valuation(50)


@pytest.mark.parametrize("ordinary", [True, False])
def test_never_attribute_the_following_award_to_q(scenario, ordinary):
    sample = scenario(ordinary=ordinary, mixed=not ordinary)
    sample.paid.update(muse_quote_epoch=EPOCH + 1, muse_award_id="wrong")
    receipt = sample.run()
    assert receipt["result"] == "collection_recipients_observed"
    assert set(receipt["amounts"]) == {MINER}
    if ordinary:
        assert "muse_quote_epoch" not in receipt and "muse_award_id" not in receipt
    else:
        assert receipt["muse_quote_epoch"] == EPOCH
        assert receipt["muse_award_id"] == muse.award_id(sample.grant)
        assert receipt["muse_payment"]["actual_rao"] == sample.paid["miner_emissions_rao"][WINNER]


@pytest.mark.parametrize("fault", ["ownership", "missing_reveal", "stale", "zero", "missing", "ambiguity"])
def test_no_confirmation_when_attribution_fails(scenario, fault):
    sample = scenario(mixed=True)
    if fault == "ownership":
        sample.owners[3] = OTHER
    elif fault == "missing_reveal":
        sample.reveals.pop("primary")
    elif fault == "stale":
        sample.validators["primary"] = "differs"
    elif fault == "zero":
        sample.paid["miner_emissions_rao"][WINNER] = 0
    elif fault == "missing":
        del sample.paid["miner_emissions_rao"][WINNER]
    else:
        sample.paid["ambiguous_recipient_uids"] = [3]
    receipt = sample.run()
    assert receipt["result"] == "inspect"
    assert receipt["muse_payment"]["actual_rao"] is None


def test_terminal_replay_preserves_last_collection_and_never_requires_another_award(
    scenario, monkeypatch, tmp_path
):
    sample = scenario()
    d = tmp_path / "distributions"
    d.mkdir()
    for doc in (sample.quote, sample.paid):
        (d / f'{doc["epoch"]}.json').write_text(json.dumps(doc))
    previous = {"through": EPOCH - 1, "last_paid": {"quote_epoch": EPOCH - 1}, "inspection_epochs": []}
    monkeypatch.setattr(settlement.signing, "KmsSigner", lambda *a, **kw: SIGNER)
    monkeypatch.setattr(settlement, "verify_closed_payment", lambda *args: sample.run())

    def tick(progress, closed):
        return settlement.observe(
            {"LAB_ARENA_SIGNING_KEY_ID": "fixture"},
            sample.db,
            tmp_path,
            progress,
            closed,
            EPOCH - 1,
            VALIDATORS,
        )

    assert tick(previous, EPOCH) == previous
    progress = tick(previous, EPOCH + 1)
    assert progress["last_paid"] == previous["last_paid"]
    marked = progress["last_muse"]
    assert marked["quote_epoch"] == EPOCH and marked["boundary"] == 770
    assert marked["actual_rao"] == sample.paid["miner_emissions_rao"][WINNER]
    assert tick(progress, EPOCH + 1) == progress
    assert tick(previous, EPOCH + 1) == progress
    signal = notices({"settlement": progress, "distribution": {"epoch": EPOCH + 1, "result": "inspect"}})
    assert signal["finalized Muse award observed (quote epoch)"] == EPOCH
    assert not signal.get("finalized collection recipients received miner emissions")
    assert not signal.get("closed miner distribution requires inspection")


def test_missing_or_mismatched_muse_evidence_is_not_replayed_as_a_payment(scenario):
    sample = scenario()
    sample.quote["muse_award_id"] = "0" * 64
    with pytest.raises(ValueError, match="Muse quote"):
        sample.run()


def test_watcher_tracks_a_short_muse_payment_separately_from_collection(scenario, tmp_path, monkeypatch):
    sample = scenario(mixed=True)
    paid = sample.paid["miner_emissions_rao"]
    paid[BURN] += paid[WINNER] - 123
    paid[WINNER] = 123
    d = tmp_path / "distributions"
    d.mkdir()
    for doc in (sample.quote, sample.paid):
        (d / f'{doc["epoch"]}.json').write_text(json.dumps(doc))
    monkeypatch.setattr(settlement, "verify_closed_payment", lambda *args: sample.run())
    prior = {"through": EPOCH - 1, "inspection_epochs": []}
    current = settlement.observe({}, sample.db, tmp_path, prior, EPOCH + 1, EPOCH, VALIDATORS)
    assert current["last_paid"]["actual_rao"] == paid[MINER]
    assert current["last_muse"]["actual_rao"] == 123
    signals = notices({"settlement": current})
    assert signals["last Muse quote below 95% of reference ALPHA (epoch)"] == EPOCH
    assert "last paid quote below 95% of reference ALPHA (epoch)" not in signals


def test_unverified_award_stays_pending_across_a_later_success():
    summary = dict(
        quote_epoch=EPOCH,
        distribution_epoch=EPOCH + 1,
        result="inspect",
        quoted_microusd=0,
        boundary=770,
        block_hash="h770",
        muse_award_id="a" * 64,
        receipt_sha256="b" * 64,
        muse_payment={"actual_rao": None, "reference_target_rao": None},
    )
    progress = {"inspection_epochs": []}
    settlement._record_payment(progress, summary)
    assert notices({"settlement": progress})["Muse award requires inspection (quote epoch)"] == EPOCH
    settlement._record_payment(
        progress,
        dict(
            summary,
            quote_epoch=EPOCH + 1,
            distribution_epoch=EPOCH + 2,
            result="muse_recipients_observed",
            muse_payment={"actual_rao": 123, "reference_target_rao": 123},
        ),
    )
    assert notices({"settlement": progress})["unreconciled Muse award epochs"] == 1


def test_supplier_only_review_is_not_a_collection_or_muse_failure():
    progress = {"inspection_epochs": []}
    payment = dict(
        result="inspect",
        quote_epoch=EPOCH,
        distribution_epoch=EPOCH + 1,
        quoted_microusd=0,
        supplier_only=True,
    )
    settlement._record_payment(progress, payment)
    assert progress["last_supplier"] == payment and progress["inspection_epochs"] == []
    signals = notices({"settlement": progress})
    assert signals["unreconciled supplier-only epochs"] == 1
    assert not signals.get("unreconciled paid collection distribution")


def test_signed_snapshot_reports_quoted_terms_before_settlement(scenario, monkeypatch):
    from lab_arena import store
    from scripts.collection_participation_watch import _signed_validator_snapshot

    sample = scenario(mixed=True)
    monkeypatch.setattr(store, "ArenaStore", lambda _: sample.db)
    sample.db.collection_reward_start_epoch = lambda: EPOCH - 1
    monkeypatch.setattr(settlement.signing, "KmsSigner", lambda *a, **kw: SIGNER)
    snap = SimpleNamespace(
        settlement_epoch_id=lambda _: EPOCH,
        current_block=105,
        last_epoch_block=50,
        block_hash="h105",
        network_genesis_hash=SCOPE["genesis_hash"],
    )
    report = _signed_validator_snapshot({"LAB_ARENA_SIGNING_KEY_ID": "fixture"}, sample.db, None, None, snap)
    assert report["muse_award_id"] == muse.award_id(sample.grant)
    assert report["muse_due_epoch"] == EPOCH + 2
    assert report["muse_target_microusd"] == sample.grant["amount_microusd"]
    assert report["muse_ppb"] == 500_000_000
    assert report["champion_ppb"] == 0
    assert report["collection_ppb"] == 125_000_000
    assert "actual_rao" not in report
