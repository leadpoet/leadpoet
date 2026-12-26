from types import SimpleNamespace

import pytest

from lab_arena import collection_settlement as settlement


def test_calculate_realized_amount_separately_from_the_fixed_quote():
    observed = settlement.measured_amounts(
        {"miner": 32170},
        {"burn": 65535, "miner": 33, "second": 2},
        {"miner": 61357185},
        147600823680,
        {"tao_rao_per_alpha": 2500000, "tao_price_microusd": 172850000},
    )
    assert observed["miner"] == {
        "quoted_microusd": 32170,
        "actual_rao": 61357185,
        "actual_microusd_at_signed_price": 26513,
        "reference_target_rao": 147600823680 * 33 // 65570,
    }


def test_wait_for_the_successor_and_retry_failed_reads_without_moving_the_cursor(
    tmp_path, monkeypatch
):
    import json

    folder = tmp_path / "distributions"
    folder.mkdir()
    for epoch, count in [(11, 1), (12, 0), (13, 0)]:
        (folder / f"{epoch}.json").write_text(
            json.dumps({"epoch": epoch, "job_count": count, "boundary": epoch * 360})
        )

    def unavailable(*args):
        raise ConnectionError("archive unavailable")

    monkeypatch.setattr(settlement, "verify_closed_payment", unavailable)
    prior = settlement.observe({}, None, tmp_path, {}, 11, 11, {"primary": "a"})
    assert prior["through"] == 10
    with pytest.raises(ConnectionError):
        settlement.observe({}, None, tmp_path, prior, 12, 11, {"primary": "a"})
    assert not (tmp_path / "settlements/11.json").exists()
    receipt = {
        "quotes_microusd": {"miner": 50},
        "amounts": {"miner": {"actual_rao": 4, "reference_target_rao": 5}},
        "quote_epoch": 11,
        "distribution_epoch": 12,
        "result": "collection_recipients_observed",
    }
    monkeypatch.setattr(settlement, "verify_closed_payment", lambda *args: receipt)
    done = settlement.observe({}, None, tmp_path, prior, 13, 11, {"primary": "a"})
    assert (
        done["through"] == 11
        and json.loads((tmp_path / "settlements/11.json").read_text()) == receipt
    )
    monkeypatch.setattr(settlement.signing, "KmsSigner", lambda *a, **kw: object())
    monkeypatch.setattr(settlement, "_verify_empty_quote", lambda *args: True)
    done = settlement.observe({"LAB_ARENA_SIGNING_KEY_ID":"fixture"}, None, tmp_path, done, 13, 11, {"primary": "a"})
    assert done["through"] == 12 and done["last_paid"]["quote_epoch"] == 11


@pytest.fixture
def payout(monkeypatch):
    validators = {"primary": "a", "rizzo": "b", "yuma": "c"}
    keys = ["a", "b", "c", "miner"]
    weights = {"a": 65535, "miner": 33}
    state_hash = "source"
    quoted = dict(
        epoch=11,
        boundary=300,
        parent_hash="p299",
        block_hash="b300",
        state_hash=state_hash,
        job_count=1,
        job_set_sha256="set",
        expected_weights_u16=weights,
        quotes_microusd={"miner": 32170},
        result="inspect",
    )
    paid = dict(
        epoch=12,
        boundary=660,
        parent_hash="p659",
        block_hash="b660",
        state_hash="later",
        job_count=0,
        job_set_sha256="empty",
        quotes_microusd={},
        total_miner_rao=10000,
        miner_emissions_rao={"miner": 4, "a": 9996},
        ambiguous_recipient_uids=[],
        other_mechanism_miner_rao={},
        result="inspect",
    )
    signed = {
        "state_hash": state_hash,
        "reward_basis": {
            "valuation": {"tao_rao_per_alpha": 10**9, "tao_price_microusd": 100}
        },
    }
    matches = dict.fromkeys(validators, "matches")
    reveals = {
        k: {"commit_block": 200, "reveal_block": 350, "transition_hash": "proof"}
        for k in validators
    }
    db = SimpleNamespace(get_weight_state=lambda *args: {"state_doc": signed})
    monkeypatch.setattr(settlement, "ArenaStore", lambda _: db)
    monkeypatch.setattr(
        settlement.distributions,
        "receipt_at",
        lambda *args: {11: quoted, 12: paid}[args[-2]],
    )
    monkeypatch.setattr(
        settlement.distributions, "registry_at", lambda *args: list(keys)
    )
    monkeypatch.setattr(settlement, "compare_weights_hash", lambda *args: "expected")
    monkeypatch.setattr(
        settlement.distributions, "validator_vectors", lambda *args: dict(matches)
    )
    monkeypatch.setattr(settlement, "match_reveals", lambda *args: dict(reveals))
    return (
        lambda: settlement.payment_receipt(
            None, None, db, None, None, 11, 300, 660, validators
        ),
        paid,
        matches,
        reveals,
    )


def test_shared_hotkey_does_not_attribute_combined_alpha_to_lab(payout):
    check, _, _, _ = payout
    source = settlement.ArenaStore(None).get_weight_state("finney", 71, 11)["state_doc"]
    source["tool_market"] = {"allocations_microusd": {"miner": 250}}
    receipt = check()
    assert receipt["result"] == "collection_recipients_observed"
    assert receipt["miner_emissions_rao"]["miner"] == 4
    assert receipt["amounts"]["miner"]["actual_rao"] is None
    assert receipt["amounts"]["miner"]["actual_microusd_at_signed_price"] is None


def test_proves_delayed_payment_without_changing_the_original_receipts(payout):
    check, paid, _, _ = payout
    result = check()
    assert result["result"] == "collection_recipients_observed"
    assert (result["quote_epoch"], result["distribution_epoch"]) == (11, 12)
    assert (
        result["state_hash"] == "source"
        and result["distribution_state_hash"] == "later"
    )
    assert result["quotes_microusd"] == {"miner": 32170} and result["job_count"] == 1
    assert result["amounts"]["miner"]["actual_rao"] == 4 and paid["result"] == "inspect"


@pytest.mark.parametrize(
    "fault",
    [
        "wrong_weight",
        "missing_reveal",
        "uid_reuse",
        "other_mechanism",
        "unexpected_recipient",
    ],
)
def test_unattributed_or_unproven_transfers_require_inspection(payout, fault):
    check, paid, matches, reveals = payout
    if fault == "wrong_weight":
        matches["rizzo"] = "differs"
    if fault == "missing_reveal":
        reveals.pop("yuma")
    if fault == "uid_reuse":
        paid["ambiguous_recipient_uids"] = [1]
    if fault == "other_mechanism":
        paid["other_mechanism_miner_rao"] = {"1": 1}
    if fault == "unexpected_recipient":
        paid["miner_emissions_rao"]["other"] = 1
    assert check()["result"] == "inspect"


def test_reveals_belong_to_the_quote_period_and_precede_distribution(monkeypatch):
    from leadpoet_canonical.chain_source_v2 import ss58_encode_account_id

    accounts = {
        k: bytes([i]) * 32 for i, k in enumerate(("primary", "rizzo", "yuma"), 1)
    }
    validators = {name: ss58_encode_account_id(key) for name, key in accounts.items()}
    records = [
        {
            "hotkey_public_key": k.hex(),
            "submitted_at": 122,
            "reveal_round": 481,
            "commitment_hex": "ab",
        }
        for k in accounts.values()
    ]
    monkeypatch.setattr(
        settlement, "decode_timelocked_weight_commits", lambda _: records
    )
    monkeypatch.setattr(
        settlement.distributions, "registry_at", lambda *args: ["burn", "miner"]
    )
    monkeypatch.setattr(
        settlement, "timelocked_weight_commits_storage_key", lambda **kw: "queue"
    )
    cutover = SimpleNamespace(subnet_epoch_index=lambda e: 7, to_dict=lambda: {})
    at = {"transition": 301}

    def prove(**kw):
        assert (
            kw["netuid"] == 71
            and kw["reveal_deadline_block"] == 659
            and kw["inclusion_block"] == 122
        )
        assert kw["subnet_epoch_index"] == 7 and kw["expected_weights"] == [
            (0, 65535),
            (1, 10),
        ]
        assert kw["expected_recipient_uid_hotkeys"] == [
            {"hotkey": "burn", "uid": 0},
            {"hotkey": "miner", "uid": 1},
        ]
        return dict(
            reveal_block=at["transition"], reveal_block_hash="a", transition_hash="w"
        )

    monkeypatch.setattr(
        settlement,
        "HostValidatorChainSource",
        lambda **kw: SimpleNamespace(prove_timelocked_reveal_transition=prove),
    )
    rpc = SimpleNamespace(call=lambda **kw: "queue")

    def replay():
        return settlement.match_reveals(
            rpc,
            cutover,
            {"genesis_hash": "g", "valid_from_block": 100},
            {
                "epoch": 11,
                "boundary": 300,
                "parent_hash": "p",
                "expected_weights_u16": {"miner": 10, "burn": 65535},
            },
            {"boundary": 660},
            validators,
        )

    assert set(replay()) == set(validators)
    at["transition"] = 660
    assert not replay()
    at["transition"] = 299
    assert not replay()
    at["transition"] = 302
    records.append(dict(records[0]))
    records[1]["submitted_at"] = 50
    assert set(replay()) == {"yuma"}


def test_optional_archive_failure_keeps_existing_billing_post_step_enabled(
    tmp_path, monkeypatch
):
    import sys
    from lab_arena import store
    from scripts import collection_participation_watch as watch

    monkeypatch.setattr(
        sys,
        "argv",
        ["watch", "--environment-file", "unused", "--state-directory", str(tmp_path)],
    )
    monkeypatch.setattr(
        watch,
        "_read_scoped_environment",
        lambda _: {"LAB_ARENA_SUPABASE_URL": "unused", "LAB_ARENA_SERVICE_KEY": "test"},
    )
    responses = {
        "collection_participation_v1": {"first_epoch": 11},
        "collection_logging_enforcement_status_v1": {
            "enforcing": False, "enforce_from": "2026-12-03T20:00:00+00:00",
            "open_hotkeys": 0, "forfeited_jobs": 0, "forfeited_microusd": 0, "early_forfeits": 0,
        },
        "collection_auto_refill_runway_v1": {"windows": 1, "draws": 2, "ready": 3, "starts_30m": 4},
        "collection_funding_concentration_v1": {
            "starts_24h": 0, "unattributed_24h": 0, "accounts_24h": 0, "top_starts_24h": 0,
            "backup_accounts": 0, "backup_verified_minutes": None, "backup_room_microusd": None,
        },
        "collection_routable_packs_v1": [],
        "collection_capacity_v1": {"starts_5m": 1, "lanes": 4, "as_of": "2026-12-15T00:00:00Z",
                                   "fundable": True, "inventory": [], "hour": [], "held_failures": []},
        "collection_credit_settled_usage_sweep_v1": {"jobs": 0, "credited_calls": 0},
        "collection_research_export_jobs_v1": [],
    }
    monkeypatch.setattr(
        store, "PostgrestTransport",
        lambda *a, **kw: SimpleNamespace(rpc=lambda name, params: responses[name]),
    )
    monkeypatch.setattr(watch, "edge_snapshot", lambda *a: {})
    monkeypatch.setattr(watch, "worker_snapshot", lambda: {})
    monkeypatch.setattr(watch, "validator_snapshot", lambda *a: {})
    monkeypatch.setattr(
        watch.collection_distributions, "observe", lambda *a: {"epoch": 12}
    )

    def offline(*args):
        raise ConnectionError("offline")

    monkeypatch.setattr(settlement, "observe", offline)
    observed = {}
    monkeypatch.setattr(watch, "save", lambda folder, data: observed.update(data))
    assert not watch.main()
    assert observed["read_errors"] == {}
    assert observed["research_exports"]["listed"] == 0  # Nothing to export opens no object store.
    assert observed["settlement"] == {}
    (tmp_path / "status.json").write_text('{"last_read":{"distribution":{"epoch":12}}}')
    assert not watch.main()
    assert observed["read_errors"] == {"settlement": "ConnectionError"}
    assert observed["distribution"] == {"epoch": 12}
    del responses["collection_logging_enforcement_status_v1"]
    assert not watch.main()
    # A missing or failed runway read is advisory, like the logging status read.
    del responses["collection_capacity_v1"]
    assert not watch.main()
    assert observed["read_errors"]["capacity"] == "KeyError"
    del responses["collection_routable_packs_v1"]
    assert not watch.main()
    assert observed["read_errors"]["dispatch"] == "KeyError"
    assert observed["reserve"]["unissued"] == 3
    del responses["collection_auto_refill_runway_v1"]
    assert not watch.main()
    assert observed["read_errors"]["reserve"] == "KeyError"
    assert observed["funding"]["starts_24h"] == 0
    del responses["collection_funding_concentration_v1"]
    assert not watch.main()
    assert observed["read_errors"]["funding"] == "KeyError"
    assert "logging_enforcement" in observed["read_errors"]

    # Keep the unit's post-start billing sweep on a partial, verifiable read.
    del responses["collection_participation_v1"]
    responses["collection_reward_schedule_v1"] = {"first_epoch": 11}
    monkeypatch.setattr(settlement, "observe", lambda *args: {"through": 11})
    assert not watch.main()
    assert observed["read_errors"]["collection"] == "KeyError"
    assert observed["settlement"]["through"] == 11
    del responses["collection_reward_schedule_v1"]
    assert watch.main()
    assert observed["read_errors"]["settlement"] == "KeyError"


def test_preupgrade_inspection_receipts_remain_visible_after_later_success_without_rewriting(tmp_path):
    import json
    from scripts.collection_participation_watch import notices
    directory=tmp_path/"settlements"
    directory.mkdir()
    for epoch,result in ((63,"inspect"),(64,"inspect"),(65,"collection_recipients_observed")):
        path=directory/f"{epoch}.json"
        path.write_text(json.dumps({"schema":"leadpoet.collection.revealed_payment.v1","quote_epoch":epoch,
                                   "distribution_epoch":epoch+1,"result":result}))
        path.chmod(0o600)
    original={p.name:p.read_bytes() for p in directory.iterdir()}
    prior={"through":65,"last_paid":{"quote_epoch":65,"distribution_epoch":66,"result":"collection_recipients_observed"}}
    state=settlement.observe({},None,tmp_path,prior,66,63,{})
    assert state["through"]==65 and state["last_paid"]==prior["last_paid"]
    assert state["inspection_epochs"]==[63,64]
    assert notices({"settlement":state})["unreconciled paid collection distribution"]
    assert settlement.observe({},None,tmp_path,state,66,63,{})==state
    assert {p.name:p.read_bytes() for p in directory.iterdir()}==original


def test_cached_zero_needs_signed_originals_and_funded_cases_use_normal_full_proof(tmp_path, monkeypatch):
    from hashlib import sha256
    import json
    from lab_arena import signing, weight_state
    from scripts.collection_participation_watch import VALIDATORS
    from leadpoet_canonical.arena_weights import COLLECTION_BASIS_SCHEMA

    signer = signing.LocalSigner.generate()
    env = {"LAB_ARENA_SIGNING_KEY_ID":"fixture"}
    genesis = settlement.chain.load_arena_cutover(env).network_genesis_hash.removeprefix("0x")
    epoch = 26763
    burn, miner, _ = VALIDATORS.values()
    empty = {"schema_version":COLLECTION_BASIS_SCHEMA,"source_epoch":epoch-1,"job_count":0,
             "job_set_sha256":sha256(b"").hexdigest(),"quotes_microusd":{}}
    quote = dict(empty, job_count=1690,job_set_sha256="2"*64, quotes_microusd={miner:123})
    valuation = {"block":1000, "block_hash":"0x"+"a"*64,"miner_alpha_rao":10**9,"tao_rao_per_alpha":10**9,
                 "tao_price_microusd":100,"price_updated_at":1,"observed_at":1,"emission_microusd":100}
    def signed(basis, *, other_epoch=epoch):
        state = weight_state.build_accepted_weight_state(
            signer, network="finney", netuid=71, genesis_hash=genesis, epoch=other_epoch, valid_from_block=1000,
            valid_until_block=1359, reward_basis={**basis,"valuation":valuation if basis["job_count"] else None},
            burn_hotkey=burn, issued_at="2026-11-25T00:00:00Z", slot_eligibility=None)
        return {"state_hash":state["state_hash"],"state_doc":state}
    current = {"state":signed(quote), "ledger":quote}
    monkeypatch.setattr(settlement, "ArenaStore", lambda db: SimpleNamespace(get_weight_state=lambda *a:current["state"]))
    monkeypatch.setattr(settlement.signing,"KmsSigner",lambda *a,**kw:signer)
    db=SimpleNamespace(rpc=lambda name,args:current["ledger"])
    directory=tmp_path/"distributions"
    directory.mkdir()
    cached={"state_hash":current["state"]["state_hash"],"boundary":9639396,"epoch":epoch,"job_count":0}
    def write_cached(): (directory/f"{epoch}.json").write_text(json.dumps(cached))
    write_cached()
    (directory/f"{epoch+1}.json").write_text(json.dumps({"epoch":epoch+1,"boundary":9639756}))
    calls=[]
    def verify(*args):
        calls.append(args[2]["epoch"])
        return {"schema":"leadpoet.collection.revealed_payment.v1", "result":"inspect", "quote_epoch":epoch, "distribution_epoch":epoch+1,
                "quotes_microusd":{miner:123},"amounts":{miner:{"actual_rao":1,"reference_target_rao":2}}}
    monkeypatch.setattr(settlement,"verify_closed_payment",verify)
    prior={"through":epoch-1,"inspection_epochs":[]}
    def observe(): return settlement.observe(env,db,tmp_path,prior,epoch+1,epoch,VALIDATORS)
    current["ledger"]=empty
    with pytest.raises(ValueError,match="original jobs"):observe()
    assert prior=={"through":epoch-1,"inspection_epochs":[]} and calls==[]
    current["state"]=signed(empty)
    cached["state_hash"]=current["state"]["state_hash"];write_cached()
    assert observe()["through"]==epoch and calls==[] and not (tmp_path/"settlements").exists()
    current["state"]=signed(quote); current["ledger"]=quote
    cached["state_hash"]=current["state"]["state_hash"];write_cached()
    current["state"]["state_doc"]["reward_basis"]["job_count"]=0
    with pytest.raises(ValueError):observe()
    current["state"]=signed(quote)
    observed=observe()
    assert calls==[epoch] and observed["inspection_epochs"]==[epoch] and observed["last_paid"]["actual_rao"] is None


def test_old_gaps_rotate_behind_forward_work_and_only_one_paid_proof_runs_per_tick(tmp_path, monkeypatch):
    import json
    receipts = tmp_path / "settlements"
    receipts.mkdir()
    corrupt = receipts / "99.json"
    corrupt.write_text("unreadable")
    corrupt.chmod(0o600)
    distribution = tmp_path / "distributions"
    distribution.mkdir()
    # The source for 100 arrives late. 98 and 101 have genuine paid work.
    def source(epoch):
        (distribution/f"{epoch}.json").write_text(json.dumps({"epoch":epoch, "job_count":1, "boundary":epoch*360}))
    for epoch in (98,99,101,102): source(epoch)
    proofs = []
    def verify(env, db, quote, paid, validators):
        epoch = quote["epoch"]
        proofs.append(epoch)
        return {"schema":"leadpoet.collection.revealed_payment.v1", "result":"inspect" if epoch==98 else "collection_recipients_observed",
                "quote_epoch":epoch,"distribution_epoch":epoch+1, "quotes_microusd":{"miner":50},
                "amounts":{"miner":{"actual_rao":4,"reference_target_rao":5}}}
    monkeypatch.setattr(settlement, "verify_closed_payment", verify)
    def tick(previous): return settlement.observe({},None,tmp_path,previous,102,98,{})
    state=tick({"through":100})
    assert state["through"]==101 and state["last_paid"]["quote_epoch"]==101
    assert proofs==[101] and state["repair_epochs"]==[100,99,98]
    state=tick(state)
    assert state["repair_error"]=={"epoch":100,"error":"FileNotFoundError"} and state["repair_epochs"]==[99,98,100]
    state=tick(state)
    assert state["repair_error"]["epoch"]==99 and corrupt.read_text()=="unreadable"
    state=tick(state)
    assert proofs==[101,98] and state["repair_epochs"]==[100,99] and state["inspection_epochs"]==[98]
    assert state["last_paid"]["quote_epoch"]==101 and state["through"]==101
    source(100)
    state=tick(state)
    assert proofs==[101,98,100] and state["repair_epochs"]==[99]
    assert state["last_paid"]["quote_epoch"]==101 and state["through"]==101


def test_upgrade_scans_existing_history_in_bounded_batches(tmp_path):
    progress = {"through":100}
    settlement._audit_history(tmp_path, progress, 1, 100)
    assert progress["repair_epochs"]==list(range(100,84,-1)) and progress["inspection_backfill_next"]==84
    settlement._audit_history(tmp_path, progress, 1, 100)
    assert progress["repair_epochs"]==list(range(100,68,-1)) and progress["inspection_backfill_next"]==68
