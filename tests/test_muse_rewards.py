"""Local keys only. No live approval, key or model is supplied by this test."""
import base64
import json
from types import SimpleNamespace as NS

import pytest
from bittensor_wallet import Keypair

from lab_arena import signing, weight_state
from leadpoet_canonical import arena_weights as aw, muse_rewards as muse
from tests.lab_arena.collection_rewards_test import BURN, EPOCH, GENESIS, MINER, SECOND, SIGNER, SCOPE, state, valuation


def build(award, quotes=None, market=None, signer=SIGNER, **changes):
    prior = state(quotes or {})
    fields = dict(SCOPE, netuid=71, network="finney", burn_hotkey=BURN, reward_basis=prior["reward_basis"],
                  issued_at=prior["issued_at"], tool_market=market, muse_award=award)
    return weight_state.build_accepted_weight_state(signer, **dict(fields, **changes))


def test_empty_award_cannot_be_downgraded_or_signed():
    with pytest.raises(aw.ArenaWeightError):
        build({})

WINNER, OWNER, OTHER = [Keypair.create_from_uri("//Muse" + name).ss58_address
                        for name in ("Winner", "Owner", "Other")]
KEYS = [BURN, MINER, SECOND, WINNER]


@pytest.fixture
def reviewer(monkeypatch):
    key = signing.LocalSigner.generate()
    monkeypatch.setattr(muse, "REVIEWER_PUBLIC_KEY_DER", key.public_key_der)
    receipt = award(key)
    monkeypatch.setattr(muse, "REVIEWED_RESULTS", (
        dict(first_epoch=EPOCH, end_epoch=EPOCH+140, release_sha256="1"*64, reserve_floor_microusd=1,
             result={k:receipt[k] for k in muse.RESULT_FIELDS}),))
    return key


def award(key, quotes=None, market=None, reserve=250_000, **changes):
    basis = state(quotes or {})["reward_basis"]
    remaining = 1_000_000 - sum((quotes or {}).values()) - sum((market or {}).get("allocations_microusd", {}).values())
    doc = dict(schema_version=muse.AWARD_SCHEMA, epoch=EPOCH, round_id="registered-1", uid=3,
               hotkey=WINNER, owner=OWNER, genesis_hash=GENESIS[2:], valid_from_block=50, valid_until_block=409,
               reviewer_key_hash=key.public_key_hash, prior_state_hash="sha256:" + "1" * 64, score_sha256="2" * 64,
               eligibility_sha256="3" * 64, evidence_sha256="4" * 64, confirmation_sha256="5" * 64,
               settlement_sha256="6" * 64, transition_sha256="7" * 64, amount_microusd=remaining - reserve,
               reserve_microusd=reserve, basis_sha256=muse.basis_hash(basis, BURN, market))
    if not quotes and not market:
        doc["valuation"] = valuation(50)
    doc.update(changes)
    doc["signature_b64"] = base64.b64encode(key.sign(muse.award_message(doc))).decode("ascii")
    return doc


def graph(**changes):
    fields = dict(netuid=71, block_number=50, block_hash=valuation(50)["block_hash"], hotkeys=KEYS,
                  coldkeys=[BURN, MINER, SECOND, OWNER], validator_permit=[True, False, False, False])
    return NS(**dict(fields, **changes))


def test_no_live_pin_or_self_authorization(monkeypatch):
    assert muse.REVIEWER_PUBLIC_KEY_DER is None
    with pytest.raises(aw.ArenaWeightError, match="not configured"):
        build(award(SIGNER))
    monkeypatch.setattr(muse, "REVIEWER_PUBLIC_KEY_DER", SIGNER.public_key_der)
    with pytest.raises(aw.ArenaWeightError, match="independent reviewer"):
        build(award(SIGNER))


def test_input_signature_state_and_epoch_binding(reviewer):
    auth = award(reviewer)
    doc = json.loads(json.dumps(build(auth)))
    assert doc["schema_version"] == aw.WEIGHT_STATE_V2
    assert aw.verify_accepted_weight_state_signature(
        doc, public_key_der=SIGNER.public_key_der, expected_public_key_hash=SIGNER.public_key_hash
    ) == doc["state_hash"]
    assert muse.award_id(auth) == muse.award_id(award(reviewer))
    assert aw.derive_arena_weights(doc, KEYS)["sparse_weights_u16"] == [21845, 65535]
    for field in ("round_id", "hotkey", "owner", "eligibility_sha256", "evidence_sha256", "score_sha256",
                  "confirmation_sha256", "prior_state_hash", "settlement_sha256", "transition_sha256"):
        tamper = dict(auth)
        tamper[field] = OTHER if field in ("hotkey", "owner") else "b" * 64
        with pytest.raises(aw.ArenaWeightError):
            build(tamper)
    auth["valuation"]["emission_microusd"] += 1
    with pytest.raises(aw.ArenaWeightError):
        build(auth)
    assert doc["muse_award"]["valuation"]["emission_microusd"] == 1_000_000
    for bad in (dict(doc, schema_version=aw.ACCEPTED_WEIGHT_STATE_SCHEMA_VERSION),
                {k: v for k, v in doc.items() if k != "muse_award"},
                dict(doc, weekly_slot_decay={}), dict(doc, slot_eligibility="until_replaced")):
        with pytest.raises(aw.ArenaWeightError):
            aw.validate_accepted_weight_state(bad)
    with pytest.raises(aw.ArenaWeightError):
        build(award(reviewer), {MINER: 100})
    with pytest.raises(aw.ArenaWeightError):
        build(award(reviewer), genesis_hash="a" * 64)


@pytest.mark.parametrize("changes", [
    {"round_id": ""}, {"uid": 0}, {"uid": 65536}, {"uid": True}, {"hotkey": BURN},
    {"amount_microusd": 0}, {"amount_microusd": 750_001}, {"amount_microusd": 749_999},
    {"reserve": 0}, {"reserve": 999_990}, {"reserve": True}, {"epoch": EPOCH + 1},
    {"valid_until_block": 410}, {"valid_from_block": 49}, {"confirmation_sha256": "0"*64},
    {"extra_field": "burn"}, {"transition_sha256": ""}, {"settlement_sha256": None},
    {"valuation": dict(valuation(50), price_updated_at=1500)}, {"genesis_hash": "b"*64},
])
def test_bad_receipts_fail_before_gateway_signs(reviewer, changes):
    def reject(_message):
        raise AssertionError("gateway must not sign invalid v2")
    receipt = award(reviewer, **changes)
    with pytest.raises(aw.ArenaWeightError):
        build(receipt, signer=NS(public_key_hash=SIGNER.public_key_hash, algorithm=SIGNER.algorithm, sign=reject))


def test_pinned_graph_owner_and_current_registration(reviewer):
    doc = build(award(reviewer))
    for n in (50, 409):
        muse.validate_muse_owner(doc, graph(), at_block=n)
    for n in (49, 410, True):
        with pytest.raises(aw.ArenaWeightError):
            muse.validate_muse_owner(doc, graph(), at_block=n)
    for wrong in (graph(block_hash="0x"+"f"*64), graph(netuid=72), graph(block_number=51),
                  graph(coldkeys=[BURN, MINER, SECOND, BURN]), graph(coldkeys=[BURN, MINER, SECOND, OTHER]),
                  graph(validator_permit=[True]*4), graph(hotkeys=KEYS[:3]+[OTHER])):
        with pytest.raises(aw.ArenaWeightError):
            muse.validate_muse_owner(doc, wrong)
    with pytest.raises(aw.ArenaWeightError):
        aw.derive_arena_weights(doc, KEYS[:3] + [OTHER])
    muse.validate_muse_owner(state({}), None)


def market(amount=125_000):
    return dict(schema_version=aw.TOOL_MARKET_SCHEMA, epoch=EPOCH, emission_microusd=1_000_000,
                allocations_microusd={SECOND: amount})


def test_all_protected_amounts_and_departed_recipients(reviewer):
    quotes, tool = {MINER: 125_000}, market()
    doc = build(award(reviewer, quotes, tool), quotes, tool)
    result = aw.derive_arena_weights(doc, KEYS)
    assert result["sparse_weights_u16"] == [32768, 16384, 16384, 65535]
    assert result["collection_share_ppb"] == 125_000_000
    assert result["muse_share_ppb"] == 500_000_000
    assert result["burned_residual_ppb"] == 250_000_000
    assert result["champion_share_ppb"] == 0
    new_keys = [BURN, OTHER, OWNER, WINNER]
    gone = aw.derive_arena_weights(doc, new_keys)
    assert gone["sparse_weights_u16"] == [65535, 65535]
    assert gone["collection_share_ppb"] == 0
    assert gone["burned_residual_ppb"] == gone["muse_share_ppb"] == 500_000_000
    for h in (MINER, SECOND):
        with pytest.raises(aw.ArenaWeightError, match="overlaps"):
            build(award(reviewer, quotes, tool, hotkey=h), quotes, tool)
    with pytest.raises(aw.ArenaWeightError, match="basis"):
        build(award(reviewer, quotes, tool), {MINER: 124_999}, market(125_001))
    only_tool = dict(market(250_000), valuation=valuation(50))
    assert build(award(reviewer, market=only_tool), market=only_tool)["tool_market"] == only_tool


def test_ordinary_fallback_preserves_bytes_and_quantized_claims(reviewer):
    for amount in (1, 100_000):
        q = {MINER: amount}
        ordinary = build(None, q)
        assert aw.accepted_weight_state_body(ordinary) == aw.accepted_weight_state_body(state(q))
        assert ordinary["state_hash"] == state(q)["state_hash"]
        before = aw.derive_arena_weights(ordinary, KEYS)
        with pytest.raises(aw.ArenaWeightError, match="round|normalized"):
            aw.derive_arena_weights(build(award(reviewer, q, reserve=100_000), q), KEYS)
        assert aw.derive_arena_weights(ordinary, KEYS) == before
        assert "muse_share_ppb" not in before


def test_normal_validator_signing_path_matches_host_and_restores_exact_submission(reviewer):
    from tests.test_arena_weights import _ArenaChain, _Drand, _StateSource, _chain_profile
    from lab_arena.weight_signer import ArenaWeightSigner

    prior, matured = history()
    paid = receipt(prior)
    digest = muse.settlement_hash(paid)
    permit = award(reviewer, prior_state_hash=prior["state_hash"], settlement_sha256=digest,
                   transition_sha256=muse.transition_hash(prior["state_hash"], EPOCH-1, muse.MANAGED_HOTKEYS, digest),
                   valid_from_block=900, valid_until_block=1259, valuation=valuation(900))
    doc = build(permit, valid_from_block=900, valid_until_block=1259)

    class Evidence(_StateSource):
        def read(self, *, epoch):
            return {EPOCH: doc, EPOCH-1: prior, EPOCH-2: matured}[epoch]

        def read_verified_muse_settlement(self, *, quote_epoch):
            assert quote_epoch == EPOCH-2
            return paid

    class Chain(_ArenaChain):
        def read_finalized_snapshot(self, **kwargs):
            snap = super().read_finalized_snapshot(**kwargs)
            snap["header"]["block"] = 1000
            snap["epoch_authority"].update(settlement_epoch_id=EPOCH, current_block=1000,
                                           last_epoch_block=900, next_epoch_block=1260)
            snap["metagraph"].update(hotkeys=KEYS, coldkeys=graph().coldkeys,
                                     validator_permit=graph().validator_permit)
            return snap

        def verify_muse_admission(self, proposal, snapshot, settled_state, previous_state, event):
            assert (proposal, settled_state, previous_state, event) == (doc, matured, prior, paid)

        def read_chain_signing_runtime(self, **kwargs):
            return dict(super().read_chain_signing_runtime(**kwargs), runtime_block=1000, finalized_block=1000,
                        genesis_hash=GENESIS[2:])

    calls = []

    class Backend(_Drand):
        def generate_commit(self, **kwargs):
            calls.append((kwargs["uids"], kwargs["weights_u16"]))
            return super().generate_commit(**kwargs)

    options = dict(
        validator_hotkey=muse.MANAGED_HOTKEYS[0], hotkey_public_key_hex="3" * 64, chain_source=Chain(doc),
        chain_profile=dict(_chain_profile(), genesis_hash=GENESIS[2:]), drand_backend=Backend(),
        verify_sr25519=lambda sig, _payload: sig == b"x" * 64, arena_public_key_der=SIGNER.public_key_der,
        arena_public_key_hash=SIGNER.public_key_hash, network="finney", netuid=71, burn_hotkey=BURN,
        state_source=Evidence(doc),
    )
    signer = ArenaWeightSigner(**options, sign_sr25519=lambda _payload: b"x" * 64)
    signed = signer.prepare({"accepted_state": doc})
    assert calls == [([0, 3], [21845, 65535])]
    host = aw.derive_arena_weights(doc, KEYS)
    for field in ("state_hash", "weights_hash", "sparse_uids", "sparse_weights_u16"):
        assert signed[field] == host[field]
    repeated = signer.prepare({"accepted_state": doc})
    assert len(calls) == 1 and signed["extrinsic_hex"] == repeated["extrinsic_hex"]

    from lab_arena.weight_signer import ArenaWeightSignerError
    paid["event_index"] += 1
    with pytest.raises(ArenaWeightSignerError, match="prior evidence commitment"):
        signer.prepare({"accepted_state": doc})
    paid["event_index"] -= 1

    def forbid_resigning(_payload):
        raise AssertionError("restart must recover without signing again")

    recovered = ArenaWeightSigner(**options, sign_sr25519=forbid_resigning).recover(
        {"accepted_state": doc, "recovery_record": signed["recovery_record"]})
    assert recovered["extrinsic_hex"] == signed["extrinsic_hex"]
    assert len(calls) == 1


def test_v2_signer_must_not_prepare_with_only_a_signed_gateway_document(reviewer):
    from tests.test_arena_weights import _ArenaChain, _Drand, _StateSource, _chain_profile
    from lab_arena.weight_signer import ArenaWeightSigner, ArenaWeightSignerError

    doc = build(award(reviewer))
    options = dict(
        validator_hotkey=BURN, hotkey_public_key_hex="3" * 64, chain_source=_ArenaChain(doc),
        chain_profile=dict(_chain_profile(), genesis_hash=GENESIS[2:]), drand_backend=_Drand(),
        verify_sr25519=lambda *_: True, arena_public_key_der=SIGNER.public_key_der,
        arena_public_key_hash=SIGNER.public_key_hash, network="finney", netuid=71, burn_hotkey=BURN,
        sign_sr25519=lambda _: pytest.fail("missing prior settlement must fail before signing"),
    )
    for source in (None, _StateSource(doc)):
        with pytest.raises(ArenaWeightSignerError, match="Muse evidence"):
            ArenaWeightSigner(**options, state_source=source).prepare({"accepted_state": doc})


def history():
    source = state({})
    return tuple(build(None, epoch=EPOCH-n, valid_from_block=900-360*n, valid_until_block=1259-360*n,
                       reward_basis=dict(source["reward_basis"], source_epoch=EPOCH-n-1))
                 for n in (1, 2))


def receipt(prior):
    return {"epoch": EPOCH-1, "boundary": 900, "state_hash": prior["state_hash"], "burn_hotkey": BURN,
            "ambiguous_recipient_uids": [], "miner_emissions_rao": {BURN: 100}, "other_mechanism_miner_rao": {},
            "total_miner_rao": 100, "event_index": 19, "block_hash": valuation(900)["block_hash"],
            "parent_hash": "0x" + "d" * 64}


def test_no_carry_over_or_early_recognition():
    from lab_arena.collection_distributions import validate_matured_receipt
    from scripts.collection_participation_watch import VALIDATORS

    assert set(muse.MANAGED_HOTKEYS) == set(VALIDATORS.values())
    prior, matured = history()
    paid = receipt(prior)
    observed = dict.fromkeys(muse.MANAGED_HOTKEYS, [(0, 65535)])
    options = dict(matured=matured, prior=prior, hotkeys=KEYS, validators=muse.MANAGED_HOTKEYS,
                   observed_weights=observed)
    validate_matured_receipt(paid, **options)
    for bad in (dict(miner_emissions_rao={WINNER: 99, BURN: 1}), dict(total_miner_rao=101),
                dict(ambiguous_recipient_uids=[3]), dict(other_mechanism_miner_rao={"1": 1}),
                dict(epoch=EPOCH), dict(state_hash=matured["state_hash"])):
        with pytest.raises(ValueError):
            validate_matured_receipt(dict(paid, **bad), **options)
    observed[muse.MANAGED_HOTKEYS[0]] = [(3, 65535)]
    with pytest.raises(ValueError, match="stale managed"):
        validate_matured_receipt(paid, **options)


def test_pinned_owner_and_permit_storage():
    from lab_arena.chain_source import ValidatorChainSourceV2, ValidatorChainSourceV2Error
    from leadpoet_canonical.chain_source_v2 import _twox128
    from scalecodec.utils.ss58 import ss58_decode
    from hashlib import blake2b

    subnet = (71).to_bytes(2, "little")
    raw = bytes.fromhex(ss58_decode(WINNER))
    def key(name, suffix):
        return "0x"+(_twox128(b"SubtensorModule")+_twox128(name)+suffix).hex()
    operator = key(b"SubnetOwner", subnet)
    owner = key(b"Owner", blake2b(raw, digest_size=16).digest() + raw)
    flags = key(b"ValidatorPermit", subnet)
    identity = key(b"Keys", subnet+b"\x03\x00")
    data = {owner: ss58_decode(OWNER), operator: ss58_decode(BURN), flags: "1001000000", identity: raw.hex()}
    digest = "0x" + "2"*64

    def rpc(method, params, **kwargs):
        assert method == "state_getStorage" and params[1] == digest
        return "0x" + data[params[0]]

    source = ValidatorChainSourceV2(rpc_call=rpc, archive_rpc_call=rpc, epoch_authority_supplier=lambda: {})
    auth = dict(hotkey=WINNER, uid=3, owner=OWNER)
    meta = dict(hotkeys=KEYS, owner_hotkey=BURN)
    source._muse_recipient(auth, BURN, meta, digest)
    for k, v in ((flags, "1001000001"), (flags, "0c010000"), (flags, "1001000002"),
                 (owner, ss58_decode(OTHER)), (operator, ss58_decode(OWNER)), (identity, ss58_decode(OTHER))):
        previous = data[k]
        data[k] = v
        with pytest.raises(ValidatorChainSourceV2Error):
            source._muse_recipient(auth, BURN, meta, digest)
        data[k] = previous


def test_actual_transition_requires_all_managed_proofs_and_canonical_header(reviewer, monkeypatch):
    from lab_arena import chain_source as cs
    from leadpoet_canonical.chain_source_v2 import weights_storage_key
    from scalecodec.utils.ss58 import ss58_decode

    prior, matured = history()
    record = receipt(prior)
    auth = award(reviewer, valid_from_block=900, valid_until_block=1259, valuation=valuation(900))
    doc = build(auth, valid_from_block=900, valid_until_block=1259)
    first = record["block_hash"]
    current = "0x" + "2"*64
    roster = dict(owner_hotkey=BURN, hotkeys=KEYS+list(muse.MANAGED_HOTKEYS))
    snapshot = dict(header=dict(block=1000, state_root="3"*64), finalized_block_hash=current[2:],
                    metagraph=roster, epoch_authority=dict(last_epoch_block=900, next_epoch_block=1260,
                                                           subnet_epoch_index=1357))
    def no_rpc(**_):
        pytest.fail("this fixture must not contact any node")

    src = cs.ValidatorChainSourceV2(rpc_call=no_rpc, epoch_authority_supplier=lambda: {})
    checks, hits = [], []
    def registry(number, digest, *, root=None):
        assert digest == {899: record["parent_hash"], 900: first, 1000: current}[number]
        if number == 1000:
            assert root == snapshot["header"]["state_root"]
        return dict(parent_hash=record["parent_hash"][2:]), roster

    def check_owner(permit, burn, meta, h):
        assert permit == auth and burn == BURN and meta == roster
        checks.append(h)

    def check_reveal(**kwargs):
        assert kwargs["subnet_epoch_index"] == 1356
        assert kwargs["expected_weights"] == [(0, 65535)]
        assert kwargs["expected_recipient_uid_hotkeys"] == [{"uid": 0, "hotkey": BURN}]
        hits.append(kwargs["validator_hotkey"])
        return dict(reveal_block=915)

    monkeypatch.setattr(src, "_muse_graph", registry)
    monkeypatch.setattr(src, "_muse_recipient", check_owner)
    monkeypatch.setattr(src, "_check_muse_event", lambda *_: None)
    monkeypatch.setattr(src, "prove_timelocked_reveal_transition", check_reveal)
    stale = {}
    monkeypatch.setattr(src, "_muse_storage", lambda key, h: stale.get((key, h), "0x040000ffff"))
    queue = [dict(hotkey_public_key=ss58_decode(k), submitted_at=650, reveal_round=42, commitment_hex="42")
             for k in muse.MANAGED_HOTKEYS]
    monkeypatch.setattr(cs, "decode_timelocked_weight_commits", lambda _: queue)

    def verify():
        src.verify_muse_admission(doc, snapshot, matured, prior, record)

    verify()
    assert hits == list(muse.MANAGED_HOTKEYS) and checks == [first, current]
    stale[weights_storage_key(netuid=71, validator_uid=5), current] = "0x040300ffff"
    with pytest.raises(cs.ValidatorChainSourceV2Error, match="stale managed"):
        verify()
    stale.clear()
    last = queue.pop()
    with pytest.raises(cs.ValidatorChainSourceV2Error, match="missing"):
        verify()
    queue.append(last)
    monkeypatch.setattr(src, "prove_timelocked_reveal_transition", lambda **_: None)
    with pytest.raises(cs.ValidatorChainSourceV2Error, match="unproved"):
        verify()


def test_wrong_state_root_and_noncanonical_hash_are_not_admitted():
    from lab_arena.chain_source import ValidatorChainSourceV2, ValidatorChainSourceV2Error
    digest, root = "0x"+"f"*64, "1"*64

    def rpc(method, params, **kwargs):
        if method == "chain_getBlockHash":
            return digest
        assert method == "chain_getHeader" and params == [digest]
        return {"number": "0x384", "stateRoot": "0x"+root,
                "parentHash": "0x"+"a"*64, "extrinsicsRoot": "0x"+"b"*64}

    chain = ValidatorChainSourceV2(rpc_call=rpc, archive_rpc_call=rpc, epoch_authority_supplier=lambda: {})
    with pytest.raises(ValidatorChainSourceV2Error, match="root"):
        chain._muse_graph(900, digest, root="2"*64)
    with pytest.raises(ValidatorChainSourceV2Error, match="canonical"):
        chain._muse_graph(900, "3"*64, root=root)


def test_unregistered_prior_win_is_not_a_live_award(reviewer):
    # Correct signature and a real registration do not establish eligibility.
    with pytest.raises(aw.ArenaWeightError, match="unreviewed Muse result"):
        build(award(reviewer, round_id="unreleased-1"))


def test_reviewed_tenure_is_finite_and_protects_floor(reviewer, monkeypatch):
    issued = award(reviewer)
    window, = muse.REVIEWED_RESULTS
    assert muse.tenure(issued) == window
    for epoch in [EPOCH-1, EPOCH+140]:
        with pytest.raises(aw.ArenaWeightError):
            muse.tenure(dict(issued, epoch=epoch))
    monkeypatch.setattr(muse, "REVIEWED_RESULTS", (dict(window,reserve_floor_microusd=250001),))
    with pytest.raises(aw.ArenaWeightError, match="reserve"):
        build(issued)


@pytest.mark.parametrize("failure", ["none","wrong_beneficiary","expired","ack_lost","debt_changed","wrong_price","bad_receipt","supplier_unavailable","null_valuation"])
def test_epoch_publish_once_or_retain_ordinary_state(reviewer, failure):
    from lab_arena import collection_rewards, store

    prior,matured=history()
    event=receipt(prior)
    digest=muse.settlement_hash(event)
    permit=award(reviewer,prior_state_hash=prior["state_hash"],settlement_sha256=digest,
                 transition_sha256=muse.transition_hash(prior["state_hash"],EPOCH-1,muse.MANAGED_HOTKEYS,digest),
                 valid_from_block=900,valid_until_block=1259,valuation=valuation(900))
    data=dict(award=permit,first_epoch=EPOCH,release_sha256="1"*64,settlement=event)
    if failure=="null_valuation":
        data["valuation"]=None
    if failure=="bad_receipt":
        data["settlement"]=dict(event,boundary=890)
    snapshot=graph(block_number=900,block_hash=valuation(900)['block_hash'])
    current=graph(block_number=1260 if failure=="expired" else 901)
    if failure=="wrong_beneficiary":
        current.coldkeys[-1]=OTHER
    class Store:
        issued=None
        counts=0
        def publish_weight_state(self,net,uid,epoch,sha,state):
            self.counts+=1
            if failure=="debt_changed" and "muse_award" in state:
                raise store.ArenaStoreError("proof stale")
            assert self.issued is None
            self.issued=state
            if failure=="ack_lost":
                raise store.ArenaStoreError("lost confirmation")
            return dict(state=state,state_hash=sha)
        def collection_reward_quotes(self,epoch):
            return dict(state({MINER:300_000} if failure=="null_valuation" else {})["reward_basis"])
        def get_weight_state(self,net,uid,epoch):
            doc={EPOCH:self.issued,EPOCH-1:prior,EPOCH-2:matured}.get(epoch)
            return dict(state_doc=doc,state_hash=doc['state_hash']) if doc else None
        def muse_review_phase(self,epoch,pin,key):return "ordinary"
        def glimmer_epoch_evidence(self,epoch):
            assert epoch==EPOCH
            return data
    backend=Store()
    scope=dict(SCOPE,valid_from_block=900,valid_until_block=1259)
    chain=NS(accepted_weight_epoch_scope=lambda:scope, muse_boundary_age=lambda start:(15, 180),
             metagraph_at=lambda height:snapshot,metagraph=lambda **kw:current)
    def market():
        if failure=="supplier_unavailable":
            raise ValueError("unknown allocations")
        return NS(has_unallocated=lambda **args:False)
    def publish():
        return collection_rewards.epoch_state(backend,chain,SIGNER,epoch=EPOCH,burn_hotkey=BURN,
            valuation_source=lambda b:valuation(b,920000 if failure=="wrong_price" else 1000000),
            market_store=market)
    doc=publish()
    assert doc==publish()
    assert ('muse_award' in doc)==(failure in ('none','ack_lost'))
    assert backend.counts==(2 if failure=='debt_changed' else 1)
    if failure=="null_valuation":
        assert doc["reward_basis"]["quotes_microusd"]=={MINER:300_000}


def test_disabled_public_settlements_do_no_lookup():
    from lab_arena.service import ArenaService, ServiceError
    service=NS(_config=NS(mode="live"),_chain_scope=lambda:("finney",71))
    with pytest.raises(ServiceError,match="glimmer_settlement_missing"):
        ArenaService.public_muse_settlement(service, EPOCH-2)


def test_muse_receipt_has_no_passthrough(reviewer):
    from lab_arena.service import ArenaService, ServiceError
    prior,_=history()
    event=receipt(prior)
    def case(values):
        proof=award(reviewer,settlement_sha256=muse.settlement_hash(values))
        doc=build(proof)
        service=NS(_config=NS(mode="live"),_chain_scope=lambda:("finney",71),
                   _reward_signer=lambda:SIGNER,
                   _store=NS(get_weight_state=lambda *a:dict(state_doc=doc,state_hash=doc["state_hash"]),
                             glimmer_epoch_evidence=lambda epoch:dict(award=proof,settlement=values)))
        return ArenaService.public_muse_settlement(service,EPOCH-2)
    assert case(event)==event
    for tamper in [dict(event,hidden="reject"),dict(event,ambiguous_recipient_uids=["private"]),
                   dict(event,miner_emissions_rao={BURN:"arbitrary"})]:
        with pytest.raises(ServiceError):case(tamper)
