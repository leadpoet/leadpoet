"""One-shot controller rehearsals. Inject a disposable reviewer and no production login."""

from copy import deepcopy
from types import SimpleNamespace as NS

import pytest

from scripts import muse_epoch_authority as producer
from lab_arena import collection_rewards, signing
from leadpoet_canonical import muse_rewards as muse, arena_weights as aw
from tests.test_muse_rewards import (
    EPOCH,
    BURN,
    GENESIS,
    SIGNER,
    KEYS,
    MINER,
    SECOND,
    OWNER,
    WINNER,
    OTHER,
    history,
    receipt,
    reviewer,
    graph,
    state,
    valuation,
)


def sealed(x):
    body = {k: v for k, v in x.items() if k != "frame_sha256"}
    return dict(body, frame_sha256=producer.sha256_json(body).split(":")[1])


class Store:
    accepted = None
    posted = None
    lost = False
    changed = False
    count = 0

    def __init__(self, key, quotes, suppliers):
        self.prior, self.matured = history()
        self.receipt = dict(receipt(self.prior), miner_emissions_rao={BURN: 10**9}, total_miner_rao=10**9)
        (rule,) = muse.REVIEWED_RESULTS
        basis = state(quotes)["reward_basis"]
        del basis["valuation"]
        self.current = sealed(
            dict(
                status="open",
                epoch=EPOCH,
                valuation=valuation(900),
                prior=self.prior,
                matured=self.matured,
                quotes=basis,
                suppliers=suppliers,
                winner=rule["result"],
                reserve=250000,
                first=rule["first_epoch"],
                end=rule["end_epoch"],
                release=rule["release_sha256"],
                reviewer=key.public_key_hash,
            )
        )

    def frame(self, q):
        if self.accepted:
            return dict(epoch=q, status="accepted")
        if self.posted:
            return dict(epoch=q, status="consumed")
        self.count += 1
        if self.count > 2 and self.changed:
            return sealed(dict(self.current, reserve=350000))
        return deepcopy(self.current)

    def pricing(self, q):
        pass

    def authorize(self, grant, paid, digest, until):
        assert self.posted is None and until == 540 and digest == self.current["frame_sha256"]
        self.posted = dict(
            award=grant,
            settlement=paid,
            first_epoch=self.current["first"],
            release_sha256=self.current["release"],
            valuation=self.current["valuation"],
        )
        if self.lost:
            raise TimeoutError()
        return grant

    def get_weight_state(self, n, u, q):
        st = {EPOCH: self.accepted, EPOCH - 1: self.prior, EPOCH - 2: self.matured}.get(q)
        return dict(state_doc=st, state_hash=st["state_hash"]) if st else None

    def glimmer_epoch_evidence(self, q):
        return self.posted or {}

    def publish_weight_state(self, n, u, q, digest, doc):
        assert self.accepted is None and digest == doc["state_hash"]
        self.accepted = doc
        return dict(state_hash=digest, state=doc)

    def collection_reward_quotes(self, q):
        return deepcopy(self.current["quotes"])

    def muse_review_phase(self, q, pin, key):
        return "proving"

    def prepare_muse_capacity(self, q, value):
        return True


class Evidence:
    age = 170
    missed = False
    registered = True

    def __init__(self, db):
        self.db = db

    def window(self, q, b):
        assert b == 900
        if not muse.review_open(self.age // 12, self.age):
            raise ValueError("late")
        return 540

    def valuation(self, start):
        return valuation(start)

    def receipt(self, previous):
        return self.db.receipt

    def owner(self, s):
        if not self.registered:
            raise ValueError("owner changed")
        return KEYS

    def prove(self, s, f, r):
        from lab_arena.collection_distributions import validate_matured_receipt

        observed = {k: [(0, 65535)] for k in muse.MANAGED_HOTKEYS}
        if self.missed:
            observed.pop(muse.MANAGED_HOTKEYS[0])
        validate_matured_receipt(
            r,
            matured=f["matured"],
            prior=f["prior"],
            hotkeys=KEYS,
            validators=muse.MANAGED_HOTKEYS,
            observed_weights=observed,
        )


def issue(db, age=216):
    market = NS(
        has_unallocated=lambda **kw: bool(db.current["suppliers"]),
        epoch_allocations=lambda **kw: db.current["suppliers"],
    )
    return collection_rewards.epoch_state(
        db,
        NS(
            accepted_weight_epoch_scope=lambda: dict(
                valid_from_block=900, valid_until_block=1259, epoch=EPOCH, genesis_hash=GENESIS
            ),
            muse_boundary_age=lambda b: (age // 12, age),
            metagraph_at=lambda b: graph(block_number=b, block_hash=valuation(b)["block_hash"]),
            metagraph=lambda **kw: graph(block_number=900 + age // 12),
        ),
        SIGNER,
        epoch=EPOCH,
        burn_hotkey=BURN,
        valuation_source=valuation,
        market_store=lambda: market,
    )


@pytest.fixture
def setup(monkeypatch, reviewer):
    monkeypatch.setattr(producer, "FINNEY_SN71_SIGNING_KEY_HASH", SIGNER.public_key_hash)
    monkeypatch.setattr(muse, "MANAGED_HOTKEYS", (BURN, *muse.MANAGED_HOTKEYS[1:]))

    def new(quotes, supply):
        db = Store(reviewer, quotes, supply)
        proof = Evidence(db)
        return db, proof, lambda: producer.review_once(db, EPOCH, proof, SIGNER.public_key_der, reviewer)

    return new


@pytest.mark.parametrize(
    "quotes,supply",
    [({}, {}), ({MINER: 250000}, {}), ({}, {SECOND: 250000}), ({MINER: 125000}, {SECOND: 125000})],
)
def test_end_to_end_with_and_without_existing_obligations(setup, quotes, supply):
    db, evidence, run = setup(quotes, supply)
    assert issue(db, 41) is None
    assert run() == "authorized" and run() == "consumed"
    doc = issue(db)
    assert doc["reward_basis"]["quotes_microusd"] == quotes
    assert doc.get("tool_market", {}).get("allocations_microusd", {}) == supply
    assert doc["muse_award"]["amount_microusd"] == 750000 - sum(quotes.values()) - sum(supply.values())
    assert (
        aw.verify_accepted_weight_state_signature(
            doc, public_key_der=SIGNER.public_key_der, expected_public_key_hash=SIGNER.public_key_hash
        )
        == doc["state_hash"]
    )
    assert run() == "accepted" and issue(db, 700) == doc


@pytest.mark.parametrize(
    "failure",
    [
        "missing",
        "late",
        "amount",
        "stale",
        "missed",
        "changed",
        "replaced",
        "owner",
        "expiry",
        "price",
        "old_state",
        "overlap",
        "wrong_key",
        "no_reserve",
        "after_deadline",
    ],
)
def test_adverse_preserves_normal_quote(setup, failure):
    db, evidence, run = setup({MINER: 125000}, {SECOND: 125000})
    if failure == "stale":
        db.receipt["state_hash"] = "sha256:" + "a" * 64
    if failure == "amount":
        db.receipt["total_miner_rao"] -= 1
    if failure == "missed":
        evidence.missed = True
    if failure == "changed":
        db.changed = True
    if failure == "owner":
        evidence.registered = False
    if failure == "price":
        evidence.valuation = lambda b: valuation(b, 700000)
    if failure == "late":
        evidence.age = 541
    if failure == "replaced":
        db.current["winner"] = dict(db.current["winner"], round_id="other")
    if failure == "expiry":
        db.current["end"] = EPOCH
    if failure == "overlap":
        db.current["quotes"]["quotes_microusd"] = {WINNER: 125000}
    if failure == "old_state":
        db.current["matured"] = db.prior
    if failure == "no_reserve":
        db.current["reserve"] = 0
    if failure == "wrong_key":
        db.current["reviewer"] = SIGNER.public_key_hash
    db.current = sealed(db.current)
    if failure == "after_deadline":
        assert run() == "authorized"
    elif failure != "missing":
        with pytest.raises(ValueError):
            run()
        assert not db.posted
    doc = issue(db, 540)
    assert "muse_award" not in doc
    assert doc["reward_basis"]["quotes_microusd"] == db.current["quotes"]["quotes_microusd"]
    assert doc["tool_market"]["allocations_microusd"] == {SECOND: 125000}
    assert run() == "accepted"


def test_unknown_publish_ack_cannot_pay_twice(setup):
    db, _, run = setup({}, {})
    db.lost = True
    with pytest.raises(TimeoutError):
        run()
    assert run() == "consumed"
    assert issue(db) == issue(db)
    assert run() == "accepted"


def test_unreleased_never_reads_database_or_signs():
    with pytest.raises(ValueError, match="no independent release"):
        producer.run(None, None)


def test_preserve_normalized_payments_before_review_signs(setup, reviewer, monkeypatch):
    db, _, run = setup({MINER: 250000}, {SECOND: 250000})
    monkeypatch.setattr(reviewer, "sign", lambda blob: pytest.fail("must refuse before signing"))
    with pytest.raises(ValueError, match="rounding"):
        run()
    assert not db.posted
    doc = issue(db, 540)
    assert doc["tool_market"]["allocations_microusd"] == {SECOND: 250000}
    assert doc["reward_basis"]["quotes_microusd"] == {MINER: 250000}


def test_prearmed_session_survives_wait_and_arms_only_one_in_once_mode(setup, reviewer, monkeypatch):
    _, _, _ = setup({}, {})

    class Simulated(producer.Database):
        def __init__(self):
            self.armed = set()
            self.conn_locks = set()
            self.last = 0
            self.polled = []

        def _query(self, sql, args):
            assert now[0] - self.last < 300
            self.last = now[0]
            if "try_advisory_lock" in sql:
                assert args[0] not in self.conn_locks
                self.conn_locks.add(args[0])
                self.polled.append(args[0])
            elif "unlock" in sql:
                self.conn_locks.discard(args[-1])
            else:
                assert args[0] in self.conn_locks
            return True

        def frame(self, q):
            return dict(status="accepted", epoch=q)

    now = [0]
    rule = dict(muse.REVIEWED_RESULTS[0], end_epoch=EPOCH + 2)
    ev = NS(reads=NS(accepted_weight_epoch_scope=lambda: dict(epoch=EPOCH + now[0] // 4320)))
    db = Simulated()
    assert producer.supervise(db, ev, rule, SIGNER.public_key_der, reviewer) == "accepted"
    assert db.polled == [EPOCH] and not db.conn_locks
    db = Simulated()
    monkeypatch.setattr(producer.time, "sleep", lambda s: now.__setitem__(0, now[0] + s))
    assert producer.supervise(db, ev, rule, SIGNER.public_key_der, reviewer, serve=True) == "accepted"
    assert db.polled == [EPOCH + 1, EPOCH] and not db.conn_locks and now[0] == 4320


def test_packet_publish_between_phase_and_read(setup):
    db, _, run = setup({}, {})

    def during(*args):
        assert run() == "authorized"
        return "ordinary"

    db.muse_review_phase = during
    assert issue(db)["muse_award"] == db.posted["award"]


def test_actual_replacement_with_disjoint_term(setup, monkeypatch):
    db, _, run = setup({}, {})
    old = muse.REVIEWED_RESULTS[0]
    new = dict(old, result=dict(old["result"], round_id="second", eligibility_sha256="8" * 64))
    monkeypatch.setattr(muse, "REVIEWED_RESULTS", (dict(old, first_epoch=EPOCH - 5, end_epoch=EPOCH), new))
    with pytest.raises(ValueError, match="unreviewed"):
        run()
    assert db.posted is None
    db.current = sealed(dict(db.current, winner=new["result"]))
    assert run() == "authorized"
    assert issue(db)["muse_award"]["round_id"] == "second"


@pytest.mark.parametrize("duration,eligible", [(112, True), (450, False)])
def test_reveal_proof_precedes_pricing_and_expiry_preserves_both_debts(setup, reviewer, duration, eligible):
    db, proof, run = setup({MINER: 125000}, {SECOND: 125000})
    clock = [41]
    events = []
    live = proof.prove

    def phase(q, p, k):
        return "pricing" if events else "proving"

    def clockcheck(q, start):
        proof.age = clock[0]
        if not muse.review_open(proof.age // 12, proof.age):
            raise ValueError("expired")
        return 540

    def replay(*args):
        live(*args)
        clock[0] = 144 + duration
        if clock[0] >= 540:
            assert "muse_award" not in issue(db, clock[0])
        else:
            assert issue(db, clock[0]) is None

    def price(q):
        events.append(q)
        if clock[0] < 540:
            assert issue(db, clock[0]) is None
        clock[0] += 20

    db.muse_review_phase = phase
    proof.window = clockcheck
    proof.prove = replay
    db.pricing = price
    assert issue(db, clock[0]) is None
    if eligible:
        assert run() == "authorized"
    else:
        with pytest.raises(ValueError, match="expired"):
            run()
        assert db.posted is None
    doc = issue(db, clock[0] + 30)
    assert ("muse_award" in doc) == eligible
    assert doc["reward_basis"]["quotes_microusd"] == {MINER: 125000}
    assert doc["tool_market"]["allocations_microusd"] == {SECOND: 125000}


def test_wrong_login_key_and_cold_connection_cannot_prearm(setup, reviewer):
    db, proof, _ = setup({}, {})
    with pytest.raises(ValueError, match="ineligible reviewer"):
        producer.supervise(
            db, proof, muse.REVIEWED_RESULTS[0], SIGNER.public_key_der, signing.LocalSigner.generate()
        )
    cold = producer.Database.__new__(producer.Database)
    cold.armed = {EPOCH}
    cold._query = lambda *_: False
    with pytest.raises(ValueError, match="lost reviewer lease"):
        cold.arm(EPOCH)


def test_unresolved_transition_stops_even_if_next_epoch_would_pass(setup, reviewer, monkeypatch):
    db, evidence, _ = setup({}, {})
    (rule,) = muse.REVIEWED_RESULTS
    evidence.missed = True
    now = [EPOCH]
    evidence.reads = NS(accepted_weight_epoch_scope=lambda: dict(epoch=now[0]))
    monkeypatch.setattr(producer.time, "sleep", lambda s: pytest.fail("unresolved event must stop"))
    active = set()
    db.arm = lambda q: active.add(q)
    db.release = active.discard
    with pytest.raises(ValueError, match="managed"):
        producer.supervise(db, evidence, rule, SIGNER.public_key_der, reviewer, serve=True)
    assert not db.posted and not active


def test_crash_stays_blocked_until_independent_reconciliation(tmp_path, setup, reviewer):
    db, ev, run = setup({}, {})
    ev.reads = NS(accepted_weight_epoch_scope=lambda: dict(epoch=EPOCH))
    (rule,) = muse.REVIEWED_RESULTS
    with pytest.raises(TimeoutError):
        with producer.review_record(tmp_path, rule, EPOCH):
            raise TimeoutError()
    with pytest.raises(ValueError, match="independent recovery"):
        producer.supervise(db, ev, rule, SIGNER.public_key_der, reviewer, serve=True, journal=tmp_path)
    assert (tmp_path / "unresolved.json").exists()
