"""The first validator read cannot consume a reviewed epoch before its required evidence exists."""

from types import SimpleNamespace as NS

import pytest

from lab_arena import collection_rewards as fees
from leadpoet_canonical import muse_rewards as muse
from tests.lab_arena.collection_rewards_test import BURN, EPOCH, SCOPE, SIGNER, MINER, state, valuation
from tests.test_muse_rewards import reviewer  # noqa: F401


class Store:
    active = True
    saved = None
    prepared = 0

    def get_weight_state(self, network, netuid, epoch):
        return self.saved

    def collection_reward_quotes(self, epoch):
        return state({MINER: 250000})["reward_basis"]

    def glimmer_epoch_evidence(self, epoch):
        return {}

    def muse_review_phase(self, epoch, pin, key):
        return "pricing" if self.active else "ordinary"

    def prepare_muse_capacity(self, epoch, value):
        self.prepared += 1
        return True

    def publish_weight_state(self, network, netuid, epoch, digest, doc):
        assert self.saved is None
        self.saved = dict(state_doc=doc, state_hash=digest)
        return dict(state=doc, state_hash=digest)


def read(store, age, blocks):
    chain = NS(accepted_weight_epoch_scope=lambda: SCOPE, muse_boundary_age=lambda start: (blocks, age))
    return fees.epoch_state(
        store,
        chain,
        SIGNER,
        epoch=EPOCH,
        burn_hotkey=BURN,
        valuation_source=valuation,
        market_store=lambda: NS(has_unallocated=lambda **kw: False),
    )


def test_first_read_waits_only_with_reviewed_term_and_independent_role(reviewer):
    s = Store()
    assert read(s, 41, 3) is None
    assert s.saved is None
    assert read(s, 170, 13) is None
    assert s.prepared >= 1
    paid = read(s, 541, 42)
    assert "muse_award" not in paid
    assert paid["reward_basis"]["quotes_microusd"] == {MINER: 250000}
    assert read(s, 1, 0) == paid


def test_inactive_never_waits():
    assert not muse.REVIEWED_RESULTS
    assert read(Store(), 12, 1)


@pytest.mark.parametrize("clock", [(540, 22), (100, 45), (-1, 0), (9, -1)])
def test_clock_mismatch_or_cutoff_is_ordinary(clock, reviewer):
    assert read(Store(), *clock)


def test_disabled_or_unavailable_reviewer_is_ordinary(reviewer):
    s = Store()
    s.active = False
    assert read(s, 41, 3)
    s = Store()

    def unavailable(*args):
        raise TimeoutError()

    s.muse_review_phase = unavailable
    assert read(s, 41, 3)
