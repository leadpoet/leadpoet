from types import SimpleNamespace

import pytest

from scripts import collection_validator_lag as lag

A = ((0, 65535), (35, 776))
B = ((0, 65535), (35, 49564))
C = ((0, 65535), (35, 53048))
D = ((0, 65535), (35, 57519))


def test_normalize_sorts_chain_pairs():
    raw = SimpleNamespace(value=[(35, 776), (0, 65535)])
    assert lag.normalize(raw) == A
    assert lag.normalize(None) == ()


def test_classify_current_and_lagged_vectors():
    history = [C, B, A]
    assert lag.classify(C, history) == (0, True)
    assert lag.classify(B, history) == (1, True)
    assert lag.classify(A, history) == (2, True)
    assert lag.classify(((0, 1),), history) == (None, False)
    assert lag.classify((), history) == (None, False)


def test_classify_with_history_shorter_than_max_lag():
    assert lag.classify(B, [C, B]) == (1, True)
    assert lag.classify(A, [C]) == (None, False)


def test_classify_flags_repeated_reference_vectors():
    # A repeated reference cannot tell a current vector from a copy of the earlier one.
    assert lag.classify(B, [B, B, A]) == (0, False)
    assert lag.classify(B, [B, A, B]) == (0, False)
    assert lag.classify(B, [C, B, B]) == (1, False)
    # A match on a single older vector is certain even when newer vectors repeat.
    assert lag.classify(A, [B, B, A]) == (2, True)
    # Matches beyond MAX_LAG are ignored.
    assert lag.classify(A, [D, C, B, A, A]) == (3, True)


def test_labels_and_stale():
    assert lag.label(0, True) == 0
    assert lag.label(2, True) == 2
    assert lag.label(0, False) == "undetermined"
    assert lag.label(1, False) == ">=1"
    assert lag.label(None, False) == "unmatched"
    assert [lag.stale(v) for v in (0, 1, ">=1", "undetermined", "unmatched")] == [False, True, True, False, False]


def _epoch(block, vectors, stake):
    uids = sorted(vectors)
    return dict(block=block, uids=uids, stake=stake, hotkeys={u: f"hk{u}" for u in uids}, vectors=vectors)


def test_report_attributes_stale_stake():
    stake = {0: 60.0, 72: 30.0, 3: 10.0}
    epochs = [
        _epoch(30, {0: C, 72: B, 3: C}, stake),
        _epoch(20, {0: B, 72: A, 3: B}, stake),
        _epoch(10, {0: A, 72: A, 3: A}, stake),
    ]
    rows = lag.report(epochs, reference_uid=0, count=2)
    assert [r["boundary"] for r in rows] == [30, 20]
    assert {v["uid"]: v["lag"] for v in rows[0]["validators"]} == {0: 0, 3: 0, 72: 1}
    assert rows[0]["stale_stake_share"] == 0.3
    assert rows[1]["stale_stake_share"] == 0.3


def test_report_handles_repeats_unmatched_and_missing_reference():
    stake = {0: 50.0, 72: 25.0, 250: 15.0, 9: 10.0}
    epochs = [
        _epoch(30, {0: B, 72: B, 250: A, 9: ((1, 1),)}, stake),
        _epoch(20, {0: B, 72: A, 250: A, 9: ()}, stake),
        _epoch(10, {0: A, 72: A, 250: A, 9: ()}, stake),
    ]
    first = lag.report(epochs, reference_uid=0, count=1)[0]
    assert {v["uid"]: v["lag"] for v in first["validators"]} == {0: "undetermined", 72: "undetermined",
                                                                  250: 2, 9: "unmatched"}
    assert first["stale_stake_share"] == 0.15
    missing = [_epoch(20, {0: (), 72: A}, {0: 1.0, 72: 1.0}), _epoch(10, {0: (), 72: A}, {0: 1.0, 72: 1.0})]
    row = lag.report(missing, reference_uid=0, count=1)[0]
    assert row["reference_usable"] is False
    assert {v["lag"] for v in row["validators"]} == {"undetermined"}
    assert row["stale_stake_share"] == 0


class FakeChain:
    def __init__(self, head, tempo, first):
        self.head, self.tempo, self.first = head, tempo, first

    def get_current_block(self):
        return self.head

    def query_subtensor(self, name, block, params):
        assert name == "LastMechansimStepBlock" and params == [71]
        if block < self.first:
            return SimpleNamespace(value=0)
        return SimpleNamespace(value=self.first + (block - self.first) // self.tempo * self.tempo)


def test_boundaries_walks_back_one_epoch_at_a_time():
    chain = FakeChain(head=10_000, tempo=361, first=361)
    assert lag.boundaries(chain, 71, 2) == [9_747, 9_386, 9_025, 8_664, 8_303]
    assert lag.boundaries(FakeChain(head=1_050, tempo=361, first=361), 71, 8) == [722, 361]


def test_boundaries_refuses_a_non_decreasing_chain():
    class Stuck(FakeChain):
        def query_subtensor(self, name, block, params):
            return SimpleNamespace(value=500)

    with pytest.raises(RuntimeError):
        lag.boundaries(Stuck(head=600, tempo=1, first=1), 71, 4)
