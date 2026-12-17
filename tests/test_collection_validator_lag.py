from types import SimpleNamespace

from scripts import collection_validator_lag as lag

A = ((0, 65535), (35, 776))
B = ((0, 65535), (35, 49564))
C = ((0, 65535), (35, 53048))


def test_normalize_sorts_chain_pairs():
    raw = SimpleNamespace(value=[(35, 776), (0, 65535)])
    assert lag.normalize(raw) == A
    assert lag.normalize(None) == ()


def test_classify_current_and_lagged_vectors():
    history = [C, B, A]
    assert lag.classify(C, history) == 0
    assert lag.classify(B, history) == 1
    assert lag.classify(A, history) == 2
    assert lag.classify(((0, 1),), history) is None


def test_classify_is_undetermined_when_the_reference_repeats():
    # An unchanged reference cannot distinguish a current vector from a copied one.
    assert lag.classify(B, [B, B, A]) == 0
    assert lag.classify(A, [B, A, A]) == 1
    assert lag.classify(A, [A, B, A]) == 0
    assert not lag.determinable([B, B, A])
    assert lag.determinable([C, B])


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
    first = {v["uid"]: v["lag"] for v in rows[0]["validators"]}
    assert first == {0: 0, 3: 0, 72: 1}
    assert rows[0]["stale_stake_share"] == 0.3
    assert rows[1]["stale_stake_share"] == 0.3


def test_report_marks_unchanged_reference_undetermined():
    stake = {0: 1.0, 72: 1.0}
    epochs = [_epoch(20, {0: A, 72: A}, stake), _epoch(10, {0: A, 72: A}, stake)]
    rows = lag.report(epochs, reference_uid=0, count=1)
    assert rows[0]["determinable"] is False
    assert {v["lag"] for v in rows[0]["validators"]} == {"undetermined"}
    assert rows[0]["stale_stake_share"] == 0
