"""Extra local callers can prepare only inside an already active 32-process shard."""
from scripts import run_locked_collection as worker


def test_partial_large_shard_has_bounded_preparation_slots():
    for tier in (4, 16, 40, 66, 128, 256, 512):
        normal = [worker.governed_lane_ids(tier, shard) for shard in range(16)]
        prepared = [worker.governed_lane_ids(tier, shard, preparing=True) for shard in range(16)]
        total = 72 if tier == 66 else tier
        assert [i for part in prepared for i in part] == list(range(total))
        assert all(len(group) <= 32 for group in prepared)
        assert [i for i, r in enumerate(prepared) if r] == [i for i, r in enumerate(normal) if r]
    assert worker.governed_lane_ids(66, None, preparing=True) == range(66)
    assert worker.governed_lane_ids(66, 2, preparing=True) == range(64, 72)
