"""Reviewed first-turn Sales 1000 recovery offers for native readiness checks."""

from __future__ import annotations

from lab_arena.collection_sales_recovery import SCHEMA

REVIEWED_PLAN_SHA256 = "1f178172fdbd4340a6adff071bbda0c9548cccf544391ff0f2162787a84e4ff1"

# Counts include only first-turn failures. Five history-bound parents remain held.
BATCHES = {
    "pool-01a4b21f7e0807e03b1952b754e342af66b8f4c8527662e6c1e0fce5a4712b29": 2,
    "pool-8a7189834851fcb6d409c6a1add1810aa91f4a0d2849ca5c0bf4f5aa1885b246": 3,
    "pool-54b5fed92d9ec393daee7ae240f66cb5fe754a8175c3b48d25ac706aa4cc4635": 10,
    "pool-49c8d0d6909eac686107271e2d6577beae7e071c4c27d342941d2ef027b79609": 6,
    "pool-72b41e597cb569bf5589677cfea6bac91cddbaf236aa48c974b44cbf7fd9d9b8": 4,
    "pool-940634e5196116921625d2618760ca0209d4a1434d198db0cc913e9849a54966": 2,
}

if sum(BATCHES.values()) != 27:
    raise RuntimeError("reviewed Sales recovery first-turn census differs")
