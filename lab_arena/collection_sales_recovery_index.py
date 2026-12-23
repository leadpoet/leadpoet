"""Reviewed first-turn Sales 1000 recovery offers for native readiness checks."""

from __future__ import annotations

from lab_arena.collection_sales_recovery import SCHEMA

REVIEWED_PLAN_SHA256 = "1f178172fdbd4340a6adff071bbda0c9548cccf544391ff0f2162787a84e4ff1"

# First-turn failures remain the existing 27-slot release surface.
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

# Separate, explicitly reviewed continuation surface: five assignments and seven
# new turns. Keep these out of BATCHES so first-turn readiness cannot widen.
HISTORY_BATCHES = {
    "pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54": 3,
    "pool-1d1de44dd079e6397bfc8904dd1bb338ff9fb4fe73692e0f0b4498e92ee6042b": 1,
    "pool-b68b33c35acf5ef4be1849ae9b34232b380c36e82e9ae3ebcae0cb6748d96210": 1,
}

if sum(HISTORY_BATCHES.values()) != 5:
    raise RuntimeError("reviewed Sales recovery history census differs")
