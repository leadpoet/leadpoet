"""Reviewed first-turn Sales 1000 recovery offers for native readiness checks."""

from __future__ import annotations

from lab_arena import ranked_campaign as ranked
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

# Only these four history children have a reviewed no-send attempt-2 path.
# The remaining fifth child is intentionally attempt-1-only.
HISTORY_REPLACEMENT_ATTEMPT2_SLOTS = frozenset({
    ("pool-1d1de44dd079e6397bfc8904dd1bb338ff9fb4fe73692e0f0b4498e92ee6042b", 0),
    ("pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54", 0),
    ("pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54", 1),
    ("pool-b68b33c35acf5ef4be1849ae9b34232b380c36e82e9ae3ebcae0cb6748d96210", 0),
})
HISTORY_ATTEMPT1_ONLY_SLOTS = frozenset({
    ("pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54", 2),
})

# This additive amendment keeps the original reviewed plan digest intact.
# Native claims for replacement attempts must return the same amendment hash.
REPLACEMENT_AMENDMENT = {
    "schema": "sales-1000-recovery-replacement-amendment-v1",
    "reviewed_plan_sha256": REVIEWED_PLAN_SHA256,
    "replacement_slots": [
        {"batch_id": "pool-1d1de44dd079e6397bfc8904dd1bb338ff9fb4fe73692e0f0b4498e92ee6042b", "slot": 0},
        {"batch_id": "pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54", "slot": 0},
        {"batch_id": "pool-8300e75e24f9c71c7256bc10af6640dd1f159a554bdede594cdff6ecd26a5f54", "slot": 1},
        {"batch_id": "pool-b68b33c35acf5ef4be1849ae9b34232b380c36e82e9ae3ebcae0cb6748d96210", "slot": 0},
    ],
    "attempt": 2,
    "prior_attempt": 1,
    "prior_status": "failed",
    "prior_artifact_sha256": None,
    "proof_builder": "arena_ops.sales_recovery32_replacement_proof_v1(text,bigint)",
    "required_zero_counts": ["prior_call_count", "prior_dispatch_count", "prior_receipt_count"],
    "history_bound_continuation": True,
    "fifth_history_slot_attempt": 1,
}
REPLACEMENT_AMENDMENT_SHA256 = ranked.digest(REPLACEMENT_AMENDMENT)

if len(HISTORY_REPLACEMENT_ATTEMPT2_SLOTS) != 4 or len(HISTORY_ATTEMPT1_ONLY_SLOTS) != 1:
    raise RuntimeError("reviewed Sales recovery replacement census differs")
if HISTORY_REPLACEMENT_ATTEMPT2_SLOTS | HISTORY_ATTEMPT1_ONLY_SLOTS != {
    (batch, slot) for batch, count in HISTORY_BATCHES.items() for slot in range(count)
}:
    raise RuntimeError("reviewed Sales recovery replacement slots differ from history roster")
if REPLACEMENT_AMENDMENT_SHA256 != "38f692f2835baac9bc1bf822aa5158720f0c9ffde68ef0401d605ba2685a899b":
    raise RuntimeError("reviewed Sales recovery replacement amendment differs")
if HISTORY_REPLACEMENT_ATTEMPT2_SLOTS != frozenset(
    (item["batch_id"], item["slot"]) for item in REPLACEMENT_AMENDMENT["replacement_slots"]
):
    raise RuntimeError("replacement allowlist differs from the frozen amendment")
