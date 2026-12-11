# Arena improvement reward slots

Slot thresholds, shares, decay and signed-state rules are owned by `lab_arena/rewards.py`,
`leadpoet_canonical/lab_arena_rewards.py` and their tests, including
`tests/lab_arena/reward_slot_kernel_test.py`, `tests/lab_arena/slot_allocation_total_emissions_test.py`,
`tests/lab_arena/weekly_slot_decay_kernel_test.py` and `tests/lab_arena/reward_thresholds_nov10_test.py`.
Empty slots and shares belonging to unregistered hotkeys go to the existing
burn hotkey. Unused shares are not redistributed to other holders.

## Rollout order

Validators must support `allocation_basis: total_emissions` before its gateway
cutover. The dashboard must interpret this mode without multiplying the tier
percentages by the pool a second time.

Validators must support the optional, signed `weekly_slot_decay` clock before
the gateway enables it. Roll out support with the switch off, verify primary,
Rizzo and Yuma have the matching shared parser and weight kernel, then enable
the switch with `configure_lab_arena_production.py --weekly-slot-decay enabled`
through its existing check/apply controls and the canonical gateway release. The clock carries the
verified source hash and promotion epoch for each occupied slot. It
uses the existing accepted-state persistence; no new reward table is needed.
Missing source or promotion proof stops new state issuance instead of inventing
tenure. Already issued states remain available during recovery.
