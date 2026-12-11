# Reconciling Gamma supplier earnings

Accruals and epoch targets come from `scripts/tool_market_accruals.sql` and `scripts/tool_market_epoch_targets.sql`. What they cannot show:

Verify each reported commitment and reveal against the finalized chain, then inspect the actual `IncentiveAlphaEmittedToMiners` event and UID ownership at the relevant distribution block. Consensus, registration churn, rounding and prices affect received alpha. The event shows total miner incentive. It does not assign each unit of alpha to a specific tool call or distinguish other earnings for a shared UID. The statement leaves `realized_alpha_rao` unknown.

**Missing or disputed delivery.** A missing report can mean a missing acknowledgment of a successful reveal. The signed amount remains reserved against its original epoch for investigation. The software neither marks it paid nor schedules it twice. It has no automatic release of that reservation and no guarantee of a fiat-equivalent minimum. An exceptional reallocation would require independent finalized evidence, a rule for attributing actual incentives where several revenue sources share a UID, and an audited resolution preserving the original target.
