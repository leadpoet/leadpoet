# Miner-funded ICP decision comparison

The [matched frontier prospecting evaluation](ranked-prospecting-evaluation.md) covers the separate 20-lead multi-turn workflow.

This SN71 study tests whether Inkling 2 Mini and TypeSafe Jev respond correctly to one change in a buyer rule or a lead record. The 24 synthetic pairs cover a changed rule, a decisive fact, missing evidence with and without a research source, a change in source availability, and an irrelevant fact. Both arms receive identical evidence and four possible actions. No tools contact prospects. The qualification target comes from the synthetic case definition.

Mini uses OpenRouter chat on PrimeIntellect Flex. Jev uses the Decisions API on TypeSafe ZDR. Each request pins a single endpoint and price ceiling, disables fallback and requires zero retention. Each of the 96 one-call jobs has a 500 micro-USD ceiling. The signed sales-sandbox grant funds inference. Its original rate and the epoch reward limits govern miner compensation. Actual provider charges, including failed or unresolved calls, remain in the native ledger.

## Automatic release of selected cases

Migration 865 adds a claim-time release check to the frozen ICP and ranked prospecting studies. Each arm advances through groups of ten distinct cases in frozen order. The operator still selects the funded slots. Running jobs drain before the next group opens. A verified result counts even when the model chooses the wrong sales action. Keep every interruption in the original denominator when reporting coverage.

Three interruptions of the same kind among the last ten completed cases on one arm pause that arm. Ten consecutive interruptions also pause it. Workers finish outstanding jobs, wait 15 minutes from their last completion, then may claim one fresh case from the signed selection. A verified result resumes the arm. A failed probe leaves it held for review. A terminal case with an unresolved charge holds the arm until reconciliation. The gate never reissues a previously claimed slot. The ranked study also requires both original canaries to pass its existing operational checks.

Before and during a rollout, read the owner-only decision for each model. Compare the returned counts with the private study report. An empty selection has no available slots. The existing funding and route checks still apply to every slot shown.

```sql
SELECT model, reason, failure_kind, measured, interrupted, pending, probe_after,
       cardinality(eligible_slots) AS eligible
FROM public.collection_evaluation_release_v1(:'batch_id');
```

`no_dispatch` means the ledger has no vault dispatch for the interrupted case. `http_429`, for example, identifies a recorded HTTP response. `post_dispatch_failure` groups interruptions after dispatch when the ledger provides no specific HTTP error. Use the original job evidence to diagnose the cause. For `probe_failed_review`, review the evidence and fund a corrected, versioned study through the usual approval process.

## Run a bounded comparison

1. Preview the pack offline. Generate each receipt once to a new path in an owner-controlled directory. Keep its exact bytes, including the final newline.

   ```sh
   python -m scripts.prepare_collection_experiment icp-fit plan --canary --receipt "$PRIVATE/icp-canary.json"
   python -m scripts.prepare_collection_experiment icp-fit plan --receipt "$PRIVATE/icp-full.json"
   ```

   | Scope | Slots | Maximum provider spend | Receipt SHA-256 |
   | --- | ---: | ---: | --- |
   | Canary, first pair on both models | 4 | $0.002 | `d6f1549a7f6abba35dd3bb5bea410645d73ac5bf59e73cd4566eba90d2eb8dcc` |
   | Full study, including the canary | 96 | $0.048 | `f6b5d5f29663d177737196ff0b9ee6a6212d0a3d829bd4253adcd570100f51ab` |

   Hold full-scope selection pending the [matched configuration comparison](#compare-jev-and-mini-on-the-same-evidence).

2. Use the normal releases for the worker, gateway, and measured vault. Verify the new vault image and attestation through its existing deployment procedure. Apply migration 861 through the reviewed migration process. It registers the immutable roster. An operator must still select eligible slots. The existing pool, finalized epoch, release controls, strict public route catalogs and attested miner funding must all be available.
3. Stage the pack in the governed standing worker's existing private Linux offers directory.

   ```sh
   python -m scripts.prepare_collection_experiment icp-fit stage --batch pool-e1230b4a3b15ef6dbf9646881e33235e67ed1b9161f7d46541c4609034b3183d --directory "$OFFERS"
   ```

4. Upon approval for the canary, the database owner admits the four-slot digest, slot count and ceiling to `arena_ops.approved_scopes`. Register the receipt using `arena_ops.register_collection_queue_scope_v1`. The queue operator previews `arena_ops.prioritize_registered_draws(receipt, false)` and then applies the reviewed result with `true`. Pass receipt bytes as a bound text parameter. Check for four verified original exchanges including the Jev response's dated model, provider, native generation ID and actual charge. Resolve any discrepancy before approving the full digest through the same procedure. Previously issued slots keep their original identity.
5. Run `python -m scripts.prepare_collection_experiment icp-fit report` under the existing private evidence-reader configuration. Review both-correct counts per edit, false submissions, missed submissions, completed latency and settled cost. A missing score or a failed call with uncertain billing leaves full cost per correct decision unavailable. Exporters skip this evaluation pack.

These four rule families support a diagnostic for decision sensitivity. A sales-platform pilot still needs blinded human-reviewed leads, precision at the buyer's actual pursuit capacity, and full workflow cost per accepted lead. The customer benchmark belongs in the private lab panel. [Lab pilot PR](https://github.com/leadpoet/Poet-26B/pull/93) · [OpenRouter Decisions request contract](https://github.com/OpenRouterTeam/typescript-sdk/blob/main/src/models/decisionsrequest.ts)

## Compare Jev and Mini on the same evidence

The v1 pack measures Mini at 128 output tokens with default reasoning. Keep the 96-slot expansion on hold while that configuration is under review. A catalog listing alone cannot establish that a payer can use a route. Before interpreting a canary, check the original exchanges for the selected provider, exact revision, action, finish reason and charge. Record route refusals and output-limit failures separately.

`icp-fit report` includes `paired_with_jev`. Its coverage partitions the 48 planned cases into both models verified, only Mini verified, only Jev verified and neither verified. Among cases with two verified actions, the four exact-action counts distinguish agreements on the correct action, each model's unique correct decisions and cases both missed. The two verified cost sums use that same subset. A completed edit pair requires a verified decision from both models on both sides of the edit. For spend or reliability across all assignments, use the per-model failure counts and ledger, including unresolved bills. An empty matched subset has zero observations.

For the next development comparison, keep Jev's pinned Decisions request as the common control. On one verified Mini endpoint, replay the same synthetic cases with the existing 128-token request and a 512-token request differing only in the output limit. Compare those with the candidate product configuration (reasoning disabled and a structured four-action response). Treat the structured configuration as a bundle. Freeze the request settings before scoring, and record valid actions, truncation, wrong actions, latencies, cache hits and actual charges. A new route or request shape needs its own batch identity and reviewed vault and budget bindings before miner dispatch. The existing receipts identify v1 only.

For a subsequent synthetic pack, connect three tasks to one buyer brief. Give query generation a frozen corpus of public-style fictional posts with relevant and distractor IDs, then measure retrieval at a fixed depth and query budget. Give Mini, Jev and rules the same qualification evidence, including conflicting and missing facts. For outreach, hold the account evidence constant and score factual support separately from a blinded human preference on writing quality. Within each task, fix upstream evidence for head-to-head attribution. In a separate end-to-end replay, let query results affect downstream decisions and count the total cost per supported accepted lead. Split by brief and account family before generating variants. Keep Jev's decisions as evaluation evidence; independently verified labels and data rights govern any later training export.
