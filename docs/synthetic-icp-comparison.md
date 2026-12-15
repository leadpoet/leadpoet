# Miner-funded ICP decision comparison

The matched frontier prospecting evaluation (`lab_arena/collection_ranked_spec.py`) covers the separate 20-lead multi-turn workflow.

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

2. Use the normal releases for the worker, gateway, and measured vault. Verify the new vault image and attestation through its existing deployment procedure. Apply migration 861 through the reviewed migration process. It registers the immutable roster. An operator must still select eligible slots. The existing pool, finalized epoch, release controls, strict public route catalogs and attested miner funding must all be available.
3. Stage the pack in the governed standing worker's existing private Linux offers directory.

   ```sh
   python -m scripts.prepare_collection_experiment icp-fit stage --batch pool-e1230b4a3b15ef6dbf9646881e33235e67ed1b9161f7d46541c4609034b3183d --directory "$OFFERS"
   ```

4. Upon approval for the canary, the database owner admits the four-slot digest, slot count and ceiling to `arena_ops.approved_scopes`. Register the receipt using `arena_ops.register_collection_queue_scope_v1`. The queue operator previews `arena_ops.prioritize_registered_draws(receipt, false)` and then applies the reviewed result with `true`. Pass receipt bytes as a bound text parameter. Check for four verified original exchanges including the Jev response's dated model, provider, native generation ID and actual charge. Resolve any discrepancy before approving the full digest through the same procedure. Previously issued slots keep their original identity.
5. Run `python -m scripts.prepare_collection_experiment icp-fit report` under the existing private evidence-reader configuration. Review both-correct counts per edit, false submissions, missed submissions, completed latency and settled cost. A missing score or a failed call with uncertain billing leaves full cost per correct decision unavailable. Exporters skip this evaluation pack.

The ICP and GTM reports separate verified decisions from failed attempts. `verified_call_cost_microusd` covers only verified results. `failed_settled_microusd` covers confirmed charges on failed or rejected jobs. `failed_billing_incomplete` counts failed jobs with outstanding bills. While that count is positive, the amount is a subtotal, or `null` if no charge is confirmed. Rerun the report after reconciliation to read later receipts. The original score and evidence stay frozen.

## Frontier Sol and Sonnet comparison

Migration 888 adds a matched evaluation-only roster (`pool-f5a432a3fdeddbe348cef434406ca45e589d6d314cad272bfa5735ffed74bd96`) on the same 48 paired single-fact-edit cases using `openai/gpt-6.2-sol` (`azure` strict ZDR) and `anthropic/claude-sonnet-5.5` (`google-vertex/global` strict ZDR) through the attested vault's generic `evaluation_chat_v1` namespace (`15,000` micro-USD per-job ceiling, `$1.44` maximum total inference).

```sh
python -m scripts.prepare_collection_experiment icp-fit plan --frontier --canary --receipt "$PRIVATE/icp-frontier-canary.json"
python -m scripts.prepare_collection_experiment icp-fit plan --frontier --receipt "$PRIVATE/icp-frontier-remainder.json"
python -m scripts.prepare_collection_experiment icp-fit stage --frontier --batch pool-f5a432a3fdeddbe348cef434406ca45e589d6d314cad272bfa5735ffed74bd96 --directory "$OFFERS"
python -m scripts.prepare_collection_experiment icp-fit report --frontier
```

| Scope | Slots | Maximum provider spend | Receipt SHA-256 |
| --- | ---: | ---: | --- |
| Canary, first case on Sol and Sonnet | 2 | $0.03 | `ecd6806197db998722b8cc7a5a437c3ed431e9d57ccd2971425902cdb365a3cd` |
| Remainder | 94 | $1.41 | `36185740a0cf5b7d760a2f8f494a51ced142b383b70b69f14d33fb0aa28a0d87` |

These four rule families support a diagnostic for decision sensitivity. A sales-platform pilot still needs blinded human-reviewed leads, precision at the buyer's actual pursuit capacity, and full workflow cost per accepted lead. The customer benchmark belongs in the private lab panel. [Lab pilot PR](https://github.com/leadpoet/Poet-26B/pull/93) · [OpenRouter Decisions request contract](https://github.com/OpenRouterTeam/typescript-sdk/blob/main/src/models/decisionsrequest.ts)
