# Matched frontier prospecting evaluation

Measure how many of 20 requested leads Sonnet and Opus can submit correctly on each of the same 36 synthetic campaigns previously run with Inkling Mini and Qwen. The 14 markets, buyer briefs, 32-candidate ranked shortlists, tool budgets, action schemas and native grader are frozen. Each model has 720 requested lead slots. The 36 campaigns are the paired observations. Vertex uses its default temperature. The earlier local models used temperature zero.

The source is Poet-26B commit `eb6e0f79399c87782ad12f0c1749a2e66efb9736`. Only the case identities and hashes belong in Git. The governed worker reconstructs the inputs from protected fixtures and keeps the original exchanges in private evidence storage. Results have evaluation-only status. [Case manifest](../lab_arena/ranked_cases.json)

Offline validation replayed the 1,904 archived Mini calls and 1,232 archived Qwen calls with the new adapter. All 72 campaign scores and all original request digests matched after restoring each local model's original decoding and model fields. The verified baselines are Mini 26/720 and Qwen 18/720. A Claude score requires new provider calls.

| Scope | Jobs | Maximum inference cost | SHA-256 of queue receipt |
| --- | ---: | ---: | --- |
| First matched pair | 2 | $11.66 | `27a527b826147dbe2ed613b192f85f89e30b0f880a9c7f00876a5094cdce8266` |
| Remaining pairs | 70 | $408.10 | `32aba83fc5e520be695b1dfd05a54c0dbb710c472b3d1804c713c9269b482152` |

Each Sonnet job is capped at $3.89 and each Opus job at $7.77. A fully used roster consumes at most $419.76 in inference. Miner rewards use the signed 1.30× rate and the existing epoch limits. The $420 authorization applies to Claude inference.

## Operator procedure

After both original canaries, migration 865 releases the selected remainder in groups of ten cases per model. The owner can inspect each arm's hold reason, pending jobs and next probe time. [Release policy and readback](synthetic-icp-comparison.md#automatic-release-of-selected-cases)

1. Generate both receipts locally. Their slot sets are disjoint. Compare both hashes and ceilings with the table.

   ```sh
   python -m scripts.prepare_collection_experiment ranked-prospecting plan --scope canary --receipt "$PRIVATE/claude-canary.json"
   python -m scripts.prepare_collection_experiment ranked-prospecting plan --scope remainder --receipt "$PRIVATE/claude-remainder.json"
   ```

2. Release the reviewed gateway, worker and matching attested vault. Apply the reviewed database migration through the existing owner process. Only a change to the measured vault's credential handling, permitted egress or request protocol requires its reproducible build and Safe signatures. The case bank, model revisions and prices live outside the measured vault. Verify the deployed identity before accepting keys or dispatching. [Vault release procedure](gamma-lead-order-vault.md#releasing)
3. Install the pinned Poet checkout under the worker's private `experiment-inputs/ranked-prospecting/<commit>/` directory next to its offers directory. Mount the same read-only checkout at the gateway and set `LAB_ARENA_RANKED_HARNESS` to its `harness/campaign-fixtures` directory. The gateway replays the previous model actions in the pinned simulator and checks the complete next request before authorizing a charge. Stage the pack after all 36 initial inputs validate.

   ```sh
   python -m scripts.prepare_collection_experiment ranked-prospecting stage --batch pool-cdee88411edaf34cfb9253409c5296d564935aeaf0d4bd493682514521a6c8aa --directory "$OFFERS"
   ```

4. Use the established `arena_ops.approved_scopes`, `register_collection_queue_scope_v1` and `prioritize_registered_draws` procedure for the **canary receipt only**. Preview before applying. Require both jobs to reach terminal submission, replay successfully with the original responses and have a settled miner bill. A missing or unresolved bill keeps the remaining 70 on hold. Review both canary results before prioritizing the remainder. [Queue procedure](synthetic-icp-comparison.md#run-a-bounded-comparison)
5. Read the scorecard with `python -m scripts.prepare_collection_experiment ranked-prospecting report --experiment-inputs "$EXPERIMENT_INPUTS"`. Compare verified accepted leads, violations and settled cost on matched completed cases. Incomplete runs reduce coverage. Report both completed coverage and the original denominator before using results to choose a training experiment.

DecisionModels REAX uses its own provider credential and discrete decision API. Its earlier ICP evaluation and these multi-turn Claude campaigns answer different questions. DecisionModels keys require separate miner consent. The provider's public inference credential alone cannot verify the account funding source or the settled cost of an individual call. [DecisionModels API reference](https://decisionmodels.io/docs/api/reference) · [DecisionModels ICP pilot](https://github.com/leadpoet/leadpoet/pull/1656)

After the gateway release and migration 864, miners can run `leadpoet decisionmodels-register --spend-limit-usd 5` with their wallet and hotkey options. The example sets a $5 ceiling. The CLI verifies the vault identity, prompts privately for the key and sends the encrypted envelope with signed consent for REAX 1.3 in the EU. The miner can check it with `leadpoet decisionmodels-statement` and withdraw consent with `leadpoet decisionmodels-revoke --submission-id <uuid>`. A pending enrollment authorizes zero paid calls. The $420 Claude budget has a separate scope.

Use `--model MODEL_ID` to restrict enrollment to another model, or explicitly pass `--model '*'` to allow future models on the same EU inference endpoint under the same research scope and spending ceiling. The chosen scope appears on the miner's statement. Each funded experiment still needs its own authorized jobs.
