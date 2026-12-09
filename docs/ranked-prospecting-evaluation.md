# Matched frontier prospecting evaluation

Measure how many of 20 requested leads Sonnet and Opus can submit correctly on each of the same 36 synthetic campaigns previously run with Inkling Mini and Qwen. The 14 markets, buyer briefs, 32-candidate ranked shortlists, tool budgets, action schemas and native grader are frozen. Each model has 720 requested lead slots. The 36 campaigns are the paired observations. Vertex uses its default temperature. The earlier local models used temperature zero.

The source is Poet-26B commit `eb6e0f79399c87782ad12f0c1749a2e66efb9736`. Only the case identities and hashes belong in Git. The governed worker reconstructs the inputs from protected fixtures and keeps the original exchanges in private evidence storage. Results have evaluation-only status. [Case manifest](../lab_arena/ranked_cases.json)

Offline validation replayed the 1,904 archived Mini calls and 1,232 archived Qwen calls with the new adapter. All 72 campaign scores and all original request digests matched after restoring each local model's original decoding and model fields. The verified baselines are Mini 26/720 and Qwen 18/720. A Claude score requires new provider calls.

| Scope | Jobs | Maximum inference cost | SHA-256 of queue receipt |
| --- | ---: | ---: | --- |
| First matched pair | 2 | $11.66 | `27a527b826147dbe2ed613b192f85f89e30b0f880a9c7f00876a5094cdce8266` |
| Remaining pairs | 70 | $408.10 | `32aba83fc5e520be695b1dfd05a54c0dbb710c472b3d1804c713c9269b482152` |

### December 5 public-action comparison

The first December 4 Sonnet and Opus calls each returned an action and reasoning metadata. The original evaluator stopped before executing either action. Those jobs have no campaign score. Their combined settled Claude inference charge was $0.029448.

The revised manifest sets `response_policy` to `grade_public_actions_v2`. The evaluator executes the public action in `message.content`. Separate provider reasoning fields stay out of the next turn, the scorecard and training exports. Replay still verifies the original private exchange. Total completion tokens and the complete settled bill include reasoning usage. Input hashes, tools, grader, case order and limits match the original comparison.

For this revision append `--public-actions` to each operator command below and supply batch `pool-278d246327e615b545d1c6c16f5999784e8d1f44db49e6227adaabfb33668afd` when staging. Install migration 868 before releasing the matching gateway and worker. The measured vault protocol is unchanged. Register the separately approved two-slot receipt first. The old canaries cannot open this batch.

| Scope | Maximum inference | New receipt SHA-256 |
| --- | ---: | --- |
| First matched pair | $11.66 | `624fb0dfaf3ab5af6231343b47bb7c56270d66271af20a20e8de171d1ae023e8` |
| Remaining 70 | $408.10 | `39059e7a1c60cfe49ac899a03f533e36779f106f9bb9a573bcc6de3bd0c57870` |

Count both original charges against the $420 inference ceiling. Review verified terminal submissions and settled miner bills before releasing the remainder. Read `accepted_lead_difference_vs_mini` with `matched_cases_verified`: each delta is Claude's accepted leads minus Mini's on the same completed pairs. Mini had 1/20 on the first case and 26/720 across all 36. Keep unfinished cases visible as coverage gaps.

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


## December 5 explicit action limit

The first public-action canaries received 19 successful provider replies costing $1.011080. Both ended on a well-formed array containing 26 actions. The schema allows at most 24. Neither model submitted any leads. The earlier $0.029448 and these settled charges both count toward the original $420 inference ceiling.

The bounded version adds “Send at most 24 tool calls per turn. Split larger batches across turns.” to the shared prompt. The new case hashes are calculated against the pinned Poet checkout. The same 36 cases, schema, grader and budgets are retained. Migration 870 limits this new batch to slots 0 and 1. It creates zero queue selections. The old results and their prompt hashes remain available for replay.

```sh
python -m scripts.collection_ranked_prospecting plan --bounded-actions --scope canary --receipt "$PRIVATE/bounded-pair.json"
python -m scripts.collection_ranked_prospecting stage --bounded-actions --batch pool-50a22ff5f7bd980be308923e983292e7966f47c076e73233894e2bc20ad6edf4 --directory "$OFFERS"
```

Preview the exact two-slot receipt `55edf8cd773a9b670bc90be9744035acaec2b0868d0c28e4250c6601aafd06a0` under the existing queue procedure. Carry previous actual charges into the cumulative ceiling before requesting release. Maximum additional inference for the pair is $11.66. Change only the selected pair after the normal gateway and worker release and migration.

For the same Mini case, serve the pinned `thinkingmachines/inkling-2-mini` checkpoint `ed40e7da625f594fc9c4990f5f66be24873c22d7` on loopback under its canonical model name. Verify the serving checkpoint from the launch record. Use the pinned Poet harness and the same subnet checkout on the node.

```sh
python -m scripts.ranked_inkling_canary --harness "$PINNED_POET/harness/campaign-fixtures" --port "$PORT" --output "$PRIVATE/bounded-mini.json"
python -m scripts.collection_ranked_prospecting report --bounded-actions --experiment-inputs "$EXPERIMENT_INPUTS" --mini-canary "$PRIVATE/bounded-mini.json"
```

Transfer the Mini receipt only through approved private storage. The report replays the original actions before computing the paired difference. Without a matched Mini receipt the historical 1/20 is excluded from the difference. Review both verified Claude submissions and their miner bills before any proposal for the 70 remaining jobs. The original full roster ceiling plus the amounts already spent exceeds $420; any future selection must fit the remaining dollars.

## December 8 Gate 0 Mini and Sol roster

Migrations 888 and 891 register the matched bounded-action Gate 0 v2 roster (`pool-c248c10dfb5d95b2232f672659bf8009fe590a202bc3c36956e7e00ef289349d`) across all 36 frozen 20-lead campaigns (`RP-s1`..`RP-s36`) pairing `thinkingmachines/inkling-2-mini` (`primeintellect/flex` strict ZDR, `$0.15` ceiling) and `openai/gpt-6.2-sol` (`azure` strict ZDR, `$3.89` ceiling) on the generic `evaluation_chat_v1` vault namespace.

```sh
python -m scripts.collection_ranked_prospecting plan --gate0 --scope canary --receipt "$PRIVATE/gate0-canary.json"
python -m scripts.collection_ranked_prospecting plan --gate0 --scope remainder --receipt "$PRIVATE/gate0-remainder.json"
python -m scripts.collection_ranked_prospecting stage --gate0 --batch pool-c248c10dfb5d95b2232f672659bf8009fe590a202bc3c36956e7e00ef289349d --directory "$OFFERS"
python -m scripts.collection_ranked_prospecting report --gate0 --experiment-inputs "$EXPERIMENT_INPUTS"
```

| Scope | Jobs | Maximum inference cost | SHA-256 of queue receipt |
| --- | ---: | ---: | --- |
| Canary (`RP-s1` on Mini and Sol) | 2 | $4.04 | `e3285a6f5d4dde2e1359e5ab2e08759b2e7abfb13bdd6b87b6d2477d3b7b3a87` |
| Remainder (`RP-s2`..`RP-s36`) | 70 | $141.40 | `e76f9864f831df7aa0e5e681f7b3f0775b3a379c92111d2a87322c11a04cc47e` |
