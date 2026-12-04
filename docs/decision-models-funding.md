# Decision Models funding for SN71

## Proposed use

A miner could fund a second opinion on a company's fit with a buyer's criteria. Decision Models returns a choice and its probabilities. The research agent would receive the choice as evidence. The independent verifier would retain responsibility for assessing the completed job. The existing collection enrollment offers OpenRouter and Deepline for provider-specific research grants. Decision Models enrollment is proposed.

Start with `reax-1.3`, Decision Models' pinned EU text model. The December 3, 2026 catalog lists $0.40 per million billed input tokens. At 1,000 billed tokens per decision, 10,000 decisions would cost $4. Applying the 1.5× rate quoted in the December 3 research terms to that spend would yield a $6 target if every job qualified. The published REAX 1.4 preview was free on that date. Measure actual workload volume, accuracy and billed input tokens before offering funded work. [Model catalog](https://api.decisionmodels.io/v1/models) · [Pricing](https://decisionmodels.io/pricing) · [Existing research terms](https://gateway.subnet71.com/arena/v1/collection/terms?mode=live&task_scope=live_gtm_research&funded_provider=deepline)

## Qualification

The existing [paired ICP study](synthetic-icp-comparison.md) supplies 48 synthetic cases with known answers. Use identical evidence, instructions and action choices to compare REAX with the Jev and Mini arms. Run the first matched pair to check integration. Report false submissions, missed submissions, incomplete responses, latency and cost across the full set. Before paid enrollment, also compare at least 100 previously adjudicated public or synthetic cases representative of the proposed work, with the labels hidden from the provider. Match the incumbent on false and missed submissions and account for every attempted call.

Preview the first pair offline from the repository root:

```sh
python -m scripts.decisionmodels_icp_pilot
```

For an operator-funded run, configure `DECISIONMODELS_API_KEY` through the operator's secret store, then supply a fresh local journal path:

```sh
python -m scripts.decisionmodels_icp_pilot --live --max-cost 0.03 --output reax-pair.jsonl
```

At the checked tariff, the maximum is 0.0229376 in the account currency (USD or EUR) for two calls, before tax. The model caps each call at 28,672 billed tokens. The runner checks the public tariff before dispatch. The provider's per-key spend cap can additionally bound the account debit. Preview all 48 with `--all`; the live full set needs an explicit ceiling of at least 0.5505024 at this tariff. Keep the journal private. Each submitted request has a durable attempt record, and any uncertain outcome stops the run. Reconcile the request against provider usage before starting a separate run. A reported zero and a missing charge are recorded separately.

A `verified` pilot means every selected case produced a valid decision with a consistent reported model version and a known charge, including zero. `positive_charge_calls` counts requests reporting a positive charge. Proof that the miner paid from purchased credit requires separate provider evidence.

## Proposed miner enrollment

Extend `leadpoet collection-register --task-scope live_gtm_research` with `--fund-provider decisionmodels`. The miner would enter a dedicated key in the hidden prompt and sign the provider, permitted operation, lifetime limit, reward terms and data rights using their registered hotkey. Seal the runtime key locally to the attested vault. Reuse the existing registration, receipt, statement and revocation commands. Older signatures authorize only their original provider and operation. [Enrollment](../lab_arena/collection_cli.py) · [Signed grants](../lab_arena/collection_pool.py) · [Provider-scoped funding](../scripts/822-provider-scoped-research-funding.sql)

1. **Validate the grant.** A successful inference proves the key works. The public model list accepts anonymous requests, while balance, usage and key administration require a dashboard session. Establish how the vault can verify the account holder's delegation and identify rewardable paid credit using only a scoped credential. The miner keeps their dashboard credentials private. Provider terms allow product integration and place responsibility for key use on the account holder. [API contract](https://api.decisionmodels.io/openapi.json) · [Provider terms](https://decisionmodels.io/legal/terms)
2. **Bind the call to its payer.** Extend intake and database constraints, the attested vault and the research worker together. Require an authorized job, key fingerprint, unrevoked grant and available reservation. Limit dispatch to the fixed question and `POST https://api.decisionmodels.io/v1/systemone` with EU processing. Check the answering model, model version and any fallback. Pilot material must be synthetic or cleared public company evidence. [Intake](../lab_arena/collection_intake.py) · [Vault](../lead_order_vault/vault.py) · [Worker](../lab_arena/collection_research_pool.py) · [Data handling](https://decisionmodels.io/docs/regions)
3. **Reconcile actual spend.** Reserve the maximum permitted charge before dispatch. Bind provider request ID, model/version, tier, `S1-Charge-Nanos` and `S1-Currency` to the vault-signed receipt. Carry fractions through aggregation to the subnet's micro-USD ledger. Verify paid, free and promotional calls against the provider ledger. Start with verified USD charges. Define the exchange rate and its reservation bound before accepting EUR grants. A timeout keeps its hold. A replay can return a receipt without the answer, so cost recovery and job completion need separate evidence. [Retry contract](https://decisionmodels.io/docs/errors)
4. **Prove the miner journey before opening enrollment.** Check registration, one permitted call, its miner-visible receipt and statement, and revocation with a real paid test key. Concurrent requests must respect the lifetime cap. A retry must settle at most once. A revoked or exhausted key must receive no new calls. Incomplete work, unverified spend and free calls earn no target. These checks apply to new Decision Models grants only.
