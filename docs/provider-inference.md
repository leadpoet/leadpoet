# Miner-funded provider inference

Once the new vault build is approved, a new model, campaign, prompt or output schema can use the same approved inference operation. The gateway authorizes each funded job. Changing where a credential can go or what the vault can do with it requires a new measured release. [Vault release procedure](gamma-lead-order-vault.md#releasing)

| Provider | Miner enrollment | Permitted operation | Funding |
| --- | --- | --- | --- |
| OpenRouter | `leadpoet collection-register --attested-vault --spend-limit-usd 5 --inference-model '*'` | Text chat completions at `openrouter.ai/api/v1/chat/completions` | The existing subnet reservation, revocation and provider-bill checks apply. |
| DecisionModels | `leadpoet decisionmodels-register --spend-limit-usd 5 --model '*'` | None yet. The vault validates EU decision requests for `api.decisionmodels.io/v1/systemone`, then refuses them with `decisionmodels_vault_spend_cap_required`. | Enrollments stay pending. Funding needs a measured release that enforces the miner's total and per-call charge inside the vault, plus gateway proof of payer ownership and settled call cost. |

OpenRouter supports text, structured responses, sampling controls and client-side function calls. An experiment can declare new functions and return their results on the same build. The worker executes those functions. Use a dedicated funding key with paid account-default plugins disabled, since OpenRouter can apply those settings to every request. [Client tool protocol](https://openrouter.ai/docs/guides/features/tool-calling) · [OpenRouter plugin defaults](https://openrouter.ai/docs/guides/features/plugins/overview)

Both examples opt into future models with a total $5 ceiling. Pass a single model ID to restrict consent. OpenRouter miners sign the opt-in on their attested live `sales_sandbox` registration. The vault binds the standing envelope to a hash of that full signed registration and checks it on every call. A miner with an active grant can opt in using `--replace-active` and signing the replacement. [Standing collection enrollment](locked-collection.md#enrollment)

For a new OpenRouter workflow, select and fund a subnet job. Call `prepare_provider_inference` with the lease, sealed envelope, signed registration, exact wire bytes and maximum liability. Reserve the returned request hash and liability under an `inference-` identifier, then dispatch the document through `VaultClient.provider_inference`. The vault fixes the destination and checks the model, price ceilings, token limit, single provider route and privacy settings. The gateway checks the live lease, selected slot, registration, remaining spending authority and reservation. Only a matching authorization for the current vault boot opens the key. Replaying a consumed reservation fails.

The vault signs the request and response digests and the approved liability. The client verifies them before accepting the reply. Campaigns with stricter rules use their own admission checks. The matched Claude run requires replay against the pinned scenario before every paid turn. [Claude evaluation and canary release](ranked-prospecting-evaluation.md#operator-procedure)

## Registered correction teachers

A selected P8 correction uses the existing OpenRouter operation with the measured
`provider_inference.training_chat.v1` capability. It preserves the worker's
`generate-N` identifiers for replay, billing and recovery. The vault derives the
training settings from the request bytes. The gateway verifies the route, effort,
tariff and training permission. PostgreSQL verifies the assigned arm, live lease,
selected slot, signed enrollment and single-use reservation. The response and
any credit observation must match the signed receipt.

**Release this capability once.** The earlier Small-specific vault candidate
from #1696 is superseded. Do not sign that candidate for this path.

1. Keep the affected draws disabled. Check the exact reviewed commit and migration
   digests. Drain outstanding affected leases and keep settlement and privacy reads
   available. Apply 871 then 872 in order through the normal migration process.
   872 adds an owner-controlled pair registry, without registering miners or selecting work.
2. Follow the [vault release procedure](gamma-lead-order-vault.md#releasing) for
   a newly measured build, including both owners' approval. Verify the actual boot,
   pinned identity and training capability. Roll out the matching gateway and worker
   together. Keep the previous deployment pins for rollback.
3. Confirm current route and terms evidence and funded, unrevoked sealed grants for
   **each** arm. Check the operator's Flash/Flex hold before funding the Mini
   source. Migration 810 parks Flash by default. A parked control holds both
   corrections. This release never lifts that hold. A miner may sign for
   just one model or explicitly choose `*`.
   Existing ordinary grants stay ordinary. A successful catalog query is insufficient
   evidence of available funding. Without eligible consent the allocator skips that arm.
4. With separate spending approval, use the [bounded P8 canary](registered-sales-programs.md#inkling-2-small-on-mini-qualification-errors).
   Verify one signed settlement per dispatch, privacy reads, usage, no unresolved
   reservations and the exported checkpoint match before expanding. If any check fails,
   stop selection, drain and reconcile outstanding calls. Disable the registry row
   as owner if necessary. Retain it so the legacy endpoint stays closed. Restore the
   prior paired release only after affected work has drained.

**Adding a compatible teacher.** Review the exact model license, serving terms,
publisher, revision, endpoint, precision and training basis. Add one entry to
`CORRECTION_TEACHERS` in `lab_arena/collection_intake.py` with an existing catalog-approved
control. Mirror the two route pins in a reviewed owner-only registry migration.
Deploy the matching application code and run the catalog, checkpoint, worker and
database tests. The registry cannot give an arbitrary model access to a miner key.
Do not add model names to the measured vault. Changing the destination, authorization
scope, request capabilities or billing boundary still requires a measured release.
This path does not extend Deepline credentials or enable DecisionModels spend.
