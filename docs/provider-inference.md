# Miner-funded provider inference

Once the new vault build is approved, a new model, campaign, prompt or output schema can use the same approved inference operation. The gateway authorizes each funded job. Changing where a credential can go or what the vault can do with it requires a new measured release. [Vault release procedure](gamma-lead-order-vault.md#releasing)

| Provider | Miner enrollment | Permitted operation | Funding |
| --- | --- | --- | --- |
| OpenRouter | `leadpoet collection-register --attested-vault --spend-limit-usd 5 --inference-model '*'` | Text chat completions at `openrouter.ai/api/v1/chat/completions` | The existing subnet reservation, revocation and provider-bill checks apply. |
| DecisionModels | `leadpoet decisionmodels-register --spend-limit-usd 5 --model '*'` | EU decisions at `api.decisionmodels.io/v1/systemone` | Enrollments stay pending until the gateway can independently verify payer ownership and settled call cost. |

OpenRouter supports text, structured responses, sampling controls and client-side function calls. An experiment can declare new functions and return their results on the same build. The worker executes those functions. Use a dedicated funding key with paid account-default plugins disabled, since OpenRouter can apply those settings to every request. [Client tool protocol](https://openrouter.ai/docs/guides/features/tool-calling) · [OpenRouter plugin defaults](https://openrouter.ai/docs/guides/features/plugins/overview)

Both examples opt into future models with a total $5 ceiling. Pass a single model ID to restrict consent. OpenRouter miners sign the opt-in on their attested live `sales_sandbox` registration. The vault binds the standing envelope to a hash of that full signed registration and checks it on every call. A miner with an active grant can opt in using `--replace-active` and signing the replacement. [Standing collection enrollment](locked-collection.md#enrollment)

For a new OpenRouter workflow, select and fund a subnet job. Call `prepare_provider_inference` with the lease, sealed envelope, signed registration, exact wire bytes and maximum liability. Reserve the returned request hash and liability under an `inference-` identifier, then dispatch the document through `VaultClient.provider_inference`. The vault fixes the destination and checks the model, price ceilings, token limit, single provider route and privacy settings. The gateway checks the live lease, selected slot, registration, remaining spending authority and reservation. Only a matching authorization for the current vault boot opens the key. Replaying a consumed reservation fails.

The vault signs the request and response digests and the approved liability. The client verifies them before accepting the reply. Campaigns with stricter rules use their own admission checks. The matched Claude run requires replay against the pinned scenario before every paid turn. [Claude evaluation and canary release](ranked-prospecting-evaluation.md#operator-procedure)
