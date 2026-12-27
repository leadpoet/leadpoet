# Miner-funded provider inference

Once the new vault build is approved, a new model, campaign, prompt or output schema can use the same approved inference operation. The gateway authorizes each funded job. Changing where a credential can go or what the vault can do with it requires a new measured release. [Vault release procedure](gamma-lead-order-vault.md#releasing)

| Provider | Miner enrollment | Permitted operation | Funding |
| --- | --- | --- | --- |
| OpenRouter | `leadpoet collection-register --attested-vault --spend-limit-usd 5 --inference-model '*'` | Text chat completions at `openrouter.ai/api/v1/chat/completions` | The existing subnet reservation, revocation and provider-bill checks apply. |
| DecisionModels | `leadpoet decisionmodels-register --spend-limit-usd 5 --model '*'` | None yet. The vault validates EU decision requests for `api.decisionmodels.io/v1/systemone`, then refuses them with `decisionmodels_vault_spend_cap_required`. | Enrollments stay pending. Funding needs a measured release that enforces the miner's total and per-call charge inside the vault, plus gateway proof of payer ownership and settled call cost. |

The OpenRouter option adds permission for one exact chat model or, with `'*'`, every eligible model in the global sales sandbox. This permission shares the grant’s lifetime limit. You cannot raise that limit in place. To replace the grant with the same permission, use `collection-register --replace-registration-id ORIGINAL_ID` with the new total and an explicit `--inference-model`. A plain `collection-topup` does not renew that permission.

The Decision Models command shows the hotkey, model scope, EU region and your provider spending limit before asking for the key. Use a terminal and confirm only the scope you intend to sign. The wildcard `*` covers every model in that region. Enrollment stores the encrypted key and signed consent. It does not enable provider calls.

If confirmation is interrupted, run `leadpoet decisionmodels-statement` with the same wallet, hotkey and gateway. Check the submission ID before signing again. A new registration creates a new ID. To revoke one submission, run `leadpoet decisionmodels-revoke --submission-id SUBMISSION_ID` and check for `revoked` with that ID.

The request flow is owned by `lead_order_vault/provider_inference.py` and `VaultClient.provider_inference` in `lab_arena/lead_orders/vault_client.py`.

Use a dedicated funding key with paid account-default plugins disabled, since OpenRouter can apply those settings to every request. [OpenRouter plugin defaults](https://openrouter.ai/docs/guides/features/plugins/overview)

## Registered correction teachers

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
