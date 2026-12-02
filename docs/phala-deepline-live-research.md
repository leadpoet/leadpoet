# Phala TDX Vault Activation, `live_gtm_research` Standing Pool, and V4 Multi-Stage Chains

This runbook covers the four production capabilities added for Finney SN71 standing post-training and grounded live GTM research:

1. Turnkey Phala Intel TDX vault activation (`scripts/deploy_lead_order_vault.py`),
2. Standing `live_gtm_research` pool enrollment (`OpenRouter` + `Deepline` paid at `1.50x` verified settled spend),
3. V4 multi-stage `"chain"` sandboxes (`P12`–`P15`, 15–35 tool-grounded steps), and
4. Multi-round iterative `bf16` student checkpoints (`--student-revision <40-hex-sha>`) while keeping hosted `fp4` `C3` runs quarantined out of SFT/RLOO targets.

---

## 1. Activate and verify the Phala TDX vault

Build the vault using the existing **Lead-order vault release** workflow. Take the OCI digest from its reproducible `release.json`. Use the [Phala production dstack 0.6.5 image](https://cloud.phala.com/dstack/0.6.5) and the [published Base KmsAuth proxy](https://github.com/Phala-Network/phala-pay/blob/a851670d6c6835dd1b936160edbfb88a5ffe8d5f/deploy/onchain-kms.json).

1. Prepare the app through Phala with the release's exact Docker Compose YAML, Base KMS, sealed `LEAD_ORDER_VAULT_CALLER_TOKEN`, private logs/sysinfo, the pre-launch script set to exactly `NOOP_PRE_LAUNCH_SCRIPT` and TLS passthrough to port 8080. Attach it to the existing Safe-owned DstackApp `0xcE60D7B49d8871A2a1277Fc5835704434145BB15`. Save the **exact serialized app-compose JSON** from provisioning. If using `phala cvms attestation --json`, extract the string with `jq -jer '.compose_file'` to preserve its bytes. Review the complete envelope and check its hash against Phala's proposed on-chain transaction. The CLI checks the embedded YAML against this repository's template rendered with the reproducible OCI digest.
2. Have the app owner, the 2-of-2 Safe `0x1CdeB07437b4ABE4c5D7714641f6d3b319F37aA1` on Base, approve the reviewed hash (and the node's device, if new) and confirm registration. See "Releasing" in `docs/gamma-lead-order-vault.md`. Configure the existing caller secret through the operator credential path.
3. For hardware verification, use the official dstack 0.6.5 `dstack-verifier` executable on a trusted operator host, or preload its reviewed image with `docker pull --platform linux/amd64 ghcr.io/dstack-tee/dstack-verifier:0.6.5@sha256:a8f4d606ec53bbbf05bb128d618de1de8fbe2f0b8679d326b34710260a290ca4`. The verifier needs access to Intel collateral and dstack's OS measurements. The CLI invokes Docker with `--pull=never` when a local verifier executable is unavailable.

```sh
python scripts/deploy_lead_order_vault.py compose-hash \
  --app-compose prepared-app-compose.json --image-digest "$RELEASE_DIGEST"

python scripts/deploy_lead_order_vault.py activate \
  --url "$TLS_PASSTHROUGH_ORIGIN" --app-id "$APP_ID" \
  --kms-contract 0x2f83172A49584C017F2B256F0FB2Dca14126Ba9C \
  --app-compose prepared-app-compose.json --image-digest "$RELEASE_DIGEST" \
  --expected-compose-hash "$OWNER_APPROVED_HASH"

python scripts/deploy_lead_order_vault.py status --verify-live
```

At startup the vault requests a dstack V1 attestation binding both public keys and its fresh TLS key to the measured workload. Activation checks the full Intel TDX quote, current TCB status, event log, production OS measurement, application ID, compose hash and measured KMS CA. It also verifies both key signatures, TLS key possession, the app registration and current Base approval. Only a successful check writes the deployment file. Distribute these public pins through the existing release process. `--offline` previews the configuration without activating it.

Miners verify the published boot TLS key on their live connection. After a restart, a client with the full verifier can authenticate the new boot automatically. Re-run activation and publish the refreshed pins so other miners can enroll without installing that verifier. A pending verification fails before the CLI reads credentials. Plain `status` reports the local configuration. `status --verify-live` also checks the serving vault and current Base approval.

---

## 2. `live_gtm_research` Standing Pool (`OpenRouter` + `Deepline` at `1.50x`)

Existing `sales_sandbox` standing enrollments (`POOL_SCOPE = "sales_sandbox"`) remain 100% unchanged. `LIVE_RESEARCH_POOL_SCOPE = "live_gtm_research"` adds a separate standing consent scope authorizing **both** the miner's OpenRouter key and enrolled Deepline key for grounded B2B sales and GTM research (`research-*` scenarios) at `1.50x` verified settled OpenRouter + Deepline spend.

### Independently funded provider calls

For a single-provider grant, read the published terms using
`leadpoet collection-terms --mode live --task-scope live_gtm_research --fund-provider deepline`.
Pass the same scope and provider, the returned `--accept-terms` hash, and the lifetime
`--spend-limit-usd` to `collection-register`. The OpenRouter variant needs its runtime
and read-only management keys. The Deepline variant needs only its own runtime key.
Both require the verified Phala deployment. Existing two-key and sandbox enrollments
keep their original scope and terms.

For new cases, the manifest compiler accepts `--independent-payers` in place of named
registration/hotkey/coldkey arguments. It still needs the licensed training index, the
original ICP and operator approvals, permitted operations and hosts. The governor picks
normal before reserve for **each provider**, using verified available wallet funds and
remaining signed room. Private balance checks can restore an idle or replenished grant
before a new paid claim. An unreadable or stale balance cannot win a new assignment.
Each request, delayed receipt, private statement and reward share remains attributable
to the key that paid. The sum of reward shares equals the normal verified job target.

### Database Cutover

Apply migration `scripts/798-standing-live-gtm-research-pool.sql` and, for separate providers, `scripts/822-provider-scoped-research-funding.sql` (idempotent; preserves all existing `sales_sandbox` grants, leases, and function authorities).

### Miner CLI Commands

1. **Inspect `live_gtm_research` terms:**
   ```bash
   leadpoet collection-terms --mode live --task-scope live_gtm_research
   ```
2. **Enroll `OpenRouter` + `Deepline` keys (requires the configured and verified Phala TDX deployment):**
   ```bash
   export OPENROUTER_API_KEY="sk-or-v1-..."
   export OPENROUTER_MANAGEMENT_KEY="sk-or-v1-..."
   export DEEPLINE_API_KEY="dl_..."

   leadpoet collection-register \
     --mode live \
     --task-scope live_gtm_research \
     --spend-limit-usd 250 \
     --accept-terms <terms_sha256>
   ```
   (You may also pass `--deepline-key` or enter keys interactively at the masked prompt.)
3. **Atomically top up an active `live_gtm_research` grant:**
   ```bash
   leadpoet collection-topup \
     --task-scope live_gtm_research \
     --spend-limit-usd 500 \
     --accept-terms <terms_sha256>
   ```

### Run and export a licensed case

Use a private batch file outside the sales offer directory. The runner accepts one frozen case, one model and one explicitly licensed registration per invocation. The authenticated validator relay is the existing `scripts.collection_research_worker`. The private batch has these fields:

```json
{
  "schema": "collection.licensed-research-pool.v1",
  "mode": "live", "task_scope": "live_gtm_research",
  "payment_rule": "verified_actual_cost_v1",
  "terms_sha256": "sha256:3b6ed7b701f34933db3e7ff01597761584fe1b89e1fc8ad8496d3ecfbca5783d",
  "registration_id": "<licensed enrollment UUID>",
  "scenario_id": "<research-case ID from the frozen train-only case index>",
  "model": "<approved generator model ID>", "budget_microusd": 25000,
  "research_index_sha256": "<64-hex canonical JSON hash of private index>",
  "seed": "<unique private run name>"
}
```

Build the train-only case index with `scripts.prepare_collection_research_index`. To compile hash-bound `collection.licensed-research-pool.v1` packs, matching `collection.research-grant.v1` pins, scoped `LAB_ARENA_COLLECTION_RESEARCH_GRANT_*` environment files, and validated `--worker-commands` bundles in one step, run:

```bash
python -m scripts.prepare_collection_experiment prepare-live-research \
  --research-index /private/research-index.json \
  --prompt /private/prompt.json \
  --registration-id "$LICENSED_REGISTRATION_UUID" \
  --miner-hotkey "$MINER_SS58" \
  --owner-coldkey "$OWNER_SS58" \
  --approvals-file /private/approvals.json \
  --license-spec /private/case-licenses.json \
  --expires-at "$EXPIRES_UNIX" \
  --output-dir /private/live-research-packs
```

This example prepares packs only. To also generate runnable relay command files, supply the deployed SN71 checkout on each host (`--gateway-runner-repo` and `--validator-runner-repo`), the gateway index, prompt, champion and Poet repository paths plus the validator champion checkout, root filesystem, dependencies and work directory (see `prepare-live-research --help`). Use absolute paths on the corresponding hosts, and set `--gateway-remote-dir` when the deployed bundle has a different location. The base environment file stays on the gateway. The generated environment files contain only the mode, grant path and grant hash.

Run `scripts.run_locked_collection --preflight` with the private batch, prompt, case index and pinned champion/Poet checkouts. Bind its batch ID to the existing operator-approved `ResearchGrant`, exact ICP, registration, model, licensed hosts and allowed Deepline requests. The four deployment receipts are required for funding delegation, zero retention, source reuse and personal data. Keep the same settings and invoke `scripts.run_locked_collection --research-stdio --research-case-index <index> --max-jobs 1` over the authenticated private relay. Supply one private `--worker-commands` file per licensed pack to `scripts.collection_relay` and set `--workers` to run independent packs concurrently. Each gateway command uses its own approved grant file and hash. Research keys must be sealed under the signed research consent. The governor checks normal/reserve priority, balances, lane availability, epoch capacity and the licensed registration before dispatch.

The native grade compares the full submitted company record with verified evidence from the frozen case. A verified success or failure with a complete capture and fully settled charges earns 1.5× actual miner spend. Uncovered claims stay in private storage pending native verification. Use `python -m scripts.collection_batch export --batch <private-batch> --prompt <private-prompt> --output <new-private-zip>` on a completed batch. The archive keeps the positive or negative label with the original consent and journal hashes. Licensed source material stays in the private evidence store.

---

## 3. V4 Multi-Stage Chain Sandboxes (`P12`–`P15`)

`lab_arena/collection_programs.py` now admits `"grader": "chain"` in `validate_catalog_entry`, alongside `"posting"`, `"qualification"`, `"outreach"`, and `"native"`.

- `P12`–`P15` 15–35 step GTM chain sandboxes register via `scripts/collection_program_sources.py admit-sandbox` using the same six signed gate witnesses as V3 sandboxes.
- Exact-state counterfactual failure recovery (`C4`, `_locked_mistake`) and worker completion verification (`collection_worker.py`) treat `"chain"` sandboxes with the same committed-state semantics as `"outreach"` and `"native"`.

---

The frozen builder must include the V4 task subtree and its exact `docs/v4-gtm-chains-charter.md` Git object. The native reference solver and the negative controls can run offline. Enabling a production family also requires original qualifying teacher/student records and an independently signed registry entry for its exact training partition. A registry entry for another family cannot establish those facts.

## 4. Multi-Round Iterative `bf16` Student Checkpoints (`--student-revision`)

By default (when `--student-revision` is omitted), `import_collection_student.py`, `collection_program_sources.py`, and `freeze_sales_sandbox.py` strictly enforce the untuned foundation pin in `APPROVED_STUDENTS` (`thinkingmachines/inkling-2-mini` @ `ed40e7da625f594fc9c4990f5f66be24873c22d7` or `qwen/qwen3.5-4b` @ `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`).

For Round `N >= 1` post-training loops, pass `--student-revision <40-char-lowercase-hex-sha>` to admit a merged `bf16` checkpoint of an approved student architecture:

1. **Sign local `bf16` node `C3` rollouts & `C4` failure checkpoints:**
   ```bash
   python -m scripts.collection_program_sources sign-students \
     --family P12 \
     --producer poet-round1 \
     --student-revision <round1_bf16_sha40> \
     --runs /path/to/poet-rollouts/index.json \
     --private-key /path/to/trainer.key \
     --champion-repo /path/to/champion \
     --poet-repo /path/to/Poet-9B \
     --output /path/to/signed-round1-nodes
   ```
The signer reads Poet’s original `settings.json` and each run’s `student.json` alongside the native files to verify the checkpoint identity. Select one active model and revision per training freeze. Prior signed runs remain in the archive.

2. **Freeze Round `N+1` training arms (`A1`/`A2`/`A3`/`A4`/`A8`/`A14` + `S1`–`S3`):**
   ```bash
   python scripts/freeze_sales_sandbox.py freeze \
     --export-root /path/to/exports \
     --output /path/to/frozen-round2 \
     --student-model thinkingmachines/inkling-2-mini \
     --student-revision <round1_bf16_sha40> \
     --node-bundle /path/to/signed-round1-nodes \
     --champion-repo /path/to/champion \
     --poet-repo /path/to/Poet-9B
   ```

Hosted `fp4` subnet `C3` failure-mining runs (`primeintellect/fp4`) carry `origin="hosted_quantized_student"` in the frozen case map and remain quarantined out of positive `bf16` SFT and RLOO arms (`A1`, `A2`, `A3`, `A10`, `A12`, `A13`, `A14`).
