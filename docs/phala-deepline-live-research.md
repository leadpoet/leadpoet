# Phala TDX Vault Activation, `live_gtm_research` Standing Pool, and V4 Multi-Stage Chains

This runbook covers the four production capabilities added for Finney SN71 standing post-training and grounded live GTM research:

1. Turnkey Phala Intel TDX vault activation (`scripts/deploy_lead_order_vault.py`),
2. Standing `live_gtm_research` pool enrollment (`OpenRouter` + `Deepline` paid at `1.50x` verified settled spend),
3. V4 multi-stage `"chain"` sandboxes (`P12`–`P15`, 15–35 tool-grounded steps), and
4. Multi-round iterative `bf16` student checkpoints (`--student-revision <40-hex-sha>`) while keeping hosted `fp4` `C3` runs quarantined out of SFT/RLOO targets.

---

## 1. Turnkey Phala TEE Vault Activation (`scripts/deploy_lead_order_vault.py`)

`collection-register` and `collection-topup` automatically seal miner credentials locally to the Intel TDX enclave as soon as `lead_order_vault/deployment.json` is populated.

### Step 1: Build Reproducible Image & Compute `compose_hash`

Build the reproducible image via `.github/scripts/lead_order_vault_build.sh` (or download the `lead-order-vault-<sha>` release artifact) and compute the deterministic SHA-256 `compose_hash` for Base `addComposeHash`:

```bash
python scripts/deploy_lead_order_vault.py compose-hash \
  --compose-file dist/lead-order-vault/docker-compose.yml
```

Or compute the hash directly for a reproducible OCI digest:

```bash
python scripts/deploy_lead_order_vault.py compose-hash \
  --image-digest sha256:<64-hex-digest>
```

### Step 2: Approve on Base & Activate `deployment.json`

After deploying the compose file on Phala Cloud (with `-8080s` TLS passthrough) and approving `compose_hash` on the Base app contract (`addComposeHash`), verify live TDX attestation + Base KMS state and atomically write `lead_order_vault/deployment.json`:

```bash
python scripts/deploy_lead_order_vault.py activate \
  --url https://<app>-8080s.<gateway-domain> \
  --app-id 0x<40-hex-app-id> \
  --kms-contract 0x<40-hex-base-kms-contract> \
  --chain base \
  --expected-compose-hash 0x<64-hex-compose-hash> \
  --verify-live
```

In `--verify-live` mode (the default), `activate`:
- Fetches `kmsInfo()` from `--kms-contract` on Base (when `--kms-root-public-key` is omitted),
- Connects over TLS 1.3 directly to `/v1/identity` and proves TLS terminates inside the enclave (`tls.spki_sha256`),
- Verifies both secp256k1 key chains (`encryption` and `receipts`) back to the KMS root for `app_id`,
- Confirms `registeredApps`, `currentAppEpoch == 0`, and `allowedComposeHashes(compose_hash) == true` on Base, and
- Atomically replaces `lead_order_vault/deployment.json`.

To stage a pre-verified config without network calls (e.g., in CI or air-gapped packaging), pass `--offline --kms-root-public-key <compressed-secp256k1-hex>`.

### Step 3: Check Deployment Status

```bash
python scripts/deploy_lead_order_vault.py status
```

---

## 2. `live_gtm_research` Standing Pool (`OpenRouter` + `Deepline` at `1.50x`)

Existing `sales_sandbox` standing enrollments (`POOL_SCOPE = "sales_sandbox"`) remain 100% unchanged. `LIVE_RESEARCH_POOL_SCOPE = "live_gtm_research"` adds a separate standing consent scope authorizing **both** the miner's OpenRouter key and enrolled Deepline key for grounded B2B sales and GTM research (`research-*` scenarios) at `1.50x` verified settled OpenRouter + Deepline spend.

### Database Cutover

Apply migration `scripts/798-standing-live-gtm-research-pool.sql` (idempotent; preserves all existing `sales_sandbox` grants, leases, and function authorities).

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

Build the train-only case index with `scripts.prepare_collection_research_index`. Run `scripts.run_locked_collection --preflight` with the private batch, prompt, case index and pinned champion/Poet checkouts. Bind its batch ID to the existing operator-approved `ResearchGrant`, exact ICP, registration, model, licensed hosts and allowed Deepline requests. The four deployment receipts are required for funding delegation, zero retention, source reuse and personal data. Keep the same settings and invoke `scripts.run_locked_collection --research-stdio --research-case-index <index> --max-jobs 1` over the authenticated private relay. Research keys must be sealed under the signed research consent. The governor checks normal/reserve priority, balances, lane availability, epoch capacity and the licensed registration before dispatch.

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
