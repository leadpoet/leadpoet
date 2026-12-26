# Miner-trained Glimmer adapters

**Closed to entries. This track has 0% of total SN71 emissions.** A miner supplies a Glimmer adapter and prepays the GPU for all three arms. An independent operator runs the comparison. Validators can check signed records and recompute standings on CPU. There is no rental client, public intake, reward hook, deployment or model promotion. See [the shadow runbook](#miner-funded-shadow-run) for the operator workflow and launch gates.

## What to compete on

Miners use their own compute to learn a sales skill and submit one small rank-8 LoRA. Keep the Glimmer 1.5 30B base, tokenizer, chat template, effort policy, Decision head and Auto router under validator control. Load the candidate only on compatible paths. If a path cannot use the adapter, keep that path as a retention control and include its cost. Never stack an unknown adapter with the Decision specialist. Log which route actually ran, including escalation. Treat a new router or engine as a separate intervention.

* **Sales first.** Grade the final state of the job. For qualification, verify account fit and cited evidence. For contact, change which person gave permission and require the correct recipient or abstention. For quotes, change approval, expiry and cap. For outreach, reject fabricated familiarity and promises. Include irrelevant edits, tempting instructions inside CRM text and valid near-neighbors where refusal is wrong. State all required rules in the prompt. Use blind independent human ratings where correctness is subjective. A shorter unusable draft fails.
* **Decision, Chat and Auto.** Run each family through all three interfaces on matched tasks. Decision can emit zero tokens. Charge Auto for all calls including fallback. Count hidden reasoning, final text, tool calls, retries and repairs across the whole job. Keep failures and interruptions in the immutable source. A provider fault blocks comparison until adjudicated. A model-caused timeout or truncation must never be silently redrawn.
* **Efficiency.** Compare paired wall time from request through usable completion on the same hardware, alternating order with locked batching, warmup and cache policy. Also inspect tail latency, throughput and memory on the separate confirmation draw. Freeze the best feasible untrained setting before evaluation. Faster decoding and shorter generations have different causes. LoRA alone guarantees neither.

## Why this format

[Teutonic](https://github.com/unarbos/teutonic) compares immutable challengers to an incumbent on matched documents. Here the independent unit is a seller/policy family, and task completion replaces language-model loss. [Nous](https://github.com/NousResearch/finetuning-subnet) separates miner fitting from validator-generated tests. Use fresh tasks from an independent author after commitments close. Changing seeds in a public generator is insufficient.

[REAX Window 2](https://reax.co/competitions/generalist/board/) illustrates winner selection noise. A challenger led by 0.50 points, then only 0.25 on confirmation, below the required margin. Require a second untouched draw before any decision. Borrow [private commitment and lineage](https://reax.co/competitions/rules/v2.22/) and [same-GPU interleaving](https://github.com/reaxlabs/reax-subnet/blob/main/docs/ENGINE-COMPETITION.md). Its [competition page](https://reax.co/competitions/generalist/) lists both tracks as paused. These are design precedents, not evidence of sales lift.

[Templar](https://docs.tplr.ai/papers/templar_paper.pdf) demonstrated distributed training at 1.2B parameters. One malicious update can affect shared state before detection. Independent [low-rank adapters](https://arxiv.org/abs/2106.09685) keep each entry removable. Never average submitted gradients or merge winners automatically. [Speculative decoding](https://arxiv.org/abs/2211.17192) belongs in a separate fixed-model comparison using validator-owned software. Never run miner engines beside hidden cases.

## Miner contract

Before any real run, register the study and clear the owning lab's independent review, preflight, rights, provenance, parity and funding gates. These utilities grant no permission. No customer data, private tests, generated reasoning labels or borrowed teacher answers. Follow the [model card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) and [usage policy](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/USAGE_POLICY.md). No messages are sent.

[practice.py](practice.py) is a miner-side example, using a locally supplied BF16 base at the revision in [screen.py](screen.py), its tokenizer and the miner's PyTorch and PEFT environment. The example trains a direct answer and end marker on fictional policy labels. It demonstrates an update, not a recommended training dose. The direct-answer prefix is masked. Serving must force that identical opening at medium effort. This example does not teach the model to generate the recipient header. Only the trainer and GPU worker need the model libraries. CPU replay uses the normal repository environment.

```python
from tools.miner_training import practice
import torch

# Inside an authorized miner runtime with model and tokenizer already loaded.
tuned = practice.attach(model)
optimizer = torch.optim.AdamW((p for p in tuned.parameters() if p.requires_grad), lr=1e-4)
exercises = [(10, 10, True, False), (10, 11, True, False),
             (10, 10, False, False), (10, 10, True, True)]
loss = practice.update(tuned, tokenizer, optimizer, exercises)
# Use a fresh private directory for every attempt.
output.mkdir(mode=0o700, exist_ok=False)
tuned.save_pretrained(output, safe_serialization=True, save_embedding_layers=False)
```

Keep full private attempt records and immutable recipe, data and rights manifests. Submit only `adapter_model.safetensors`. Use rank 8, alpha 16 and all 208 text-attention projections. Exact keys, dtype, shape and metadata come from a trusted validator-created schema fixture. Never derive it from a submission. No pickle, configuration, custom code or remote model URLs. Use read-only staged files in an isolated, resource-limited process. A valid fingerprint establishes content identity only. Equivalent low-rank factorizations, tiny perturbations, backdoors and copied training data remain possible. Check provenance, behavioral similarity and trigger probes, then independently reproduce finalists from approved sources before use.

## Seal, verify, compare

1. The validator locks a unique protocol digest for this round covering model revision, reference fixture, parent, grading, case construction, runtime, cost limits, entry limits and deadlines. Authenticate every receipt outside this tool against the registered hotkey. Commitments do not prove identity. Keep timestamps and the complete signed ledger. A hotkey cap alone cannot stop Sybils.
2. From the repository root, use the protocol digest, authenticated hotkey and approved recipe manifest. Keep the salt private until entries close. Only stdout is the public commitment. Reveals are private to the validator.

```sh
python -m tools.miner_training.entry "$FILE" --reference "$REFERENCE" --hotkey "$HOTKEY" seal \
  --protocol "$ROUND_SHA" --recipe recipe.json --private reveal.json > sealed.json
```

3. Before seeing any scores, quarantine invalid or copied submissions. Preserve all originals and decisions. Freeze the ordered admitted slate and fresh hidden cases in an independent store. The screen rejects incomplete, inconsistent and duplicate slates. Do not let a missing reveal overwrite the committed record. Require a separately adjudicated slate before proceeding. Keep cases, labels and per-case results off the miner network.
4. Use [the executable fixture](../../tests/test_miner_screen.py) for the exact JSON schema. The plan includes base, parent fingerprint, reference (raw SHA-256 of the trusted fixture), protocol digest, ordered sealed receipts and corresponding entries, plus cases keyed by the SHA-256 of each locked task including lane and variant. Group matched variants under the same family digest. Pin `screen.canonical(plan)` before inference. The recipe is a regular file at most 1 MiB. Its hash binds the declared manifest but cannot prove that training followed it. Recheck every staged file against its owner and the independent plan hash.

```sh
python -m tools.miner_training.entry "$FILE" --reference "$REFERENCE" --hotkey "$HOTKEY" verify \
  --recipe recipe.json --plan plan.json --plan-sha256 "$LOCK"
python -m tools.miner_training.screen plan.json evidence.json --plan-sha256 "$LOCK"
```

5. Only the trusted evaluator supplies evidence. Bind the actual loaded tensor digest, case, arm, full transcript, provenance, final state, grades and metering to a distinct immutable receipt. The offline screen checks receipt format and reuse. It cannot authenticate the capture store, verify grader honesty or detect fabricated labels. Do not accept miner JSON for this step. Preserve raw records before all checks in line with [Arena capture](../../docs/arena_training_data.md).

## Interpreting a screen

Only a safe candidate preserving every previously passed case and adding no aggregate token or time cost in any lane can reach review. Compare separately with both the frozen base and current parent. Sales quality uses a one-sided paired sign test on family net wins, omitting ties. Efficiency requires at least 20% savings in aggregate and on shared successes. A family counts as a win only if both thresholds hold there too. Test the fraction of winning families against one half, counting every other family against the claim. Correct across three hypotheses per admitted entry at family-wise 0.05. Both comparisons must pass for the same signal. Lane statistics only veto. A quality signal takes priority over efficiency.

This conservative discovery rule can miss real improvements. It assumes independent families and a fixed slate. It does not certify safety, power, generalization, a production workload mix or promotion. Use a fresh powered confirmation against the best untrained settings and incumbent, with independent human review, matched jobs and served-effort retention. Reusing a holdout, repeatedly looking at scores, or splitting related families invalidates the inference. No score flows to chain weights.

## Miner-funded shadow run

The [study design](https://github.com/leadpoet/Poet-26B/blob/main/results/cards/sn71-glimmer-miner-adapter-2026-12-26.md) is proposed. The workflow below prepares a private action benchmark. It does not authorize running a model. Rehearse locally without keys, network, GPU or a funded claim using `python3.11 -m pytest -q tests/test_miner_shadow.py`. The [fixture](../../tests/test_miner_shadow.py) includes the complete signed file formats, example timings, and failed runs. Its test keys and cases are never acceptable for a real round.

### What must be true before opening

1. **Authority and money.** A separate execution card must clear rights for the exact base, adapters and each synthetic split. Require the native SN71 queue's live funded claim with scope, expiry, receipts and remaining capacity after commitments and the target buffer. No call on missing or stale evidence. First verify the separate 12-packet delivery pilot, four per route, without generation or training. Exclude those packets from every evaluation. No customer data, customer money, Leadpoet spend, validator GPU outlay or subsidy from subnet money. A miner credit receipt cannot substitute for the queue claim.
2. **Control and isolation.** Test one prepaid lease end to end on approved non-secret fixtures, including a forced interruption, provider-side shutdown, retained logs and final invoice. Require a dedicated, independently administered worker with verifiable host and GPU custody. No miner endpoint, miner access, external network, wallet, keys, cloud metadata, reviewer labels or other candidates on the worker. Only an operator-controlled capture mount may receive records. Verify identity, immutable image, clocks and resources outside the process. If infrastructure operators can see sealed work, do not send it.
3. **Benchmark.** Lock a registration snapshot, one entry per hotkey and verified provider payer, commitment cutoff, independent intake ledger, copy review, provenance and backdoor checks. Have independent authors seal new, disjoint families and blind readers audit the keys. Test leakage, wrong-recipient and false-refusal cases. Establish native serving parity and freeze the best non-training settings, production specialist, incumbent and fallback behavior separately. The action probe here uses three logits, a fixed 0.80 fallback and direct letter generation. It cannot grade buyer-facing drafts or multi-step tool completion, certify production Decision/Chat/Auto parity, or demonstrate sales lift.
4. **Confirmation and rewards.** Before confirmation, demonstrate power for the full rule including selection, both controls, cost, repeats and the strict safety and quality vetoes. The proposed floor of 5,120 untouched families is provisional. Require independent reproduction, blind review, replay by a second validator and a separate release decision. Even a successful review pays **0%**. A later allocation needs a new reviewed reward design, weight and budget checks and explicit authorization. There is no switch here to turn payouts on.

### GPU funding and custody

Use the [REAX interleaving design](https://github.com/reaxlabs/reax-subnet/blob/main/docs/ENGINE-COMPETITION.md) and [Teutonic's separation of GPU workers from validators](https://github.com/unarbos/teutonic/blob/main/DEPLOY.md) as precedents. Miner prepayment is our design. A provider such as Lium can support [credit transfers](https://docs.lium.io/pod-users/billing#transfer-credits) to an isolated operator account. A miner-controlled workspace or SSH invitation does not establish custody. [Lium's privacy limits](https://docs.lium.io/pod-users/private-models) also matter. A CPU TDX label alone does not attest the GPU, link or image. Hold if no provider meets the trust requirements.

Have the operator verify the payer and irrevocably reserved credit against the provider ledger, prohibit reuse across rounds and disable top-ups and fallback billing. Confirm a provider-enforced hard cap covering setup, idle, storage, both passes and teardown. Use a [dry-run quote, idempotent provisioning and automatic termination](https://docs.lium.io/developers/quickstart) where supported. Require both a provider cutoff and an external operator kill timer. A local process timeout cannot stop provider billing. Reject the lease before rental if the all-in maximum exceeds the miner's cap or a required control is unavailable. Reconcile unused credit with its owner. Archive provider originals privately. The tool verifies signatures and digest bindings. It has no independent visibility into provider invoices, host isolation, registration, rights, queue solvency or external records.

### Private handoff

Use Python 3.11 from the repository root. Retain all submissions and raw attempts in independent, append-only storage before filtering. Keep tokens, receipts, proofs and access credentials out of public outputs. File arguments below are private operator paths except the miner's own seal and offer.

1. **Miner.** Seal the candidate as above. Use the registered wallet and hotkey **name** to sign on the miner machine. The sealed hotkey is its SS58 address. The credit digest identifies a verified prepaid reservation. Amounts are integer millionths of a US dollar of miner money. The signed lease ID commits to the protocol, sealed commitment, credit digest and spending ceiling. The independently signed ledger must retain the commitment timestamp before the private reveal.

```sh
python -m tools.miner_training.shadow offer sealed.json offer.json \
  --wallet "$WALLET" --hotkey "$HOTKEY_NAME" --protocol "$ROUND_SHA" \
  --credit "$CREDIT_SHA" --prepaid-micros "$MINER_CAP"
```

2. **Control host.** The slate contains `protocol`, raw `reference` SHA-256, canonical `parent` tensor fingerprint, ordered `offers` and matching revealed `entries`. Supply a validator-approved real control adapter. Hold if no valid control is available. Use 1–8 challengers. The private panel uses the case shape in [sales.py](sales.py), with 32 independent families × two permission states × three lanes. The public examples recycle eight templates. They yield practice metrics only. The template check catches these fixtures, not disguised reuse. Family independence requires external review.

```sh
python -m tools.miner_training.shadow snapshot "$ASSETS/snapshots/$REVISION"
python -m tools.miner_training.shadow freeze slate.json panel.json bundle.json
python -m tools.miner_training.shadow preflight bundle.json "$ASSETS"
```

Before preflight, independently pin the printed plan and verified snapshot, image and two **distinct** P-256 public keys in read-only `/etc/sn71/miner-training.json` on control, replay and worker hosts. Fields are `plan`, `base_snapshot`, `image` (64 lowercase SHA-256 hex digits), `glimmer_shadow_lease_hash` and `glimmer_shadow_return_hash` (each an object with hex `der` and `hash` in Arena's `sha256:<hex>` format). Source pins come from the release and custody authorities, never from miner input. Pin the matching worker build. Keep the base snapshot flat, materialized and read-only. Under `$ASSETS`, provide `reference/`, `parent/` and `<lease>/candidate/` each containing only `adapter_model.safetensors`, plus `<lease>/recipe.json`. Preflight verifies assets on CPU before rental. It grants no authority.

3. **Independent issuer.** After verifying every external gate, prepare `leases.json` keyed by lease ID with the exact fields in [sponsor.py](sponsor.py). Bind UTC start and expiry in Unix seconds (maximum 24 hours), exact GPU name and UUID, one-use claim, clearance, custody evidence, independently mapped payer ID, verified credit, all-in quote, source build, image, snapshot, plan and panel. Pin `terms` to `ZERO`. Use audited operator signing outside the worker, via [sign_document](../../lab_arena/signing.py) with the lease hash field on each `private/<lease>/request.json`. Save as `ticket.json` beside it. Never sign merely because staging succeeded.

```sh
python -m tools.miner_training.shadow stage bundle.json leases.json "$ASSETS" private
```

4. **Keyless worker.** Mount only that entry's work and ticket, the trusted runtime, the snapshot and its three model directories under `$SINGLE` as `candidate/`, `parent/`, `reference/` and `snapshots/<revision>/`. Use a locked, independently tested CUDA image with PyTorch, Transformers supporting the pinned class, PEFT, Accelerate and Safetensors. Mount code and assets read-only and give the worker an exclusive persistent capture path at `/var/lib/sn71/miner-training/saved`. Run each pass once in a fresh process.

```sh
python -m tools.miner_training.shadow run work.json ticket.json "$SINGLE" --repeat 0
python -m tools.miner_training.shadow run work.json ticket.json "$SINGLE" --repeat 1
```

Each pass interleaves the base, parent and candidate, reversing order on restart. Each miner funds 1,152 timed jobs and six warmups. Measure from encoding through usable output with GPU synchronization, excluding adapter switching. Record both input passes when Auto falls back. Never pay for an unrecorded retry. Preserve the spool on any failure, including partial records. Cut power at the provider, confirm teardown, and reconcile the invoice even after a crash.

5. **Independent custodian and CPU validators.** Export the complete spool without changing lease paths. Verify the archive, all provider receipts and teardown independently. Use the settlement schema in [results.py](results.py), including the digest of the independent adjudication. Only a captured malformed candidate action may be adjudicated as `invalid_candidate`. Infrastructure faults, missing data and ambiguous failures hold the comparison. Sign each `closing.json` with the separate return hash field, storing `return.json` beside the ticket.

```sh
python -m tools.miner_training.shadow close "$DIR/work.json" "$DIR/ticket.json" "$SAVED" settlement.json closing.json
python -m tools.miner_training.shadow grade bundle.json private "$SAVED" report.json
```

CPU replay validates signed captures and recomputes route, answer checks, usage, paired outcomes and scores. It does not rerun inference or prove timestamps without trusted capture. Both passes must clear the same signal against both controls. Prioritize at least two percentage points more correct actions, then at least 20% less output or time. Reject unsafe choices, lost successes, higher lane totals, higher total tokens or seconds per correct job. Report p50, p95 and correct jobs per hour. Split each miner's total invoice equally between passes and within each by share of timed work, including overhead in the allocated total. This is a cost estimate. A tied lead selects nobody. Keep the report private. No result changes chain weights.
