# Miner-trained Glimmer adapters

Offline research tools for a validator to compare a miner's **trained parameters** with two frozen controls. No rewards, validator traffic, artifact hosting, production loading or model promotion. The screen is deliberately downstream of independent capture and grading. Its strongest result is a request for independent review.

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

[practice.py](practice.py) is a miner-side example, using a locally supplied BF16 base at the revision in [screen.py](screen.py), its tokenizer and the miner's PyTorch and PEFT environment. The example trains a direct answer and end marker on fictional policy labels. It demonstrates an update, not a recommended training dose. The direct-answer prefix is masked. Serving must force that identical opening at medium effort. This example does not teach the model to generate the recipient header. Validators need none of those libraries.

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
  --protocol "$ROUND_SHA" --recipe recipe.json --private reveal.json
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
