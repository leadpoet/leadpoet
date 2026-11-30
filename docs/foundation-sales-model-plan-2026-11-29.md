# Audit Summary & Foundation Sales Model Plan (`Inkling-2-Mini` + Phala Subnet)

**Date:** November 29, 2026  
**Repositories Audited:** `leadpoet/Poet-9B` (`9eff248`) and `leadpoet/leadpoet` (`683b6a05e`)

**Scope and status:** This is a research proposal, not a replacement for signed
funding terms or the C1–C6/A1–A14 collection plan. PR #1458 adds pinned Inkling
student compatibility, optional short-reasoning materialization and safer
enrollment tools. Explicit per-run spending caps remain required because the
proposed defaults can be below the broker's first-call reservation. It does not activate a hosted student
route, retire existing funding modes, replace the queue, launch
new experiments or implement the proposed Inkling preference/RL trainer. Under
the user's November 29 correction, migration 795 restores 1.5× for new assignments
and enrollment terms; already assigned jobs retain their recorded rate.
Gamma remains separate. Proposed trainer changes below require their own
implementation and evaluation; collecting a trace does not establish a model gain.

---

## 1. Executive Summary: What Happened & Where Things Stand

1. **No malicious sabotage by Claude Fable or Opus, but real code bugs and SFT limits:**
   - Core gradient math, LoRA merging, and serving parity in `Poet-9B/train_lora.py` and `Poet-9B/node/train_inkling.py` are clean and verified (`T0(b)` logprob gap `< 0.003` nats; stock HF `Trainer` in `STD` reproduced `T4`; `ANC4` KL-anchoring stopped `Q4G`'s collapse; closed models were excluded from targets).
   - **Unintentional bugs confounded specific runs:** `--keep-reasoning` in `Poet-9B/render.py` left `<think>...</think>` unsupervised (`trained=False`) while `FINDINGS.md` falsely claimed those tokens were in `E`'s loss (`E` and `Q4R` trained on oracle DeepSeek thoughts as input, then ran with untrained self-thoughts at eval); `32K`/`112K` token cuts stripped `94%`/`50%` of final answers; and live sales-set evals omitted `presence_penalty=1.5`.
   - **Reported experimental result:** The tested unanchored off-policy SFT settings (`lr = 2e-5` to `2e-4`) regressed on the reported narrow synthetic/Arena evaluations. Anchoring to base (`ANC4`, `BETA = 4`) reduced that regression (`0.700` vs `0.721`). These results motivate controlled follow-up experiments; they do not prove that all off-policy SFT on simple traces cannot add capability.

2. **Current `leadpoet` + `Poet-9B` `v3` state is over-engineered in the wrong places and targeting the wrong base model:**
   - **The Phala TEE vault itself is clean (~1,100 LOC):** [lead_order_vault](gamma-lead-order-vault.md) seals miner OpenRouter and Deepline keys inside Intel TDX with Base KMS attestation and signed receipts so plaintext keys never hit Leadpoet workers.
   - **The surrounding `collection_*` state machine is bloated (~41.6K LOC, 471 commits in 5 days, SQL migrations up to `789`):** Content-addressed frozen packs, `12.5x` over-reserved slot caps (`$0.10` reserved for `$0.008` runs), and non-resetting lifetime grants stranded 36 miner keys at ~5% of daily emission (`$174` total enrolled) while leaving **9 of 14 training arms at `0` rows**.
   - **Wrong student pinned in code + active `v3` bugs:** Both repos previously hard-pinned `Qwen/Qwen3.5-4B` ([collection_programs.py](../lab_arena/collection_programs.py), `Poet-9B/harness/gtm-tasks/student_v3.py`), stripped `<think>` on 13/14 arms in [freeze_sales_sandbox.py](../scripts/freeze_sales_sandbox.py) while Stage 1 eval (`Poet-9B/harness/gtm-tasks/candidate_trials.py`) hardcoded `enable_thinking: True`, left `</think>` unsupervised in `A6` (`Poet-9B/render.py`), and omitted reward centering in `A14` (`Poet-9B/node/train_preferences.py`).

> [!IMPORTANT]
> **Strategic Pivot:** Commit to **`Inkling-2-Mini`** (`26B` total / `3.4B` active per token) as the single base model, keep the **Phala TDX vault + cost-plus miner emissions** as the data engine, strip out rigid frozen-pack/lifetime-cap friction, and shift data + training from **off-policy SFT on 3-turn tables** to **KL-anchored Step-DPO and Centered-Advantage GRPO on multi-stage GTM chains and live research**.

---

## 2. Why `Inkling-2-Mini` Is the Clear Base to Build On

Untuned `Inkling-2-Mini` (`ed40e7da625f594fc9c4990f5f66be24873c22d7`, `3.4B` active parameters/token) already outperforms untuned and tuned `Qwen3.5-4B` and `Qwen3.5-9B` by a massive margin across every GTM benchmark (`Poet-9B/FINDINGS.md`):

| Model | Active Params / Token | Stage Tasks | Front Chains | Unseen Families | Back-Half Chains (Hardest) | Research Success v2 |
|---|---:|---:|---:|---:|---:|---:|
| **`Inkling-2-Mini` (Untuned, local vLLM)** | **3.4B** (`26B` MoE) | **1.000** | **0.948** | **0.969** | **0.774** (`24/57` full pass) | **0.715** |
| `Qwen3.5-9B` (Untuned, hosted) | 9.0B | 0.741 | 0.732 | 0.767 | 0.463 (`3/57` full pass) | — |
| `Qwen3.5-4B` (Untuned, local vLLM) | 4.0B | 0.701 | 0.721 | 0.667 | 0.289 (`0/57` full pass) | — |
| `DeepSeek V4.1 Flash` (Teacher ceiling) | Frontier MoE | 0.989 | 0.971 | 0.996 | 0.948 (`46/57` full pass) | 0.998 |

### Why Earlier Inkling Trains (`INK-B`, `INK-R2`, `EI1`) Regressed — and How We Fix All Four Causes
1. **Zero KL anchor + `10x` too high learning rate:** `INK-B`, `INK-R2`, and `EI1` ran unanchored SFT at `lr = 2e-4`, `rank = 32` (`Poet-9B/node/node2/ei1-node2.sh`). On Qwen, even `lr = 2e-5` collapsed (`0.721 -> 0.144`) until `BETA = 4` KL-anchoring (`ANC4`) completely eliminated the drift (`0.700`). Inkling never got a KL-anchored run.
2. **Stripped reasoning destroyed chain stability:** Stripping Inkling's `<|content_thinking|>` caused `INK-B` and `Arm a` to loop (`2.4x` model calls). Keeping concise reasoning (`<= 128` tokens) in `Arm b` beat `Arm a` by **`+0.130` (`95% CI [+0.02, +0.24]`)** on back-half chains (`Poet-9B/results/gtm-tasks/reasoning-arms-2026-11-24.txt`).
3. **Zero negative signal on Inkling's actual failure modes:** SFT only pushes up observed tokens; it never penalizes Inkling's specific mistakes (skipping `stop_sequence`, over-calling search, misreading multi-hop state).
4. **Hosted 4-bit API ≠ local weights:** Hosted OpenRouter Inkling scored `0.563` vs local vLLM's `0.715` (`Poet-9B/FINDINGS.md`). Student rollouts must come from the **exact pinned weights on vLLM**, not degraded 4-bit third-party endpoints.

---

## 3. Simplifying `leadpoet/leadpoet`: Keep Phala + Emissions, Cut the Friction

Miners authorize provider spending in exchange for SN71 emission targets. The restored target is `1.5x` verified eligible provider spend. At the existing `90%` epoch budget ceiling, `$1,000` of emission can authorize about `$600` of eligible calls before price and settlement effects. Phala custody requires an actually deployed and verified vault; configured support alone does not establish live custody. **Keep the security core and signed spending controls.**

```mermaid
flowchart LR
    Miner["SN71 Miner (OpenRouter + Deepline Keys)"] -->|"Seal to TDX Enclave"| Vault["Phala TDX Vault (lead_order_vault ~1.1K LOC)"]
    Queue["Dynamic Standing Task Queue (PostgreSQL)"] -->|"Lease Next Priority Task"| Worker["Parallel Collection Workers (16 to 64 lanes)"]
    Worker -->|"Encrypted Envelope + Job MAC"| Vault
    Vault -->|"ZDR No-Fallback Call + Signed Receipt"| Providers["OpenRouter Teachers + Deepline B2B Tools"]
    Vault -->|"Verified Cost Receipt"| Ledger["Epoch Cost-Plus Ledger (1.5x Eligible Spend -> Validator Weights)"]
    Nodes["1-2 GPU Nodes (vLLM Inkling-2-Mini Exact Pin)"] -->|"On-Policy 8x Rollouts + Failure Forks"| Queue
    Worker -->|"Verified Traces & Fork Corrections"| Freeze["Dataset Export -> Inkling RL / Step-DPO"]
```

### What to Keep Unchanged
- **Phala Intel TDX Key Vault ([lead_order_vault](gamma-lead-order-vault.md)):** Make `--attested-vault` (`LAB_ARENA_STANDING_VAULT=1`) the **single standard path** for miner credentials. Plaintext keys never enter Leadpoet servers; Base KMS attestation and monotonic per-key receipt sequence numbers let miners audit every cent spent.
- **Cost-Plus Verified Emission Payouts:** New assignments receive `1.5x` actual settled eligible provider cost, for complete verified passes and failures. Previously assigned jobs retain their recorded rate. The existing governor and final allocation rules remain authoritative. They do not guarantee a fixed alpha payment or eliminate the documented proportional scaling when epoch targets exceed the available pool.
- **Strict Train/Test Partition Guards:** Keep test seeds (`101–299`), held-out sandboxes (`V3-H1`, `V3-H2`), and the 640-chain benchmark sealed outside training.

### Four Concrete Simplifications in `leadpoet/leadpoet`
1. **Retire legacy credential & pricing modes:** Deprecate the parallel AWS KMS credential path, fixed-quote pilot calibration (`collection_batch prices`), daily slot-count limits (`1–6`), and legacy comparison/correction scopes once current grants finish. Have **one** enrollment flow (`collection-register --attested-vault`) and **one** payout rule (standing pool cost-plus).
2. **Replace immutable batch hash-chains (`pool-<sha256>.json`) with a Dynamic Priority Queue:**
   - Right now, changing a model cap, swapping a throttled provider route (`deepinfra/fp8` -> `coreweave/fp8`), or adding scenarios requires witness batches, `route_parent` pointers, and new SQL migrations (`783`–`789`).
   - Instead, version **sandbox/task definitions** in the registry, and let an operator enqueue `(sandbox_rev, scenario_id, task_type, allowed_routes[], max_cost_microusd, priority)` rows directly into PostgreSQL. Route failover across pre-approved ZDR distillable endpoints (`deepinfra`, `coreweave`, `mistral/zdr`) should happen automatically in the broker without mutating batch IDs.
3. **Stop Stranding Miner Keys (Fix Reservations & Top-Ups):**
   - **Right-size reservations:** Set pre-call reservation to `max(2.5 * p95_model_task_cost, $0.015)` instead of flat `$0.10` on `$0.008` runs — immediately unlocking `4x–5x` more throughput from existing miner balances.
   - **Support rolling daily caps or 1-command signed limit increases:** Let miners sign `--daily-spend-usd 25` (resetting every 24h up to their OpenRouter key limit) or replace their active cap in 1 command (`collection-register --spend-limit-usd 50 --replace-active` / `collection-topup`).
4. **Enforce Mandatory 50-Case Pre-Flight Gates in CI/CLI Before Any Queue Insertion:**
   - Never allow `existing_approved_native_family` bypasses ([sandbox_programs_v3.json](../lab_arena/sandbox_programs_v3.json)). Every new or edited sandbox must pass: (a) independent visible-only rule solver `200/200`, (b) lazy-policy `0%` check, (c) `DeepSeek V4 Pro >= 90%` on 50 seeds, and (d) **untuned `Inkling-2-Mini` pass rate between `15%` and `70%`** (if Inkling already passes `> 70%`, the task is too easy to buy at volume).

---

## 4. Detailed Data & Training Plan for `Inkling-2-Mini`

### Phase A: What Data to Generate (Targeting Where Inkling Actually Fails)

Untuned `Inkling-2-Mini` already aces 3-turn single-tool tasks (`1.000` stage, `0.948` front chains). Buying 50,000 more runs on `P7`–`P10` wastes emissions on problems Inkling already solves or tiny 200-pattern tables. **Focus 100% of new data on Inkling's `0.774` back-half chain and `0.715` live-research gaps:**

| Stream | Where It Runs | What It Produces | Why It Lifts `Inkling-2-Mini` |
|---|---|---|---|
| **1. On-Policy Inkling Rollout Groups (`8x` per case)** | **1–2 Dedicated GPU Nodes** (pinned `vLLM` nightly + `ed40e7da...` weights, concise thinking ON) | Groups of `8` authentic Inkling trajectories graded by deterministic code checks; keep **frontier cases where Inkling passes `1` to `6` of `8` (`12.5%–75%`)**. | Zero quantization/teacher mismatch. Directly exposes Inkling's own passing reasoning vs its own looping/suppression mistakes on the exact same prompt. |
| **2. Exact-State Counterfactual Forks (`C4` on Inkling Mistakes)** | **Miner Subnet via Phala (`OpenRouter`:** `DeepSeek V4 Pro`, `Kimi K3.1 Pro`, `Qwen3.8-27B`**)** | On cases where Inkling passes `0/8` or `1/8`, rewind to the exact failing step (`branch_runs.locate`) and have 2 open teachers continue from Inkling's state (`2` tries each, keeping concise CoT `<= 200` tokens). | Teaches capabilities Inkling lacks *at the exact state Inkling gets stuck*, supervising **1 deciding turn** instead of overwriting Inkling's style across 30 turns. |
| **3. Multi-Stage Chain Sandboxes (`P11` + `P12`–`P15`)** | **Node (`8x` Inkling) + Subnet (`C4` forks)** | 3-to-6 stage workflows (`12–30` tool calls): account qualification -> contact discovery -> alias/consent deduplication -> `stop_sequence` suppression -> CRM commit, with **empty search results, conflicting dates, and distractor sister companies**. | Directly mirrors the `front` and `back-half` chain failure modes (`stop_sequence` drops and search-miss loops) with deterministic millisecond grading. |
| **4. Grounded Live B2B Research Traces (`Deepline` + `OpenRouter`)** | **Miner Subnet via Phala (`Deepline` + `OpenRouter`)** | Real web/company sourcing & verification trajectories verified by deterministic URL/quote/date grounding checks (already supported by Phala `lead_order_vault`'s Deepline proxy!). | Targets the `0.715 -> 0.90+` research-success gap on messy real-world HTML/API responses that synthetic tables never replicate. |

---

### Phase B: Building the `Inkling-2-Mini` Post-Training Stack (`Poet-9B`)

Right now `Poet-9B/node/train_preferences.py` and `Poet-9B/node/train_anchor.py` only support Qwen. Build **`node/train_inkling_post.py`** on top of verified `Poet-9B/node/train_inkling_r2.py` (`--group-experts`, verified `< 0.0001` loss gap) with three core upgrades:

#### 1. Add Token-Level Forward-KL Anchoring to Untuned Inkling
At every supervised token position `at` (typically `100–600` tokens on a deciding turn, even when context is `32K`), compute base Inkling logits with LoRA disabled (`lora_scale = 0`, forward-only `torch.no_grad()`, **no extra backward pass**):

$$\mathcal{L}_{\text{token}}(t) = \mathcal{L}_{\text{task}}(t) + \beta \, D_{\text{KL}}\!\left(\pi_{\text{base}}(\cdot \mid x_{<t}) \,\|\, \pi_{\theta}(\cdot \mid x_{<t})\right)$$

- Use gentle optimization: `lr = 1e-5` to `2e-5` (`10x` lower than `INK-B`/`EI1`'s `2e-4`), `rank = 16`, `alpha = 16`, `10%` linear warmup, `BETA = 1.0` to `4.0`.
- **Keep concise `<|content_thinking|>` (`<= 200` tokens) AND its closing `<|message_end|>` token supervised** on every trained turn (matching `render_inkling.py`'s `return_assistant_tokens_mask=True`).

#### 2. Implement Exact-State Step-DPO (`pairs` mode for Stream 2 & On-Policy Pass/Fail Forks)
For a shared multi-turn prefix $x$ where `chosen` action $y^+$ (either Inkling's own passing branch or a verified teacher continuation) succeeded and `rejected` action $y^-$ (Inkling's failing turn) broke a check:

$$\mathcal{L}_{\text{Step-DPO}} = -\log \sigma\!\left(\beta_{\text{DPO}}\left[\log \frac{\pi_\theta(y^+ \mid x)}{\pi_{\text{base}}(y^+ \mid x)} - \log \frac{\pi_\theta(y^- \mid x)}{\pi_{\text{base}}(y^- \mid x)}\right]\right) + \beta_{\text{KL}} \, \overline{D}_{\text{KL}}(\pi_{\text{base}} \,\|\, \pi_\theta)$$

- **Why single-step fork DPO beats full-trajectory DPO on Inkling:** Only the branching turn (`~150–400` tokens) is supervised, avoiding length bias, preventing `32K` answer-truncation loss (`T0(c)`), and fitting comfortably in single-GPU memory up to `40K+` prefixes.

#### 3. Implement Centered-Advantage Offline & Online GRPO / RLOO (`groups` mode for Stream 1)
For a group of $K = 8$ on-policy Inkling rollouts $\{y_1, \dots, y_8\}$ with deterministic verifier rewards $\{r_1, \dots, r_8\} \in [0, 1]$ (skipping zero-variance groups where $\max_i r_i = \min_i r_i$):

$$A_i = r_i - \frac{1}{K - 1}\sum_{j \neq i} r_j, \qquad \mathcal{L}_{\text{RLOO}} = -\frac{1}{K}\sum_{i=1}^K \frac{A_i}{|y_i|}\sum_{t \in y_i} \log \pi_\theta(y_{i,t} \mid x, y_{i,<t}) + \beta_{\text{KL}} \, \overline{D}_{\text{KL}}(\pi_{\text{base}} \,\|\, \pi_\theta)$$

- Unlike the buggy `reward_step` in `train_preferences.py`, **failing/partial-credit rollouts ($r_i < \bar{r}$) get negative advantage ($A_i < 0$)**, directly pushing down Inkling's probability of repeating failed searches or leaving suppressed leads contactable.
- Once verified offline, wrap this in a **2-node Online GRPO loop** (Node A: `vLLM` Inkling generating 8-rollout groups on multi-stage chains; Node B: `train_inkling_post.py` stepping RLOO/GRPO and syncing LoRA weights every `50` steps).

---

### Phase C: Explicit Dec 1 Execution Order & High-Power Paired Evaluation Protocol

**Plan Consolidation Decision (Nov 30):** On **Dec 1**, node hours run **only this `Inkling-2-Mini` screen** (`Poet-26B/node/run_dec1_inkling_screen.py`), superseding the 14-arm `Qwen3.5-4B` training sweep in `sandbox-plan-v3-2026-11-28.md` while directly putting the subnet's `1.50x` `C1`/`C2`/`C4` open-teacher data (`S1.jsonl`, `S2.jsonl`) to work on `Inkling-2-Mini`.

#### Stage 0 — Mandatory Untuned + `A15` Probe Gate (*Before* Any Gradient Step)
1. **Score untuned `bf16` `Inkling-2-Mini` (`INK-Base`, `3` repeats, matched decoding)** across held-out sandboxes (`V3-H1`, `V3-H2`, `contact-P9`, `contact-P10`, `P11`), **`back-chains`** (`0.774` vs `0.948`), **`research-v2`** (`0.715` vs `0.998`), and **`V4-HELDOUT` vs `V4-HELDOUT-NOCOMPACT`** (paired compaction A/B).
2. **Score `INK-Rules` (`A15`, no training)** via `Poet-26B/harness/gtm-tasks/learned_rules.py` (`fit` -> `draft` -> `pick` -> `test` on `P9` and `P10`).
3. **Headroom Gate:** Any sandbox where untuned `INK-Base` passes `>= 85%` is marked **saturated** — no GPU `C3` rollout hours are spent pairing non-existent failures on saturated sandboxes.

#### Stage 1 — Matched-Budget `Inkling-2-Mini` Screen (`train == eval` decoding)
1. **`INK-Base`:** Untuned `Inkling-2-Mini` (`3` seeded repeats on the exact same `vLLM` server).
2. **`INK-Rules` (`A15`, no training):** Dev-picked prompt working rules drafted from Inkling's own `P9`/`P10` fit failures. If `INK-Rules` beats `INK-Base`, every trained arm must also beat `INK-Rules`.
3. **`INK-Teacher-KL` (`S1.jsonl`, `BETA = 4`, `lr = 2e-5`, `--reasoning-cap 200`):** KL-anchored SFT on the subnet's verified `C1`/`C2`/`C4` open-teacher passes (`freeze_sales_sandbox.py materialize --arm S1 --keep-short-reasoning`).
4. **`INK-ANC-EI`:** KL-anchored SFT (`BETA = 4`, `lr = 2e-5`, short CoT kept) on Inkling's own `bf16` passing runs from mid-difficulty (`2–6/8`) non-saturated tasks.
5. **`INK-StepDPO`:** KL-anchored exact-state Step-DPO combining subnet `S2.jsonl` (`C4` teacher continuations) with on-policy `bf16` pass-vs-fail forks.
6. **`INK-RLOO`:** Centered-advantage RLOO + KL anchor on `8x` on-policy `bf16` Inkling rollout groups.

**Noise-Aware Paired Promotion Rule (`stats.paired` + Holm Step-Down):**
- Paired per-item differences and standard errors across identical `(panel, unit)` IDs (raw unpaired `pass_rate` comparisons are rejected).
- Zero Holm-significant regression across held-out sandboxes, **`back-chains`**, and **`research-v2`** (`>= 0.65` floor).
- Pooled `95%` paired lower bound `> 0` over both `INK-Base` and `INK-Rules` (`A15`). Multi-round iterative RL (`run_iterative_inkling_rl.py` Round 2+) and paid subnet `V4` (`P12`–`P15`) enrollment remain locked until Round 1 clears this gate.

---

## 5. Concrete Execution Roadmap

### Step 1 — Immediate Cleanup & Unblocking (Days 1–2)
- **Subnet (`leadpoet`):**
  1. Reuse the existing ledger and immutable manifests. Use Phala automatically only when its deployment verifies, retain explicit per-run caps that cover broker reservations, and enable `reconcile-v3 --include-c2` for bounded exact-state variant corrections. The atomic `--replace-active` / `collection-topup` path changes one grant without revoking working funding on a failed replacement. Do not activate the rejected $0.015–$0.035 default-cap proposal.
  2. Register `Inkling-2-Mini` (`ed40e7da...`) as a first-class canonical student in [collection_programs.py](../lab_arena/collection_programs.py) and [collection_node_runs.py](../lab_arena/collection_node_runs.py) for signed GPU-node bundles (`C3` & `C4` failure checkpoints), and export subnet multi-variant passes, forks/pairs, and non-zero-variance 8-run reward groups (`S1`, `S2`, `S3`) in [freeze_sales_sandbox.py](../scripts/freeze_sales_sandbox.py). **Do not** route student `C3` runs through degraded 4-bit OpenRouter providers.
  3. Run the 50-case Inkling pass-rate gate on `P7`–`P11`; cap spend on any sandbox Inkling already passes `> 70%`, and fast-track `P11` + 3 new multi-stage chain sandboxes (`P12`–`P14`).
- **Trainer (`Poet-9B`):**
  1. Build `node/train_inkling_post.py` (KL-anchored SFT, Step-DPO, and centered-advantage RLOO on `Inkling-2-Mini`, keeping concise `<|content_thinking|>` + `<|message_end|>`).
  2. Run unit tests + a 20-step loss/KL/logprob parity check (`T0(b)`) before launching any full run.

### Step 2 — Targeted Data Collection (Days 2–4)
- Spin up **1–2 GPU nodes** serving pinned `Inkling-2-Mini` on `vLLM` nightly: collect `8x` rollouts across `P11`+, multi-stage training chains (`seeds >= 3007`), and harder `P7`–`P10` strata (~`8,000–12,000` rollouts in `< 24` hours).
- Export Inkling's `0/8` and `1/8` failure checkpoints into the Phala-backed miner queue (`C4` at 40–66 worker lanes) so miner OpenRouter keys generate `~4,000–8,000` verified multi-teacher exact-state corrections, while starting Phala-metered `Deepline` + `OpenRouter` grounded B2B research collection.

### Step 3 — 4-Arm `Inkling-2-Mini` Screen & Online RL Scale-Up (Days 5–8)
- Run `INK-Base`, `INK-ANC-EI`, `INK-StepDPO`, and `INK-RLOO` (`2` checkpoints each, matched token budget) and score on `Back-Half Chains`, `Front Chains`, `P11`/held-out chains, and `Research Success v2`.
- Take the winning recipe (`Step-DPO`, `RLOO`, or `Step-DPO -> Online GRPO`) into **iterative online GRPO** across expanding multi-stage GTM and live `Deepline` research environments.
