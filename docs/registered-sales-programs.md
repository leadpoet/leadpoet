# Registered sales experiments

V3 runs through the existing standing miner pool. The operator selects the tasks, model routes and limits. The original enrollment and verified actual-cost reward rules apply. Frozen historical manifests retain their original producer and grader.

## Expanding an existing overnight collection

Use `prepare-v3 expand-overnight --recommended-caps --followups` with the same four families, paths, and approved teacher routes as the original packs. The expansion stages the remaining C2 comparisons on training ordinals 0–199 and eight C1 draws per model on ordinals 400–599. Ordinals 200–399 are reserved for development. The operator must include the staged slots in the funded selection before the worker can claim them.

The recommended ceilings, in USD per run, are 0.025 for DeepSeek Flash and Nemotron, 0.045 for Qwen, 0.065 for Mistral, 0.10 for DeepSeek Pro and 0.18 for Kimi. The broker reserves the maximum cost of the next call while prior charges remain spent. For example, recent accepted Kimi runs needed up to 0.176181 USD of combined headroom. Miners earn from verified actual costs under their signed terms. The existing per-grant and per-run spending checks apply to each claim.

## Starting a program

Use the approved champion repository, the private Poet repository and the production rubric. Stage a finite one-case C1 pack with the following command. Set an explicit approved per-run ceiling with `--cap-microusd`, and use `--cap-for MODEL=MICROUSD` for individual models. The ceiling must cover the broker's worst-case request reservation and the full run, not only average observed cost. The proposed automatic $0.015–$0.035 caps were not retained: the current Kimi route reserves more than $0.078 for even a minimal 8,192-token request. Each assignment reserves only its own model's ceiling; existing packs keep their signed limits.

```sh
python -m scripts.prepare_collection_experiment prepare-v3 C1 \
  --family P9 --pack-count 1 --followups \
  --directory "$OFFERS" --inputs "$INPUTS" --prompt "$PROMPT" \
  --champion-repo "$AGENT" --poet-repo "$POET" \
  --cap-microusd "$APPROVED_RUN_CAP"
```

Miners enrolling in the standing pool automatically seal their credentials to a configured, verified Phala TDX vault. A malformed deployment or failed attestation stops enrollment without a plaintext fallback. The shipped empty deployment retains the existing KMS path; `--legacy-kms` is an explicit opt-out.

To replace one standing grant with a new signed total spending limit, run `leadpoet collection-register --spend-limit-usd 50 --replace-active` (or `leadpoet collection-topup --spend-limit-usd 50`). If several grants are active, select exactly one with `--replace-registration-id UUID`. An omitted priority preserves that grant's priority. The server validates the new credentials and signed terms before atomically replacing the selected grant. A failed replacement leaves the old grant intact. A grant with active paid work must finish before replacement; sibling grants, original bills and earned rewards stay unchanged. This is a new agreement under the displayed terms, not an automatic balance refill or a change to earlier signed rewards.

Omit `--pack-count 1` to stage the rest with the same settings. Repeat `--family` for P7, P8, P9 and P10. A changed budget or model configuration cannot buy a slot already staged. C1 assigns six approved open models four times on each of 200 cases per sandbox. C2 uses the close and far teachers on 100 evenly spaced matching cases, four times each on two trainable variants. Base, brief and review use the same underlying case ordinal. The fourth variant is held out. The pinned producer controls the true task identities and tool schemas.

C1 (`["C4", "C5"]`) and C2 (`["C4"]`) packs created with `--followups` request automatic research follow-ups. `reconcile-v3 --include-c2` also considers released C2 (`brief` and `review`) packs for exact-state C4 corrections without changing historical C2 batch IDs. Corrections keep the parent's explicit per-model ceilings; a third approved teacher inherits at most the parent's largest ceiling. After its normal checks, the watcher reviews up to four changed scenario groups within its 40-second follow-up window. On a selected failed case, two independent experts continue twice each from the observed state. Repeated observations of the same student decision are deduplicated. For each of 100 paired ordinals per training presentation, up to three funded-expert mistakes and four independently signed node-student mistakes may supply a correction state. The two source allocations keep both comparisons available. The high-effort C5 pass-rate sweep uses up to 50 base cases per sandbox after all six teachers complete four verified low-effort trials, with 25–75% passing. C5 retains its results and payments for evaluation. Its assistant turns are masked from training and never enter preference pairs.

## Local students and restatements

On the producing node, use `sign-students --runs INDEX.json --family P9 --producer NAME --private-key PEM --output BUNDLE --champion-repo AGENT --poet-repo POET` with the same Python module. The private JSON array identifies each real native folder, producer run ID, student model and weight revision, and repeat 0–7. The reader replays the original tools and final grade, checks the training partition, and preserves the model's original exposed reasoning. Approved untuned students are `thinkingmachines/inkling-2-mini` at `ed40e7da625f594fc9c4990f5f66be24873c22d7` and `Qwen/Qwen3.5-4B` at `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`.

Copy the signed bundle to the authorized training location. The gateway only needs the trusted public key configured in `LAB_ARENA_COLLECTION_TRAINER_PUBLIC_KEY_FILE`. Use `prepare-v3 C4 --student-bundle BUNDLE` with the same paths and spending caps to continue signed student failures. The full signed C3 dataset includes passing and failing runs. Hosted `prepare-v3 C3 --student-model thinkingmachines/inkling-2-mini --followups` dispatches `primeintellect/fp4` (`thinkingmachines/inkling-2-mini-20261120`) on strict zero-retention miner OpenRouter keys and reconciles failures into `C4` frontier rescues (`reconcile-v3 --include-c3`); because hosted OpenRouter routes serve quantized `fp4` weights, dataset freezing quarantines hosted `C3` draws out of positive `bf16` SFT and RLOO arms (`A1`, `A2`, `A3`, `A10`, `A12`–`A14`, `S1`, `S3`) and uses them exclusively for preference and exact-state correction pairs (`A4`, `A8`, `S2`).

The hosted C3 funding preview also checks OpenRouter’s distillable-model catalog for the exact student revision. A strict ZDR endpoint can be available while this separate requirement is unavailable. In that case the worker holds the route before leasing a miner job. The original request retains its distillation and privacy controls when the route becomes eligible.


Use `sign-restatements --runs INDEX.json --producer NAME --private-key PEM --output BUNDLE` for the original C6 node records. The training reader requires eight distinct, signed attempts at the same authenticated teacher checkpoint, replays that checkpoint and checks the model's actual action before selecting equivalent restatements. All private data stays out of the repositories.

## Registering additional sandboxes

The included catalog binds each existing sandbox to the reviewed producer revision, native verifier, immutable train/evaluation partition, route safeguards, variants and case-pattern count. A new trainable sandbox requires a signed registry record and six content-addressed gate artifacts. They cover a separate solver on 200 seeds, the observed teacher panel size and at least 90% passes with every miss reviewed, four failing lazy policies, at least 24 patterns, an untuned student pass rate of 15–75%, and a training partition distinct from evaluation.

The operator can install the reviewed record with `admit-sandbox --record FILE --public-key PEM --artifacts PROOFS --directory REGISTRY --ca-file RDS_CA --local-port TUNNEL`. The gateway and exporter read signed entries from `LAB_ARENA_SANDBOX_REGISTRY`. The service role has read-only catalog access. Before opening new slots, deploy the registry to the exporter and verify that the watcher's private export status has no packs awaiting a registry update (`awaiting_registry_reader`). During a staggered release, the status also counts jobs waiting for the new reader (`awaiting_registry_jobs`). It retries those packs each tick and publishes them once it can verify their contents. Funding requires matching registry identity in the worker and the database. An evaluation-only entry can be frozen without authorizing a paid training run.

For a new standing experiment, `prepare-pool --max-generated-tokens 16384` pins the long-turn harness. Existing packs retain their original turn limit and source revision. The total run-token limit and signed spend cap still apply. If the ledger declines the larger reservation before dispatch, the worker can request up to 8,192 tokens under the same call ID. A response that runs out of tokens remains a labelled incomplete trajectory.

For new registered packs, `--reference-route deepinfra/fp8` selects the other already approved DeepSeek Pro endpoint at program creation. `--long-turn-model MODEL` applies the reviewed longer allowance only to that model. The same flags on `reconcile-v3` apply to newly purchased C4 corrections. Previously staged slots remain immutable. C5 continues using the routes and limits of the C1 runs it compares.
