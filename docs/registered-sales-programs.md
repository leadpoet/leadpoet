# Registered sales experiments

V3 runs through the existing standing miner pool. The operator selects the tasks, model routes and limits. The original enrollment and verified actual-cost reward rules apply. Frozen historical manifests retain their original producer and grader.

## Expanding an existing overnight collection

Use `prepare-v3 expand-overnight --recommended-caps --followups` with the same four families, paths, and approved teacher routes as the original packs. The expansion stages the remaining C2 comparisons on training ordinals 0–199 and eight C1 draws per model on ordinals 400–599. Ordinals 200–399 are reserved for development. The operator must include the staged slots in the funded selection before the worker can claim them.

The recommended ceilings, in USD per run, are 0.025 for DeepSeek Flash and Nemotron, 0.045 for Qwen, 0.065 for Mistral, 0.10 for DeepSeek Pro and 0.18 for Kimi. The broker reserves the maximum cost of the next call while prior charges remain spent. For example, recent accepted Kimi runs needed up to 0.176181 USD of combined headroom. Miners earn from verified actual costs under their signed terms. The existing per-grant and per-run spending checks apply to each claim.

Use `prepare-v3 scale-overnight --ordinal-count 200` with the same four families and paths to stage hosted Inkling C3 on base, brief and review, plus eight-repeat C2 on brief and review. The preset enables recommended caps and C4 follow-ups. It preserves existing slot ownership and the reserved development range. Include newly authorized slots in any active funded selection.

Use `prepare-v3 pilot-wedge` with the same four V3 families and paths. It schedules Inkling C3 and teacher C2 on brief and review. Existing work retains its original owner. For an initial bounded run, use `--ordinal-start 400 --ordinal-count 1`. The default start of zero also schedules the first 200 training cases. Check the funded selection and reuse matching draws before adding new ones. C3 failures can produce C4 corrections from their original decision state.

For a registered V4 chain family, the preset schedules C3 across all three training presentations, eight teacher C1 draws per model on base, and C2 on brief and review. Each family needs its own signed training admission. Run the V3 and registered V4 families separately so a missing V4 admission cannot hold up V3.

Evaluate a resulting checkpoint and the untuned model on the same untouched workflows and tool budgets. Record the paired native pass differences and run the same tasks with the frontier comparator. Track citation support, per-contact opt-out violations, routing, latency and cost. The brief/review training grades and the number of released traces describe collection. Customer pilot decisions require observed held-out outcomes. See the [Poet pilot evaluation plan](https://github.com/leadpoet/Poet-26B/blob/main/docs/pilot-ready-execution-plan.md).

The daily case map counts prospective recipe entries from released gateway trajectories. A row eligible as evidence can still be excluded from training when the download is built. Only the matched comparisons use the family selection. A12 compares presentations within P9 and A13 compares P9 with P10. Other arms include all eligible sandboxes. A zero there can coexist with signed student or restatement examples in the completed training download. For materialized counts, read `delivery.json` in the student's current `qwen-training.tar.gz` or `inkling-training.tar.gz`. The hourly service builds both downloads from the snapshot used for the case map. Check that `inputs.snapshot` matches the map before comparing results, since the previous download stays available during a rebuild. Then select the comparison and its `counts`. Each comparison lists A1–A14 and S1–S3 with their example counts and recipe digests. Both comparisons share the files under `P9-P10/` except for A12, A13 and their controls, which each comparison stores separately.

## Starting a program

### Direct hosted student runs

For `prepare-v3 C3`, specify `--student-model thinkingmachines/inkling-2-mini`. The approved hosted route uses FP4. The Qwen student checkpoint is available through signed node imports. The overnight and pilot presets keep their existing model selection.

Reasoning defaults to `low`. For approved reasoning-off draws, add `--student-reasoning-effort none`. The export still checks actual token usage and eligibility. Use `--followups` for correction candidates. Preparing a pack does not authorize spending or start a paid job.

### Inkling 2 Small on Mini qualification errors

Small is an opt-in P8 correction teacher. The owner approved the direct
model terms for synthetic corrections on December 6, 2026. The reviewed
route is `thinkingmachines/inkling-2-small-20261107` on `deepinfra/fp4`.
The [OpenRouter distillation catalog](https://openrouter.ai/collections/distillable-models)
omits this revision. The following public check verifies the route and
publisher identity without credentials, inference, funding or queue writes.

```sh
python -m scripts.prepare_collection_experiment check-teacher-screen \
  --model thinkingmachines/inkling-2-small
```

The [publisher](https://thinkingmachines.ai/model-card/inkling-2-small/) and
[pinned model card](https://huggingface.co/thinkingmachines/Inkling-2-Small/blob/885d78bfca61a7e9a498e33cfa7ad35850533b8c/README.md)
identify the weights as Apache 2.0. The [model use policy](https://thinkingmachines.ai/model-acceptable-use-policy/)
applies. [OpenRouter sections 5 and 6](https://openrouter.ai/terms) defer
output rights to the applicable model terms. [DeepInfra sections 7 and 11](https://deepinfra.com/terms)
cover data retention and restrict uses competitive with its business.
Scope this experiment to internal synthetic sales decisions for the vertical
Mini model. Do not resell inference or use this approval for a competing
service. Reassess if the product, funding arrangement or terms change. The model
catalog identifies the publisher but cannot attest the served FP4 bytes.
Do not import earlier evaluation outputs.

Only the exact reviewed standing chat routes can omit the optional catalog
filter. Explicit false is rejected. Flash keeps the catalog check and filter.
Both routes require zero retention, no data collection and no fallback.
Before funding, verify both routes and complete a separately approved owner-paid
tool canary. Follow the [registered teacher release steps](provider-inference.md#registered-correction-teachers)
for migrations 871 and 872, the shared measured vault release, and the paired
gateway and worker. Check that both arms have eligible, opted-in OpenRouter
funding. The dedicated C3 source still runs on the existing Mini path.
Neither the manifest nor the catalog check authorizes spend.
The December 6 gateway inventory had no fresh released Mini source available.
The first 1,002 groups had review markers and the other 200 were at the
source limit. Preserve those markers and the existing purchase ledger.
Confirm the chosen training ordinal is still unowned before publishing.
For a fresh case, freeze the teacher pair in the C3 manifest so that the
automatic watcher leaves it for this experiment. Ordinary C3 packs remain
with the existing watcher. The eight Mini draws have a separate maximum
of $0.12. Use a distinct approved receipt for those draws.

```sh
python -m scripts.prepare_collection_experiment prepare-v3 C3 \
  --directory "$OFFERS" --inputs "$INPUTS" --prompt "$PROMPT" \
  --champion-repo "$CHAMPION" --poet-repo "$POET" \
  --family P8 --student-model thinkingmachines/inkling-2-mini \
  --ordinal-start 600 --ordinal-count 1 --recommended-caps --followups \
  --c4-teachers thinkingmachines/inkling-2-small,deepseek/deepseek-v4.1-flash-1017
```

After the C3 export, pair Small with Flash on each verified eligible Mini
failure. Both get two attempts from the same checkpoint. If no failure
qualifies, stop. Do not automatically purchase additional cases.

```sh
python -m scripts.prepare_collection_experiment reconcile-v3 \
  --directory "$OFFERS" --inputs "$INPUTS" --exports "$EXPORTS" \
  --prompt "$PROMPT" --environment-file "$ENVIRONMENT" \
  --include-c3 --collections C3 --family P8 --max-cases 1 \
  --c4-teachers thinkingmachines/inkling-2-small,deepseek/deepseek-v4.1-flash-1017 \
  --c4-teacher-cap-microusd 25000
```

One case can yield several distinct failed decisions. Review the staged
counts and liability before selecting slots. Each pack covers one decision
and costs at most four times the explicit per-run cap. Select only the
approved draws under a fresh, bounded receipt. For the initial smoke, use
25,000 micro-USD per run and exactly one full four-slot pack ($0.10 maximum).
Verify the selected and issued counts against that receipt. The allocator requires a
matching slot and cap even when the standing queue has no selection.
Compare verified recoveries and settled cost per recovery on paired
decisions. Only verified, eligible corrections can enter the pair review.

### Amazon Ergo teacher screen

The proposed P8 experiment compares Amazon Ergo-1.0, DeepSeek Flash, DeepSeek
Pro and an unaided Inkling 2 Mini retry on the same verified Mini errors.
The [lab preregistration](https://github.com/leadpoet/Poet-26B/blob/main/docs/prospecting-frontier-preregistration-2026-12-02.md#amazon-ergo-teacher-screen)
defines the outcome, controls and training decision. Use the fictional
account qualification task only.

Run `python -m scripts.prepare_collection_experiment check-teacher-screen`
to read public OpenRouter catalog evidence. The pin is
`amazon/ergo-1.0-20261201` on `amazon-bedrock/us`. A nonzero exit identifies
a blocked check. On December 3, 2026 the US endpoint appeared in the strict
zero-retention inventory and the revision was absent from the distillable
catalog. The check sends no inference requests.

Before viewing teacher outputs, freeze the input packs and run:

```sh
python -m scripts.prepare_collection_experiment freeze-teacher-screen \
  --batch "$P8_C4_PACK" --inputs "$INPUTS" --prompt "$PROMPT" \
  --champion-repo "$AGENT" --poet-repo "$POET" --output "$PRIVATE_COHORT"
```

Repeat `--batch` for every prespecified input pack. The command replays the
normal provenance checks, picks at most one verified error per pattern and
writes up to 50 state references to a new private file. For funded failures
it needs the usual read access to the source job and evidence store. For
node sources it needs the trusted producer public key. Record the cohort file
digest before comparing arms.

This file is a research input. Funded release requires the lab gate, an
eligible exact route, a verified owner-funded synthetic probe, reviewed
worker and database admission, and a separate scoped receipt with the
approved per-run and aggregate caps. The original 1,792-slot receipt owns
only its original draws. Keep the [Amazon license and use policy](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0-license.html)
with the route evidence.

#### Internal evaluation on Pareto Inference

The Pareto arm measures how often Ergo recovers a verified fictional account
qualification error. Its assignment is the 50-case cohort in the
[lab freeze record](https://github.com/leadpoet/Poet-26B/blob/main/results/ergo-p8-teacher-screen-2026-12-03.json).
The original Bedrock route in that record identifies the proposal at freeze time.
The evaluation pins `amazon/ergo-1.0-20261201` to `pareto-inference/mxfp4`
through OpenRouter. The public preflight checks strict zero retention, tools,
reasoning, precision and prices. Requests permit only Pareto and disable fallback.

On the private gateway, use the original cohort, source-pack directory, hash-addressed
inputs, rubric and pinned repositories. The default command verifies all source
grants and checkpoints, re-derives the C4 generation allowances and checks the
public catalog. It makes zero inference calls.

```sh
python -m scripts.evaluate_pareto_ergo \
  --cohort "$PRIVATE_COHORT" --offers "$C4_PACKS" --inputs "$INPUTS" \
  --prompt "$PROMPT" --champion-repo "$AGENT" --poet-repo "$POET"
```

After the lab's Gate 0 and owner funding approval, supply a dedicated
`ERGO_EVAL_OWNER_OPENROUTER_KEY` with a provider-side spending limit. Add
`--run --case-cap-microusd "$APPROVED_CASE_CAP" --total-cap-microusd "$APPROVED_TOTAL_CAP"`.
Each call must fit both remaining ceilings at $1 per million input tokens
and $3 per million output tokens. Price or route drift blocks execution.
The command creates `pareto-ergo-evaluation-v1/` beside the cohort and refuses
a second run there. After an interruption, reconcile billing and the existing
case records before considering any new spend. A missing summary denotes an interrupted run.

The grader checks the final decision and which sources the model had seen when
it wrote the memo. Private records contain case ordinals, bounded verdicts and
costs. Prompts, answers and reasoning stay in memory. Keep all 50 assignments
in the denominator. Compare case ordinals with Mini, Flash and Pro only when
checkpoint, tools and actual allowances match. This runner covers the Pareto arm.
Its results never enter the miner queue, reward system or training export.

Commercial student training remains a separate decision. The question to
resolve with Amazon is whether Leadpoet may train and commercially deploy a
separate Inkling-based model on synthetic outputs from this Ergo revision
served by Pareto through OpenRouter. Record that decision against the model
and route before proposing training admission.
[Amazon license](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0-license.html) ·
[Pareto terms](https://paretoinference.com/terms) ·
[OpenRouter routing](https://openrouter.ai/docs/guides/routing/provider-selection).

### Staging funded programs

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

C1 (`["C4", "C5"]`) and C2 (`["C4"]`) packs created with `--followups` request automatic research follow-ups. `reconcile-v3 --include-c2` also considers released C2 (`brief` and `review`) packs for exact-state C4 corrections without changing historical C2 batch IDs. The bounded watcher checks student (C3), then brief/review (C2), then base (C1) sources. Within each class it starts with P8 and P9. Use `--collections C3,C2 --include-c2 --include-c3 --max-cases 100` for a targeted sweep. New C4 manifests use each teacher’s recommended ceiling by default. For new P10 failures the watcher rotates Kimi BF16, DeepSeek Pro and Mistral Large by the failed decision hash. For other registered families it selects the first two eligible teachers in the fast pool. Both paths skip the source model. Flash, Qwen and Mistral reserve up to $0.025, $0.045 and $0.065 per run, respectively. `--c4-teacher-cap-microusd` overrides the ceiling for new reconciled corrections. Signed bf16 student sources can use `prepare-v3 C4 --student-bundle BUNDLE --c4-teachers fast` with the same default ceilings. Existing manifests and paid results retain their identities. After its normal checks, the watcher reviews up to 16 changed scenario groups within its 40-second follow-up window. Up to four cases with new offers share a locked inventory check. The watcher records those cases as reviewed only after publication succeeds. Each saved group emits cumulative counts in `followup_checkpoint` on stderr. For an interrupted invocation, use its last checkpoint as a lower bound. Never add checkpoints together. The final `reviewed` report on stdout still covers the whole successful invocation. A saved review must match its batch, scenario and dataset digest before the next invocation skips it. On a selected failed case, two independent experts continue twice each from the observed state. Repeated observations of the same student decision are deduplicated. For each eligible training ordinal and presentation, up to three funded failures and four independently signed node-student failures may supply distinct correction states. The two source allocations keep both comparisons available. The high-effort C5 pass-rate sweep uses up to 50 base cases per sandbox after all six teachers complete a matched set of four or eight verified low-effort trials, with 25–75% passing. The watcher checks the effort recorded for every draw. A draw with reasoning off can supply a C4 correction but cannot calibrate C5. Eligible eight-draw C1 waves produce eight high-effort trials per teacher. A targeted sweep can use `reconcile-v3 --family P10 --c4-teachers frontier --reference-route deepinfra/fp8` to rotate Kimi BF16, DeepSeek Pro and Mistral Large across new failed decisions, two teachers per decision. C5 retains its results and payments for evaluation. Its assistant turns are masked from training and never enter preference pairs.

## Local students and restatements

On the producing node, use `sign-students --runs INDEX.json --family P9 --producer NAME --private-key PEM --output BUNDLE --champion-repo AGENT --poet-repo POET` with the same Python module. The private JSON array identifies each real native folder, producer run ID, student model and weight revision, and repeat 0–7. The reader replays the original tools and final grade, checks the training partition, and preserves the model's original exposed reasoning. Approved untuned students are `thinkingmachines/inkling-2-mini` at `ed40e7da625f594fc9c4990f5f66be24873c22d7` and `Qwen/Qwen3.5-4B` at `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`.

The native untuned Inkling revision above has BF16 dense weights and packed NVFP4/MXFP8 experts. Its single model shard is `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1`. An authenticated node run of that checkpoint records this weight format in export provenance. The checkpoint identity alone does not establish its execution precision. Complete original trajectories, native grades, and supported A4/A8/S2 evidence remain available. The BF16 student arms exclude this mixed checkpoint. A14 made by an older freeze must pass the same check at materialization. An all-BF16 successor needs its own verified checkpoint identity.

Copy the signed bundle to the authorized training location. The gateway only needs the trusted public key configured in `LAB_ARENA_COLLECTION_TRAINER_PUBLIC_KEY_FILE`. Use `prepare-v3 C4 --student-bundle BUNDLE` with the same paths and spending caps to continue signed student failures. The full signed C3 dataset includes passing and failing runs. Hosted `prepare-v3 C3 --student-model thinkingmachines/inkling-2-mini --followups` dispatches `primeintellect/fp4` (`thinkingmachines/inkling-2-mini-20261120`) on strict zero-retention miner OpenRouter keys and reconciles failures into `C4` frontier rescues (`reconcile-v3 --include-c3`); because hosted OpenRouter routes serve quantized `fp4` weights, dataset freezing quarantines hosted `C3` draws out of positive `bf16` SFT and RLOO arms (`A1`, `A2`, `A3`, `A10`, `A12`–`A14`, `S1`, `S3`) and uses them exclusively for preference and exact-state correction pairs (`A4`, `A8`, `S2`).

For hosted Inkling C3, the funding preview checks the pinned Apache-2.0 model revision, the PrimeIntellect fp4 endpoint, zero retention and tool support. This exact student route can run before OpenRouter lists it in its distillable catalog. Other hosted students still require the catalog check.


Use `sign-restatements --runs INDEX.json --producer NAME --private-key PEM --output BUNDLE` for the original C6 node records. The training reader requires eight distinct, signed attempts at the same authenticated teacher checkpoint, replays that checkpoint and checks the model's actual action before selecting equivalent restatements. All private data stays out of the repositories.

## Registering additional sandboxes

The included catalog binds each existing sandbox to the reviewed producer revision, native verifier, immutable train/evaluation partition, route safeguards, variants and case-pattern count. A new trainable sandbox requires a signed registry record and six content-addressed gate artifacts. For V3 and V4 (`chain`) sandboxes, they cover a separate solver on 200 seeds, the observed teacher panel size and at least 90% passes with every miss reviewed, four failing lazy policies, at least 24 patterns, an untuned student pass rate of 15–75%, and a training partition distinct from evaluation. For V5 frontier-breaker (`frontier_v5`, `P16`–`P19`) sandboxes, admission replaces single-shot 90% teacher saturation with search asymmetry: at least 64 structural patterns, seven failing heuristic/shortcut policies, an evaluation-only frontier `pass@1` rate in 30–75%, open-route search coverage of at least 80% with at least +10 percentage points lift over frontier `pass@1` (every remaining miss reviewed), and student curriculum or mid-trajectory prefix pass rate in 15–75%.

The operator can install the reviewed record with `admit-sandbox --record FILE --public-key PEM --artifacts PROOFS --directory REGISTRY --ca-file RDS_CA --local-port TUNNEL`. The gateway and exporter read signed entries from `LAB_ARENA_SANDBOX_REGISTRY`. The service role has read-only catalog access. Before opening new slots, deploy the registry to the exporter and verify that the watcher's private export status has no packs awaiting a registry update (`awaiting_registry_reader`). During a staggered release, the status also counts jobs waiting for the new reader (`awaiting_registry_jobs`). It retries those packs each tick and publishes them once it can verify their contents. Funding requires matching registry identity in the worker and the database. An evaluation-only entry can be frozen without authorizing a paid training run.

For a new standing experiment, `prepare-pool --max-generated-tokens 16384` pins the long-turn harness. Existing packs retain their original turn limit and source revision. The total run-token limit and signed spend cap still apply. If the ledger declines the larger reservation before dispatch, the worker can request up to 8,192 tokens under the same call ID. A response that runs out of tokens remains a labelled incomplete trajectory.

For new registered packs, `--reference-route deepinfra/fp8` selects the other already approved DeepSeek Pro endpoint at program creation. `--long-turn-model MODEL` applies the reviewed longer allowance only to that model. The same flags on `reconcile-v3` apply to newly purchased C4 corrections. Previously staged slots remain immutable. C5 continues using the routes and limits of the C1 runs it compares.

For a funded canary on fresh cases, add `--mistral-budget-fallback` (alias `--mistral-budget-retry`) to `prepare-v3 C1` or `prepare-v3 C2 --teacher-cohort remaining` once the workers, exporter and follow-up compiler support it. After a successful Mistral turn, if the ledger declines an 8,192-token reservation before dispatch, the worker may request 6,144 tokens under the same job and key limits. An ambiguous provider outcome ends the call. C5 and frontier-effort comparisons inherit their C1 baseline's setting. The export records the authorized fallback separately from the actual per-turn allowance in the provider request. Previously issued opt-ins retain their original manifests.

Compare with standard draws on fresh cases matched by workflow, case pattern, route and repeat count. Check the reservation failure rate, verified task passes per assigned draw, output truncations and total settled cost per verified pass before expanding.

The separate `frontier_effort` diagnostic measures eight low-effort and eight high-effort draws per teacher on one selected P10 base case. It uses DeepSeek Pro and Mistral Large with the original routes, limits and harness. The low-effort controls must have a 25–75% within-model pass rate and settled native grades. A different teacher must have a permanently output-limited, rejected draw in the same six-model panel. The compiler refuses another diagnostic or a previous high-effort purchase on that case. High results remain in the pass-rate export with all training labels masked. Report the two teachers separately. This selected-case measurement cannot establish an average effect across P10.

Operators can preview the diagnostic with `python -m scripts.prepare_collection_experiment frontier-effort --directory OFFERS --inputs INPUTS --exports EXPORTS --prompt PROMPT --batch ORIGINAL_BATCH --scenario CASE --snapshot FROZEN_SNAPSHOT --interrupted REJECTED_RUN`. Use `--publish` on the same inputs to stage the verified manifest under the ordinary spending controls.
