# Arena training review

Qualification examples now always keep an original episode in one split.
The episode is identified by round, submission, stage and ICP position; retries
and repeated judgments do not create new evaluation tasks. Company aliases and
duplicate records link their episodes before records are filtered or deduplicated.
The optional ICP holdout and temporal cutoff apply to these complete groups.
Missing episode identity sends a candidate to analysis. The manifest records
the grouping policy and checks episode overlap. Existing datasets are not
rewritten; rebuild them to apply this rule.

Qualification, observed agent-step, and full-thinking builders now use the
same in-memory source grouping and split bucket. Each verified source links
its original episode, submitted company aliases, the ICP fingerprint in the
default `company_and_icp` mode, and exact main-execution model request bodies.
These links are made before any family selects labels or targets. The default
seed, evaluation percentage, mode, and optional temporal cutoff are shared.
`--eval-mode company` keeps the company and episode links but omits the ICP
link in all three preparation CLIs. A temporal cutoff sends earlier members
of a group with later evidence to analysis. Invalid episode identity fails
closed. Retained records, labels, observed targets, and quality status do not
change.

Run the preparation CLIs on the **same verified export corpus** with the same
split options before combining their train or evaluation files. Different
source corpora or manual split options do not have a cross-family split
guarantee. The readiness report builds each scorer cohort's labels from its
exact cohort while using the full supplied corpus for split links; it does
not mix scorer cohorts into one label dataset. No split plan is persisted.

Each dataset preparation CLI writes the original `train.jsonl`, `eval.jsonl`,
`analysis.jsonl`, and `manifest.json`, plus a private `curation.json` sidecar.
The sidecar uses `leadpoet.lab_arena.training_curation.v1`. It binds each flag
and retained qualification verdict projection to the exact raw record hash and
source example hash. It also binds the complete source split record hashes, so
editing a record and updating only its review decision cannot reuse an old
curation manifest. It does not change raw records, their labels, the dataset
version, split assignment, scoring, or competition eligibility. The training
permission records **confirmed operator authorization** for Leadpoet's
foundational Sales LLM CPT and SFT (2026-11-07). It does not clear every record's
provider terms, source rights, or customer/privacy permissions. See the
[training-use policy](arena_training_data.md#training-use-authorization-and-remaining-restrictions).

Use `--review-sample-size N` to write `review.jsonl`. A reviewer may copy a row
to a decision JSONL file and set `human_review_status` to `accepted` or
`rejected`, with a nonempty `reviewer` and `review_reason`. For accepted
qualification records, set `reviewed_label` to the exact `original_label`.
For agent-step and full-thinking records, leave `reviewed_label` null. The
record ID, record hash, split file, source dataset version, curation version,
and source provenance fields must stay unchanged. Each decision binds the
review policy, flags, and retained verdict projection used to create the
sample. Missing or stale versions, unknown statuses, duplicate decisions,
changed provenance, and label changes fail the entire preparation.

Pass `--review-decisions decisions.jsonl` with the same source exports and
rules, and a new `--output` directory, to write a separate reviewed dataset.
Only accepted candidates enter its train/eval files. Rejected and unreviewed
candidates go to analysis. An empty decision file gives empty reviewed train
and eval files and exit code 2. The reviewed manifest binds the source dataset
and curation versions, decision hashes, and reviewed record hashes. Review does
not bypass the existing source, scorer cohort, privacy, evidence, or strict
thinking checks. A changed label needs a separate evidence-backed curation
contract; this version rejects it.

Quality acceptance does not grant data rights. Before using a reviewed dataset
for CPT or SFT, establish the applicable rights for its inputs, outputs, reasoning
and derived labels. Exclude unresolved or prohibited material from the training
corpus. The existing exporters produce candidates, not legal clearance or an
automatic training job. Earlier `unconfirmed` manifests and review decisions
remain historical evidence. Regenerate a new dataset and curation from retained
sources under the current policy; do not edit old manifests to claim approval.

## Compare exact-state recoveries against unaided retries

This report measures rescue-generation yield and settled generator cost at matched
exact states. It does not measure training value against ordinary demonstrations at
matched training compute; that needs a separate training comparison.

Freeze a private analysis plan **before** observing either outcome. Choose distinct
native student failures, classify each by failure type, and register one specific
batch/slot for each arm. Use the immutable native source record (student checkpoint,
original rejected action, pre-action messages and tools) plus the original manifests
and prompts. Split by source campaign before assigning cases. Reserve variants of a
case for the same split. For each arm keep its model, version, route, tool/evaluator
revision, actual visible inputs and settled charges in the private export.

Example of the private plan shape (replace the batch IDs and file references with
their actual values):

    {"intervention":"expert_continuation","experiments":[{"manifest":"retry.json","prompt":"rubric.json"},{"manifest":"expert.json","prompt":"rubric.json"}],"cases":[{"source_file":"source.json","failure_type":"unsupported_claim","retry":{"batch_id":"RETRY_BATCH","slot":0,"arm_id":"retry"},"correction":{"batch_id":"EXPERT_BATCH","slot":0,"arm_id":"repair"}}]}

In the normal private-export environment run:

    python -m scripts.paired_recovery_report PLAN.json EXPORT_ROOT SNAPSHOT_SHA256

The report joins the original native slot and source to hash-verified exported runs.
It verifies the snapshot and opens archives for the registered batches. It checks the
visible prefix, tool catalog, environment and original arm allowances. Source records
must name a registered student model because C4 can also fork an expert failure. For an
`expert_continuation` contrast, retry must use the student and correction a different
expert. The result includes the model switch. Both arms must run under equal
allowances, including `budget_microusd`. The native recommended per-run caps differ
by model, so existing student and expert batches never qualify; an expert contrast
needs batches registered with equal budgets. For `same_solver_hint`, freeze
`corrective_hint` on each case; the verified correction trajectory must show exactly
one extra user hint after the original checkpoint, with an identical solver and route.
Use that design only when the approved runner actually records this intervention.
Existing registered C4 packs provide two expert repeats per source and expert, not a
student retry or visible-hint intervention. For those, register the two repeat slots in
advance under `repeat_control` (first in the retry slot, second in the correction slot)
to measure ordinary recovery variability; its incremental-repairs-per-dollar field is null.
An ordinary whole-scenario retry cannot substitute for either exact-state branch.

The plan must cover every registered source in each batch it names, and a
`repeat_control` plan must put the earlier repeat of one registered arm in the retry
slot and a later repeat of the same arm in the correction slot. The report refuses
other plans, so a plan cannot keep only the sources whose outcomes looked good. The
export carries no timestamps or plan hash, so the report cannot prove which batches
were chosen before outcomes. Record the plan file's SHA-256 privately before reading
results; the report prints the same digest as `plan_sha256` for comparison.

When every assigned pair has two verified verdicts, the output has `status:
"complete"` with outcomes by arm and failure type, verified correction examples and
settled generator spend. The matched difference counts correction-only rescues minus
retry-only rescues. Its rate divides by total correction-arm generator spend; both
arms' totals are reported, and unsettled costs suppress the rate. If any planned run
is missing or incomplete, the output has `status: "incomplete"` with missing and
incomplete counts per arm and no net figure, because dropped runs can depend on the
outcome. Use separate studies for different allowances.
For cross-arm comparisons, both frozen arms must grant the same optional later-turn
retry after the ledger declines a reservation. An older manifest has no such opt-in.
When a comparison grants it, `registered_later_turn_retries` lists the maximum
tokens and number of assigned sources with each allowance. Actual use requires
the recorded generation receipt. An ordinary repeat compares two slots of one frozen arm.
This retrospective reader does not dispatch jobs or change funding or training eligibility.

## Count collection failure tags

`scripts/report_arena_failure_tags.py` counts the collection judge's controlled
failure tags in one or more private review bundles (`collection.review.v1`, from
`python -m scripts.collection_batch bundle`). It reads only the primary judge's
tags for the headline counts, with a fixed severity tier per tag, splits by
scenario family, generator and batch, and seeded example run IDs. Second-judge
agreement uses only random-overlap runs (every eligible run in a pilot). Every
stored run lands in one coverage bucket; failed pilot attempts are listed beside
them. `--compare-bundle` adds a per-tag share change against a baseline and lists
critical tags whose share rose.

    python -m scripts.report_arena_failure_tags --bundle PRIVATE/batch.json \
      --output PRIVATE/failure-tags.json

The output is a new mode-0600 file; stdout carries counts and the report hash only.
Judge notes, claim text, abstention reasons and packet content never enter it. Tags
direct collection, curation and evaluation. They are not training labels, and this
reader changes no label, split, eligibility or review.
