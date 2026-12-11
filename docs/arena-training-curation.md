# Arena training review

Split grouping, review sidecars and report behaviour are owned by
`lab_arena/training_curation.py`, the `scripts/prepare_arena_*_dataset.py` CLIs,
`scripts/paired_recovery_report.py`, `scripts/report_arena_failure_tags.py` and
their tests, including `tests/lab_arena/training_curation_test.py`,
`tests/lab_arena/training_cross_family_split_test.py`,
`tests/lab_arena/paired_recovery_report_test.py` and
`tests/lab_arena/failure_tag_report_test.py`.

Run the preparation CLIs on the **same verified export corpus** with the same
split options before combining their train or evaluation files. Different
source corpora or manual split options do not have a cross-family split
guarantee. The readiness report builds each scorer cohort's labels from its
exact cohort while using the full supplied corpus for split links; it does
not mix scorer cohorts into one label dataset. No split plan is persisted.

Quality acceptance does not grant data rights. Before using a reviewed dataset
for CPT or SFT, establish the applicable rights for its inputs, outputs, reasoning
and derived labels. Exclude unresolved or prohibited material from the training
corpus. The existing exporters produce candidates, not legal clearance or an
automatic training job. Earlier `unconfirmed` manifests and review decisions
remain historical evidence. Regenerate a new dataset and curation from retained
sources under the current policy; do not edit old manifests to claim approval.
See the [training-use policy](arena_training_data.md).

## Compare exact-state recoveries against unaided retries

This report measures rescue-generation yield and settled generator cost at matched
exact states. It does not measure training value against ordinary demonstrations at
matched training compute; that needs a separate training comparison.

Freeze a private analysis plan **before** observing either outcome. The export
carries no timestamps or plan hash, so the report cannot prove which batches
were chosen before outcomes. Record the plan file's SHA-256 privately before reading
results; the report prints the same digest as `plan_sha256` for comparison.

## Count collection failure tags

Tags direct collection, curation and evaluation. They are not training labels.
