# Sales sandbox training data

Freeze a private dataset from the existing verified export index on the operator host. The freeze includes successful runs, verified failures and released partials, along with the source and dataset hashes. A quarantine remains outside the dataset. A training manifest reports zero examples for an arm until its actual inputs exist.

`training_eligible_runs` counts complete, non-excluded sources, including verified failures. `retained_incomplete_runs` counts preserved partial evidence; it is not a count of training-ready examples. Arm recipes report the actual examples selected. Raw provider reasoning remains in the immutable sources even when a materialized training arm deliberately strips it or applies its short-reasoning limit.

```sh
python -m scripts.freeze_sales_sandbox freeze \
  --export-root "$HOME/.local/share/leadpoet/collection/watch/exports" \
  --student-model thinkingmachines/inkling-2-mini \
  --output /private/path/sandbox-freeze
python -m scripts.freeze_sales_sandbox materialize \
  --bundle /private/path/sandbox-freeze --arm A8 --keep-short-reasoning \
  --output /private/path/A8.jsonl
```

Use a new output path for each freeze or materialization. Pass `--snapshot DIGEST` to reproduce a specific immutable index. When only one approved student model (`thinkingmachines/inkling-2-mini` at `ed40e7da625f594fc9c4990f5f66be24873c22d7` or `qwen/qwen3.5-4b` at `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`) appears in eligible student runs or corrections, `freeze` selects it automatically; when both exist in the same snapshot, pass `--student-model` so student training arms (`A1`–`A4`, `A8`, `A10`–`A14`) never mix architectures. Pass `--keep-short-reasoning` to `materialize` to preserve concise exposed reasoning (`<= short_reasoning_words` words per turn) on student, fork-pair, restatement and group-RL arms (`A1`–`A4`, `A8`–`A14`), not only `A6` (`A5` and `A7` remain reasoning-stripped controls). The private bundle contains each training trajectory once in `sources.zip`. Recipe files point into that ZIP. The case map counts passes, failures and incomplete runs separately by case, model and presentation. Earlier sandbox data is marked separately from v3.

For P8, A8 can include a signed student's unsupported memo and the passing expert's evidence lookup at the same checkpoint. The student must have introduced the error and left the memo in place. Every lookup in the expert's first action must open previously unseen evidence cited for a failed field in its final verified memo. The pair records the fields and source IDs alongside the original step checks. Eligible miner payments continue to follow verified work and settled costs.


The original registered P9/P10 charter disagreed with its native task state in most scenarios. The current index marks these cases with `training_exclusion`. A freeze retains their original grades, reasoning and exact-state pairs under `diagnostics/` in `sources.zip`. The file `provenance.json` points back to each immutable private archive. Only the certified original P9 draw 145 and P10 draw 8 in the three training presentations can supply labels from this revision. New recipes omit diagnostic rows. If materializing an older recipe reports a diagnostic source, freeze the same snapshot to a new path and use the new recipes.

In the second registered P9/P10 build, the prompts omitted the grader’s exact citation rule. A verified ordinary pass remains eligible. A complete expert failure also remains eligible when its only lost native credit is the disposition: the model accessed the evidence, committed the full plan and supplied every required citation. Other failures, incomplete runs and continuations from this build remain diagnostic. The current case map counts them under `unstated_exact_citation_rule`. The third build states the rule in all training presentations.



| Arms | Inputs and use |
| --- | --- |
| A1, A2 | Untuned student passes. A2 uses full groups of eight with two to six verified passes. |
| A3, A4 | Pair a student's failure with its own pass or a teacher's pass on the identical initial task and tools. |
| A5, A6 | Identical close-teacher passes and action targets. A5 strips reasoning. A6 preserves complete short exposed reasoning on the same rows. The manifest records the threshold, default 256 words per turn. Use the Poet trainer’s `--train-short-reasoning 512` option for A6 to put short reasoning tokens under supervision. |
| A7 | Passing low-effort DeepSeek Pro trajectories with action targets. |
| A8, A9 | Verified pairs from the exact state before a student or expert mistake. Only the differing next action is a loss target. The recipe counts each distinct pair of learner inputs and targets once. When short rationales yield additional examples, the private download includes the corresponding `-short.jsonl` file. Every original attempt stays in the shared archive. |
| A10 | Student passes and observed failures tagged with their first failed check. In the failure example the model predicts the check label from the trajectory. |
| A11 | Equivalent restatements from independent, authenticated untuned student draws at a verified teacher state. |
| A12, A13 | Balanced passes on three training presentations or two sandboxes. Materialize `--control` for an equal number of single-sandbox, base-presentation passes. |
| A14 | Complete groups of eight untuned student runs with native rewards. Each member retains its own original actions and run ID. |
| S1 | Multi-variant (`base`, `brief`, `review`) verified passing `C1`, `C2` and `C4` trajectories across the six approved open teachers (`manifest["subnet_arm_counts"]["S1"]`). |
| S2 | Verified subnet exact-state correction forks (`A8` + `A9` across all training variants) plus matched `C1`/`C2` pass-versus-fail trajectory pairs with distinct visible actions (`manifest["subnet_arm_counts"]["S2"]`). |
| S3 | Eight distinct verified draws from one frozen generator cohort, model, revision, route, effort, task and tools, with differing native rewards. Generator provenance accompanies the materialized group. Four-draw cohorts are not combined across models to fill this arm. These are teacher-policy records, not on-policy student GRPO data (`manifest["subnet_arm_counts"]["S3"]`). |

Signed C3 and C6 inputs are optional. Supply the private producer bundles with repeated `--node-bundle` or `--restatement-bundle` arguments, the two approved source repositories with `--champion-repo` and `--poet-repo`, and the independently pinned `LAB_ARENA_COLLECTION_TRAINER_PUBLIC_KEY_FILE`. The verifier replays the original student run or compares the observed restatement with its frozen teacher state. An expert's success on a task cannot stand in for student evidence.

Use the same trained-token budget across comparisons. For Qwen, the pinned Poet trainer at `f4f006eb556f839b42d9f90b823654230cb627a1` reads SFT rows with `node/train_anchor.py`, preference arms with `node/train_preferences.py pairs`, and A14 rows with `node/train_preferences.py groups`. These trainers are not interchangeable with Inkling. Poet `node/train_inkling.py` and `node/train_inkling_r2.py` provide its SFT preparation path; use the exact approved tokenizer/template and the trainer's reasoning options. The exported Inkling pair/group records retain their verified targets, but this PR does not implement an Inkling preference or group-RL optimizer. Do not feed them to the Qwen trainer as if that were an Inkling train. Save the freeze's snapshot, recipe and source digests with the checkpoint and evaluation outcomes. C5 high-effort sweeps contribute to the case map only. Evaluation seeds, held-out sandboxes and the fourth tool presentation stay out of training.

Before comparing A5 and A6, prepare the two materialized files together on the training machine with Poet-9B’s `node/prepare_short_pair.py` and the pinned student tokenizer. It writes both matched inputs, exact source and output hashes, and the count of over-limit rationales. The raw freeze keeps every original. [Poet preparation instructions](https://github.com/leadpoet/Poet-9B/blob/494be2cd33d710caa43ccf76b39c59cb4cb1276b/docs/sandbox-v3-producer.md#preparing-the-a5-and-a6-comparison)

The worker can load the `contact-desk-commit-feedback.v2` tool interface from the pinned Poet producer `0e20366f4f447186310aead9d8f8acc7fd9948ef`. This source uses the same world for the assigned agent, checkpoint replay and training export. Existing source revisions retain their original interfaces. Installing this reader does not register the producer or purchase any work. A prospective matched qualification must select the new source for every arm, keep the prior partition and scoring controls, and verify the exact hosted routes before broader collection.
