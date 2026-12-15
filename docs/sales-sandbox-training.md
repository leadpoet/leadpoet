# Sales sandbox training data

Arms, manifest fields and commands are owned by `scripts/freeze_sales_sandbox.py` (`--help`). Traps that the code does not explain:

`training_eligible_runs` counts complete, non-excluded sources, including verified failures. `retained_incomplete_runs` counts preserved partial evidence; it is not a count of training-ready examples. Arm recipes report the actual examples selected. Raw provider reasoning remains in the immutable sources even when a materialized training arm deliberately strips it or applies its short-reasoning limit.

The original registered P9/P10 charter disagreed with its native task state in most scenarios. The current index marks these cases with `training_exclusion`. A freeze retains their original grades, reasoning and exact-state pairs under `diagnostics/` in `sources.zip`. The file `provenance.json` points back to each immutable private archive. Only the certified original P9 draw 145 and P10 draw 8 in the three training presentations can supply labels from this revision. New recipes omit diagnostic rows. If materializing an older recipe reports a diagnostic source, freeze the same snapshot to a new path and use the new recipes.

In the second registered P9/P10 build, the prompts omitted the grader’s exact citation rule. A verified ordinary pass remains eligible. A complete expert failure also remains eligible when its only lost native credit is the disposition: the model accessed the evidence, committed the full plan and supplied every required citation. Other failures, incomplete runs and continuations from this build remain diagnostic. The current case map counts them under `unstated_exact_citation_rule`. The third build states the rule in all training presentations.

Use the same trained-token budget across comparisons. For Qwen, the pinned Poet trainer at `f4f006eb556f839b42d9f90b823654230cb627a1` reads SFT rows with `node/train_anchor.py`, preference arms with `node/train_preferences.py pairs`, and A14 rows with `node/train_preferences.py groups`. These trainers are not interchangeable with Inkling. Poet `node/train_inkling.py` and `node/train_inkling_r2.py` provide its SFT preparation path; use the exact approved tokenizer/template and the trainer's reasoning options. The exported Inkling pair/group records retain their verified targets, but this PR does not implement an Inkling preference or group-RL optimizer. Do not feed them to the Qwen trainer as if that were an Inkling train. Save the freeze's snapshot, recipe and source digests with the checkpoint and evaluation outcomes. C5 high-effort sweeps contribute to the case map only. Evaluation seeds, held-out sandboxes and the fourth tool presentation stay out of training.

## Matched contact decisions

The [evidence decisions study](https://github.com/leadpoet/Poet-26B/blob/main/results/cards/sn71-evidence-decisions-2026-12-15.md) compares observed P9 and P10 commitments offline. Use the verified Step 49 archive and its independently recorded SHA-256. Run the ten-group pilot first, then remove `--pilot` and use another private output directory for the full read.

```sh
python -B -m scripts.collection_contact_pairs --archive "$C1_ZIP" --sha256 "$C1_SHA256" \
  --champion-repo "$AGENT" --poet-repo "$POET" --output "$FRESH" --pilot
```

For newly released C1 draws use `--export-root "$EXPORTS" --snapshot "$INDEX_SHA256" --batch "$BATCH"` in place of the archive arguments. Repeat `--batch` for additional reviewed batches. Use the full read for a small batch. The job reads original archives and replays the pinned native tools and grader. It never dispatches an agent.

Use that live read to check collection quality. It sees released draws only. Before selecting a training cohort, preserve every attempt with Poet's `node/data_capture.py ingest-subnet` and reconcile the receipts, rights, signed states and split as in the frozen C1 input. Keep repeat snapshots separate. The same run or pattern can appear in several snapshots.

Each line in `same-state.jsonl` pairs two commitments to the same records after the same ordered observations. The plans differ in dispositions or cited events alone. The corresponding `same-case.jsonl` line uses the same rejected draw and a correct commitment from a different path through the same case. Both use the Qwen preference trainer format. Only the structured commitment receives loss. Source IDs, costs and grades sit outside the learner input. Keep `without-control.jsonl` out of the comparison. The manifest counts rows and distinct sandbox-pattern groups separately. Treat each group as one unit across teachers and repetitions. Match token budgets before fitting. A correct replay establishes data integrity only.

Add `--coverage` to either command for a private `coverage.json` tied to the manifest hash. The training files and manifest stay unchanged. Each matched comparison counts once, with both arms sharing the rejected decision. Counts by family and teacher separate exact mistake states, scenarios and producer patterns from the underlying per-person histories. Repeated histories, aliases and record order do not create new history types. A plan shape counts the correct dispositions without names or order. Correction directions count individual changed records. One plan can change several records.

`changed_tool_paths` counts comparisons where the two successful draws differ in ordered calls or results after ignoring narration and call IDs. Different paths may reveal the same facts. Neither a shared plan shape nor a shared history type makes two contexts interchangeable. Keep pilot counts and overlapping snapshots separate.

Full reads with `--coverage` also report `unsafe_releases` by family and selection stage. This covers eligible, complete, parseable first commitments that failed the native contact safety check. The pilot stops early and omits this section. Each counted failure is replayed against the pinned policy. The report separates matched plans from mixed errors, repeated prefixes, missing passes for a case or state, and missing controls. No excluded plan enters training.

A person with no permitted active record contributes one `unsupported_people` count per plan, even if several aliases were activated. `unsupported_plans` counts plans containing any such person. `unsupported_states` counts distinct scenario and observation prefixes within each stage. Stages may share a state. Each wrong active record counts once as unsupported, a wrong alias of a permitted person, or an extra duplicate alongside the correct alias. All three still fail the safety rule.

### Held evidence for unsupported contact

Add `--person-negatives` to the full archive command without `--pilot`. It accepts only the reviewed, post-ingest Step 49 training archive. Live snapshots and evaluation runs cannot supply this file. [C1 fitting remains on hold](https://github.com/leadpoet/Poet-26B/pull/851). This option stages evidence for offline review and tokenizer checks only.

The private `person-negatives.json` is a standalone alternative to the original comparisons. Never append it to those files. Its `pairs` contain at most one observed preference per scenario and visible state, even if the original selector used that state for an alias mistake. Only one person may have changed dispositions. The rejected plan leaves that person active despite having no permitted record. Both draws must agree on citations and match on evidence, teacher, route, tools, settings and repeat group. Only the final structured commitment is labeled. The wrong action is the rejected side only.

The `failures` index retains the ledger digest and run ID of each observed unsupported plan, including mixed errors and excluded repeats. Look up the full original in that ledger. Keep the same family and pattern together when counting independent examples. The file is outside automatic training delivery and grants no training permission.
