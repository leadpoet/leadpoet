# Prospecting campaign backlog

The subnet already has the right durable mechanism: registered V3 programs,
private prompt and source inputs, immutable `pool-*.json` offers bound to the signed funding terms, a native
scheduler, and duplicate/ownership checks in `collection_program_schedule`.
This change adds a thin planner around that mechanism. It does not add an
allocator, change signed terms, change worker parallelism, call a provider, or
submit a live run.

## Campaign matrix

`pilot-wedge` is the current native program for the four registered synthetic
sales workflows:

* P7 posting;
* P8 qualification;
* P9 outreach;
* P10 outreach.

For each selected family and campaign ordinal, the native compiler stages:

| Work | Native program | Registered dimensions |
| --- | --- | --- |
| Student runs | C3 | Inkling-2-mini, brief/review variants, eight repeats |
| Teacher comparisons | C2 | six approved teacher routes, brief/review variants, eight repeats |
| Exact-state rescue | C4 follow-up | only after a verified native failure; existing reconcile path selects two independent teachers |

The planner reports these slots per family and shard, and the spend ceiling per
model. It starts at ordinal 400 by default. Ordinals 0–199 belong to the first
wave and 200–399 remain reserved for development; both are refused. Shards are
disjoint contiguous ordinal windows; their union covers the requested range
without silent empty shards.

Ordinals 400 onward are fresh surface draws, not new tasks. Each of P7–P10 has
200 registered patterns and `case_pattern = ordinal % 200`. Ordinals 400–599
redraw exactly the patterns used by training ordinals 0–199, reserved
development ordinals 200–399 and the held-out panels; only the random surface
details differ. The campaign adds no new patterns, so its results are not
independent of those panels.

## Plan without touching the queue

```bash
python -m scripts.prepare_prospecting_campaign plan \
  --family P7 --family P8 --family P9 --family P10 \
  --ordinal-start 400 --ordinal-count 4 \
  --output /private/state/prospecting-smoke.json
```

This four-ordinal smoke previews 1,792 draws. Every preview requires an explicit
`--ordinal-count`. For a larger campaign, select one shard per preview using
`--shard-index` and `--shard-count`. The preview prints the families, ordinal
range, planned slots, spend ceilings and `plan_sha256`. Save that digest with
the review. The saved JSON also records model and presentation dimensions and
the conditional C4 policy. Identical inputs produce the same plan digest.

`spend_ceiling` multiplies the planned draws by the native per-run caps
(`RECOMMENDED_CAPS_MICROUSD`). It reports the miner spend ceiling in total and
per model, Kimi's draws and share of the teacher ceiling, and the reward-target
ceiling at each registered pool rate. These are upper bounds, not forecasts;
settled charges are usually lower. Conditional C4 rescue follow-ups and their
reward targets come on top.

This is the capacity policy: keep enough disjoint ready ordinal windows to
cover the currently available workers, and refill the next window when one is
claimed or exhausted. There are no fixed percentage quotas and no second
money allocator. The existing signed caps and capacity governor remain the
authority. If all selected windows are owned or exhausted, the native
publisher refuses equivalent slots instead of inventing duplicates; add a new
eligible ordinal window and rerun the plan.

## Materialize scheduler-compatible offers

After the operator supplies the existing private prompt, inputs, champion and
Poet repositories, the wrapper delegates to the native compiler. It writes the
same private `pool-*.json` offers that the scheduler already consumes:

```bash
python -m scripts.prepare_prospecting_campaign publish \
  --plan /private/state/prospecting-smoke.json \
  --plan-sha256 "$REVIEWED_PLAN_SHA256" \
  --kimi include \
  --prompt /private/prompt.json \
  --directory /private/pool \
  --inputs /private/inputs \
  --champion-repo /private/champion \
  --poet-repo /private/poet
```

`--kimi` has no default. The registered teacher set includes Kimi K3.1 Pro,
whose output-use terms for training are an open owner decision, so the operator
must pass `--kimi include` or `--kimi exclude`. The registered pilot-wedge
program pins all six teachers and cannot drop one, so `--kimi exclude` refuses
and publishes nothing. A Kimi-free campaign needs its own registered program.

Set `REVIEWED_PLAN_SHA256` to the complete `sha256:...` printed by the
reviewed preview. Publishing reads the saved plan once, checks that digest,
and regenerates the plan with the current campaign settings before staging
offers. If the file, recommended caps or planned dimensions differ, generate
and review a new preview. Earlier saved v1 plans still work when they match.
The existing `materialize` name is an alias for `publish` and takes the same
plan and digest. Both refuse overrides to the reviewed dimensions. The native
publisher still validates private inputs and enables the registered C4 behavior.
An active funded selection must include the slots before a worker can claim them.
The existing publisher checks frozen registry and source revisions, preserves
existing ownership, refuses equivalent funded slots, and skips already-owned
pilot-wedge slots. This is the repeat/overlap proof; the plan does not maintain
a parallel completion ledger that could drift from the scheduler.

After verified C3/C2 results exist, run the existing `reconcile-v3` follow-up
path. It creates C4 only from the original native decision state, deduplicates
the same failure, and selects the approved independent teachers. A provider
failure, a timeout, or a live-web case is not silently relabeled as a synthetic
training example.

## Readout analyses

The first readout should report reach and denominators before any rate. The
verified native smoke gives concrete capacity checks, not quality claims:

* ordinals 400–403 across P7–P10: 32 variant scenarios and 1,792 draws;
  repeating the identical window added zero slots;
* the first 50-ordinal shard of a 200-ordinal, four-family run: 200
  family/ordinal pairs, 400 variant scenarios, 48 materialized offers, and
  22,400 distinct draw slots. All four shards, compiled concurrently into one
  empty local pool, produced 192 offers, 1,600 scenario variants and 89,600
  distinct native slot keys. These are offline capacity checks. At the
  recommended per-run caps that full run has a miner spend ceiling of
  $5,824 (Kimi $2,304 over 12,800 draws) and a reward-target ceiling of
  $7,280 at the 1.25x pool rate, before C4 follow-ups; the 1,792-draw smoke
  window has a $116.48 spend ceiling. The plan output recomputes these.

Use the resulting receipts for these analyses:

| Analysis | Unit and denominator | Report |
| --- | --- | --- |
| C2 versus C3 | completed native draws by family and presentation; separate missing/provider-error rows | component pass/error rates and reach |
| Brief versus review | same family × ordinal × route, with equal repeats | paired delta and confidence interval |
| Repeat stability | unique family × ordinal × presentation × route, eight draws | pass-count distribution and disagreement rate |
| C4 recovery | distinct eligible native failure sources; only matched retry/correction receipts | source reach, recovered cases, and cost per recovered case |
| Full prospecting benchmark | separate, sealed campaign IDs in the Poet plan | accepted leads per 20 requested and all-in cost per accepted lead against Sol and Sonnet, once the campaign fixtures and grader are ready |

Keep model/route bundled in the main C2/C3 component report unless the receipt
denominator supports a route-level comparison. Cross-link the held-out
benchmark and its acceptance criteria in [Poet-26B PR 73](https://github.com/leadpoet/Poet-26B/pull/73).

## Scope and evidence

P7–P10 are registered synthetic programs, not authority to scrape Leadpoet,
DeepLine, customer systems, or live web data. Any live research route requires
its own private grant and terms. Raw prompts, trajectories, tool payloads,
account data, weights, and provider logs stay in approved private storage.
Git records only the planner, tests, and this operating contract.

Use the registered held-out panel for component regression and the separate
sealed campaigns for the end-to-end claim. Because the held-out panels draw from
the same 200 patterns per family as this campaign, a component gain after
training on these rows may reflect pattern familiarity; it is not independent
generalization evidence. Report workflow
quality, verified handoff rate, latency, failures, and total cost per accepted
job. A materialized offer or passing dry-run is not a measured model lift and
does not authorize training by itself; curation still checks quality, rights,
and training eligibility separately.
