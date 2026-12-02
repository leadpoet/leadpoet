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

For each selected family and new training ordinal, the native compiler stages:

| Work | Native program | Registered dimensions |
| --- | --- | --- |
| Student runs | C3 | Inkling-2-mini, brief/review variants, eight repeats |
| Teacher comparisons | C2 | six approved teacher routes, brief/review variants, eight repeats |
| Exact-state rescue | C4 follow-up | only after a verified native failure; existing reconcile path selects two independent teachers |

The planner reports these slots per family, variant, model, and shard. It uses
new ordinals 400 onward by default. Ordinals 200–399 remain reserved for
development and are refused. Shards are disjoint contiguous ordinal windows;
their union covers the requested range without silent empty shards.

## Plan without touching the queue

```bash
python -m scripts.prepare_prospecting_campaign plan \
  --family P7 --family P8 --family P9 --family P10 \
  --ordinal-start 400 --ordinal-count 200 \
  --shard-index 0 --shard-count 4 \
  --output /private/state/prospecting-shard-0.json
```

The output is a hash-bound matrix with the materialized range, expected C3/C2
slots, model and variant dimensions, the conditional C4 policy, and the native
slot key. It is a dry-run only. Re-running it with the same inputs produces the
same `plan_sha256`. This digest identifies the estimate. The scheduler identifies
actual offers with their native content hashes. Adjacent shards cover disjoint ordinals.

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
python -m scripts.prepare_prospecting_campaign materialize \
  --family P7 --family P8 --family P9 --family P10 \
  --ordinal-start 400 --ordinal-count 200 \
  --shard-index 0 --shard-count 4 \
  --recommended-caps \
  --prompt /private/prompt.json \
  --directory /private/pool \
  --inputs /private/inputs \
  --champion-repo /private/champion \
  --poet-repo /private/poet
```

The wrapper accepts only those private paths (plus an optional scoped
environment file) and constructs the canonical invocation of
`python -m scripts.prepare_collection_experiment prepare-v3 pilot-wedge`.
It pins the campaign's registered variants, eight repeats, student route,
recommended caps, and ordinal shard; dimension-changing native overrides are
refused, including abbreviated flags. Pilot-wedge enables its registered C4
follow-up behavior itself.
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
  distinct native slot keys. These are offline capacity checks.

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
sealed campaigns for the end-to-end claim. Report workflow
quality, verified handoff rate, latency, failures, and total cost per accepted
job. A materialized offer or passing dry-run is not a measured model lift and
does not authorize training by itself; curation still checks quality, rights,
and training eligibility separately.
