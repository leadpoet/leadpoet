# Open Source Agent Competition operator guide

This guide keeps the operator procedures and traps that code cannot show.
For agent workflow regressions, use [offline replays](../tools/agent_eval/README.md).
Round mechanics are owned by `lab_arena/service.py`, `lab_arena/contracts.py`
and `lab_arena/wiring.py`.

The round ID names the evaluation day. `icp_set_date` names the
previous submission day's bank, which remains fixed during restart and retry.
Historical rounds retain their actual bank date; they are not relabelled as a
previous-day evaluation. Rounds without the frozen delayed-disclosure marker
retain their historical disclosure behavior.

Code previews and promotion to public Git branches use the same completed
evaluation gate. Queued, incomplete, and cancelled evaluations do not release
submitted code. Provider credentials are never public. The CLI's public-rerun
consent covers source disclosure.

## Private execution trajectories

Migration `365-lab-arena-trajectories.sql` adds one private table,
`lab_arena_trajectory_events`. Use the existing private gateway database
access for operator reads. See [telemetry and redaction](../TELEMETRY.md).
These events are diagnostics, not scoring evidence
or validator attestations.

## Capture summary reader

The operator's admin Data capture tab reads captured competition model usage for
one submission. Public round data shows verified reasoning only for runs that
pass the training check, so the site needs this private aggregate.

Function semantics are owned by `scripts/593-lab-arena-capture-summary-reader.sql`
and the additive readers `598-lab-arena-capture-summary-v2.sql`,
`684-lab-arena-capture-summary-v3.sql`, `801-collection-capture-summary.sql`
and `847-collection-queue-status-reader.sql`. All use the NOLOGIN role
`leadpoet_capture_reader` and the same reader key.
These provider-reported counts do not prove export completeness or training
eligibility. The reader does not run the exporter's privacy or structure
sanitizer.

Existing database `PUBLIC` grants also apply to this role. `NOINHERIT` does not
remove them, and revoking a grant from the reader cannot override `PUBLIC`.
Review and record that effective surface; do not revoke unrelated shared grants
as part of this rollout. The distinct opaque reader key is restricted at nginx
to the canonical `POST /rest/v1/rpc/...` routes of these readers, with JSON
arguments in the body. Other methods, paths, query strings, non-public schema
profiles and method/path override headers return 403. Explicit `public` profiles
are allowed. Both the normalized URI and original request target must match.
This is an HTTP boundary, not a claim of database-level one-function isolation.
The backend must remain loopback-only and its internal role JWT must remain
private ([subnet API access](../deploy/aws/subnet-api/README.md)).

To add a reader, apply the exact committed migration through the owner path,
deploy the renderer's exact POST allowlist with it, and read back the
definition and permissions. Preserve PUBLIC privileges; verify the opaque key
denies all routes except the canonical POSTs. To roll back a reader, remove
only its allowlist route and revoke its EXECUTE from `leadpoet_capture_reader`;
the other readers and the key remain unchanged. To retire the key, remove
`capture_reader_key` from the renderer input and restart the pair; to also
close the database path, run
`REVOKE leadpoet_capture_reader FROM <reviewed_authenticator>`. Neither step
touches Arena data.

Reader key traps:

- A stopped permission review is not permission to activate the key. Do not
  rerun 593 after an unknown commit without readback.
- Never reuse the Arena, gateway or public key for the site's
  `LEADPOET_ARENA_CAPTURE_KEY`.
- Never invoke a mutating legacy RPC to test the boundary.
- Rollback: remove `capture_reader_key` from the renderer input and restart the
  pair, which revokes the key.

### OpenRouter throttling during collection

On the worker host, run this from the deployed runner directory to compare HTTP
429s per response at different levels of parallelism on each model and route.

```sh
journalctl -u 'leadpoet-collection-shard@*.service' -u leadpoet-collection-pilot.service \
  --since '1 hour ago' -o cat | python3 -m scripts.summarize_collection_throttles
```

Each private `collection_openrouter_post` event includes the client start and end
times. For sealed calls the start is after local queue admission. Overlap is
estimated from completed intervals across workers. Calls still running at the
end of the window and missing journal records can lower the estimate.
Compare rates within a route using the response count in each bucket.
The report counts in-flight spending refusals (402) separately. A 429 with
`limit_source=unknown` means the response supplied no recognized source.
Inspect the event for an available error type, provider code, retry delay, or
numeric limit headers. [OpenRouter's guide to rate limits](https://openrouter.ai/docs/api_reference/limits)

### Collection queue health

Worker health from `collection_queue_status_v1()` is explicitly
`configuration_only`: this database does not contain a process heartbeat, so a
stale start or expired lease must be confirmed against worker logs before
remediation.

No selected-slot rows means the allocator's documented unrestricted fallback
pool; it is not reported as an empty finite campaign. The current schema has no
durable empty-plan marker, so the reader does not guess one from zero counts.

The owner registers a validated campaign receipt once through the reviewed
database-owner path (`848-register-queue-scopes.sql`). The raw-receipt scope
function remains owner-only database diagnostics and is not reachable through
the capture key or nginx. Removing the 848 registry table or receipt is a
separate owner-reviewed rollback and is not required to pause the reader.

## Competition boundary

Source admission is documented for miners in
[miner model submissions](../docs/miner-model-submissions.md) and owned by
`lab_arena/source_bundle.py`. Code review is owned by `lab_arena/code_review.py`.
Only `code_review_status=passed` can freeze a miner into evaluation.

#### Reviewer outage hold

Our reviewer infrastructure failing is not the miner's failure. When an
accepted review is still pending or in flight, or failed with a provider
timeout, rate limit, unavailable route, preparation or transport error, the
round does not exclude it at the benchmark deadline. Credit and
authentication errors (the miner's own key), invalid output, refusals and
source errors keep their outcomes. Mechanics are owned by
`scripts/701-lab-arena-review-infrastructure-hold.sql` and
`tests/lab_arena/test_lab_arena_review_outage_hold.py`.

Sentry reports `arena.review_infrastructure_hold`. `decision_code=retrying`
means the window is still open. `operator_required` means it has closed and
the round waits for a decision:

```bash
python3 scripts/lab_arena_admin.py review-hold --round <round-id> --action rerun --dry-run
python3 scripts/lab_arena_admin.py review-hold --round <round-id> --action rerun
python3 scripts/lab_arena_admin.py review-hold --round <round-id> --action release
```

`rerun` is the supported trigger to rerun reviews that failed on our side. It
records the hold if missing and moves the review window once, to the cap
`stage_1_start + 120m`. The review worker then retries those reviews, and the
driver continues the round's normal stages once they finish. Repeating it
changes nothing further. It refuses a round that is not `open`, so a
committed, scored or published round is never reopened. It also refuses a
round where no review failed on our side, so the miners' own failures keep
their outcome. `release`
lets the round continue without the still-blocked entries, which are then
excluded with `code_review_incomplete`, as before the hold. For a long
outage, `cancel --reason operator` is the alternative. A held round blocks no
other round: the next daily round opens on schedule.

A withdrawn reviewer route reports `arena.review_route_missing`, before paid
reviews start at the replacement cutoff. The check only reports: it never
changes routing, retries or spend. Move the route before the cutoff.

## Execution checkpoint deadline

Only the model decides when to finalize. Arena scores the valid output it saved
by the deadline. Checkpoint mechanics are owned by `lab_arena/runner.py`.

On a Linux x86_64 root validator host, use
`scripts/probe_arena_checkpoint_gvisor.py` with the exact candidate checkout,
installed trusted Python rootfs, runsc path, and an isolated short workdir.
Its two five-second runs check the helper mount/import, valid checkpoint before
timeout, malformed replacement, and a valid file written only during kill.
This local probe has no providers or database writes; it does not prove a live
paid Arena completion.

## Host provider keys

The organizer supplies host provider keys for execution and judging of the
public baseline:

- `LAB_ARENA_OPENROUTER_API_KEY`
- `LAB_ARENA_SCRAPINGDOG_API_KEY`
- `LAB_ARENA_DEEPLINE_API_KEY`

Baseline judging continues to use the organizer's keys.

A shared provider account failure, rate limit, or provider server failure is
an infrastructure failure. It does not give a miner a score of zero. A real
caller error, such as invalid request data, is returned to the bundle.

Key selection, fallback and judge retries are owned by `lab_arena/broker.py`;
the champion reward factor is pinned by
`tests/lab_arena/test_lab_arena_service_rules.py`.

### Provider costs

The current sourcing policy gives each ICP a $4.00 sourcing admission limit.
A call admitted below $4 may finish above $4; record its full charge
and retain its result, then refuse further paid calls for that ICP. Valid
output is still scored, and the other ICPs continue. The admission limit is
not an absolute upstream charge ceiling.

An unresolved charge stays reserved and is never silently treated as zero.
Cost eligibility is pinned by `tests/lab_arena/flat_per_icp_cost500_postgres_test.py`.

## Required service configuration

The service reads its `LAB_ARENA_*` settings in `lab_arena/wiring.py`. Key
boundaries:

- `LAB_ARENA_SERVICE_KEY`: use a scoped
  `sb_secret_` API key whose JWT template role is `lab_arena_service`.
- `LAB_ARENA_BASELINE_SOURCE_URL`: optional in live mode. The only live daily
  baseline source is the promoted `leadpoet/leadpoet-sales-agent` `lab` branch.
  Remove an old `main` override before service startup. Shadow mode can set a
  different public HTTPS candidate archive.
- `LAB_ARENA_SIGNING_KEY_ID` is
  needed only when a live, reward-enabled published round is activated.

For a release upgrade, apply only the required committed migrations through
the configured repository migration helper before service startup. Then check
the service wiring:

```bash
python3 scripts/run_lab_arena_service.py --check-only
```

### Frozen grading and repairable reviewer runtime

Grading bytes stay frozen. Only unfinished judgments may use an exact-source
repaired reviewer runtime, because graded results must stay reproducible.

The round's `scorer_image_digest/reference` remains its immutable grading and
cache identity. Never change it to repair unfinished reviews. Grading prompts,
models, evidence rules, scoring code and dependencies remain in that image.
Do not substitute the entire latest scorer for a frozen round.

`scripts/build_arena_reviewer_runtime.py --grading-image <digest-reference>`
composes one runtime image on that exact base. It does not rebuild dependencies
or copy current grading modules. Unknown source
shapes fail the build. The tool
checks the actual added image layer and unchanged process configuration.
Each correction option and its pinned file hashes are owned by its
`scripts/arena_reviewer_*_seam.py` script and matching
`tests/test_arena_reviewer_*_seam.py` test. Preserve the prior runtime's
explicit correction options when building its replacement; select a new option
in addition to those options.

Deploy a verified composition through the trusted reviewer-runtime mapping.
The mapping is separate from frozen round configuration. A score lease pins
the selected runtime when its generation starts. A later deployment cannot
change that lease's image; a later unfinished retry can use the repair.
Execution images, accepted judgments, frozen cache keys, partial checkpoints,
provider request identity and score calculation do not change. The normal
judge queue and completion path remain the only scoring path.

Apply migration `495-lab-arena-reviewer-runtime-selection.sql` through the
canonical migration helper. Build with `--push`, then independently verify the
published digest with `--verify-image`. On the reviewed gateway release, run
`scripts/register_arena_reviewer_runtime.py` with `--grading-image`,
`--runtime-image`, and the protected `--environment-file`. Its default is a
read-only plan; activation requires `--apply` and
`LEADPOET_ARENA_REVIEWER_RUNTIME_APPLY=1`. Do not update a frozen round or
replace the default grader with an older round's runtime image. Rollback uses
the same registration command to select the original grading image for future
leases; existing leases and accepted work stay intact.

Before activation, replay the affected failure and completed positive/negative
controls. Compare original and extracted request payloads and grading outputs.
After activation, check both grading and runtime identities on actual leases,
accepted-work hashes, cost settlement, publication and downstream weights.
Successful image construction or a host restart alone does not prove recovery.

### Verify a scorer release separately from a host release

A gateway or validator restart does not rebuild the scorer image. The CI image
smoke build does not push an image or update production configuration. A merged
scorer fix is therefore not evidence that any round runs it.

For a change intended to affect scoring:

1. Build and publish the image with `scripts/build_lab_arena_judge_image.sh`
   from the clean, reviewed source. Test the affected path and controls inside
   that exact digest, including the normal runner, broker, cost settlement,
   completion and publication path where relevant.
2. Update only `LAB_ARENA_SCORER_IMAGE` through the protected configuration
   procedure. Use the digest-pinned reference. Run the canonical gateway
   release so both API and the sole round driver load it. Restart validators
   only when their host code also requires deployment.
3. Read back the selected image from both actual API and driver processes.
   Retain the image digest, build source and test results. A host source SHA or
   successful health response does not establish scorer deployment.
4. At normal benchmark commitment, verify the round's persisted image digest
   and reference, then the actual execution/scoring leases. Only then report
   the scorer as active for that round. An open round can still display its
   earlier image until commitment; an already committed round keeps its pin.

These are release acceptance checks, not a new runtime identity gate. Do not
require gateway and scorer Git SHAs to match, add validator attestation, or
change a frozen round to make the checks pass. Report an incomplete scorer
release as incomplete even when the host deployment succeeded.

Judge model routes are owned by `lab_arena/reasoning_models.json` and
`lab_arena/scoring.py`. Judge-only activation does not enable
miner full-thinking, alter its baseline or relax its evidence requirements.

Start the service (local or shadow only; production uses `gw_restart.sh`,
which runs `--no-driver` API replicas plus one `--driver-only` process):

```bash
python3 scripts/run_lab_arena_service.py --host 127.0.0.1 --port 8792
```

## Canonical restart claim drain

The restart and claim-drain procedure is in
[paired restart](../docs/arena_paired_restart.md). For normal validators see
[Normal Arena validators](../docs/arena_normal_validator_weights.md).

The 18 GB Docker free-space guard (`GATEWAY_DOCKER_LIVE_RUNTIME_MIN_FREE_BYTES`,
default `18000000000` in `gw_restart.sh`) is the owner's threshold. Do not lower
it, and do not grow EC2 instances or storage to fix accumulation.

The service creates a daily round at 00:00 UTC by default. Set
`LAB_ARENA_DAILY_CUTOFF_UTC` to select another hour, or create one manually:

```bash
python3 scripts/lab_arena_admin.py create --cutoff 2026-09-05T00:00:00Z
```

Each round freezes `LAB_ARENA_NETWORK` and `LAB_ARENA_NETUID` in its
configuration. API and driver instances only select rounds in their configured
chain scope. Historical rows without these fields are treated as Finney/netuid
71. This permits a pinned testnet service to use the shared database without
redirecting or advancing a Finney round. Reward activation and published reward
history are independent for each chain scope.

## Runner configuration

Each runner needs Linux AMD64, root access for the sandbox mounts, and an
executable gVisor `runsc`. A validator that runs submitted dependencies needs
CPython 3.11 to resolve wheels for the sandbox. Run the validator with CPython
3.11, or provide the trusted interpreter at `/usr/local/bin/python3.11` or
`/usr/bin/python3.11`. Start the runner with:

```bash
python3 scripts/run_lab_arena_runner.py
```

When the three-strike guards stop a runner from claiming work, inspect and
repair that host before restarting it; healthy runners can claim the retries.
The guards are pinned by `tests/lab_arena/execute_host_cooldown396_postgres_test.py`.

Old test work directories under `/var/lib/lab-arena` can keep their image and
source caches. Review the dry-run candidate list from
`scripts/prune_arena_workspace_caches.py` before rerunning it with `--apply`.
Install and enable `deploy/leadpoet-arena-cache-retention.service` and `.timer`
only after the dry-run candidate list has been reviewed on that host.

## Miner flow and Git promotion

Miners use `python scripts/lab_arena_miner.py interactive`; see
[miner model submissions](../docs/miner-model-submissions.md).

Configure one repository-scoped host credential: `LAB_ARENA_GIT_SSH_KEY_PATH`
for a write-enabled deploy key, or `LAB_ARENA_GITHUB_TOKEN`. Do not set both.
SSH requires a verified GitHub host key and a private key readable only by its
owner. Credentials never enter miner runs.

Outside promotion, `main` remains a development branch. A later `main`-only push
does not affect production. The next daily round loads the promoted `lab` code;
the organizer still owns the baseline entry, while the winning miner remains
the reward payee.

## Rewards and competition controls

Competition publication is separate from reward activation. Shadow rounds and
rounds created with rewards disabled cannot activate rewards later.
An activated database record is not proof that chain weights were submitted;
verify canonical publication, validator submission, finalization, and readback.

Keep the live Arena service available for weight-state requests while pausing
new competition work. Set `LAB_ARENA_DAILY_CUTOFF_UTC=disabled` to stop automatic
creation of new rounds; existing rounds continue. Set
`LAB_ARENA_REWARDS_ENABLED=false` to create future rounds with rewards disabled.
This setting is frozen into each round and does not change existing rounds or
their governing reward history. Validators continue their independent weight
loop. Setting `LAB_ARENA_MODE=off` or stopping the Arena service also removes
weight-state availability and is a service shutdown, not a scoring-only pause.

### Reopen a round published after a reviewer outage

`review-hold --action rerun` (above) also covers a round that already
published `no_king` with only the baseline because every challenger review
failed with `code_review_provider_unavailable`, our route rather than the miner.

```bash
python3 scripts/lab_arena_admin.py review-hold --round <round-id> --action rerun --dry-run
python3 scripts/lab_arena_admin.py review-hold --round <round-id> --action rerun \
  --approval-ref <who-approved> --expect-round-sha256 <round_sha256 from the dry run>
```

The dry run prints the round hash, each listed row's hash, every field that
changes, the next round and `republish_by`. It changes nothing. It refuses,
with its reason, unless the preconditions in
`scripts/702-lab-arena-review-outage-reopen.sql` hold (tested by
`tests/lab_arena/test_lab_arena_review_outage_reopen.py`).
Repeating the apply step changes nothing.

If the round has not republished by `republish_by`, the driver cancels
it with `review_outage_reopen_expired`. Cancelling unblocks the next round and
keeps the archived `no_king` basis. A round that republishes crowned still
needs baseline promotion before the next cutoff, as any crowned round does.
`scripts/lab_arena_admin.py cancel` stays the emergency exit.

## Rollback floors

- Do not roll back to a version that ignores the
  `LAB_ARENA_BENCHMARK_DISCLOSURE_FROM` marker while a marked round still needs
  privacy.
- After atomic 587 changes the dependent RPCs,
  `585-lab-arena-review-deadline-recovery-rollback.sql.template` fails closed
  on those new hashes. Do not edit its guards to force rollback;
  any rollback across that dependency needs its own exact reviewed plan.
- After a baseline capture snapshot freezes, do not use the older `a88f94b2`
  or `4b51d975` releases, which do not understand that snapshot. Use a
  corrected release that preserves the contract.
