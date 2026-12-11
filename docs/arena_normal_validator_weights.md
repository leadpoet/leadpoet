# Normal Arena validators

The primary, Yuma, Rizzo, and other subnet validators run
`python neurons/validator.py` with their own local Bittensor hotkey. This entry
point runs the same `lab_arena.validator` implementation as the installed
`leadpoet-validate` command and the managed service.
Nitro, an enclave, KMS key unwrapping, and the retired auditor client are not
needed to run this process.

## Scoring and authorization

On mainnet, a registered hotkey with an on-chain validator permit has validator
status, including below 75,000 effective subnet stake weight. New Arena
execution/scoring jobs and planned capacity additionally require **at least
75,000 effective subnet stake weight**. Exactly 75,000 qualifies. Activity does
not bypass the scoring minimum or disqualify a permitted validator.
Every qualifying validator can claim automatically; round runner lists do not
grant or deny access. Test networks retain the existing gateway rule: active
or permitted for scoring, without the mainnet stake minimum. Weight retrieval
requires a validator permit on every network. Both checks use the shared
gateway role helpers; validator identity is separate from scoring eligibility.

Arena reads chain `total_stake` (Bittensor `Metagraph.S`) from its finalized
snapshot, with the existing 60-second cache. Stake changes take effect after
finality and cache refresh. Missing or invalid chain data stops new claims.
Registration, stake, and same-coldkey miner exclusions use one snapshot.
Lease ownership, signatures, stage rules, code review, and miner self-dealing
checks remain in place.

The Arena minimum applies when issuing a lease. A stake decrease alone does not
reject an already-issued job's source/image access, provider calls, or result.
Existing identity and lease protections still apply. Below-threshold claims
for new work return `403 runner_stake_below_minimum`; the runner idles and keeps weights
running. No recent benchmark work is required to retrieve the signed weight
state, regardless of stake.
Subnet registration and a validator permit are required for retrieval at every
stake level. Existing signed transactions recover independently of new work.
An exact signed-request retry can recover its already-issued lease after a
stake-only drop, without allocating or extending work.

`LAB_ARENA_RUNNER_HOTKEYS` names planned validators, not an access allowlist.
New rounds require at least one eligible planned validator. This check does
not reduce the configured miner admission limit. Zero eligible planned
validators stops creation of a new round, but not processing existing rounds
or publishing weight state.
Existing round configurations and admitted submissions are not rewritten.

The validator pulls assigned miner source, runs the existing Arena ICP and
scoring path, and reports results with its local hotkey. Miner provider
credentials remain in the gateway broker. Validators and submitted models do
not receive the raw keys. The existing gVisor/runsc sandbox is still needed for
scoring; removing Nitro does not remove the model sandbox.

On a private ECR scorer cache miss, the runner uses its active lease to get
temporary download links from the gateway. The gateway limits access to the
exact common scorer image frozen into that round. The runner uses the existing
OCI digest, size, platform, and safe extraction checks before caching the image.
Validators need no AWS account or shared registry credential. Public registry
images keep their existing download path.

Download links are bearer capabilities. They are sent with `Cache-Control:
no-store`, kept in memory, and excluded from logs. ECR links last at most one
hour and can remain valid after the issuing lease ends. The gateway issues
them only while the requesting validator's lease is active. Miner provider
credentials are separate and remain in the gateway broker.

Weights start independently, before scoring setup. An empty queue, missing
runsc, scoring setup error, or scoring-loop error causes scoring to wait/retry,
without stopping the weight loop. New weight preparation does not depend on
recent scoring work. Scoring works again when its dependency recovers.
Known host failures include a safe reason and the configured local path in
logs. Provider exception text and runtime subprocess output are not logged.
`scoring loop resumed` means polling recovered; an accepted completion is still
needed to prove that actual Arena work succeeded.

## Weight submission

The validator signs its weight-state request with its own local hotkey. The
gateway verifies the request signature, freshness, action, epoch, and chain
scope, then checks registration and the validator permit in its finalized
metagraph. Anonymous requests and hotkeys without permits cannot retrieve the
signed weight state, which includes its signed reward basis. All permitted
validators can retrieve this state without recent work, at any stake level.
Weight access does not query Arena participation records. The old public
reward-basis routes are removed, and public round
responses no longer include the signed reward basis. The signing public key
and normal public competition results
remain public; this access rule does not make revealed on-chain weights private.

The validator verifies the gateway signing-key pin and the signed accepted
Arena state, including the governing reward basis, chain identity, subnet,
epoch window, and burn hotkey. It derives the same canonical winner/burn vector
from finalized UID ownership and signs the time-locked commitment with its own
local hotkey. The existing runtime, nonce, mortal transaction, and exact
transaction checks still apply.

Finney runtimes 494, 495, 497, 498 and 499 use the same
`commit_timelocked_mechanism_weights` call and signature payload layout, with
transaction version 2 and a 32-block mortality window. The signer rejects
unknown transaction versions and any era that extends beyond the accepted
weight state's validity.

Runtime 501 (from block 9,693,957) uses transaction version 3. It adds the
`CheckPqBinding` signed extension, which has no extrinsic or signed-payload
bytes, so the call index (`0776`), call fields and extrinsic encoding are
unchanged and only the signed transaction version differs. The 501 fixtures
rebuild two finalized commits by other validators (blocks 9,694,200 and
9,694,201) byte for byte and verify their sr25519 signatures; the same
payload with transaction version 2 does not verify.

A runtime the profile does not list inherits the nearest earlier measured
runtime's profile, so an upgrade that keeps the transaction version still
signs. A changed transaction version is rejected until it is measured. Runtime
499 was compared with 498 on the metadata of finalized block 9,680,000: the
call index, call fields, signed extensions and encoded call are identical.
Reveal proofs still need a measured event profile for each runtime.

The finalized snapshot finds the current SN71 epoch boundary by probing
`LastEpochBlock` first, then falls back to the index search.

Historical reads (epoch boundaries, the just-finished epoch's snapshot,
inclusion state and reveal proofs) use the archive endpoint. It is
load-balanced across nodes at different heights; after runtime 501 some
trailed the live finalized head by 300 to 1,150 blocks. When the archive
answers a block read with null, or any read with a JSON-RPC error such as an
unknown block, the same call is repeated on the live node, which keeps about
256 blocks of state. Transport failures are not retried there. Every caller
still checks the hashes, headers and state it receives, and a block neither
node has fails the cycle, which retries on the next poll.

The fixtures for runtimes 495, 497, 498, 499 and 501 use finalized blocks
9,578,566, 9,587,206, 9,639,045, 9,680,442 and 9,694,116, respectively. Each
fixture pairs the parent block's runtime metadata with SN71 reveal events in
the finalized block: validator UIDs 0 and 155 through runtime 498, UIDs 250,
72 and 3 for runtime 499, and UIDs 23 and 104 for runtime 501.

Reward-basis v2 uses the [improvement reward slots](arena_reward_slots.md).
The gateway and validator use the same canonical slot allocation code. Keep
validators updated before a v2 basis becomes effective; historical v1 signed
states and pending transaction recovery retain their original arithmetic.
New accepted states using a v2 reward basis sign
`slot_eligibility: until_replaced`, so occupied slots keep paying past the old
45-epoch basis limit while their signed decay
continues. States without the marker keep the old limit, including during a
rolling upgrade. The public eligibility status uses an existing accepted state
when one exists, so it reflects the rule that the validator will apply. It
reports unknown eligibility before a v2 state is accepted for that epoch.

The gateway publishes
each epoch's state from the governing reward basis, even when no new model has
been scored. A missing, invalid, conflicting, or expired accepted state stops that
submission. It never becomes an invented burn-only state.

Signed bytes are persisted before broadcast. Restarts and uncertain results
reuse those exact bytes. A fresh attempt requires proof of expiry, absence of
inclusion, an unchanged nonce, and a successful authenticated state read. Each
cycle attempts the current epoch first, then advances one prior reveal or report.
After an accepted state closes, a later transaction can advance the wallet nonce.
The validator can close the original journal as expired once the live and archive
reads cover every block in its mortal era, the signed bytes are absent, and the
archive confirms its signed nonce at the final block of that era. It keeps the
original signed record and writes a local expiry receipt. Only the latest
finalized nonce can authorize a retry while a state is open.

Prior work rotates across unfinished journals, including after a failed read or
report. A recovery backlog cannot consume the cycle before current signing.
Each chain operation retains its existing timeout. Success requires finalized commitment/reveal readback,
`LastUpdate`, the exact revealed vector, and unchanged rewarded UID ownership.
Commitment inclusion alone is not success.

Historical runtime 468 recovery can encounter several commitments for the same
validator in one reveal block. For that exact measured runtime, the validator
checks the full parent queue before selecting an event. Multiple entries require
a complete queue-to-event proof in runtime order, with canonical adjacent
headers, the active reveal epoch, and unchanged account UIDs. The expected
commitment must be the final entry for its account so final weight storage can
confirm its vector. Missing or ambiguous events, retained queue entries, epoch
boundaries, and unreviewed runtimes remain unproved. Preserve their journals;
this verification does not clear or replace a pending transaction.

The local host can now access its own hotkey. Protect that machine and wallet
file. Gateway signatures authenticate Arena decisions; local signing does not
independently prove that Arena accepted the correct scores. No receipt graphs,
release identity, model ancestry, or legacy Research Lab verification is used
to authorize these weights.

## Run a validator

Install the repository's existing Python dependencies in a Python 3.11 virtual
environment. The pinned Bittensor 10.5 runtime supplies drand 2.x; the old
Bittensor 9/drand 1 host environment cannot submit stateful commitments.
Create a new environment instead of upgrading the old auditor environment in
place. That can leave incompatible legacy SCALE packages installed. Keep the
existing wallet and validator state paths when changing environments.

From the updated repository checkout:

```bash
python3.11 -m venv .venv-arena
. .venv-arena/bin/activate
python -m pip install -r requirements.txt
python -m pip check
```

`setup.py` uses this same dependency list. A built package also includes the
local signer's Python modules, public chain profiles, and SN71 epoch mapping.
It does not require Nitro or enclave tooling.

Use Linux x86_64 and the existing runsc setup to score models. The current
sandbox requires root for its mounts, resource limits and isolated worker
identity. Normal startup uses existing non-interactive sudo permission when
available. It keeps the same Python environment, wallet, state and runner paths,
and configured proxies. It never prompts for a password, changes sudo policy,
or starts a second validator. A root process, including the supplied systemd
service, continues directly. Without the required permission, weights still
run and scoring reports `root_required`. Code cannot grant missing host rights.
Root inside a restricted container may still lack the required mount and
namespace capabilities; use the installed-runtime probe below to verify them.

Install the complete matching gVisor package or release bundle. Current releases
can require the companion `gvisor-bin/` directory beside `runsc`; copying only
the executable may leave an incomplete installation. Follow the
[official gVisor installation instructions](https://gvisor.dev/docs/user_guide/install/).
Select its actual absolute path with `LAB_ARENA_RUNSC_PATH` in the service's
configuration, or with `--arena-runsc-path`. The command-line flag takes
precedence, then the environment. Without an explicit setting, the validator
uses `/usr/local/bin/runsc`, or `/usr/bin/runsc` when the first path is absent.
These are the standard release-bundle and apt-package locations. It does not
search arbitrary `PATH` entries or download a replacement binary. An explicit
incorrect path fails rather than selecting a different installation.

For Finney SN71, the validator includes the public RPC endpoint, gateway URL,
and trusted gateway signing-key hash. No public-configuration exports are
needed. The root `env.example` configures Gateway/Arena services; do not copy it
for a normal validator. Validators do not need `SUPABASE_URL`,
`SUPABASE_ANON_KEY`, `SUPABASE_SERVICE_ROLE_KEY`, or `OPENROUTER_API_KEY`.
Provider credentials remain in the gateway broker.

Scoring also requires at least one Webshare proxy in the validator environment.
The recommended setup is nineteen distinct US proxies, configured as
`LAB_ARENA_WEBSHARE_PROXY_1` through `LAB_ARENA_WEBSHARE_PROXY_19`, using your
own credentials. Together with the native host route, these provide up to
twenty execution slots, subject to memory and the frozen round ceiling.
Each usable proxy must pass the startup connection and distinct public exit-IP
checks. A typed transport failure excludes that route until the next normal
startup; the log reports the excluded slot and verified capacity. Invalid
inventory or exit identity still stops scoring startup.
See [proxy configuration](arena_parallel_icps.md#validator-configuration)
for details and reuse of an existing proxy file. Without a configured proxy,
scoring setup fails and retries while the independent weight loop continues.

Keep existing state and work paths on updates. On a first installation, choose
persistent writable directories and replace the proxy placeholders below:

```bash
export LAB_ARENA_VALIDATOR_STATE_DIR="$PWD/validator-state"
export LAB_ARENA_RUNNER_WORK_DIR="$PWD/arena-runner"
export LAB_ARENA_RUNSC_PATH=/usr/local/bin/runsc
export LAB_ARENA_WEBSHARE_PROXY_1='http://USER:PASSWORD@YOUR_PROXY_HOST:PORT'

python neurons/validator.py \
  --netuid 71 --subtensor.network finney \
  --wallet.name YOUR_WALLET --wallet.hotkey YOUR_HOTKEY \
  --wallet.path /absolute/path/to/YOUR_WALLETS_DIRECTORY
```

`validator-state/` and `arena-runner/` are local runtime directories at the
checkout root. Git ignores them, but an update must keep their contents and
their configured absolute paths. Keep a separate backup of persistent state.
Do not remove these directories to make a checkout appear clean.

For a local **Finney node**, keep the network identity and add the RPC endpoint:

```bash
# Add to the validator command above:
--subtensor.chain_endpoint ws://127.0.0.1:9944
```

The endpoint must serve both WebSocket and HTTP JSON-RPC at the same origin.
Use `wss://` for a remote node; plaintext `ws://` is permitted only on loopback.
The node must follow the selected network and support the finalized reads used
by the validator. Finney archive proofs use the official public archive by
default. To use an operator-owned archive, set `LAB_ARENA_ARCHIVE_ENDPOINT` or
pass `--arena-archive-endpoint`; the command-line flag takes precedence. Test
networks use the selected live endpoint as the archive default.

Archive endpoints must be credential-free WebSocket or HTTP origins, or explicit
trusted HTTPS URLs with a path. HTTPS archive paths retain their exact case,
escaping and trailing slash; paths on other schemes remain invalid. Userinfo,
query strings and fragments are not permitted. The signer
converts `wss://` to `https://` and `ws://` to `http://` for JSON-RPC, so the
same endpoint must accept HTTP POST requests. Remote endpoints require TLS with
normal certificate verification. There is no insecure TLS bypass. Plaintext is
allowed only on a loopback address. Select an archive that you operate and
trust because its raw RPC replies remain a trust input. The existing genesis,
cutover, exact-block, runtime-profile, and signing checks reject inconsistent
chain data; they do not authenticate an arbitrary archive operator.
Do not put an RPC URL in `--subtensor.network`, and do not set the endpoint to
the bare word `finney`. A TLS connection reset means the RPC connection failed;
check the node, TLS proxy, and network path without disabling certificate checks.

An explicit `--subtensor.chain_endpoint` overrides `LAB_ARENA_CHAIN_ENDPOINT`;
otherwise that environment setting overrides the network's public endpoint.
Existing `LAB_ARENA_API_BASE_URL` and `LAB_ARENA_SIGNING_KEY_HASH` overrides
remain supported. A different gateway, network, or subnet requires its explicit
trusted gateway URL and signing-key pin. Finney SN71 defaults are not used to
trust a custom gateway. Use the trusted pin supplied by the subnet operator if
it changes. Do not blindly accept a key fetched from a gateway.
The hotkey must already exist as a private regular wallet file (mode 0600).
The validator does not create or replace wallets.

`scripts/run_arena_validator.py --environment-file ...` loads
`LAB_ARENA_ARCHIVE_ENDPOINT` from its protected environment file. The direct
`python -m lab_arena.validator` entry point reads the current process environment but
does not load a `.env` file by itself.

For example, add the selected origin to the existing private service file:

```dotenv
# /absolute/path/to/arena-validator-service.env (mode 0600)
LAB_ARENA_ARCHIVE_ENDPOINT=wss://archive.operator.example:443
```

Then run the existing launcher and verify readiness before normal service use:

```bash
sudo /absolute/path/to/.venv-arena/bin/python \
  scripts/run_arena_validator.py \
  --environment-file /absolute/path/to/arena-validator-service.env \
  --check-only
```

For the direct `python -m lab_arena.validator` command, pass
`--arena-archive-endpoint wss://archive.operator.example:443` instead.

For a service, the equivalent wallet settings are `LAB_ARENA_WALLET_NAME`,
`LAB_ARENA_HOTKEY`, and `LAB_ARENA_WALLET_PATH`.
`LAB_ARENA_EXPECTED_HOTKEY` can additionally bind deployment to an existing
public identity. Use an absolute wallet path in services.
Test networks require their matching epoch mapping and an explicit
`LAB_ARENA_BURN_HOTKEY`.

Append `--check-only` to verify local signing access, the gateway key pin,
and finalized chain identity without broadcasting or claiming work.
This check does not verify scoring. Keep it as the mandatory service startup
check so a missing scoring dependency cannot stop weight submission.
`--once` runs one scoring poll and one weight cycle; it is not a substitute
for a continuously supervised process or finalized reveal verification.

Run only one process per hotkey. Keep the same weight state directory across
updates and retries. Never put provider keys or wallet seed values in service
configuration, logs, or Git.

The supplied systemd unit is the canonical supervisor. It sends SIGTERM to the
validator and allows 9,300 seconds for current work to drain. If PM2 supervises
the direct `scripts/run_arena_validator.py` Python launcher, use fork mode,
one instance, `treekill: false`, and `kill_timeout: 9300000` milliseconds.
The Python parent handles SIGINT and SIGTERM; PM2 must signal that parent
without signaling its sandbox children at the same time. Verify the active PM2
options and the persistent state paths before a restart during active work.
The timeout alone does not prove that work drained. PM2 documents its default
1.6-second forced stop and the configurable timeout in its
[graceful shutdown guide](https://pm2.keymetrics.io/docs/usage/signals-clean-restart/).

## Diagnose scoring setup

Run `--check-scoring-only` with the same interpreter, runtime path, work path,
and account as the validator. It uses the same existing non-interactive sudo
permission as normal startup. It checks Linux x86_64, the selected executable,
rootful service identity, bounded five-second `runsc --version` and isolated
Python `pip --version` invocations, and runner
directory access, including `sandboxes`, `runs`, `images`, `sources`, and the
fixed `/tmp` socket root. It creates missing named runner directories with private
permissions and removes only its own temporary write probes. Existing runner
root permissions, wallets, journals, and cached files are preserved. Existing
`sandboxes` and `runs` directories retain the normal private-mode requirement.
Configured work-directory symlinks, including parent components, are rejected
without following or replacing them. The fixed OS `/tmp` alias is resolved and
probed without changing shared-directory permissions.

## Retired test workspace cache retention

Each Arena work directory has its own bounded image and source cache. An old
test work directory can retain its cache after the test process exits. Use the
cache retention command to inspect direct children of `/var/lib/lab-arena`.
It selects completed `images`, `sources`, and `judge-images-*` cache entries
whose markers are at least seven days old in workspaces with no recent root,
run, or sandbox activity. It preserves the active `runner`
directory, wallet directories, `runs`, `sandboxes`, results, source trees,
journals, unknown files, recent entries, and symlinks. A running Arena process
or a held workspace lock prevents removal. The command fails closed if it
cannot inspect relevant process metadata.

From the release checkout, review the exact candidates first:

```bash
sudo /home/ec2-user/arena-validator-venv311/bin/python3 scripts/prune_arena_workspace_caches.py \
  --workspace-root /var/lib/lab-arena \
  --active-work-dir /var/lib/lab-arena/runner \
  --active-work-dir /var/lib/lab-arena/minerproof2-vn1zwn \
  --active-work-dir /var/lib/lab-arena/cleanup-e2e-20260907 \
  --older-than-days 7
```

After review, use the same command with `--apply` to remove only the listed
cache entries. Output is one JSON record per entry and a total. New runners
hold a shared workspace lock while their caches are in use. The maintenance
command takes an exclusive lock and skips locked workspaces. The
`deploy/leadpoet-arena-cache-retention.service` and `.timer` units run this
bounded operation each day; install and enable the timer only after the
dry-run candidate list has been reviewed on that host.

For a service installation, from the release checkout:

```bash
sudo /absolute/path/to/.venv-arena/bin/python \
  scripts/run_arena_validator.py \
  --environment-file /absolute/path/to/arena-validator-service.env \
  --check-scoring-only
```

Use your installed interpreter and service environment file. The command reads
no wallet, contacts no gateway or chain, claims no work, and broadcasts nothing.
It exits nonzero with a reason on failure. Success explicitly reports
`sandbox_execution=not_checked`; it does not prove mounts, sandbox execution,
gateway authorization, or accepted scoring. This mode is mutually exclusive
with `--check-only` and `--once`.

`--check-scoring-only` also checks the configured proxy inventory, real CONNECT
transport, distinct public exit IPs, and memory-supported capacity using the
same checks as normal scoring startup. It makes bounded public network probes,
but no paid provider requests. Missing or invalid proxies fail this check.
`--check-only` remains a separate wallet/chain check and does not test scoring.

| Reason | Required action |
| --- | --- |
| `runsc_path_invalid` | Set the absolute path to the installed executable. |
| `runsc_missing` | Install runsc or correct the configured path. |
| `runsc_not_executable` | Check the file type, execute permissions, parent access, and noexec mounts. |
| `runsc_unusable` | Check executable architecture and the complete matching installation. |
| `runsc_probe_timeout` | Investigate why the installed runtime's version check hangs. |
| `runsc_probe_cleanup_failed` | Inspect the host for a stuck version-check process; forced cleanup could not be confirmed. |
| `dependency_installer_unavailable` | Install pip for the Python interpreter used by the validator. |
| `dependency_installer_probe_timeout` | Investigate why that interpreter's pip version check hangs. |
| `dependency_installer_probe_cleanup_failed` | Inspect the host for a stuck pip check; cleanup could not be confirmed. |
| `unsupported_host` | Use Linux x86_64 for this Arena integration. |
| `root_required` | The process is not root and existing non-interactive sudo permission was unavailable. Scoring cannot start; weights continue. |
| `unsafe_work_directory` | Inspect the reported path; preserve its contents and correct the configuration. |
| `work_directory_unwritable` | Check ownership, permissions, read-only mounts, and available storage. |
| `sandbox_launch_failed` | Inspect the private launch diagnostic and run the installed-runtime probe. |
| `sandbox_startup_timeout` | Sandbox creation exceeded its startup deadline; inspect the private launch diagnostic. |
| `proxy_environment_invalid` | Check the private proxy file path, owner, mode 0600, and syntax. |
| `proxy_inventory_invalid` | Configure at least one unique indexed proxy URL. |
| `proxy_preflight_failed` | Check proxy credentials, CONNECT access, and distinct public exit IPs. |
| `retired_parallel_config` | Remove `LAB_ARENA_MAX_PARALLEL_RUNS`; proxy and memory checks determine capacity. |

After host checks pass, exercise the actual installation with the existing
probe from the same release and with equivalent service privileges:

```bash
sudo /absolute/path/to/.venv-arena/bin/python \
  scripts/_lab_arena_runsc_probe_ci.py \
  --runsc-path /usr/local/bin/runsc
```

Substitute the exact runtime path used by the validator. Always pass
`--runsc-path` when diagnosing an installed service: omitting it downloads a
separate runtime for CI and can conceal a broken service installation.
`--dry-run` validates only the probe plan. A real pass ends with
`LAB_ARENA_RUNSC_PROBE_SUCCESS` and covers execution, worker sockets, read-only
filesystem behavior, timeout, output limits, the agent entrypoint, and cleanup.
For networking it checks the `--network=none` command and a failed outbound
connection smoke test. An unreachable destination can also make that connection
fail, so this test alone does not independently prove network isolation.
The probe uses local provider fixtures and no production leases or credentials.
On a launch failure it prints `LAB_ARENA_RUNSC_PROBE_FAILED` with the bounded,
redacted launcher exit code and stderr. The same diagnostic is retained in
private validator logs and `runtime.error` trajectory events for real jobs.
A successful `runsc --version` check alone does not prove sandbox creation.

Expected claim states such as `paused` during a gateway restart are idle, not
claim failures. Repeated authenticated zero-call host failures can exclude a
validator from new assignments for the rest of that round. A local restart does
not clear that guard; use the installed-runtime probe to check a repair without
consuming another miner job.

### Central operational diagnostics

Updated validators send bounded operational events through
`POST /arena/v1/validators/events` on their existing gateway. The normal primary
service and external `neurons/validator.py` entrypoint use the same sender.
No database credentials, new secret, or additional logging service is needed.
Apply migration `434-lab-arena-validator-events.sql` before deploying the receiver.

The existing hotkey signs each request. The gateway checks the signature,
network, subnet, and finalized validator permit, then writes private
`lab_arena_validator_events` rows. An active job lease is not required, so
scoring setup failures remain visible while weights continue. If an event names
a run, the database checks that validator's ownership and derives the round,
submission and ICP fields. Self-reported logs grant no execution, scoring,
recovery or weight authority.

Events cover startup, worker/proxy readiness, loop failures and recovery,
claim/discovery errors, sandbox startup errors, and completion delivery errors.
Five-minute state summaries include observed loop state, active work and recent
progress times. Each process has a session ID and source metadata. Compare
these observations with the existing per-run trajectories; a live weight loop
does not prove an active scoring loop.

The sender keeps at most 64 events in memory and suppresses repeated errors for
five minutes. Delivery runs separately from scoring and weights, with a bounded
transport timeout and retry backoff. Requests contain at most 16 events and
32 KiB; each event is at most 4 KiB. Storage accepts at most 60 events per minute
and 1,000 per day per validator, with bounded cleanup of records older than
14 days. Only allowlisted fields are accepted. Credentials, full provider
bodies, environment dumps and unrestricted host-log streams are excluded.

For a private operator query, use the existing protected database access:

```sql
SELECT created_at, occurred_at, validator_hotkey, event_kind,
       round_id, submission_id, icp_position, run_id,
       gateway_source_commit, content
FROM public.lab_arena_validator_events
WHERE validator_hotkey = '<validator hotkey>'
ORDER BY created_at DESC
LIMIT 50;
```

A missing heartbeat means no recent report, not a proven host cause. A process
that cannot load its signing identity, is killed before sending, cannot reach
the gateway, or still runs old code cannot report that condition centrally.
Events queued only in memory can be lost on a hard kill. The absence of reports
must therefore be checked against authenticated gateway requests and job state.
Normal external-validator upgrades activate capture; no operator must export
host log files for failures that the updated running service records.

Then verify a real eligible Arena job reaches an accepted completion, and
independently verify finalized weight reveal for that validator. An empty queue
or a live process proves neither. `included_pending_reveal` means the commitment
is included while reveal confirmation remains pending. Preserve all weight
journals through repairs and restarts. Check every affected validator separately.

## Deployment

Apply committed migration `208-lab-arena-validator-scoring-authority.sql`
before restarting the gateway to this code. It removes the duplicate SQL
runner-list gate. SQL claims remain restricted to the gateway service role.
Migrations through 207 remain prerequisites. This is not a change to scores,
promotion, rewards, or provider accounting.

The validator-only weight access correction needs no additional migration.
It does require both the updated gateway and updated normal validator client:
the client now sends a signed POST instead of an unauthenticated GET. Keep
validator journals and wallets unchanged during the paired update. There is no
anonymous compatibility fallback. Operators of validators must also
update their client; no new wallet or configuration setting is needed.

The 75,000 scoring stake gate itself needs no additional migration.
Before enabling it, verify qualifying planned capacity for every open round.
Use the canonical gateway restart and retain existing runs and validator
journals. Rolling back to a release without this gate reopens low-stake claims;
use the existing operator claim pause if the minimum must remain enforced
while repairing a rollback. Weight-state retrieval remains available.

Use the canonical gateway restart. For the validator, prepare a mode-0600
environment file with the public configuration and local wallet path, then run
the exact pushed main controller:

Canonical gateway and normal-validator restarts do not wait for GitHub Actions
test completion or GitHub release attestation. They still require the exact
local commit and build identity, runtime integrity checks, and normal epoch,
lease-drain, readiness, and live health gates.

```bash
git -C /home/ec2-user/leadpoet/leadpoet fetch --no-tags origin main
git -C /home/ec2-user/leadpoet/leadpoet show "$SHA:validator_restart.sh" \
  | VALIDATOR_DEPLOY_COMMIT="$SHA" bash
```

The controller stages exact committed source, preserves the journal/work
directories, and runs local-wallet readiness before draining the active
service. It then switches the service and retains the old release and private
configuration for rollback. It does not export an enclave key or create a new
hotkey. Use an existing owner-held wallet for the transition.

Host chain HTTP 429 retries use the canonical 60-second cooldowns. The default
30-second HTTP timeout stays unchanged; one logical call has at most 150 seconds
including both cooldowns. Other transient HTTP errors retain the shorter retry
schedule. Readiness contains multiple chain calls, so this allowance is not a
promise that every rate-limited proof will finish. Candidate preflight and
service activation each use the controller's default 300-second budget; the
activation budget includes the blocking start command and PID stability check.
The supplied unit also bounds its startup preflight to 300 seconds. Paired
restart still requires the separate bounded, same-process readiness proof.

Set `VALIDATOR_PYTHON_BIN` to select an already prepared compatible environment.
Without that override, the controller preserves the installed service unit's
explicit interpreter. It requires matching canonical start/preflight commands,
the exact loaded unit file, no drop-ins and no pending daemon reload; ambiguous
units fail before shutdown. Only a fresh installation with no unit file or
loaded unit defaults to `/home/ec2-user/arena-validator-venv311/bin/python3`.
Install the committed `requirements.txt` in the selected environment before
restarting. Keep old environments intact for rollback and other live users.
The controller checks the selected interpreter before wallet/chain readiness
and before stopping the service. It requires stable pip 26.2.2 or newer,
runtime certifi 2026.10.19 or newer, and pip's own patched certifi bundle at
that same minimum version. A source update alone does not update these packages.
It also parses both certifi bundles and rejects either compromised emSign G3
or AAA root by its exact DER fingerprint, independently of package versions.
Prepare and verify a replacement environment before activation; do not upgrade
an environment while its validator process is running.

The gateway retains its existing read-only ECR access and trusted scorer
repository setting. The validator does not need those settings. No additional
database migration or artifact-staging service is needed for scorer downloads.

The sample systemd service supervises the same normal validator. SIGTERM stops
new claims and drains current work. The old enclave need not be terminated to
run the local path; the controller does not manage unrelated enclave services.

## Validation

Run the focused gate in `docs/v2_deployment_verification_checklist.md`.
It covers local-wallet signing, safe restart/retry, finalized reveals, idle
weight submission, scoring with brokered miner credentials, and registered
validator authorization without runner lists, the exact stake boundary,
completion after a stake-only decrease, and below-threshold weight submission.

Report controlled tests, deployment readiness, and live finalized outcomes
separately. Do not claim Yuma or Rizzo is working solely because the primary is
working; each operator must run the updated process with their own wallet.

## Removing the recent-work weight gate

The gateway no longer uses the 24-hour participation lookup to authorize weight
delivery. This correction needs no database migration or validator configuration
change. Existing acceptance timestamps, lookup functions, and schema checks are
retained without rewriting job or scoring data. Restart the gateway at the fixed
commit; validators retry weight retrieval through their existing normal loop.
Scoring eligibility, miner rewards, weight vectors, wallets, and saved signed
transactions are unchanged.

## Locked collection settlement

A miner signs one spending limit for the sales sandbox. When a run completes and its trace and provider receipts verify, the ledger credits the funding hotkey at the rate set when the run was assigned. New standing assignments earn 1.5 times the settled, authorized generator charges. Earlier standing assignments retain their 1.25× rate. Both passing and failing task outcomes qualify. An unresolved receipt holds that job. [Funding and withdrawal](locked-collection.md#enrollment).

The signed weight basis retains the name `leadpoet.collection.fixed_run_quotes.v1`. For standing grants, its dollar amounts come from settled receipts. Historical fixed-price jobs retain their signed fees.

### Historical fixed-price launch

From the champion retirement epoch on Finney/71, the gateway signs a
`leadpoet.collection.fixed_run_quotes.v1` basis in the existing accepted
weight-state envelope. Update every participating validator's canonical
weight kernel before cutover. Older kernels reject the new basis.
Historical signed states and pending reveal journals keep their original
authority.

Use a signed blind pilot review and the private gateway's measured billing
records to calibrate each (scenario family, generator model). The fixed fee
is the average settled miner-funded OpenRouter and Deepline cost times 1.25,
rounded up to one micro-USD. Host-funded judge charges contribute zero to
this price. The price compiler verifies the entire pilot batch, stored
manifests, human review signature, QA report, and resolved costs. With the
migration authority, insert the compiled document into `collection_reward_launch`
as `pilot_evidence`, using network `finney`, netuid 71 and
`first_epoch = cutover_anchor.epoch + 1`. This stages the measured prices
and permits one live run. Check the source and recent finalized weights of
primary, Rizzo and Yuma before staging. The signed anchor can come from an interim burn-only epoch.

Champion retirement and paid launch are independent. To retire champions, use the migration owner to insert the next epoch and the current signed state hash into `public.collection_champion_retirement(first_epoch,previous_state_hash)`. Read back the current finalized epoch before inserting. Cancel any remaining active Finney/71 competition rounds using the existing `lab_arena_cancel_round` operation in the same transaction. The database serializes retirement against signed state publication and rejects stale anchors. The gateway immediately closes legacy submissions and promotions. With zero eligible quotes, validators use the existing designated burn hotkey for the full vector. The pilot can continue.

The worker stores
the first completed live job and its assessed artifact before activating
rewards. A fresh worker recovers that completion without another provider call.
The first accepted live job and activation commit together. A fresh finalized
chain read binds its current miner and payout epoch. Pilot runs and earlier
epochs cannot earn a retroactive quote. An operator can withdraw the staged
row before a job starts or after a failed attempt. A running or completed
launch job must be resolved first. The read-only
`collection_reward_schedule_v1()` shows the pilot-approved fees, limits
and any pending launch job. After the first paid job, its `first_epoch` is the paid settlement boundary. `collection_reward_start_v1()` identifies the first epoch signed with the collection weight basis.

### Epoch allocation and finalized payouts

For weight epoch E, sum the dollar targets of all eligible live miner-funded jobs accepted in E−1. Code checks, provider
receipts and a verified run artifact precede acceptance. Each run is counted
in precisely this epoch. The signed state binds the job count, digest,
beneficiary totals and valuation. Retrying a state read returns the first
accepted state; a late completion cannot change frozen work. Empty epochs
allocate the weight to the documented burn hotkey.

The observed USD budget is the sum of miner alpha from the last finalized
epoch-boundary `IncentiveAlphaEmittedToMiners` event, valued at the
`SwapRuntimeApi.current_alpha_price` for that block and a CoinGecko
TAO/USD quote updated within 15 minutes. A missing price or missing event
blocks issuance where there is paid work. When the sum of fees is below the
budget, miners receive the signed weight fraction for their fees and the
remainder goes to burn. In saturation each miner receives its share of all
fees and the payout has no carry-forward. Unregistered recipients' portions
go to burn. Quantization and consensus affect the eventual emission.
The miner statement labels these as weight targets. Use finalized
commitment/reveal and matching vectors for weight verification; reporting
actual token income separately requires the subsequent chain distribution.

### Historical pilot review

Build the private batch review on the authorized gateway/worker host with the
original private manifest and rubric. All outputs below are new private files.
The installed `LEADPOET_COLLECTION_REVIEW_PUBLIC_KEY_FILE` pins the actual
human reviewer's Ed25519 public key; a key supplied by a receipt cannot
authorize a release.

```sh
python3.11 -m scripts.collection_batch bundle --batch batch.json --prompt prompt.json --output review-input.json
python3.11 -m scripts.collection_review sample --for-qualification --bundle review-input.json --jobs blind.json --marks-template marks.json
```

The current pilot worker prepares the same private blind sample once the cohort
qualifies. The reviewer scores the 50 ordinary runs and signs the receipt on
their own machine. An authorized operator separately approves the measured
panel for compensated use with `collection_review qualify --allow-live`. Use
the signed receipt and that approval to compile prices.
[Judge qualification procedure](judge-output-spec.md#qualification-and-split-evidence).

```sh
python3.11 -m scripts.collection_batch prices --batch batch.json --prompt prompt.json --receipt signed-review.json --qualification panel-approval.json --output approved-prices.json
```

The compiler reconstructs the registered jobs and sealed controls. The database
checks the fee table against settled miner charges. Export eligibility follows
each miner's signed terms. Comparison grants with training rights and separately
consented corrections can contribute eligible data. [Training exports](locked-collection.md#exporting-full-synthetic-trajectories)

After champion retirement, use the current signed burn-only epoch as the staging
anchor. The compiled `cutover_anchor` contains its epoch, signed state hash and a
fresh finalized block observation. Stage the launch for `cutover_anchor.epoch + 1`
using the owner procedure above. If the observation is more than 120 seconds old,
rerun the price command for a fresh anchor. The first accepted live job fixes the
paid settlement boundary. Previously signed states keep their original history.
