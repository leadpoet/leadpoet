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
Below-threshold claims
for new work return `403 runner_stake_below_minimum`; the runner idles and keeps weights
running. No recent benchmark work is required to retrieve the signed weight
state, regardless of stake.
Subnet registration and a validator permit are required for retrieval at every
stake level.

The validator pulls assigned miner source, runs the existing Arena ICP and
scoring path, and reports results with its local hotkey. Miner provider
credentials remain in the gateway broker. Validators and submitted models do
not receive the raw keys. The existing gVisor/runsc sandbox is still needed for
scoring; removing Nitro does not remove the model sandbox.

Validators need no AWS account or shared registry credential.

Weights start independently, before scoring setup. An empty queue, missing
runsc, scoring setup error, or scoring-loop error causes scoring to wait/retry,
without stopping the weight loop. New weight preparation does not depend on
recent scoring work. Scoring works again when its dependency recovers.
Known host failures include a safe reason and the configured local path in
logs. Provider exception text and runtime subprocess output are not logged.
`scoring loop resumed` means polling recovered; an accepted completion is still
needed to prove that actual Arena work succeeded.

## Weight submission

Signing, recovery and runtime profiles are owned by `lab_arena/validator.py`
and its tests.

Reward-basis v2 uses the [improvement reward slots](arena_reward_slots.md).
The gateway and validator use the same canonical slot allocation code. Keep
validators updated before a v2 basis becomes effective; historical v1 signed
states and pending transaction recovery retain their original arithmetic.
A missing, invalid, conflicting, or expired accepted state stops that
submission. It never becomes an invented burn-only state.

Historical reads (epoch boundaries, the just-finished epoch's snapshot,
inclusion state and reveal proofs) use the archive endpoint. It is
load-balanced across nodes at different heights; after runtime 501 some
trailed the live finalized head by 300 to 1,150 blocks. When the archive
answers a block read with null, or any read with a JSON-RPC error such as an
unknown block, the same call is repeated on the live node, which keeps about
256 blocks of state. Transport failures are not retried there. Every caller
still checks the hashes, headers and state it receives, and a block neither
node has fails the cycle, which retries on the next poll.

### Copied weights

Validators may copy weights that are already revealed on chain instead of
running the client. This is expected on Bittensor and accepted on Subnet 71. It
is not a fault to fix or report.

Subnet 71 uses commit-reveal with a one-epoch reveal period. Weights that are
visible on chain were committed for an earlier epoch, so a copy is one epoch
old. Yuma consensus clips each validator's weights at the stake-weighted
consensus, so an old vector never gives a miner more than the current
validators do. When a miner's allocation rises, the copy lowers its share
slightly; when an allocation falls, the clipped weight is renormalized across
all miners, so the payout runs slightly above its reference. The copier's own
validator trust and dividends are lower.

For reference, in December 2026 UIDs 72 and 250 copied weights and held about
16% of validator stake. Over quotes 27038 to 27052, a replay of Yuma's
clipping and normalization from chain weights matched the on-chain incentive at
every boundary. Copying explained each payout's deviation from its reference:
from −15.9% to +2.1% per payout, −1.1% net over the 15 payouts. The quotes and
the 1.30× terms were unchanged. The two validators' trust was 0.83 to 0.98,
and their dividends per unit of stake were about 10% (UID 72) and 12% (UID 250)
below those of current validators.

A validator that wants to submit the current epoch can:

- Run the official client (`neurons/validator.py`). It fetches the signed
  state for the current settlement epoch, commits inside that state's
  window, and verifies the reveal. Weights run even on a host without the
  scoring sandbox.
- Point a child hotkey at a validator that runs it. From the parent's coldkey:
  `btcli stake child set --netuid 71 --children CHILD --proportions 1.0 --hotkey PARENT`.
  The change takes effect after one tempo (360 blocks). The child then sets
  weights for the parent's stake and keeps its child take from the parent's
  dividends.

Check which validators are behind with a read-only chain query:

```sh
python -m scripts.collection_validator_lag --epochs 8
```

It compares each permitted validator's weights at each boundary with UID 0's
vectors at that boundary and up to three earlier ones. Lag 0 is current. A lag
of 1 or more means the validator submitted an older epoch's vector. When UID
0's matching vector repeats, the lag is "undetermined" (possibly current) or
">=k" (behind by at least k). A vector that matches none of them, or no
weights, is "unmatched". Stale stake counts only validators known to be behind,
so it is a lower bound.

Success requires finalized commitment/reveal readback,
`LastUpdate`, the exact revealed vector, and unchanged rewarded UID ownership.
Commitment inclusion alone is not success.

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
`POST /arena/v1/validators/events` on their existing gateway. Self-reported logs
grant no execution, scoring, recovery or weight authority.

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

Use the canonical gateway restart. For the validator, prepare a mode-0600
environment file with the public configuration and local wallet path, then run
the exact pushed main controller:

```bash
git -C /home/ec2-user/leadpoet/leadpoet fetch --no-tags origin main
git -C /home/ec2-user/leadpoet/leadpoet show "$SHA:validator_restart.sh" \
  | VALIDATOR_DEPLOY_COMMIT="$SHA" bash
```

Canonical gateway and normal-validator restarts do not wait for GitHub Actions
test completion or GitHub release attestation. They still require the exact
local commit and build identity, runtime integrity checks, and normal epoch,
lease-drain, readiness, and live health gates.

The controller stages exact committed source, preserves the journal/work
directories, and runs local-wallet readiness before draining the active
service. It then switches the service and retains the old release and private
configuration for rollback. It does not export an enclave key or create a new
hotkey. Use an existing owner-held wallet for the transition.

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

## Locked collection prices

Collection economics and enrollment are in [locked collection](locked-collection.md).
For work that relies on a model judge, the owner qualifies the panel and stages
its prices as follows.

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

The price compiler verifies the entire pilot batch, stored
manifests, human review signature, QA report, and resolved costs. With the
migration authority, insert the compiled document into `collection_reward_launch`
as `pilot_evidence`, using network `finney`, netuid 71 and
`first_epoch = cutover_anchor.epoch + 1`. This stages the measured prices
and permits one live run. Check the source and recent finalized weights of
primary, Rizzo and Yuma before staging. The signed anchor can come from an interim burn-only epoch.

After champion retirement, use the current signed burn-only epoch as the staging
anchor. The compiled `cutover_anchor` contains its epoch, signed state hash and a
fresh finalized block observation. Stage the launch for `cutover_anchor.epoch + 1`
using the owner procedure above. If the observation is more than 120 seconds old,
rerun the price command for a fresh anchor. The first accepted live job fixes the
paid settlement boundary. Previously signed states keep their original history.

## Independent Muse award review

The [participant contract](../tools/miner_training/README.md#one-glimmer-champion) is separate from ordinary collection. No reviewer login, tenure, credential, private evaluation, grant or timer comes with [the restricted functions](../scripts/1276-muse-review-window.sql). With no reviewed result, normal publication takes its existing path.

An independent administrator must verify custody and the [closed-round replay](../scripts/muse_result_evidence.py) before any appointment. Pin the exact eligible winner, term, minimum reserve, release and independent public key in a reviewed release. Keep historical pins available. On replacement, close the old term at the first unused epoch and never extend an entitlement or overlap previously signed terms. Check that the full validator population required by the release can verify it. Exclude shared access through administration, migration, backups, recovery, application credentials and key policy. A database role name cannot prove custody.

Only on the separately administered reviewer host, use the exact reviewed source and a dedicated KMS P-256 signing key outside the control of gateway, validators, entrant and ordinary deployment. The independently provisioned database login must be named `arena_muse_reviewer`, with no memberships in either direction, no inheritance, table grants, other service rights or ownership. Allow direct verify-full TLS with the independently pinned RDS CA. Use a private libpq password file and no `PG*` environment. Grant only schema usage and execution of `muse_review_frame_v1(bigint)` and `muse_review_authorize_v1(jsonb,jsonb,text,bigint)`. Confirm owner isolation separately before enabling it. Do not reuse the migration account. Never transfer private keys.

Start [the reviewer](../scripts/muse_epoch_authority.py) under the reviewer's existing supervisor during the preceding epoch, after opening approval. Use one instance per term.

```bash
python3.11 -B -m scripts.muse_epoch_authority --serve --round-id "$ROUND" --reviewer-key-arn "$REVIEW_KEY_ARN" --ca "$RDS_CA"
```

A live connection arms the next approved epoch only. At boundary B for quote Q, prove the actual distribution paying Q−2 and all three Q−1 reveals before pricing. Exact identity, independent price, full debt, liabilities, claim locks, concurrent quote changes, measured timing and normalized weights can each veto the award. The gateway returns its existing pending response only with the exact active release and a live reader. End preparation at 45 finalized blocks or 540 seconds, whichever comes first. This leaves at least 315 scheduled blocks at the block cutoff. A committed grant lasts at most 120 seconds within that window. Any uncertainty leaves ordinary compensation first.

The reviewer emits only a status and epoch. `authorized` records the review, `consumed` prohibits retry, and `accepted` ends publication attempts. Check the actual signed state to distinguish an award from ordinary fallback. On a lost response re-read the stored original. Never replace an uncertain grant. If the supervisor loses the session, ordinary processing continues. Do not issue a catch-up. Stop on authority drift, missing receipts or stale allocations and reconcile before another authorization.

After Q+2, check the original settlement receipt and the collection watch's separate `last_muse` field. The award ID, UID, owner, three reveals, event and actual ALPHA must agree. The validator evidence route serves only a settlement referenced by a later award. At a final or missed epoch use the independent settlement record, never the presence of a successor. An observed shortfall is not a new liability to pay twice.

The independent reviewer's owner-only `~/.sn71-review` directory preserves one record per reviewed epoch. An unfinished operation leaves `unresolved.json`. Stop and have the independent reviewer reconcile the original authorization, accepted state, chain outcomes and settlement before archiving that file outside the active path. Never clear it to force an award, retry an unknown effect or restore a different journal. The routine gateway has no access to this host or its signer.
