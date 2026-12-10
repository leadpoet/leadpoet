# Lead-order key vault

A miner's OpenRouter or Deepline key is opened only inside a small public
service running on Phala Cloud (Intel TDX). Leadpoet stores an encrypted
envelope it cannot open, and sends each provider request through the vault,
which swaps the envelope for the key and returns a signed receipt.

## One split

The vault holds keys and proves how they were used. The gateway decides
what to buy: which models, which Deepline tools, prices and limits. So the
vault checks request shapes, not names, and almost never changes.

| Change | Vault update? |
| --- | --- |
| New OpenRouter model or price, new Deepline tool, new evaluation roster | No |
| A different Firecrawl or Deepline credit tariff | Yes: the vault checks the payer's tariff itself |
| New provider, or a provider moves its API | Yes |
| Security fix in the vault | Yes |

Each update is a new build plus one public approval on Base.

The [miner-funded inference guide](provider-inference.md) describes the consent and funding needed to reuse a sealed key across experiments and the release status of each provider.

## Why it can be trusted

- Phala's KMS releases the vault's private keys only to builds approved on
  the app's contract on Base.
- Each vault public key carries a KMS signature chain. `cli verify` and
  `cli seal` check it against the app id and KMS root key in
  `lead_order_vault/deployment.json`, then read Base themselves: the KMS
  contract must hold that root key and list the app, and the app must have
  approved the build the vault reports.
- The [vault image definition](../lead_order_vault/Dockerfile) lists every module included in the measured build.

## Rules in the vault

- OpenRouter: chat completions, Decisions, and the free generation cost
  and stored-content read-backs. A key check also reads the workspace's
  logging, data-sharing and trace-destination settings with the management
  key, and reports a workspace that keeps prompts as invalid. Deepline: `POST /api/v2/integrations/<tool>/execute`, any tool.
  Billing, plays, monitors and key management are out of reach.
- Evaluation chat (`evaluation_chat_v1`): one exact model id (no `:` variant
  such as `:online`, no auto router, and no model that bills its own web
  searches, such as Perplexity Sonar or a search-preview model), one
  pinned route with ZDR,
  `data_collection: deny`, `require_parameters` and no fallbacks, a
  `max_price`, `usage: {"include": true}` and a strict `json_schema`
  `response_format`. One call may cost at most $25 at its ceilings: every
  wire byte at the prompt price, `max_tokens` at the completion price, plus
  the request price, with `max_tokens` at most 131,072. A longer answer or
  a new model needs no release. A roster may also set `reasoning`,
  `temperature`, `top_p`, `top_k`, `frequency_penalty`, `presence_penalty`,
  `repetition_penalty`, `min_p`, `top_a`, `seed`, `stop` and `verbosity`,
  each type- and range-checked. Training and
  live (standing) chat take the same list (`provider_inference.CHAT_OPTIONS`);
  standing chat keeps its own reasoning shape. OpenRouter bills reasoning against `max_tokens` on most
  providers; a roster that turns reasoning on for a route that bills it
  separately carries that risk with its route choice. Reasoning that is on
  needs `max_tokens` above 1,024. Every other field and any repeated JSON
  member is refused. The gateway authorizes only the exact bytes of a frozen
  roster request.
- HTTPS on 443, no redirects, and a key works only on its own provider.
- The key goes only into `authorization: Bearer`. A response that contains
  the whole key, plain, URL-encoded or JSON-escaped, is withheld.
- An OpenRouter management key is used once, at `/v1/check`, to prove the
  miner owns the runtime key. It never makes a call. `check` makes only free,
  read-only requests and issues no receipt. A key whose check answers
  `402` is reported out of credit (`<key>_no_credit`), not unavailable.
- Only Leadpoet's broker, with the caller token, may use `check` and `call`.
- No database, no files, no request logs.
- Each connection carries one request, which must arrive within 10 seconds.
  A provider call ends within its timeout in total.
- TLS ends inside the vault, with a key made at each boot and held only in
  memory. The identity carries that key, signed by the receipts key. Phala's
  gateway runs in TLS passthrough (a `-8080s` URL in `deployment.json`), so
  it sees only ciphertext. `cli` and the gateway refuse any session the vault
  does not end itself.

## Receipts

Each forwarded call returns a receipt signed by the vault's receipts key. It
carries the boot id, the key fingerprint, the miner hotkey, host and path,
SHA-256 of the target, headers and bodies, and a per-key sequence number.
A miner checks the sequence numbers in the receipts Leadpoet reports: a gap
is a call Leadpoet did not report, or one of the rarer cases under Known
limits. Check receipts against the receipts key
from `cli verify`, never against the `public_key` a receipt carries.

## Who you are trusting

The vault's keys belong to the app, not to one build, so any build the
contract owner approves can open every sealed key. The owner is the real
trust point. Approvals are public on Base, but Phala has no timelock.

The owner is a 2-of-2 Safe on Base,
`0x1CdeB07437b4ABE4c5D7714641f6d3b319F37aA1`, held by Pranav and Gavin. It
has no modules or guard, so every approval needs both signatures. If either
signer loses their key, no new build can be approved.

## Standing collection ownership preflight

The experiment lab still uses its existing credential and budget paths. A miner with an existing signed standing enrollment can prepare a separate, read-only ownership check after the vault has a verified deployment. On the miner machine run `python -m scripts.check_standing_vault seal --registration signed.json` and save stdout to a private file. On the gateway the authorized operator can run `python -m scripts.check_standing_vault check --registration signed.json --sealed sealed.json`. The check verifies the original registration signature and immutable terms at signing time. It only reads the matching provider account and ownership record. It does not enroll a miner or establish that an old registration is still active.

Both encrypted envelopes bind the exact signed consent, miner hotkey and credential roles. The generic paid forwarding route rejects these envelopes. The ordinary Gamma envelopes also fail this preflight. The client checks the KMS chain, pinned TLS certificate and Base compose approval before sending an envelope on each new connection.

### Optional metered standing dispatch

Use the existing `collection-register --spend-limit-usd ... --attested-vault` entry point for a new standing grant. It verifies the deployment before prompting for credentials and submits only sealed envelopes. The separate operator preflight accepts `--paid-standing` to inspect this explicit paid purpose. Preflight-only envelopes remain ineligible for paid calls. A new miner signs the normal standing registration and sends its sealed credentials with that authorization. The gateway checks the two ownership reads and the original credential digest inside the approved vault before storing the paid runtime envelope. The plaintext key and management key do not reach the worker. Existing KMS registrations continue on their original route. The optional path requires a deployed, Base-approved vault, migration 782 and `LAB_ARENA_STANDING_VAULT=1` at the serving gateway and workers. Configure the existing vault caller credential there. Keep this opt-in off before the required production readbacks.

For each paid call the existing broker still constructs the allowed synthetic experiment request and reserves its maximum charge. The enclave can forward only OpenRouter text chat with local function tools, strict zero retention, an exact provider route and no fallback. Before forwarding, it submits the exact request hash, byte count, token and price ceilings, funding hotkey, envelope hash, job and lease binding to the fixed official gateway over HTTPS. The callback includes a per-request MAC; it contains no prompts, tool contents, API keys or reusable vault caller token. The trusted gateway checks route pricing and the native job's frozen model and route. PostgreSQL marks the existing reservation consumed once under the active funding grant. No second billing ledger exists. The enclave signs job, request, envelope, actual wire and provider response hashes on its receipt. The cost and stored-content lookups can only read the generation named in the original signed response receipt. The broker records the signed receipt next to its existing accounting entries and uses the normal cost, eligibility and reward calculations.

The funding miner reads the signed receipt of each of these calls with `leadpoet collection-receipts` (see `docs/locked-collection.md`). Only the signing hotkey's own receipts are returned. Receipt numbers are not checked for gaps on this path: each free cost look-up also takes a number, and its receipt is not stored. The miner's own provider activity log is the count to compare against.

After an interrupted send, a consumed reservation cannot authorize a second call, including on a restarted or second CVM. Unknown provider cost keeps its reservation. Only a confirmed never-consumed reservation can settle at zero without a provider bill. This design trusts the existing harness for the authorized experiment's content, plus the canonical gateway and durable ledger for spending policy. A malicious database or rollback of the trusted ledger is outside that guarantee.

## Miner steps

```bash
pip install --require-hashes --only-binary=:all: --no-deps -r lead_order_vault/requirements-verify.txt
python -m lead_order_vault.cli verify
python -m lead_order_vault.cli seal --provider openrouter --hotkey <your hotkey>
python -m lead_order_vault.cli receipts page1.json page2.json
```

Give the OpenRouter key a credit limit you can afford to lose: if the
vault's keys were ever taken, that limit is what a thief could spend. If
you see spend you did not expect, revoke the key at the provider.

Seal a Deepline key from a workspace with no connected integrations. The
vault lets the gateway call any Deepline tool, and some tools act on the
accounts a workspace connected.

`verify` prints `kms_contract` and `app_owner`. Compare `kms_contract`
once with Phala's Base KMS address on its "Cloud vs Onchain KMS" page: it
is the one value the tool cannot check for you. Every command reads Base
through its public endpoint; pass `--rpc <url>` to use one you trust.

`seal` reads the bare key (printable ASCII, no `Bearer `) from the
terminal and prints the envelope to submit as
`credentials` to `POST /lead-orders/keys`. `receipts` takes every page of
`GET /lead-orders/vault-receipts` from `since=0`. It checks each signature
against the vault's receipts key, lists any gap in each key's sequence, and
names any key to seal again because the vault's key changed. It exits 2 when
something is wrong. All commands refuse until the vault is deployed.

Your provider's own usage log is the full check of what was spent on your
key. Compare it with what Leadpoet reports now and then.

## Provider changes

Classify the change before scheduling a Phala release. These are capabilities
of the candidate source. Verify the running boot before assigning traffic.
Adding or removing a miner key never needs a release: keys are sealed
envelopes, enrolled and revoked through the gateway. A release is for a change
to the code that handles keys or checks their spend. Keep models, routes, cases and request settings
in gateway policy, inside the vault's key and spend checks.

| Change | What needs to change |
| --- | --- |
| OpenRouter model on the supported chat contract | Update the gateway model and route pins, approved tariff, license and job scope. Verify consent and the training capability before leasing. No image update for a compatible model. Teachers use consent-bound provider inference. `_DIRECT_LICENSE_CHAT_MODELS` in `vault.py` holds only the legacy Mini student (open-weight Apache-2.0); do not add models to it. Its route is the gateway's pin. |
| Evaluation roster or case bank | Freeze the model, route, cases and exact requests in the gateway on `evaluation_chat_v1`, as the GTM and ICP frontier rosters do. No image update. Measured review is needed only to pass a limit in `check_evaluation_body` (a call above $25 at its ceilings, `max_tokens` above 131,072, more than 128 messages, more than 4 stop sequences or 256 characters each), a wire above 1 MiB, a call above 900 seconds, or a different shape: free text or another `response_format`, tool calls, or non-text content. `lead_order_vault/icp_fit.py` predates this path and holds the frozen 24-pair Jev-versus-Mini study; do not add cases or models to it. |
| Training chat setting | `provider_inference.training_chat` takes every shared chat option (`CHAT_OPTIONS`, the evaluation list), reasoning effort `none` through `max` with `exclude: false`, function tools, `tool_choice` and `parallel_tool_calls`, a model's own `reasoning_details` passed back on its assistant turns (needed for reasoning models that call tools), up to 131,072 output tokens. The consent grant's max charge bounds the prompt and completion charge; a separately priced reasoning rate, which `max_price` cannot name, is bounded only by that token ceiling, and the gateway's tariff check refuses such routes. A setting on that list needs no image update. The gateway allows only effort `low` today (`collection_vault._check_training_claim`), so another effort is a gateway change. |
| Chat option on an evaluation roster | Build it into the roster's frozen requests with `lab_arena.evaluation_request_options.with_options`. No image update for the options listed under Rules in the vault. A field that can add paid work (plugins, web search, fallback models, service tiers, predicted output, a second token limit) needs measured review. |
| OpenRouter Responses or Decisions | Use the existing authorized workflow only. The synthetic ICP Decisions path is bound to exact cases. A different decision protocol or broader workflow needs measured review. |
| Public research page rule | `lab_arena/public_pages.py`, which only the gateway runs. No image update. The vault checks the payer's Firecrawl tariff; the gateway checks each page and payload, and the fixed payload (parsers off, basic proxy) is what bounds the per-page spend. |
| Deepline operation on the existing integration execute contract | Register the operation, payload, cost and reconciliation in the gateway. A new operation name alone needs no image update. |
| Direct DecisionModels SystemOne | Paid forwarding remains disabled until the vault can enforce a provider spend ceiling. A gateway estimate or operator signature cannot substitute for that proof. |
| Compatible data-tool endpoint | Follow the [two-owner registry procedure](endpoint-registry-signing.md). Reuse a scoped envelope only within its provider, host, auth and signer binding. |

Do not send inference keys through the tool registry. A new destination for
inference, credential placement, paid side effect or weaker privacy guarantee
requires review of the measured policy. No owner approval for an image
authorizes an experiment or increases a miner's budget.

### Rollout checks

1. Deploy backward-compatible gateway handlers first. Keep the existing boot
   and legacy keys serving traffic. Confirm the registry directory is durable
   and shared by all callback handlers. Test callback failure before opt-in.
2. Bundle measured changes and the two existing Base Safe owner addresses into one candidate.
   Compare with the last release. The builder normalizes timestamps to zero
   and records the exact Git commit separately. Skip the Safe transaction when
   the reviewed Phala compose hash already matches the live one.
3. Follow Releasing below for a changed hash. Verify the new boot, signer pair
   and training capability. Use a dedicated opt-in key and one authorized
   low-cost request. Match the signed receipt to the reserved cap, vendor
   charge and final settlement before expanding traffic. Never auto-retry an
   uncertain charge.
4. Revoke that scope, confirm rejection after restart, and check the old key
   path still works. On failure pause new listings, drain in-flight requests,
   reconcile unsettled calls and use the previous verified boot if needed.
   Never widen a scoped envelope to a legacy key during fallback.

## Releasing

1. Merge the change to `main`, then run **Lead-order vault release** from
   Actions on `main`. It builds the image twice, stops unless both digests
   match, pushes `ghcr.io/leadpoet/lead-order-vault@sha256:â€¦`, and uploads
   `docker-compose.yml` pinned to that digest with `release.json` (commit,
   image, normalized build timestamp, BuildKit image).
2. Prepare the update in Phala Cloud with that compose file. Set the
   pre-launch script to exactly `NOOP_PRE_LAUNCH_SCRIPT` from
   `scripts/deploy_lead_order_vault.py`: Phala replaces an empty one with its
   managed script, which runs as root and reads host-supplied settings, and
   activation refuses it. Download the prepared `app-compose.json` and run
   `python scripts/deploy_lead_order_vault.py compose-hash --app-compose
   app-compose.json --image-digest <digest>`. Its hash must equal the one
   Phala shows. On stop, the vault refuses new connections and lets calls
   in flight finish, up to the compose file's 1,000 s grace period. Check
   once, on the first update, that Phala waits for it: no receipt gap
   should appear around the restart.
3. The Safe approves the hash. Propose one Safe transaction to the app's
   contract on Base: `addComposeHash(<compose hash>)`, batched after
   `addDevice(<device id>)` when Phala reports the node's device as not
   registered. Gavin proposes and signs first; the second owner then signs
   and executes. Bring this step to Gavin with the commit from
   `release.json`, the compose hash, the Safe queue link
   (`https://app.safe.global/transactions/queue?safe=base:0x1CdeB07437b4ABE4c5D7714641f6d3b319F37aA1`)
   and the Safe transaction hash to compare before signing. This is the one
   step that grants a build the keys, so it stays a signed, manual step.
4. Before committing the update, run `python scripts/deploy_lead_order_vault.py
   stage-next --app-compose app-compose.json --image-digest <digest>`. It runs
   the same workload checks as `compose-hash` and adds the build to
   `next_compose_hashes` in `deployment.json`. Merge that, then deploy it to
   every vault client on the gateway host: the gateway (restart it with
   `gw_restart.sh` so its running release slot has the pin), the collection
   runner and the watch runner, which runs the watch, export and billing
   lookups. Check out the same `main` commit in both runners. They then accept
   the updated vault as soon as it boots, after the full boot verification and
   the Base approval check. `collection-update` refuses to drain until the
   gateway checkout, every running Arena release slot and both runners accept
   the expected build. A boot whose TLS
   key is not pinned (every restart and update) is checked with the
   dstack verifier, which runs from the pinned image with `--pull=never`, so
   the gateway host must already have `trust.VERIFIER_IMAGE`. Miners need a
   local `dstack-verifier` or that image for the same check until step 5
   pins the new boot.
   On the gateway, run the following under the normal collection release lock
   from the staged collection runner in an attached operator session. Supply the
   hash from step 2 and the Safe address independently verified in step 3.

       /usr/bin/flock --exclusive /home/ec2-user/.config/leadpoet/gateway-restart.lock \
         /home/ec2-user/venv311/bin/python3 -m scripts.deploy_lead_order_vault collection-update \
         --expected-compose-hash <sha256> --expected-owner <safe-address>

   Wait for **Collection drained** before committing the update in Phala. The
   command stops the pilot timer and waits for the dispatcher and all loaded
   shards to finish their funded jobs. It restarts the timer only after a
   different boot verifies against the expected build and Safe. An existing
   operator pause stays in place. If interrupted, keep the release lock, check
   the timer and unit states, and run `status --verify-live` from the staged
   runner. Before manually restoring a previously active timer, compare the
   verified live build and Safe with the release record and confirm the live
   boot ID differs from the old boot ID printed by the command. For a cancelled
   cutover verify the original build and owner. Confirm fresh worker starts
   and accepted work in Data Capture after resuming.
5. Run `cli verify`. It reads the approval of its `compose_hash` from Base
   and prints `app_owner`, which must be the Safe. Then run `activate` with
   the prepared `app-compose.json` and the release digest. It pins the new
   build and boot and clears `next_compose_hashes`; run `stage-next` again
   for any other build still waiting. Merge that and deploy it the same
   way, to the gateway and both runners. Run `cli verify` from each runner
   afterwards.

First deploy only: make the GHCR package public so Phala can pull it, and
fill `deployment.json` (the TLS passthrough url ending `-8080s.<gateway
domain>`, app id, KMS root key, contract, chain). The
**Lead-order vault uptime** check then runs `cli verify` every 30 minutes;
a failed run is the alert.

To check a release yourself, check out the commit in `release.json` and run
`bash .github/scripts/lead_order_vault_build.sh` from the repository root
(Docker with buildx). It prints the digest, which must match the image in
the compose file. Then compare the compose file's hash with the one
`cli verify` prints, which Base approved. The vault reports that hash
itself, so it only shows the hash is approved, not that it is the only
one. Also check the app contract's `ComposeHashAdded` events on Basescan:
every approved hash should be one you can rebuild.

## Diagnosing standing vault calls

On one worker shard, set `LAB_ARENA_VAULT_DIAGNOSTICS=1` in its environment
for the next normal worker start. The shard journals successful sealed
OpenRouter calls and privacy reads alongside failures. Other shards report
failures only. Group `collection_vault_attempt` by `operation`, `stage` and
`reason`. Use `job_tag` for distinct jobs and `call_tag` to match a privacy
read to its original paid call. A repeat privacy read is another attempt.
Compare the canary with its own traffic before comparing it to other shards.

`gate_ms` covers local admission and `elapsed_ms` the whole exchange. A vault
build with phase timing also reports `authorization_ms` and `provider_ms`
when those phases complete and the worker receives the result. Missing
timing is unknown. Worker timeouts can leave an exchange without a reply.
Compare privacy-read errors, pre-dispatch paid failures and accepted jobs
per hour before changing deadlines. Remove the shard override after sampling.

Workers share 112 vault permits. The first 80 are for paid requests.
Privacy reads use the last 32, wait at most one second for admission and
keep their permit for the full exchange. Paid requests can borrow those
32 when no reader is waiting. A timed-out local wait does not spend a
provider attempt. If a sweep spends its entire budget waiting for local
permits, skipped reads get the next turn. Otherwise the worker keeps the
original retry order. Each read still waits until it is due. A paid request the
vault never received (`forwarded` false, no `vault_http_status`) is sent
again up to twice within its original deadline, while at least half of it
remains. Each attempt journals its own event, so count paid failures that
end a call from the `not_forwarded` outcomes of `collection_openrouter_post`.

## Known limits

- A vault fault after a call is numbered, before its receipt is signed,
  also leaves a gap. So does a receipt Leadpoet failed to store; the
  gateway logs each one.
- Sequence numbers restart with the vault, and nothing lists past boots.
  Leadpoet could hide every call of a whole boot, not only one just before
  a restart or after a key's last reported call. The provider's usage log
  catches it.
- If Phala rotates its KMS root, miners must seal their keys again, with a
  new provider key: a key is registered once, and a revoked key cannot
  return. Keys registered before the vault have an older fingerprint, so
  a key revoked then can be registered again once.
- A second vault instance of the same app numbers calls under its own boot
  id. Hidden calls made only there leave no gap. Only the app's owner can
  start one.
- `cli` reads only epoch-0 approvals. If the app's owner advances the app's
  epoch on Base, every command refuses until `cli` learns epochs.
- One instance, no high availability. Anyone can open connections to it,
  and Phala's passthrough gives no per-address limit, so a flood of
  connections can keep it busy. Orders on miner keys fail while it lasts.
- A call cut mid-answer, by the provider or the network, settles as
  uncertain until its cost can be read back.
- A provider's total deadline is checked between reads, so one that
  stalls its TLS handshake or trickles its headers can run a call past its
  timeout. Both providers are certificate-checked, so this is unlikely.
- The vault does not judge which Deepline tools are worth paying for; the
  gateway does, and the receipts show every call.
- Partial key echoes, such as a few characters in a label, are not caught.
- `cli receipts` proves each call was reported, not that it was paid.
  Compare the statement's costs with the provider's usage log for that.
- A call that waits on a vault reconnect can finish after its order's
  300 s window and settle late.
