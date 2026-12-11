# Locked SN71 collection

For the finite miner-funded Jev and Inkling Mini qualification study, see the [synthetic ICP comparison](synthetic-icp-comparison.md).

Miners enroll an OpenRouter funding key for operator-run synthetic sales workflows. The initial harness is the reviewed source in [sales-agent PR 7](https://github.com/leadpoet/leadpoet-sales-agent/pull/7). The host freezes the source revision, scenario pack, generator schedule, rubric, tags, judge versions and routes. The assigned generator handles every model step, including Tyche child sessions.

## Enrollment

For optional consent covering future OpenRouter models and workflows or a DecisionModels EU credential, see [miner-funded provider inference](provider-inference.md).

1. Use your registered Finney SN71 hotkey and the [miner CLI](../README.md#install-and-register). If you already installed the miner runtime, update the checkout and run `python -m pip install --no-deps -e .` in its environment.
2. Create a dedicated, funded [OpenRouter API key](https://openrouter.ai/settings/keys) and a [read-only management key](https://openrouter.ai/blog/announcements/scoped-management-keys/) in the same workspace. Disable prompt and output logging, sharing and external trace broadcast. Only the encrypted runtime key is stored. The management key verifies that you control it.
3. Set the **total** amount of OpenRouter spending you authorize for the sales sandbox. The CLI shows the terms, prompts privately for the keys and asks you to sign with your miner hotkey.

```bash
leadpoet collection-register --wallet-name miner --spend-limit-usd 5
```

Or run `leadpoet` with no arguments (or `python3 miner.py` from the checkout) for a menu that submits an OpenRouter or Deepline key, lists your submissions, increases a spending cap and stops a submission.

This example lets the sandbox spend up to $5 across experiments. Spending authority does not refill at midnight. Calls already sent and pending provider bills count against available funds. Normal funders have priority 1 by default. Reserve funders choose `--priority 0`. For a given assignment the worker tries eligible normal keys first, then reserves. Within each group, the worker ranks grants by the lower of their uncommitted signed limit and verified OpenRouter funds. An account balance shared by several keys covers each concurrent lease only once. Key and shared budget caps can reduce this amount. Equal amounts use the earliest enrollment. A job must fit the signed limit and any known provider limit.

The gateway checks provider metadata during enrollment and when a live worker already has permission to use that key. Checks are free. They refresh after five minutes of use. A missing or older-than-15-minute reading gives a key no price advantage. Such keys can still receive work, in enrollment order, behind verified funds at their priority. This lets old grants and top-ups establish a fresh reading. OpenRouter credit belongs to the account, so a fresh reading of an empty account also empties that account's keys with older readings. New work then goes to other funded grants instead of failing on each sibling key. Other uses of an account can change its balance between checks. Management keys remain admission-only. If OpenRouter explicitly reports that a funding key hit a budget limit, new sandbox assignments pause on that credential for up to five minutes. A later verified, billed generation on the same model and route can clear the pause early. Jobs already running keep their original approvals. If OpenRouter keeps rejecting the funding key itself (HTTP 401: at least three times, for over 24 hours since its last success, while other keys work), the key gets no new work for 7 days after its latest rejection (migration 901). It can then take one job again as a recheck. An accepted call restores it, and a new rejection stops it for another 7 days (migration 904). A fresh credit reading also restores it. To resume at once, replace the grant with a working key as described below.

One registered hotkey and one funded key can support several runs at the same time, including runs in different experiments. Each running job holds its spending ceiling against that grant. If you have additional OpenRouter keys, run the same registration command with the same wallet and each distinct key. Each signed grant has its own limit and registration ID. The subnet pays verified targets to the same hotkey. Use the registration ID on your statement to revoke a specific grant.

**Increase a spending cap.** Choose **Increase spending cap for existing submission** in the menu, or run `leadpoet collection-increase --wallet-name miner --registration-id REGISTRATION_ID --increase-usd 50`. The amount is added to the grant's lifetime limit, so a $3 grant becomes $53 and its earlier charges still count. You sign the increase with your hotkey. Your keys are not sent again, and the grant keeps its terms, priority, jobs and revocation. A repeated or interrupted request never adds twice. One grant can hold up to $10,000. A grant signed at a fixed rate above the current multiplier, such as 1.50×, keeps its signed limit. To lower a limit, revoke the grant and sign a new one.

Sharded sales sandbox workers use two queues for funded finality checks below 128 lanes and up to four queues from 128 lanes. Each check reads the finalized epoch immediately before submitting its model-bound claim. Epoch valuation refresh uses a single queue. Up to two model-only eligibility reads can overlap below 128 lanes. Larger sharded tiers distribute these reads across three queues so the funded writer and receipts retain database capacity. For an established pack, a model-only check may run while one funded claim verifies its payer. Funded writers still serialize. An operator hold, a new pack, or a pending lease recovery keeps exclusive control. The database serializes every funded claim and checks the miner cap and available emissions. Workers release the host locks before model execution so billing and exports can proceed. Manifest publishers use the parent directory lock to deduplicate decisions and write immutable inputs before exposing their new manifests. The current epoch and shutdown check run again after the wait; database funding, pause and lease checks remain authoritative.

**Rewards.** A standing grant earns a dollar target of its reward multiplier times the settled, authorized provider costs for complete, verifiable work. New Sales Sandbox grants sign the published-rate agreement: each run earns the multiplier published when the run is authorized, currently 1.30×. Licensed live GTM research grants sign a fixed-rate text. At a published multiplier with no research text, research keeps publishing its 1.30× text. Each research payer earns its share of the verified charges on its own provider key. Each previously assigned run keeps its recorded rate, including running jobs and delayed settlement. Correct answers and mistakes both qualify. The worker checks the original provider receipts, task execution and trace. A verified Sales Sandbox route interruption can earn the same signed rate on eligible usage through [cooldown reimbursement](#cooldown-reimbursement). Leadpoet pays for private verification. If the epoch pool is insufficient, all targets scale proportionally. Network votes and token prices affect actual payouts.

**Changing standing terms.** The gateway publishes a new signed agreement in two steps. Migration 859 opens enrollment at 1.30×. Existing 1.50× grants can still receive work at 1.50× until migration 860 activates the new selection rule. After activation, only keys explicitly enrolled at 1.30× can fund a new job. Existing leases and their exact job rates survive both steps. Legacy grants remain readable and revocable. Each independent research payer must sign for its own provider and source profile, including the restricted public-company Deepline grant where applicable.

To switch an existing grant, use `leadpoet collection-terms` with its original scope and provider, then `leadpoet collection-topup --mode live --wallet-name YOUR_WALLET --replace-registration-id ORIGINAL_ID --spend-limit-usd NEW_LIMIT` with the same scope, provider and credential-protection options. Review the displayed terms digest. The replacement is a **new lifetime spending authorization**. Choose the amount you still intend to fund. An active lease must finish before the existing grant can be replaced. A separate funded key may enroll in advance. There is no daily cap reset or automatic signature. To fund more work under the same terms, [increase the spending cap](#enrollment) instead.

**Published reward multiplier.** Since migration 882, a change to the reward multiplier never makes an enrolled key ineligible. The published-rate agreement (`sha256:c79aafad66562b580590687bc50b5b133e7c51f0083bc8148f824c1698b2ab50`) says each run earns the multiplier published when it is authorized, within 1.00× to 2.00×. A change applies only to runs authorized after it is published. Your enrollment, key, spending limit and priority stay in force, and you can still revoke or replace the grant at any time. `leadpoet collection-terms --mode live` shows the agreement and the current multiplier beside it. Leadpoet changes the multiplier in one place, `collection_pool_reward_rate_bps_v1()`, by migration.

Grants signed on an earlier fixed-rate text (1.30× or 1.50×) keep funding work at the rate they signed. Each run they fund records that rate. To move such a grant to the published-rate agreement, replace it once with the same hotkey, the same OpenRouter runtime and management keys and the limit you choose. Find the grant's registration ID and limit with `leadpoet collection-statement --mode live`. Then run:

```bash
OPENROUTER_API_KEY=... OPENROUTER_MANAGEMENT_KEY=... leadpoet collection-topup --mode live --wallet-name YOUR_WALLET --hotkey-name YOUR_HOTKEY --replace-registration-id ORIGINAL_ID --spend-limit-usd LIMIT --accept-terms sha256:c79aafad66562b580590687bc50b5b133e7c51f0083bc8148f824c1698b2ab50
```

The new grant can fund the next job. It starts with the limit you sign, less any provider bills from the old grant that are still unresolved. Every job the old grant already funded keeps its target, its bills and its payout. The key must still work: if OpenRouter rejects it, create a working key first. Later multiplier changes need no new signature.

For operators: the claim reads each grant's rate from `collection_standing_grant_rate_bps_v1(terms)`. Payer order, priorities, signed limits, provider balances and revocation are unchanged, so a priority-0 reserve still funds work only when no priority-1 grant can. The epoch governor converts remaining emissions at the highest rate any live grant can earn. Ranked evaluation waves still require a grant earning 1.30×. A published rate that is not a two-decimal multiplier from 1.00× to 2.00× pauses published-rate grants; fixed-rate grants continue. Settlement, payees, cohort reads and auto-refill accept any recorded rate from 1.00× to 2.00×.

For operators, deploy compatible gateway and collection worker/exports before applying 859. Migration 860 requires verified 1.30× spending room for a full epoch, using the rounded-up mean of the three latest completed funded sandbox epochs with verified work among the last six. Count settled costs on all source jobs, unresolved call reservations and outstanding committed job ceilings. New keys count only with a fresh provider balance, a live signed limit and a selected draw they can afford on a usable route. Normal and reserve keys share one account ceiling. The final database transaction checks this same evidence before committing. If it is insufficient, old signed grants remain available under phase 859. Fresh research packs must bind the new signed terms. Archived research packs retain their original identities and can still be verified and exported. Neither migration changes Gamma, finalized weights, existing prices, governance priority or training capture.

For standing work, `accepted` on the job means verification completed and the job earned its target. Its training outcome can be `code_rejected` when the model gave a complete, verifiable wrong answer. When the model exhausts its steps or output allowance without a final answer, the new statement records `incomplete` and the reason. The miner still owes the actual provider charges. Older statements can show `code_rejected` on a rejected job; its original verification record identifies whether it finished. Compare targets and finalized payments for the **same job and quote epochs**. Payments for a wall-clock interval can settle work done earlier.

New governed model assignments check recent outcomes for the same OpenRouter funding key, model and provider route, including key renewals. Of the last eight terminal draws in one hour, at least three must have failed or been rejected with a confirmed positive charge and zero target. If the verified targets on priced draws fall below their original cost, a recent paid failure starts a five-minute pause. While the loss condition persists, only one new draw on that key and route can run at a time. Other eligible routes and keys can continue. A completed negative training example contributes its earned target. A tool payer’s target does not cover the model payer’s loss. An assignment waiting on the funding lock includes losses that finish before its admission check. The guard reduces repeated exposure; a single job can still spend up to its signed ceiling and earn zero.


**Prompt privacy.** Funding statements and usage receipts may be kept. The signed terms prohibit miners from keeping private prompts, model responses, reasoning or research traces. Use a dedicated workspace with input/output logging, discount data sharing and external trace destinations disabled. Enrollment refuses a workspace with a configured destination, including a disabled destination. An unreadable setting requires another enrollment check. Enrollment refusal alone creates no violation finding. See the [stored-prompt check](#stored-prompt-check) for evidence and penalties.

**Check or withdraw funding.**

```bash
leadpoet collection-statement --mode live --wallet-name miner
leadpoet collection-revoke --mode live --wallet-name miner --registration-id REGISTRATION_ID
```

The live statement shows the latest 100 jobs and up to 100 quote epochs. A job's `confirmed_miner_cost_microusd` is its known provider bill. An unresolved reservation is a hold. Join an accepted job's `quote_epoch` to `weight_targets[].epoch` to follow its reward. The epoch's `quote_microusd` is the earned target before pool scaling, and `target_microusd` is the scaled USD target when the state is signed. Withheld and forfeited work has a separate `logging_reward` entry. An epoch that includes settled usage on a failed or rejected job (migration 907) also reports `settled_usage_cost_microusd` and `settled_usage_target_microusd`; that target is already in `quote_microusd`, as it is in the signed quote.

Each epoch includes `payment.status`. `awaiting_signature` means the target has yet to be signed. `pending_receipt` means the settlement watcher has yet to verify that quote epoch. `confirmed` gives the observed `paid_alpha_rao` as a decimal string (one billion units per ALPHA), with the distribution epoch, finalized block hash and event index. The optional `marked_microusd_at_signed_price` values that payment at the quote's signed exchange rates. It does not measure cash sale proceeds. `unavailable` means the receipt could not establish the lab-only payment, including when a single UID also earned marketplace emissions. A missing receipt does not establish a zero payment.

A signed quote with a finalized settlement receipt marked `inspect` appears as `payment.status: under_review`. The statement identifies the event. If the complete native vector reconciles and the recipient is unambiguous, `observed_gross_alpha_rao` gives that hotkey's observed gross emission, including a proven zero. Attribution to the signed collection target is still open. The public row keeps its `unavailable` status and null paid total, with `payout_reason: settlement_under_review`.

A validator that misses its timelocked reveals keeps the last vector it revealed, so a distribution can follow an earlier signed target. The watcher then reads each Leadpoet validator's vector at the parent and boundary blocks. If every vector equals one of the quote epoch's signed collection state or the two before it, and those states account for every recipient, the inspection closes. The statement then shows `confirmed` with the observed `paid_alpha_rao`, its value at the quote's signed price, and `applied_weight_epochs`. A payment below the quote, including zero, stays visible as that shortfall. The public total includes it. Resolution changes no historical payment and issues none.

**Check how your key was used.** For a key sealed to the attested vault:

```bash
leadpoet collection-receipts --mode live --wallet-name miner
```

It lists each call the vault made with your key for jobs started in the last 24 hours; `--hours` reads up to 30 days. Before it checks a receipt it verifies the vault. A receipt counts only when the vault's receipts key signed it as the paid call for your hotkey, that job and that request. Each call shows its time, the provider's own request ID, and the job, scenario and model Leadpoet records for it, so you can match it to your OpenRouter activity log. This read covers vault-dispatched calls only. It does not check for gaps in receipt sequence numbers because free cost look-ups use numbers that are not stored. An activity-log charge without a matching call or `awaiting_receipt` entry is a discrepancy to investigate for a job confirmed to have used the vault, not proof by itself that Leadpoet failed to report a call. Calls made while the command runs can be missed, so run it again before comparing a recent charge. `awaiting_receipt` lists calls the vault was allowed to make that have no stored receipt: the call is still running, or it ended without one. This status does not confirm that a charge occurred or that none occurred. If `vault_verified` is false, no signed receipt was checked. Group receipt calls by `job_id`, match their provider request IDs to your OpenRouter log, then use `collection-statement` to compare each job's settled cost, unresolved reservations and reward target. The eligible job target uses its recorded assignment rate; actual token payment follows the finalized epoch weights and token price. A receipt holds hashes, never a prompt or a reply. The command exits with status 2 when a receipt fails a check or the read cannot finish. A key enrolled without the vault has no receipts.

For unattended registration, read `leadpoet collection-terms` and pass the displayed `--accept-terms DIGEST` with your limit. The CLI reads `OPENROUTER_API_KEY` and `OPENROUTER_MANAGEMENT_KEY` from the process environment or prompts privately. A previous offer signature covers only its original work. To switch an existing active registration, revoke it and sign the new sandbox terms. Historical charges and finalized payments stay on the miner’s statement. The pool covers synthetic OpenRouter experiments; live web and Deepline have separate permission requirements.

The existing watcher processes up to 50 scenario groups after checking chain state. It stops taking new export work before the settlement and billing deadline. Billing reconciliation resumes from its saved cursor and checks up to 200 original provider requests per cycle within its time budget. An unknown charge remains reserved.

The public miners page counts a run once for each hotkey with a positive provider charge on that run. Its last-funded time comes from that hotkey’s own requests. When different miners fund the model and the tools, each sees its own earned share. A miner who funds both sees one run.

## Updating the collection worker or exporter

Before changing the checkout for either service, stop its timer and let the current cycle finish. Both services use systemd `Type=oneshot`. While a funded run is executing, systemd can report `activating`.

For a watch-runner-only update, leave the pilot and its shards running. Wait for the case-map service and its trainer delivery to finish while the settlement and export timers still run. Recheck the case-map service after acquiring the release locks. If a new delivery started, release the locks and retry the next idle window. Stop the three watch-runner timers for the checkout switch, drain their services, then restore the timers and verify a new export and settlement read.

Use `systemctl show SERVICE -p ActiveState -p SubState -p MainPID -p ControlPID -p Job`. Wait for `inactive`, `dead`, both PIDs zero and an empty job. Change the checkout, restart the timer and confirm the next cycle completes on that revision. If a service fails, inspect the failed cycle before updating.

The database limits simultaneous funded jobs. On a sharded host the 66-job tier can use 72 local processes, so a worker doing preflight or final capture leaves room for another to claim an available job. Each can start up to 64 jobs per cycle, with a 30-minute limit on new work. It finishes work already leased. The paid timer checks idle funding every 30 seconds. A verified task failure earns the same rate as a pass. A confirmed interruption preserves its partial evidence and original cost holds, and another safe slot can run. A rate-limited model and route rest while other approved routes continue.

A newly claimed standing job has five minutes to authenticate its active worker. Its first authenticated credential request or successful provider-call reservation gives it the rest of its original two-hour lease. A revoked key, a refused reservation, or a wrong lease token cannot start it. If the worker never starts and no call was reserved, the existing expiry sweep frees the lane. A reservation that already committed keeps its full cost hold and lease.

Drain the existing worker, apply migration 773, and install `deploy/leadpoet-collection-paid.conf` on the service and `deploy/leadpoet-collection-paid-timer.conf` on its timer. Reload systemd before restarting the timer. `collection_worker_lanes_v1()` returns the global limit. `--max-jobs 64` is the number of serial jobs each lane can accept during its 30-minute burst. The database owner can raise the global limit using `collection_set_worker_lanes_v1(N)` after a full group of funded jobs has closed. Below 66 lanes, at least 95% of that group must be payable. From 66 lanes up, every job must have incurred an original model charge before the first job finished, and a majority must be payable. The operator also checks the most recent four tier-widths of terminal work within the last hour. At least a tier’s worth of jobs must be verified, and the targets still owed to their individual payees must cover all miner charges in the sample, counting unresolved bills at the full reservation. Actual on-chain value can differ from the target. The operator reconciles the original charges and holds, checks published trajectories for at least 90% of those payable jobs, and confirms available routes and host capacity. Only completed runs count toward the payable-job threshold for promotion. A route in cooldown receives no new calls through this promotion. A lower setting applies to new leases. Credentials and signed limits are checked for every assignment.

**Parallel gateway shards.** Migration 805 keeps the current limit and allows tiers of 4, 16, 40, 66, 128, 256 and 512. On the 14-vCPU gateway, eight independent systemd services each handle up to 32 lanes. At tier 40 they handle 32 and 8 lanes. The remaining instances exit before polling funding. All shards use the same claims, signed spending limits, route checks and epoch budget.

Standing workers share 112 slots for requests to the measured key vault. Other callers can use the remaining 16 connections. Waiting for a slot consumes the original call timeout. A worker that times out in this queue sends no provider request. The global worker limit still applies to jobs in all execution stages. On a cold connection the standing client batches the six public Base reads that verify the vault owner and approved deployment. It checks every response before using the pinned TLS session.

Under the normal release lock, stop the pilot timer, drain active jobs and install `deploy/leadpoet-collection.slice` and `deploy/leadpoet-collection-shard@.service` in `/etc/systemd/system/`. Install the same `leadpoet-collection-paid.conf` as `90-paid-collection.conf` in the shard template’s `.service.d/` directory. Install `deploy/leadpoet-collection-shard-loop` root-owned with mode 0755 at `/usr/local/libexec/leadpoet-collection-shard-loop`. Install `leadpoet-collection-shards.conf` as `95-shards.conf` on the pilot service. Reload systemd and start the existing pilot timer. Each shard starts its next bounded burst when its own work finishes. The parent waits for every shard during a release. For subsequent releases, stop that timer and confirm the parent and all shard units have drained before changing either runner.

At 256 lanes, the host admits four model previews and two funded requests at once. PostgreSQL still serializes spending decisions. The worker records `collection_funded_admission` durations in milliseconds for the local queue, finalized epoch check and claim RPC. RPC time includes transport and database waits. Use database lock samples to isolate contention. A timing event alone does not prove a job started.

Migration 873 extends the selected-slot exhaustion check to priced requests that lost the last slot after preview. It supports the reviewed 870 and 872 allocator versions. Apply it separately from the teacher rollout. Compare lock errors per 1,000 accepts, accepts per minute, signed bills, duplicate leases and privacy coverage over matched traffic before increasing capacity. Preserve the live worker revision for rollback.

Migration 810 parks future standing DeepSeek Flash draws on `particle-ai/us/flex`. The original slots retain their rank, model, budget and history. An unissued draw on this unavailable route no longer protects funding from healthy lower ranks. Unregistered higher packs still require a native preview. Existing leases can finish, and provider cooldowns expire normally.

To reopen this exact route, check the pinned revision, training permission, strict zero-retention listing and price, then verify a successful operator-funded probe with the expected tool response, exposed reasoning and original provider receipt. The database owner can then update `collection_worker_limit.park_flash_flex` to `false` in a transaction holding the existing `collection_claim:finney:71` advisory lock. Use `true` to park it again. A later provider cooldown also removes unissued Flash draws from the rank floor for its duration. Keep real cooldowns and all signed limits in force.

Before raising a tier, check settled overlap, complete exports, provider errors, database capacity, CPU, disk and available memory under load. The shared slice caps the eight shards at nine CPUs and 65% of host memory. This host configuration tops out at 256 lanes. Run 512 only with measured capacity for sixteen shards and adequate funding. To revert to the original worker, lower the global tier to at most 66, drain, remove the pilot’s shard drop-in, reload and restart its timer.


Each original funding key has private totals for settled provider charges and unresolved reservations. Its request and receipt transactions update these totals, including when a late invoice arrives. The signed-cap check can use them to prove that a draw fits. It replays the original ledger when the totals are unavailable or inconclusive. After a selective database restore, rebuild these totals from the original records with migration 831 before reopening funded claims.

Before authorizing new work the governor reserves running job ceilings and unsettled bills against 90% of the measured finalized epoch emission. It also counts current accepted targets and closed unsuccessful spend. A missing or stale valuation stops new claims. Network valuations and independent validator votes can still change realized payments.

Starting with migration 825, an old failed standing job stops reserving future emissions only after its source epoch has a signed collection quote recorded at or after the job finished. The native job must have a zero target, no accepted epoch, empty quality, and no original interruption artifact or recovery receipt. The signed Sales Sandbox grant must have funded exactly one generator request on its original OpenRouter key. Its provider-identified HTTP 4xx/5xx refusal is the only receipt. Jobs with two or more calls retain their existing emission holds during reconciliation. A successful turn, pending review, other provider, missing response or ambiguous transport status keeps the emission hold. These checks distinguish a genuine failed run from a completed run that lost its final database update. Current-epoch spend, recoverable interruptions, running and ready jobs, and all payable targets retain their existing protection. Every unknown provider bill still holds the miner’s signed funds until normal reconciliation.

The paid worker starts fresh consent-and-suppression packs with DeepSeek and uses the original model order for the other task families. This lets another program try a healthy route when the first one is unavailable. The change takes effect only when the existing pack finishes. Each scenario still gets four runs per model. A catalog or retention check that fails before a lease spends no miner funds.

## Historical offers and operator reference

The following sections document earlier fixed-price cohorts, pilots and their evidence. Their manifests and original signatures remain necessary to reproduce historical work.

## Comparison and calibration packs

The six slots in each comparison pack use the same scenario and the approved generator routes below. Each subsequent complete group advances to a fresh scenario. A provider receipt records known spend even when the run fails. Unknown bills retain their reservation. The worker cannot issue the same paid request identifier twice. Synthetic tools run locally. The worker prices the assigned generator and its approved judges before reserving the slot. An outage on a different generator does not block that assignment. The miner funds the billed generator calls. Private verifier calls use an owner-controlled credential and count against the job budget.

A verified model-only 429 may receive one replacement on its original pilot slot. The first charge can stay unknown. The worker reserves it in full and subtracts it from the replacement budget. This requires an authenticated refusal before generation and provable absence of hosted services or per-request charges. It makes no assumption about the eventual billed amount. [OpenRouter pricing](https://openrouter.ai/pricing) and [error semantics](https://openrouter.ai/docs/api/reference/errors-and-debugging).

An unresolved miner charge retains its original reservation. The existing collection watcher checks two eligible receipts at a time, using the original provider account. It revisits missing receipts after each hourly sweep. If OpenRouter supplied a generation ID on a finished job, the gateway operator can run `python -m scripts.reconcile_collection_generation --job JOB_ID --request REQUEST_ID --environment-file GATEWAY_ENV`. This reads the original generation on its authorized account and records the exact charge once. A missing or unpriced generation keeps its reservation. A revoked grant's charges also keep their reservations, unless the same hotkey has re-enrolled the same OpenRouter key. Those holds still count against the new grant's room. Migration 881 lets the watcher look them up on the original account with the original KMS-sealed credential, while that re-enrollment stays live. The watcher decrypts that credential only for these read-only cost lookups, because the signed terms let already dispatched calls be billed after revocation. A key that moved into the vault is affected too: its old KMS copy is used for these lookups until its old charges are settled. The one exception is a provider refusal: a 403 or 429 is refused before generation and is never billed. Once its original account still answers 404 for the generation at least 24 hours after the call, migration 877 records it at $0 through the same append-only settlement ledger. That releases the hold from the miner's room. Transport errors, 5xx and every other status keep their reservation. The job's outcome and earnings stay tied to the original execution.

### A witnessed route change in a private reference pack

For a capacity outage, a private synthetic pilot can use a separate immutable successor. It pins an approved alternative endpoint for the same generator revision and precision. Its `reference_successor` field identifies the original batch ID, the next unassigned slot and a private owner-funded test receipt. All other frozen batch settings must match. The database owner records the successor and verifies that the parent has no running lease and its next real slot still matches. The previous batch then closes to new claims. Historical jobs stay under their original IDs, and the next claim uses the original slot number, model, scenario, spending cap and daily allowance.

The first witnessed alternative uses CoreWeave FP8 for DeepSeek V4 Pro-0813. The worker preflights its current strict zero-retention endpoint and pins its route on every call. The successor starts with private reference inspection. It cannot price work or contribute a mixed-route qualification cohort.

A reference successor keeps its parent’s unassigned slot numbers and identifies the exact owner-funded route witness. Its rows cannot qualify a judge panel, calibrate a price or supply missing parent runs. To measure the same route independently from slot zero, freeze a fresh complete pilot manifest with the witnessed route in `routes` and its exact `route_witness_sha256`. It receives a new `rq-` batch ID. The worker verifies the original route witness before funding a job.

After independent qualification, the trajectory exporter can read the successor’s actually completed slots under their own signed consents. It verifies the owner witness, matching route, model revision, split, policy, budgets and settled generator costs in the complete qualification cohort. Training metadata retains the parent ID, absolute slot, successor ID and owner witness. Pending jobs stay out of that snapshot.

On an idle pilot poll, the worker can retry one missing judgment after a recorded temporary HTTP failure. The owner pays within the original job cap. The worker checks the saved request and voter before calling the provider. Each job gets at most one automatic recovery attempt. For manual review of a completed pilot with a missing required judge, the operator can run the existing locked worker with `--rejudge-ready JOB_ID ATTEMPT_UUID` against the original pilot manifest and rubric. It verifies the original checks, scope, inputs and saved first vote. The owner funds only the unavailable judge within the remaining job cap. The stored job and its original judgment stay intact. `collection_batch_jobs_v1` returns a separate `pilot_review_sha256` after a verified recovery, and review, export and reference progression verify that link to the original hash. A real low score or an explicit abstention does not qualify for a retry.

## Running one batch

Use an approved operator environment on the gateway. Source revisions are in `lab_arena/collection_workflow.py`. The public champion and authorized private Poet9B Git checkouts must contain those exact commit objects. The worker materializes the source trees from Git. The private checkout supplies guarded scenario generation, reference answers and deterministic graders.

1. Create a private batch JSON with `name`, `mode`, `seed`, a list of distinct `scenario_ids`, an exact provider tag for each of the six generators and two judges in `routes`, and each generator's `budgets_microusd`. The maximum batch liability is bounded by the sum of its scheduled job caps. The worker hashes these settings into the batch ID. Synthetic IDs include C26-s2027, K02-s2027, B1-s2027, E4-s2027 and P5-s2027. Guarded builders reject held-out seeds, products and tool formats. All synthetic worlds operate on simulated files, people, inboxes and CRM records.
2. Store the private rubric and examples outside Git. Use the format in the [judge contract](judge-output-spec.md). Supply `control_slots`, `drift_slots` and `control_artifacts` alongside a private case pack for a release pilot. Empty maps allow a preliminary reference batch. See the contract for freezing independently labeled planted cases and 30 previously recorded drift cases. A release pilot requires 100 judged ordinary runs spanning the six models, both judges on the pilot, and 50 actual blind human marks.
3. Run `python -m scripts.run_locked_collection --preflight --batch BATCH --prompt PROMPT --control-pack CONTROLS --champion-repo AGENT --poet-repo POET`. This validates and builds the private inputs offline. Separately test actual routes on synthetic content under the approved retention, training-use and price policies before opening funding to miners. Catalog presence is insufficient evidence of an available route.
4. In the approved gateway environment with `LAB_ARENA_COLLECTION_MODE=pilot`, run the same command without `--preflight` and with `--max-jobs 1` to execute one available funded job. Later invocations use the durable batch/slot record. The daily limit is the smaller of the operator ceiling and the slot count the miner signed at enrollment (1–6). An enrollment without an explicit count always permits one. The limit applies to each hotkey, funding owner and funding key per UTC day and mode, across both task scopes. An active job must finish before the same hotkey, owner or key can start another. A failed assignment counts toward the daily limit. A settled pilot failure can use one replacement on the same slot, with only its remaining budget. The signed rolling 24-hour spending cap still applies. Confirm progress from persisted artifacts, statements and receipts. Keep the reviewer private key and private judge inputs off miner accounts.
5. A Sales Sandbox grant covers synthetic scenarios. Live Tyche research uses its own signed funding scope and approved sources. The standard research terms require zero retention. The public-company Deepline profile described below permits ordinary workspace handling for its exact approved HTML requests. For an authorized operator research run, build a private index with `scripts.prepare_collection_research_index`, bind its digest in `research_index_sha256`, and pass `--research-case-index INDEX --research-stdio` on the gateway. Connect its binary streams to `python -m scripts.collection_research_worker` on the validator using `python -m scripts.collection_relay --worker-commands COMMANDS` on the authorized operator machine. COMMANDS is private JSON with gateway and validator command argument lists for their existing authenticated SSH/SSM aliases. Use the normal host release environment, exact scorer image cache, pinned dependency tree and champion checkout. A research process runs in gVisor with the ordinary broker and web sockets. A case with missing validation evidence stays out of training until it has sufficient evidence.
6. Build the private review bundle with `python -m scripts.collection_batch bundle`, prepare the blind sample with `scripts.collection_review sample`, and have the reviewer sign the completed marks. Keep the reviewer key off the worker. Before exporting a comparison or experiment, verify each funder’s signed rights and the release checks in the [judge contract](judge-output-spec.md). Older comparison enrollments permit private review only.

A failed pilot generation can receive one replacement on the same scenario and model with a new job ID. Its spending limit is the original slot limit less the confirmed cost of the first attempt. While a bill is unresolved, other slots can proceed. The miner's statement and the private review keep each attempt and its receipts. Only completed, evidenced runs count toward pilot calibration.

A verifier outage after generation preserves the original trace and any valid judge record. The trace stays out of training until its required judgments are complete. For the first staged live job, the operator can retry verification with `--rejudge-ready JOB_UUID ATTEMPT_UUID` against the same batch and prompt. Reusing the attempt ID protects against duplicate dispatch. The retry uses the operator's key and the job's remaining budget. The original fixed quote can enter settlement once, after the usual cutover checks.

The supplied `deploy/leadpoet-collection-pilot.timer` runs the existing worker on the gateway every five minutes. It handles one job at a time. Install the matching service and timer under systemd after verifying the pinned runner and the private batch, judge prompt and source repositories at the paths in the service. Start the service once and inspect its result before enabling the timer. The batch stops issuing jobs when its six slots per scenario are filled. Removing the timer stops polling. Revocation prevents new calls on the enrolled key.

## Activation and settlement

The collection watcher keeps the original closed-epoch records in `distributions/`. For a paid quote epoch it also writes `settlements/<quote_epoch>.json` after the following epoch closes. This receipt checks the signed job ledger, the three validators’ timelocked reveals, beneficiary ownership and the actual miner emission event. It records each miner’s quote, the alpha share implied by the submitted weights, and the amount the chain distributed. Archive errors are retried without publishing a payment confirmation or changing balances. The watcher retains each `inspect` quote epoch in `settlement.inspection_epochs` while subsequent epochs settle normally. When finalized validator vectors identify earlier signed collection states, it links `settlement-resolutions/<quote_epoch>.json`, bound to the original receipt's SHA-256, and lists the epoch in `settlement.resolved_inspection_epochs`. The resolver checks the current signed state and up to three signed predecessors. A previously unmatched receipt from the shorter lookup is retried once. A digest-linked resolution also restores the latest payout on the public miners page. An inspection whose vectors or recipients remain unidentified goes to `settlement.unmatched_inspection_epochs` and stays under review. Each tick makes at most one archive resolution read, and none in a tick that runs a historical payment proof. An outage rotates the epoch. A legacy or unverifiable earlier state cannot explain a vector. On upgrade it checks up to 16 historical receipt paths per tick. A missing paid receipt enters `settlement.repair_epochs`. After current paid work, a tick can use the existing verifier for one queued epoch. An unavailable archive read puts the epoch at the end of the queue. Existing receipts remain immutable. A cached zero-job classification requires the original signed state and matching job ledger before the cursor advances. A funding mismatch never authorizes a replacement payment.

Apply collection migrations 720–729, 732 and 733 in numeric order through the [reviewed RDS migration channel](arena-rds-migrations.md). Deploy all required validator, signer and gateway revisions through the [paired release controller](arena_paired_restart.md). Confirm native routing and data readback before opening paid collection. The existing configuration helper supports a scoped `--collection-mode pilot` check/apply. Prepare each approved live batch within one task family so its model prices and caps come from one measured pilot class.

Run `python -m scripts.collection_batch prices` on the verified, signed pilot evidence. Champion retirement closes legacy submissions and routes unallocated emissions to the designated burn hotkey. Collection qualification continues during this period. For work that relies on a model judge, qualify the panel before staging its prices under the [validator weights procedure](arena_normal_validator_weights.md). The first accepted, miner-funded live job activates collection rewards for the next epoch. The worker can recover its completed result after a restart. The subnet then quotes each verified completed job 125% of measured pilot cost for that class and model. Payout weights are proportional to those fixed quotes. An epoch with insufficient emissions scales every quote by the same factor. Surplus goes to burn. Each job contributes once, with no carry-forward.

For the witnessed CoreWeave route, price the complete six-model qualification batch with its frozen manifest.
The resulting approval records the route witness. When preparing live work, retain that witness, the measured
routes and the per-model caps. Set `pricing_pilot` to the approved full pilot’s `batch_id`, use the approved
panel digest, and omit the pilot’s control and drift cases. The worker verifies the installed price schedule and
the original route evidence before a lease. A partially collected reference successor cannot supply live prices.

## Route check on November 23, 2026

These generator routes passed owner-funded, synthetic tool calls and continuations on both Chat Completions and stateless Responses. Each request pinned the endpoint, disabled fallbacks and required author-approved text distillation, zero retention and denied data collection. Every selected endpoint reported no safety retention. The table shows actual cost across the four successful calls and the number of assistant turns with readable reasoning.

| Slot | Generator | Required endpoint | Cost (USD) | Turns with reasoning |
| --- | --- | --- | ---: | ---: |
| 1 | Kimi K3.1 Pro | `deepinfra/bf16` | 0.00556890 | 4/4 |
| 2 | DeepSeek V4 Pro-0813 | `deepinfra/fp8` | 0.00355640 | 4/4 |
| 3 | Mistral Large 4.0 | `mistral/zdr` | 0.00143360 | 4/4 |
| 4 | Qwen3.8-27B | `deepinfra/fp8` | 0.001410150 | 4/4 |
| 5 | Nemotron 3.5 Super VL | `deepinfra/fp4` | 0.00072340 | 4/4 |
| 6 | DeepSeek V4.1 Flash-1017 | `particle-ai/us/flex` | 0.000210405 | 2/4 |

All six returned the expected tool call and decision. The Responses case required reconciling several consent events. It counted original reasoning text from the same field the research recorder reads. Flash omitted reasoning on the simple Responses case and exposed it on the harder case. The measurements establish compatibility. These small compatibility calls do not establish a fixed fee. Verified native tasks use complete, measured reference jobs. Human calibration applies to work that relies on model judges.

The author licenses are [Kimi K3.1 Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro/blob/d9e99b0792a5e93b78ea9bea62a68167e36ddd9e/LICENSE), [DeepSeek Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813/blob/72e1d3230f6c080a530b0a1d46f8eb4602340597/LICENSE), [Mistral Large 4](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/af26e7869af601441d5cdf75a1272469ddc3d059/LICENSE), [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/tree/37561816e66b5b9153b1b64c10968c18c1e6f4a0), [Nemotron OpenMDW 1.1](https://openmdw.ai/license/1-1/) and [DeepSeek Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/08c8657f02291e11b6f6b63e0e16014f8e748518/LICENSE). Text distillation applies to model-generated text. Rights to third-party documents, tool results and personal data require separate clearance. [OpenRouter routing policy](https://openrouter.ai/docs/guides/routing/provider-selection) · [DeepInfra terms](https://deepinfra.com/terms) · [Mistral commercial terms](https://legal.mistral.ai/terms/commercial-terms-of-service/) · [Particle terms](https://particle.ai/terms).

For a hosted student, the worker checks that OpenRouter lists the exact model revision for distillation before leasing a miner's key. It also verifies the pinned endpoint's precision, tool support and strict zero-retention status. A model can have a priced, available endpoint while training use is unavailable.

OpenRouter returned HTTP 404 for Inkling 2 Small, Tencent HY4 and GLM-5.3 under the author-permission filter, including earlier checks without a provider selector. An earlier check found no Fable 5.2 endpoint under zero retention. Generator route tests do not qualify a judge or authorize a cutover.

For a private qualification pilot, use Kimi K3 on `deepinfra/mxfp4` and Mistral Large 3 on `mistral/zdr`. Each generator is scored only by independent families. A paid batch using that panel needs successful blind calibration, a separate signed operator approval for live use and a staged price schedule naming that approval. See the [qualification procedure](judge-output-spec.md#qualification-and-split-evidence).

The validator can verify a newly discovered company using exact, passive, same-run source fetches when the source URL, company identity, dated signal and quoted facts all match. Its evidence packet identifies these observations separately from previously verified Arena results. Incomplete research and unsupported context remain visible for review. A checkpoint alone cannot earn the fixed fee: the worker must also prove Tyche finalized the run.

Each research job gets its own authenticated gateway and validator pipes. To run several licensed cases in parallel, use `python -m scripts.collection_relay --worker-commands CASE1.json --worker-commands CASE2.json --workers 2` under the operator's existing supervisor. Each file specifies the gateway command for its own approved pack and the trusted validator command. The gateway claims each job under the existing spending and epoch limits. Empty funding queues produce an idle result. Never forward a personal SSH agent or an OpenRouter/Deepline key into the sandbox.

The optional private manifest field `thresholds` contains `accept_sum`, `salvage_min_steps` and `agreement_percent`. Defaults of 10/15, three steps and 85% are provisional. A preliminary calibration batch can establish 30 real reference outputs before that sample is frozen and rejudged as drift controls. Sealed controls are verified against private immutable artifacts, use owner-funded judge calls, and produce neither training rows nor miner rewards.

One additional owner-funded synthetic integration check ran DeepSeek V4 Pro on B1-s2057 with the public workflow runner and original Poet9B grader, then assessed the resulting trace with Astra. The model completed seven assistant turns, passed every deterministic check and received an accepted Astra record. The eight billed calls totaled $0.12361139. This compatibility run did not release a training row or earn a miner payment.

The six candidate generators also completed the same B1 sales workflow with the pinned public harness, the original Poet9B grader and the normal output limit. Each passed all six deterministic checks and received two valid qualification assessments. Across 39 original assistant turns, 29 exposed reasoning. Generation cost $0.07311137. These were owner-funded checks. The private comparison records cannot authorize training exports, miner payments or a payout rate.

## Running a correction canary

A correction branches an approved open expert from the exact step where an untuned student first made the synthetic task irrecoverable. A fresh expert arm starts at the beginning of the same task. The experiment manifest freezes the question, pass mark, source cases, split, arms, repeats, model routes, reasoning settings, output-token and step limits, and total authorized spend. The manifest sets its slot limit with `max_slots`. The default is 12 and the maximum is 4,096. The total run budget must cover every scheduled slot. These are unpaid pilot assignments and require separate signed consent. Comparison packs retain their original pricing and schedule.

To measure pass rates, use `python -m scripts.prepare_collection_experiment prepare-expert --help`. Supply the frozen split, one or more scenario IDs and approved models, a repeat count and budget. The worker rebuilds and checks the original task before leasing a slot. Use a continuation arm when an authenticated student checkpoint is available.

The gateway publishes the released synthetic terms for the active mode. The existing configuration helper can close the scope with `off` or pin an exact text digest. Miners can inspect the published text with `leadpoet collection-terms --task-scope synthetic_corrections`. To opt in after reading it, run `leadpoet collection-register --mode pilot --task-scope synthetic_corrections --daily-cap-usd AMOUNT --accept-terms DIGEST`. A previous comparison registration must be revoked before enrolling the same hotkey under new terms. Transferring a miner’s rights in original model output cannot transfer a publisher’s rights in a third-party page.

On the training machine, import the five original Poet run files using `python -m scripts.import_collection_student --help`. The training custodian then runs the following command. The private Ed25519 signing key stays on that machine. The source must be a genuine original student run. Its weight revision is a commit or a SHA-256 digest. The split file lists disjoint training and held-out template IDs, rule pools and tool variants from the actual evaluation design.

```sh
python -m scripts.prepare_collection_experiment prepare \
  --source student.json --split split.json --private-key producer.pem --output canary \
  --producer PRODUCER --producer-run-id RUN_ID --student-revision WEIGHTS_REVISION \
  --experiment-id corrections-v1 --model deepseek/deepseek-v4-pro-0813 \
  --question "Do corrections improve held-out sales task completion?" \
  --pass-mark "Positive lower bound against untuned and own-passing baselines" \
  --terms-sha256 APPROVED_DIGEST --cap-microusd 300000 --max-steps 20 --max-generated-tokens 8192
```

The gateway verifies the source against its independently pinned `LAB_ARENA_COLLECTION_TRAINER_PUBLIC_KEY_FILE`. The operator verifies the private pack with `scripts.run_locked_collection --pilot-only --preflight`, passing the normal rubric and source repositories, `--batch canary/correction-batch.json` and `--experiment-inputs canary/correction-inputs`. Stage the protected inputs beside the existing pilot worker. Publish the preflighted manifest last. The same timer tries one correction assignment before each qualification pack assignment. An empty correction queue leaves that poll available for the existing pack. Removing the optional manifest stops new experiment assignments.

Use `scripts.collection_batch experiment-audit` with `--batch`, `--prompt` and a private `--output` ZIP to inspect the generator, original student, ordered event journal, checks, claim evidence, receipts and interrupted attempts. The audit includes no approved training targets. Use `corrections` with the same arguments plus `--panel-batch`, `--panel-prompt`, the signed human `--receipt` and independent `--qualification` to release eligible correction pairs. It reconstructs the approved panel and the original experiment objects. The output keeps the rejected action and the separately labeled expert target beside their common visible prefix. The release identifies the private checkpoint by hash and reports confirmed miner cost per kept row.

Poet trains and evaluates the dataset independently. Its signed `collection.poet-evaluation.v1` record identifies the release digest, untuned, tuned and own-runs revisions, server, held-out set, split and evaluator code revision. Each paired task supplies its hashed ID, SHA-256 hashes of the three held-out partition identities in `partition_sha256`, and Boolean `base`, `tuned`, and `own_runs` outcomes. Hash each partition identity's exact UTF-8 string, with the `sha256:` prefix. Use `scripts.prepare_collection_experiment sign-feedback` on the evaluator's machine. Then run `scripts.collection_batch training-feedback --batch BATCH --prompt PROMPT --dataset-metadata METADATA --evaluation SIGNED_RESULTS --output RECEIPT`. The subnet links the verified results to the exact release and records paired task-success lift and its interval against both baselines.

The research relay uses the existing worker observation socket and immutable private collection store. Before sending an input, the gateway checks a deployment-pinned approval against the funding registration, signed terms, batch, scenario, model and input. Each case records delegated funding, source reuse and the permitted personal-data scope. A case funded under the standard research terms also records the applicable zero-retention evidence. Each licensed provider request is frozen by digest. The worker restricts direct HTTPS access to the approved hosts. Existing synthetic enrollments do not carry this research permission.

For a Deepline grant that funds basic Firecrawl requests to prespecified public corporate HTML pages, use `--task-scope live_gtm_research --fund-provider deepline --public-company-scrapes` with the existing collection terms and registration commands. This profile permits ordinary provider workspace retention for the frozen URLs. Its signed terms bind the provider, source profile, total spending limit, and priority. The allocator verifies the enrolled account's tariff and spendable balance. Priority 1 takes precedence over priority 0 for each provider separately. A pending provider bill keeps the funding hold until the original request is priced. Existing grants continue under their signed terms.


The private research journal records each approved provider request and result and each HTTP observation as it arrives. Records bind the grant, job, sequence and original body digest. A reported page is evidence of what the sandbox observed. Direct TLS connections can carry unobserved responses, so this path holds those runs out of automated training release. A capture gap, redaction or unavailable right also holds release. No research grant is installed by deployment of the code.

### Pricing a compensated correction class

Compensated ordinary collection must be active before a correction class can earn rewards. A paid correction is a separate bounded assignment with a separately approved price, legal text and live signature from its funder. The existing synthetic pilot remains unpaid.

1. Before running the pricing pilot, set `min_pricing_runs` in its manifest, or supply `--min-pricing-runs` to the private preparation command. Use one continuation arm and a single comparable template, student weight revision, rule pool, tool variant, expert route, step/token limits, reasoning settings, split and cap. Run the pilot. Wait for all attempts and provider charges to settle and complete the independent panel and training-rights review. Failed model decisions from authentically completed jobs contribute their measured generation cost.
2. Prepare the private prospective manifest for the same measured class with `mode` set to `live`, the pilot's batch ID in `pricing_pilot`, and the live consent digest in `terms_sha256`. Omit `min_pricing_runs` from this manifest. Each tariff covers one continuation arm and the fixed slots in its approved manifest. The original pilot can price one such batch. A new class requires new measurements.
3. Use `python -m scripts.collection_correction_tariff prepare --help` for the required private inputs. The command rebuilds the registered dataset and its signed human and panel approval, checks class equivalence, and computes the fixed quote as the ceiling of 1.25 times average eligible confirmed miner cost, in micro-USD. The open panel approval must explicitly cover compensated use and match the active ordinary cutover.
4. The pricing authority reviews the full candidate and signs it offline with the command's `sign` action. Configure its public Ed25519 PEM at `LAB_ARENA_COLLECTION_TARIFF_PUBLIC_KEY_FILE` in the operator environment. The `stage` action independently prepares the candidate again, verifies the signed document, and installs it through the authorized RDS owner channel. It requires the same private inputs, the signed approval, the local tunnel port and the verified CA file. The worker's service credential can read the approval. The installation is immutable and an identical retry is idempotent.
5. Compensated enrollment opens when the live mechanism has an available approved quote. The miner selects `--task-scope synthetic_corrections --mode live` and signs the new terms. Available class quotes and caps appear with those terms. An ordinary or pilot signature cannot fund these jobs. These fixed-price correction grants allow one active registration per miner and mode.
6. Use the same worker command and source stores as the pilot with the approved live manifest. On the live ordinary worker, the optional `--next-correction` manifest must also be live. Keep `--pilot-only` on unpaid workers. The runtime checks the original evidence, pricing signature, finalized ordinary cutover epoch and signed funding owner before dispatch. Removing the optional manifest stops new correction assignments. The existing settlement counts a completed live correction once at its preassigned quote, including when the model makes a mistake. Shortfalls scale in the shared collection pool. Access to prior finalized payments is unchanged. Reserve any decision to expand the arm for actual held-out lift evidence.

### Recording comparison workflows

New synthetic comparison manifests use `collection.workflow-events.v2` in `capture_version`. The core runner preserves verified provider replies, visible tool results, usage, the original workflow output and per-step native checks in private storage. Interrupted and capped attempts retain their recorded prefix. Sensitive material is withheld and the private record identifies the reason. Previously frozen versions keep their source pins and batch identities.

New experiment manifests set `max_tokens` per call and `max_run_tokens` for the whole run. The preparation command defaults the latter to 65,536. Unknown token counts stay unknown in the data and reserve the requested allowance against the run limit. A truncated final reply is recorded as unanswered. Long judge inputs are read in bounded, byte-indexed parts before a whole-run verdict. Incomplete evidence or a bounded-reader limit holds that verdict, and the original size and disposition are recorded.

### Using a gateway-funded student as the source

A gateway-funded student can provide the original failed step. The trusted operator captures the five original Poet files and the actual owner-funded requests and responses in a private, write-once artifact. The fixed namespace is `collection/owner-students/RUN/native-SHA256.json`. Its JSON has schema `collection.gateway-native.v1`, the original UTF-8 files under `original`, and the existing `leadpoet.collection.owner-student.v1` receipt pack under `provenance`. No miner upload endpoint supplies these objects.

Run `python -m scripts.prepare_collection_experiment prepare-gateway --help` for the operator command. It takes the run ID, private artifact SHA-256, frozen split file, exact repository checkouts, canary settings and protected gateway environment. It replays the original student and looks up every generation on the owner’s OpenRouter account. The ID, model, provider and confirmed cost must match. No inference runs during preparation. The worker verifies the original bytes and saved readbacks again before a miner lease. Release uses the same provenance check. External Poet sources continue to use the signed producer handoff. The funding consent, review gates, training-only split and payout rules apply to both paths.

### Private participation watch

A validator can have a finalized commitment for this epoch while the preceding epoch’s weights still apply. The watcher reports a pending reveal only when it verifies both the commitment and the preceding signed vector at the finalized block. The settlement receipt verifies what was ultimately revealed and paid.

The gateway's independent `leadpoet-collection-watch.timer` checks participation 30 seconds after each completed cycle. It counts active enrollments, jobs, immutable artifact references, settled miner bills, pending launch and cutover. For each of primary, Rizzo and Yuma it compares the finalized on-chain vector at one block with the signed state for that block's epoch. From the first retired epoch until paid collection starts, the watch verifies that the original designated burn hotkey receives the entire signed weight on all three validators. It reads the closing miner-emission event from the official archive, checks all three validators immediately before and at the boundary, and saves actual amounts by hotkey alongside the signed quotes and weights. Private receipts are kept in `watch/distributions/<epoch>.json`. If a poll is missed, the watcher catches up one closed epoch at a time. An unexpected recipient or differing validator vector raises an operator alert. After paid collection starts, the watch checks the signed collection basis against the eligible job quotes, checks each funder has a weight, and verifies a zero champion share on all three validators. Former champions can earn through funded jobs. An accepted job, a cost receipt and a published weight have distinct meanings. Candidate review counts include controls. Confirm genuine ordinary cases and signed human marks with the private review commands above.

The watch also counts public terms, registration, revocation and statement HTTP responses from new entries in the existing edge logs. Counts start at installation and include operator probes. Log rotation or an oversized window is marked as a coverage gap. Requests, query strings and identities stay out of the snapshot.

The gateway’s `leadpoet-collection-export.timer` runs the same private archive reader independently of billing and validator checks. It resumes the existing publication cursor, verifies original evidence and atomically advances the export index. The participation watcher reads its last successful result and flags stale exports after ten minutes. The publisher shares the gateway release lock during each pass. Install both the export service/timer and the matching watch service from one reviewed checkout. To roll back, first stop and drain the export timer/service, then restore the inline watcher.

Each export pass writes a complete index of about 80 MB to `watch/exports/snapshots`. `leadpoet-collection-snapshot-retention.timer` keeps that directory bounded. Every hour it keeps the current index, every index that was current in the last three hours and every index whose digest appears in a private JSON file under the collection directory, such as selection proofs, training freezes and case maps. It removes the other indexes, then archives each pinned index once to the Arena bucket at `collection/export-snapshots/<digest>.json.gz`. Pinned indexes stay on disk, because workers verify selection proofs against them. Install the service and timer from the same reviewed checkout, and stop and drain the timer with the other watch units during a checkout release. The watch alerts when the snapshot directory holds over 40 GB. `scripts/collection_snapshot_retention.py` shows how to preview a pass and restore an archived index.

Read `~/.local/share/leadpoet/collection/watch/status.json` on the gateway for current counts and block details. Read `journalctl -u leadpoet-collection-watch.service` for transitions, including an arm held while the worker reported success. The operator Mac runs `scripts/collection_watch_desktop.py` through launchd. Use `StartCalendarInterval` at minutes 0, 10, 20, 30, 40 and 50 so a missed check runs on wake. While disconnected, the private snapshot retains the last gateway observation and records the attempt time and a redacted failure reason. It sends changed states and stale or unavailable gateway reads to Notification Center and saves the latest private snapshot under `~/Library/Application Support/Leadpoet/collection-watch/latest.json`. For a first billed run, inspect its receipt and immutable artifact. For a review threshold, build the private review bundle. For a weight difference, follow the [validator verification checklist](arena_normal_validator_weights.md).

Install migration 742 before enabling the gateway watch. Use a reviewed detached checkout at the service's working directory and install its matching service and timer. Rollback is `systemctl disable --now leadpoet-collection-watch.timer` and unloading `com.leadpoet.collection-watch` on the operator Mac. Both observers perform read-only checks against production.

To preserve the first funded evidence automatically, install the reviewed private `first-funded-evidence` reader at the path in `deploy/leadpoet-collection-watch-first-funded.conf`. Install that file as `/etc/systemd/system/leadpoet-collection-watch.service.d/first-funded.conf` and reload systemd. Each watch pass can then retain one verified private receipt per arm in the gateway's `watch/first-funded/` directory. The reader uses the miner's settled billing and that same job's immutable objects. It can run again after an incomplete receipt or restart. Remove the drop-in and reload systemd to disable this readback.

### Stored-prompt check

**Enforcement starts December 3, 2026 at 20:00 UTC (noon Pacific).** Turn off input/output logging, data sharing and external trace destinations in the OpenRouter workspace that funds SN71. Remove any configured broadcast destination before enrolling. Miners may keep billing metadata, funding statements and usage receipts. If you cannot disable logging in time, revoke the funding grant with `leadpoet collection-revoke`. The public `collection-terms` and `collection/status` responses and your signed `collection-statement` show the effective date. The notice is separate from the funding terms and their signed hash.

The trusted collection worker checks OpenRouter model calls made with the funding key across hosted students, expert continuations, licensed research and parallel workers. It uses the generation ID from the original paid response. The same check can run after an interrupted response with a verified generation ID. A confirmed pre-generation refusal creates no generation to check. Owner-funded judges have separate keys. Deepline research tools use signed scopes, approved operations and separate retention approvals. There is no equivalent Deepline proof of stored content.

**Optional synthetic research audits (disabled by default).** On a single Linux worker host, proof mode can sample post-call content lookups for explicitly reviewed, governed C3 P7–P10 synthetic Inkling Mini packs with sealed OpenRouter funding keys. Strict mode always checks every eligible call. Other workloads retain their existing behavior. This does not change enrollment, zero-retention routing, receipt verification, spending, reimbursement or enforcement. Never enable sampling where full coverage is required. Sampled runs cannot establish a full-coverage release gate.

After separate rollout approval, drain workers and set both variables consistently across shards. Set `LAB_ARENA_SYNTHETIC_AUDIT_SETTINGS` to the comma-separated exact `sha256:…` settings hashes of approved experiments and `LAB_ARENA_SYNTHETIC_AUDIT_REVISION` to a fresh 64-character lowercase hexadecimal policy digest. Rotate it on known workspace, key-policy or deployment changes. Unset both and restart drained workers to revert. Require a shared local writable offers parent owned by the worker, never a network filesystem or multiple independent hosts.

Each sealed key starts with full checks. After 20 distinct clean generation proofs within an hour, each eligible success has an independent 5% chance of inspection. The hour starts at first use. Key replacement, route or revision changes, expiry, untrusted calls, unknown verdicts and unresolved selected checks require fresh proof. Pending records get the existing retries. A confirmed stored generation follows the same reporting and revocation path. Invisible provider changes can go undetected. Even with perfect lookups, sustained logging takes 59 sampled-mode calls for a 95% chance of at least one inspection. A single violation can easily be missed.

The private `.synthetic-audits/coverage.sqlite3` beside the offers directory holds hashed key and generation identifiers, configuration and expiry state, and the `decisions` totals by job ID, settings hash and revision. Each skip commits before the worker omits a lookup. Use job logs for selected, sampled-out and unchecked counts. Selection is not proof of a clean result. A job with any skipped lookup carries a sampled_privacy marker in its manifest or interruption. Exports preserve that marker, mask all loss turns and exclude it from training and correction sources. Selection counts are recorded before final settlement. Existing receipts alone do not establish coverage. State errors fall back to full checks. If `force-full` appears, drain workers, investigate storage, preserve the directory for audit and start with fresh state before re-enabling.

A finding requires recognizable protected content from the exact OpenRouter generation. Metadata, blank or redacted fields, and provider errors are insufficient. On the attested path the vault signs and returns the verdict alone for a lookup bound to the original paid receipt. The trusted worker reports the generation, job, request and lease to PostgreSQL. Migration 815 verifies the unique recorded receipt and its funding identity. The database keeps the finding and its link to the original receipt without copying model content.

Only an eligible funded call reserved at or after the deadline can establish an enforceable finding, even if an older call is checked later. One confirmed finding revokes the paying hotkey's active collection grants. It bars new registrations for that hotkey, owner coldkey or key fingerprint until clearance. Other already-enrolled hotkeys of that owner keep their grants. The tool market excludes that hotkey from new supplier registrations, asks and the order book. Arena uses its ban list when a round opens.

While a finding is open, every unsigned collection reward target for the hotkey is withheld, including earlier earnings still awaiting signature. Signing an epoch makes those forfeitures final. An operator clearance **before** signing restores the corresponding targets. A later clearance lifts eligibility restrictions but does not restore a recorded forfeit or reinstate a revoked grant. Previously signed epochs pay as recorded. Eligible work on compliant standing grants still earns its original rate, including 1.50× for existing jobs and 1.30× under the new terms. The existing epoch allocation rules apply to the remaining targets. Previously settled tool-market supplier debt is separate.

Miners retain access to `leadpoet collection-statement` and, for vault dispatches, `leadpoet collection-receipts`. To contest a finding, give the operator the affected hotkey, job ID and provider generation ID. Keep keys and private content out of the report.

Set `LAB_ARENA_LOGGING_CHECK` consistently on the gateway and workers. The default, `proof`, acts on confirmed storage and counts unchecked calls. Provider outages, absent generation IDs and unreadable responses alone cannot ban a miner. `strict` additionally holds acceptance when the worker cannot complete a check. `off` skips KMS enrollment and worker privacy reads. The vault still checks settings at enrollment, and database findings still apply.

The normal production participation watcher records the database's cutoff, current enforcement state, open hotkey count, and total recorded forfeitures in `watch/status.json` under `logging_enforcement`. The existing epoch check compares the signed quote set and validator weights. A failed read is reported as unavailable. A nonzero `early_forfeits` needs immediate operator review. Activation uses the database clock under the installed policy and requires no midnight restart.

To lift a mistaken finding, insert one `collection_logging_clearances (job_id, request_id, reason)` row per finding through a reviewed, numbered migration. Both tables are append-only. The bar, the acceptance guard and the ban lift when every finding on the miner is cleared. Recorded forfeits stay. The old grant stays revoked, so the miner enrolls again. Read open findings as the owner:

```sql
SELECT f.found_at, f.miner_hotkey, f.registration_id, f.job_id, f.request_id
FROM public.collection_logging_findings f
LEFT JOIN public.collection_logging_clearances c USING (job_id, request_id)
WHERE c.job_id IS NULL ORDER BY f.found_at;
```

The management key is used only at enrollment. Existing grants can predate the check. Later external forwarding, off-platform copies and changes to workspace export settings cannot be ruled out by a clean per-generation lookup. Workers can also lose an unfinished check on process exit. Zero-retention routing protects the upstream model-provider path. A provider's accessible private I/O log is a separate surface. A finding establishes that content was accessible from the funding workspace, not who personally read it. [OpenRouter logging](https://openrouter.ai/blog/announcements/activity-dashboard/) and [Broadcast](https://openrouter.ai/docs/guides/features/broadcast/overview).

Apply migration 815 before upgrading workers and intake. Apply migration 817 after 815; the gateway treats a database without 817 as having no ban list. Migrations and deployments have no time-of-day or enforcement-date restriction. The December 3 effective time is fixed inside 817 and only decides which funded calls can lead to penalties. Order still matters: 815's report path has no grace check until 817 is applied, so apply 817 before running workers older than 8d24c0dcb. 822 and 841 require 817; do not re-run 817 after 822. A sealed deployment also needs the approved vault image that returns the verdict. Historical KMS dispatches have no attested-vault signature. Generation costs can be compared with the provider's billing records. Each job carries its target rate for eligible, verified work. The epoch budget and finalized weights determine the payout. Arena agent submissions and the separate Gamma lead-order broker do not use this collection worker.

### Daily training counts

The existing case-map timer writes one private report each day. The training team can read it in the Arena artifact bucket under `collection/case-maps/YYYY-MM-DD/`. The object name is the SHA-256 of its contents. Each report includes its source export snapshot, native pass/fail and incomplete outcomes, excluded and waiting rows, verified case patterns, and counts for each training recipe. Capture counts refer to released trajectories. Node-only data enters training through its own verified import and freeze.

### Exporting full synthetic trajectories

Use the operator’s existing `python -m scripts.collection_batch export` command with the registered `--batch`, its frozen `--prompt`, a new private `--output` ZIP and the independent panel’s `--panel-batch`, `--panel-prompt`, `--receipt` and `--qualification`. Both public verification keys must be installed. Six-model comparisons require checkpointed capture and the training-enabled terms signed by each funder. Earlier comparison enrollments permit private audit. Correction and repeat experiments use the signed grant for their mode and scope.

Each `trajectories/<run>.jsonl` record carries the original model-visible messages and tools, grounded step and outcome labels, finish reason, measured token counts, settled miner cost, model and source revisions, and repeat-group ID. Unknown usage or unverified outcomes are null. A failed run's record exported or rebuilt after #1713 also carries `failure_cause`, the exception class from its hash-bound interruption record, and `generator_finished`, when that record names them. They never contain provider or model text. Earlier released archives are not rewritten for this field alone. Unsafe, missing or unverified prefixes have an explicit hold and no released transcript. Controls, judge prose, hidden world state and reference answers stay out of the training rows.

For the same starting state, `preferences.jsonl` references the complete passing and failing trajectories by path and digest. Verified student corrections also include both actions in `pairs/<run>.jsonl`. Inspect `metadata.json` for the included observations and dataset digest. The existing `corrections` command retains its reviewed pair-only format. The `training-feedback` command accepts an identified release and genuine, signed Poet evaluation results for either recipe.

Paid comparison exports are private. The existing gateway watcher publishes an index under `watch/exports/current.json`, pointing to an immutable `snapshots/<digest>.json`. Each scenario lists its funded runs, outstanding uploads or checks, and the ZIP and SHA-256 for released trajectories. Use this index to select the latest archive per scenario. Prior archives remain available for reproducing a dataset. Runs that pass and fail on the same starting state can be paired in the same pack. Research rows include the agent’s retrieved source text, citation checks and any observed change of decision. An agent revising its decision after new evidence is labeled separately from an expert continuing from the exact same state. Paid correction experiments continue to require their own approval and signed funding scope.

The existing one-job pilot poller accepts an optional private `--next-reference` setting. It checks the correction canary first. The setting names one exact predecessor and one complete 10-scenario reference manifest. Each owner’s signed cap and daily quota still apply. A follow-up can start only after the successor’s real slots are terminal, its charges are settled, no affordable pilot replacement remains, and at least one complete paid run passes the original task, claim, artifact and judgment checks. It uses the normal collection worker for each new job. Qualification drafts, live prices and payments remain operator actions.

The protected qualification handoff uses the existing pilot poller. Once all 60 complete-reference slots are terminal and settled, it can seal the frozen 24-scenario qualification draft. It requires at least 30 distinct, paid, two-judge reference runs and two independently established planted labels bound to the original blind packet. The operator records whether those labels came from a human or a reproducible independent model-and-ledger evaluation. Neither source contributes to the 50 independent human ratings of ordinary runs. The operator installs the decisions and their matching provenance privately. Missing inputs leave the reference selected. The separate correction lane still runs first. A complete eligible qualification cohort yields a new private packet of 50 anonymous ordinary jobs and blank rating forms. No judgment is filled in and no approval, price or payment is issued by this handoff.

Registered research programs, variants, local student imports and follow-up scheduling are described in the [operator guide](registered-sales-programs.md).

To qualify a sandbox or prioritize a cohort within already frozen packs, the database owner
can populate `collection_selected_slots` with exact `(batch_id, slot)` pairs. Replace
the set in one transaction while holding the existing collection claim advisory lock.
Both the preview and the paid claim apply the selection. Consumed slots stay in the
selection and cannot claim again. An empty table restores normal scheduling.


### Moving unissued standing C1 draws to an approved route

When the selected DeepSeek V4 Pro FP8 provider becomes unavailable, use
`python -m scripts.collection_standing_route stage` on the worker and
`authorize` on the normal operator database tunnel. Both commands take the
same original `--source` manifest, frozen `--prompt`, and one `--slot` per
requested draw. Staging uses the existing `--inputs` directory. Authorization
takes the normal TLS `--ca-file` and `--local-port`, checks current provider
availability and the alternate route's privacy and pricing, and moves only
eligible slots in the active operator selection.

Each resulting job records the replacement batch, original batch, and actual
provider route. Its case, model revision, FP8 quantization, limits, terms,
and native grader stay frozen. A staged successor alone cannot spend.
Previously issued draws of any status retain their original identity.

The worker retries a transient settlement read against the completed output. If a store or chain
read failure persists after a standing expert, student or continuation finished generating,
an operator can run `python -m scripts.recover_verified_collection --job JOB --prompt PROMPT --local-port PORT --ca-file CA`
using the original frozen prompt and the canonical migration connection. The default replay performs no writes.
It checks the stored interruption against the frozen slot and correction source, original signed grant, exact provider generations, request/response hashes,
settled costs and native completion. An approved `--apply` stores the canonical verified manifest and uses the
original job to earn its original signed rate in the current open funding epoch. The recovery row permanently
links both artifact hashes. Reapplying the same recovery yields the existing earning. Finalized quotes stay immutable.

### Ordered work from otherwise stranded standing grants

An operator may annotate a frozen selected slot with `work_rank` (0 first) and
`draw_cap` (its original provider reservation in microusd). Set these only
from the existing verified manifests and replace the selection atomically
under the collection claim lock. The default rank is zero and a default
selection keeps its original behavior.

A grant can serve a lower rank while an earlier rank remains unfinished only
if the lower draw fits both its signed limit and a fresh provider balance. The
allocator protects the minimum ceiling of every unfinished earlier rank,
including live leases. It considers other grants on the same provider account
and the funds that active reservations might release. The normal no-spend preview
registers each pack’s immutable caps. Lower-ranked work waits until every
unfinished higher-rank draw has a confirmed cap. The ordinary key priority, normal/reserve preference,
epoch limit, route controls and once-only draw rules still apply. The pack
list is a read-only hint; the actual grant decision runs inside the claim lock.

A missing cost on a first generator reply is unresolved billing. After three distinct
terminal, first-turn HTTP 200s with original OpenRouter generation IDs remain unpriced
for 30 seconds within five minutes, new governed purchases on that funding account,
model and route wait. The existing unsettled ledger supplies the evidence; when account
identity is unavailable the hold applies to the individual key. Other accounts and
models can use their original grants. Positive charges and verified zero charges are
both settled outcomes. Exact-generation reconciliation can clear the condition early.
Otherwise eligibility returns automatically as those failures leave the five-minute
window. Existing jobs, earned rewards, and unknown cost reservations keep their identity.

The database owner can preview a bounded refill of the existing Inkling C3 queue with `python -m scripts.collection_student_priority --portfolio FILE --portfolio-sha256 DIGEST --local-port PORT --ca-file CA`. Use the frozen operator portfolio with verified original model/route canaries. Add `--apply` to promote the selected original draws. The refill favors P10 and P9 brief/review cases, includes P8, and retains each signed draw cap. The existing claim and epoch governor authorize each execution. If the ready queue is empty and its valuation has expired, the operator can refresh the finalized epoch and recheck the original funding and work before refilling. When the selected brief and review draws run out, the same refill uses unissued base draws for matching P10, P9 and P8 cases. Both other wordings must already have eight verified student runs on the approved route.

The same operator visit can keep frontier C1 base demonstrations and C2 brief/review comparisons ready alongside student and rescue work. Build the frontier catalogue from the chosen standing batch IDs and gateway offers with `scripts.collection_frontier_priority.catalogue`. Pin the SHA-256 of its saved JSON and supply `--frontier-catalogue FILE --frontier-sha256 DIGEST` to the existing student-priority command. Preview the change before applying it. The refill finishes original repeat groups, balances four eligible teacher models across the available P7–P10 presentations, and keeps up to four frontier draws ready per configured lane. A concurrent claim or route change takes precedence. Funding priority, actual spending caps, worker leases and rewards remain with the native claim path.

For an exact, owner-approved collection window, Gavin and Pranav can use their
existing LabOperator sign-ins after the [queue priority access setup](collection-queue-access.md).

**Withdrawing staged offers.** Experiment inputs are content-addressed and shared: one split file can back thousands of offers. Withdraw staged pool offers only with `python -m scripts.withdraw_staged_offers --paid PILOT/paid --exports WATCH/exports BATCH...`, which previews the move. Add `--apply --to NEW_DIR` to move the offers, then only the inputs that no remaining offer reaches. Any `sha256:` digest in a remaining offer, or in an input it reaches, keeps that input in place. The command refuses offers that already have exported work. Never move a staging receipt's input list by hand: on 2026-12-09 that removed four shared splits and stopped all collection for over an hour.

An unfinished generator can leave an unresolved provider charge. That charge continues to count against the miner’s spending limit until the original provider bill settles. Once the source epoch is signed, a verified interruption with no completed output releases its reservation against future epoch rewards. Operators can verify older interruptions with `python -m scripts.reconcile_incomplete_collection --local-port PORT --ca-file FILE` and record the verified evidence with `--apply`. Completed work and possible late completions keep their existing reward path. If a worker stored its terminal interruption but lost the failure-settlement reply, supply its exact ID with `--sealed-running-job UUID` to the same command. The preview checks the original private evidence. Applying it closes verified interrupted leases and preserves the original provider reservations and receipts.

### Cooldown reimbursement

When a provider rate limit or the collection worker's route cooldown interrupts a standing Sales Sandbox job, verified usage on the miner's key earns the rate signed at assignment. At the current 1.30× rate, $1.00 in eligible provider charges adds $1.30 to the miner's reward target. Historical assignments keep their original rate. The job remains failed in experiment results. Reimbursement goes into an open reward epoch and follows the usual emission allocation.

Jobs that finished after migration 907's cutover (2026-12-09 22:37:04Z) need no operator. When a standing job fails or is rejected, each settled call on the miner's own key is credited at the job's signed rate. A late bill is credited in the next open epoch. The gateway watcher retries deferred credits on every run. The owner visits below apply only to jobs that finished before the cutover. On 2026-12-10 the authorized window from 2026-12-04T16:59:08Z was fully credited, except for bills that were still unpriced.

Apply migrations 866 and 867 in order before recording any credits. The first adds receipt-backed reward adjustments. The second exposes them in miner statements and the public contribution totals. An operator with the existing database-owner role can preview the December 4 Kimi assignment window:

```shell
python -m scripts.reconcile_cooldown_reimbursements --since 2026-12-04T17:40:00Z --until 2026-12-04T17:45:00Z --local-port PORT --ca-file FILE
```

Compare the preview's verified charges and reward target with the private incident ledger. Add `--apply` to record eligible receipts. Each page rechecks available funding when it runs. Revisit the same window when unpriced bills settle or a later epoch has room for a deferred target. Each provider charge can contribute once.

For recurring owner visits, use the same command with a fixed authorized `--since` and
`--pending-state /private/operator/reimbursement-cursor.json`. Each invocation verifies
at most 64 proof-bearing jobs with an uncredited positive charge. It scans bounded
assignment windows up to seven days wide. A complete sweep returns to the authorized
start so it can find late bills and targets deferred for capacity. The cursor also
keeps jobs that can never be reimbursed: the pinned interruption names another cause,
or a generic call error's final call is not the required 429. Later sweeps skip them,
so a sweep covers only payable and new jobs. Only `--apply` advances the cursor. A lost
cursor can be rebuilt from the original receipts; the first sweep then reads every job again.
Keep the cursor private on the existing owner operator and use its approved AWS profile.
The gateway watcher and all validators keep their current database permissions.

A pinned operator catalogue can also prioritize unissued student and teacher draws against a verified opposite-model control on the same sales case and presentation. The control has eight graded runs, including a pass and a failure. The catalogue identifies the original model, batch and slots. This lets the operator prepare an affordable student wave for the next epoch. The worker checks the signed grant, current epoch budget and provider route before funding each execution.


### Distinct Inkling corrections before repeated comparisons

Use the existing student-priority refill and supply a pinned frontier catalogue containing the already-selected C4 batches as well as the ordinary C1/C2 draws. Build it with `collection_frontier_priority.catalogue(offers, prompt, batch_ids, correction_inputs=inputs, correction_exports=exports)`. The inputs directory is the existing private `paid/experiment-inputs`; the exports directory owns the publisher's `current.json`. Callers without the new arguments keep their existing catalogue behavior.

Start with one reviewed training-split lookup mistake from the current Inkling rollout. Include its batch in the pinned catalogue across visits. The catalogue checks the stored source against its content address and original decision. The bootstrap catalogue promotes at most one distinct mistake. Once the published snapshot links an eligible Inkling preference pair to that decision, rebuild the catalogue with the original batch and new distinct mistakes. Already released mistakes, previously attempted cases and queued siblings receive no additional correction promotion. The native rank, caps, route holds, payments and leases still govern dispatch.

The existing participation monitor's `exports.distinct_usable_inkling_mistakes` counts distinct original decisions with a published, training-eligible Inkling repair. `exports.correction_archives_unchecked` counts historical candidate archives awaiting indexing. While positive, the distinct total is a lower bound. A successful job without a usable pair adds zero. Private indexed groups retain the original decision digest and the linked run IDs so the trainer can verify one complete handoff before scaling.

### Replenish a restricted queue

Gateway shard workers replenish automatically. At most once a minute per host, one
worker calls `collection_auto_refill_v1()`. Below target, it selects the oldest untouched,
enabled `auto-refill:` window whose exact receipt the owner registered, and writes one
`arena_ops.priority_audit` row. Otherwise it changes nothing and reports `covered`,
`stalled`, `reserve_needed`, `paused_or_unfunded` or `other_visit`. Workers log
`auto_refill_refilled`, `auto_refill_reserve_needed` and `auto_refill_stalled`.

Since migration 878, an approved window whose purpose starts with `auto-refill: correction`
goes before every other window, then the oldest first. That keeps distinct Inkling corrections
ahead of repeated comparisons. Build a correction window with the frontier catalogue's rescue rule:

- one draw per Inkling mistake that was never attempted and has no released repair;
- an eligible teacher on its standing route;
- the least-used model first.

The gateway watcher reads `collection_auto_refill_runway_v1()`. It raises "approved queue
windows cover under 24 hours of starts" when no registered window remains. It also raises it
when the remaining windows and ready draws cover less than a day at the last 30 minutes of
starts. Prepare, approve and register the next windows then.

Fresh prepare-v3 packs register natively on their first claim. After the approval
migration, the database owner registers each exact receipt once:

    SELECT arena_ops.register_auto_refill_reserve_v1(:'receipt');

It accepts only an enabled `auto-refill:` approval whose draws are all untouched:
registered with the receipt's identity and cap, or in a pack awaiting registration.
Windows registered through the 848 registry stay eligible. Selected slots in fresh packs
count toward supply, so one visit never stacks windows while their first claims arrive.

The native worker and the workstation visit report a covered pool as `stalled` when
no job started in ten minutes and no unexpired lease is running. They still use
30 minutes of starts to size the queue. A stall report never activates an extra window.
The workstation’s `reserve_available` field covers the original registry. The native
runway above also includes reserves registered for fresh packs.
On the operator workstation, use an authorized temporary LabOperator tunnel and regional CA.
Run every 15 minutes while collecting, with a valid SSO session and the workstation awake.

    python -m scripts.collection_queue_refill --local-port PORT --ca-file PATH

The default previews only. After release approval, add `--apply` to let one visit select
at most one whole window. Close the tunnel after each visit. Disable the schedule to stop.
The migration connection reads inventory in a read-only transaction. Only the normal queue
executor can apply a selection. No credentials belong in the scheduler.

Through normal owner review and registration, opt in a fresh receipt by starting its
approved purpose with `auto-refill:`. Register its native offers first. Keep a spare window
of distinct, approved scenarios ready. A scope already applied, disabled, partially issued,
held or already selected cannot serve as a fresh window. Never relabel old approvals.
If no reserve is available, prepare another receipt before the active supply drains.
A paused pool, missing funding or a published rate outside 1.00× to 2.00× stops replenishment.
On an ambiguous result inspect the priority audit before retrying.

Target 144 minutes at the last 30 minutes of observed starts, with one configured wave
as a floor. The count estimates unissued first-priority draws matching a current pack and
model hint. It cannot guarantee a miner, privacy clearance or funding for each draw.
If supply meets target but no pool job started in 30 minutes and no lease remains,
the operator reports `stalled` without applying a receipt. Compare selected pack IDs
against the worker's active sandbox revisions before preparing replacement work.
The native claim still enforces all three. For more than eight selected programs on Linux,
workers skip locally busy previews and scan up to 32 offers for eight probes. Locks end
before the claim or when the preview exits. Separate hosts still rely on native leases.
