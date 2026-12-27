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

**View my submissions** shows the unused portion of each signed cap. Pending reservations can reduce it. Check your provider separately for the actual account balance. The menu also lists up to three recent reward epochs for your hotkey. Estimates can change before signature. A target becomes a confirmed payment only when the receipt reports the ALPHA amount, which can be zero for very small allocations.

This example lets the sandbox spend up to $5 across experiments. Spending authority does not refill at midnight. Calls already sent and pending provider bills count against available funds. Normal funders have priority 1 by default. Reserve funders choose `--priority 0`. For a given assignment the worker tries eligible normal keys first, then reserves. Within each group, one OpenRouter account pays until none of its keys qualifies for the next assignment. Then the next account starts (migration 1265). To choose it, the worker ranks grants by the lower of their uncommitted signed limit and verified OpenRouter funds. An account balance shared by several keys covers each concurrent lease only once. Key and shared budget caps can reduce this amount. Equal amounts use the earliest enrollment. A job must fit the signed limit and any known provider limit.

The gateway checks provider metadata during enrollment and when a live worker already has permission to use that key. Checks are free. They refresh after five minutes of use. A missing or older-than-15-minute reading gives a key no price advantage. Such keys can still receive work, in enrollment order, behind verified funds at their priority. The account that is paying keeps its place while a reading is old, so neither a pause in work nor an idle second key hands the queue to a smaller account. This lets old grants and top-ups establish a fresh reading. OpenRouter credit belongs to the account, so a fresh reading of an empty account also empties that account's keys with older readings. New work then goes to other funded grants instead of failing on each sibling key. Other uses of an account can change its balance between checks. Management keys remain admission-only. If OpenRouter explicitly reports that a funding key hit a budget limit, new sandbox assignments pause on that credential for up to five minutes. A later verified, billed generation on the same model and route can clear the pause early. Jobs already running keep their original approvals. If OpenRouter keeps rejecting the funding key itself (HTTP 401: at least three times, for over 24 hours since its last success, while other keys work), the key gets no new work for 7 days after its latest rejection (migration 901). It can then take one job again as a recheck. An accepted call restores it, and a new rejection stops it for another 7 days (migration 904). A fresh credit reading also restores it. To resume at once, replace the grant with a working key as described below.

**How payer order affects concentration.** Within a priority, one account pays every start until it cannot. Others wait, even if they add more money meanwhile. An account that keeps topping up keeps its place. It loses its turn if it cannot pay for a start: its money is reserved, its key was refused in the last hour, or its terms do not allow that job. It is used again when its turn comes back. `python -m scripts.collection_payer_shadow --days 7 --local-port PORT --ca-file CA` replays recent paid starts under this order and four alternatives. It reports who would have paid and how many starts would fail if the main account stopped. It is read only. Changing the order needs an owner decision.

The collection watch uses `collection_funding_concentration_v1` (migrations 1260 and 1267) to check whether one account is funding nearly all starts. It warns when there are at least 100 live starts in 24 hours, one billing account covers at least 90% of the starts with a known account, and no eligible backup has shown at least $25 of a miner’s provider credit in the last day. That threshold is close to the peak amount held by running work in the week to December 26.

The watch uses the latest observation per eligible backup account, even if several keys share it. It reports the largest recent balance and its age in whole minutes. If every observation is stale, it reports the newest one. Idle keys are never polled. A second funder can renew a grant to refresh the balance. This private report omits identities and changes neither payer order nor payment.

One registered hotkey and one funded key can support several runs at the same time, including runs in different experiments. Each running job holds its spending ceiling against that grant. If you have additional OpenRouter keys, run the same registration command with the same wallet and each distinct key. Each signed grant has its own limit and registration ID. The subnet pays verified targets to the same hotkey. Use the registration ID on your statement to revoke a specific grant.

**Increase a spending cap.** Choose **Increase spending cap for existing submission** in the menu, or run `leadpoet collection-increase --wallet-name miner --registration-id REGISTRATION_ID --increase-usd 50`. The amount is added to the grant's lifetime limit, so a miner's $3 grant becomes $53 and earlier charges still count. You sign the increase with your hotkey. Your keys are not sent again, and the grant keeps its terms, priority, jobs and revocation. One grant can authorize up to $10,000 of your provider spend. A grant signed at a fixed rate above the current multiplier, such as 1.50×, keeps its signed limit. To lower a limit, revoke the grant and sign a new one.

Grants with [optional OpenRouter model consent](provider-inference.md) also keep their signed limit, even at the current rate. A replacement needs fresh consent to retain that permission. Review the new total and model scope before signing.

**If confirmation is interrupted**, run `leadpoet collection-statement --mode live` with the same wallet, hotkey and gateway. Check the registration ID, limit and revocation status before signing again. The gateway applies the same signed increase only once. Running the command again signs a new request and can raise your limit a second time.


**Rewards.** A standing grant earns a dollar target of its reward multiplier times the settled, authorized provider costs for complete, verifiable work. New Sales Sandbox grants sign the published-rate agreement: each run earns the multiplier published when the run is authorized, currently 1.30×. Licensed live GTM research grants sign a fixed-rate text. At a published multiplier with no research text, research keeps publishing its 1.30× text. Each research payer earns its share of the verified charges on its own provider key. Each previously assigned run keeps its recorded rate, including running jobs and delayed settlement. Correct answers and mistakes both qualify. The worker checks the original provider receipts, task execution and trace. A verified Sales Sandbox route interruption can earn the same signed rate on eligible usage through [cooldown reimbursement](#cooldown-reimbursement). Leadpoet pays for private verification. If the epoch pool is insufficient, all targets scale proportionally. Network votes and token prices affect actual payouts.

**Changing standing terms.** The gateway publishes a new signed agreement in two steps. Migration 859 opens enrollment at 1.30×. Existing 1.50× grants can still receive work at 1.50× until migration 860 activates the new selection rule. After activation, only keys explicitly enrolled at 1.30× can fund a new job. Existing leases and their exact job rates survive both steps. Legacy grants remain readable and revocable. Each independent research payer must sign for its own provider and source profile, including the restricted public-company Deepline grant where applicable.

To switch an existing grant, use `leadpoet collection-terms` with its original scope and provider, then `leadpoet collection-topup --mode live --wallet-name YOUR_WALLET --replace-registration-id ORIGINAL_ID --spend-limit-usd NEW_LIMIT` with the same scope, provider and credential-protection options. Review the displayed terms digest. The replacement is a **new lifetime spending authorization**. Choose the amount you still intend to fund. An active lease must finish before the existing grant can be replaced. A separate funded key may enroll in advance. There is no daily cap reset or automatic signature. To fund more work under the same terms, [increase the spending cap](#enrollment) instead.

**Published reward multiplier.** Since migration 882, a change to the reward multiplier does not cancel an enrollment. The published-rate agreement (`sha256:c79aafad66562b580590687bc50b5b133e7c51f0083bc8148f824c1698b2ab50`) says each run earns the multiplier published when it is authorized, within 1.00× to 2.00×. A change applies only to runs authorized after it is published. Your enrollment, key, spending limit and priority stay in force, and you can still revoke or replace the grant at any time. `leadpoet collection-terms --mode live` shows the agreement and the current multiplier beside it. Leadpoet changes the multiplier in one place, `collection_pool_reward_rate_bps_v1()`, by migration.

**Job eligibility.** A valid grant can fund only jobs that accept its scope, key protection and rate. For example, ranked evaluations require a vault-protected OpenRouter key for `sales_sandbox` and an effective rate of 1.30×. This applies to both normal and reserve keys. A 1.50× grant cannot fund those jobs. Other eligible jobs still record the rate the miner signed.

Earlier fixed-rate grants retain their signed rate (1.30× or 1.50×). To move such a grant to the published-rate agreement, replace it once with the same hotkey, the same OpenRouter runtime and management keys and the limit you choose. Find the grant's registration ID and limit with `leadpoet collection-statement --mode live`. Then run:

```bash
OPENROUTER_API_KEY=... OPENROUTER_MANAGEMENT_KEY=... leadpoet collection-topup --mode live --wallet-name YOUR_WALLET --hotkey-name YOUR_HOTKEY --replace-registration-id ORIGINAL_ID --spend-limit-usd LIMIT --accept-terms sha256:c79aafad66562b580590687bc50b5b133e7c51f0083bc8148f824c1698b2ab50
```

The new grant can fund the next job. It starts with the limit you sign, less any provider bills from the old grant that are still unresolved. Every job the old grant already funded keeps its target, its bills and its payout. The key must still work: if OpenRouter rejects it, create a working key first. Later multiplier changes need no new signature.


For standing work, `accepted` on the job means verification completed and the job earned its target. Its training outcome can be `code_rejected` when the model gave a complete, verifiable wrong answer. When the model exhausts its steps or output allowance without a final answer, the new statement records `incomplete` and the reason. The miner still owes the actual provider charges. Older statements can show `code_rejected` on a rejected job; its original verification record identifies whether it finished. Compare targets and finalized payments for the **same job and quote epochs**. Payments for a wall-clock interval can settle work done earlier.

New governed model assignments check recent outcomes for the same OpenRouter funding key, model and provider route, including key renewals. Of the last eight terminal draws in one hour, at least three must have failed or been rejected with a confirmed positive charge and zero target. If the verified targets on priced draws fall below their original cost, a recent paid failure starts a five-minute pause. While the loss condition persists, only one new draw on that key and route can run at a time. Other eligible routes and keys can continue. A completed negative training example contributes its earned target. A tool payer’s target does not cover the model payer’s loss. An assignment waiting on the funding lock includes losses that finish before its admission check. The guard reduces repeated exposure; a single job can still spend up to its signed ceiling and earn zero.


**Prompt privacy.** Funding statements and usage receipts may be kept. The signed terms prohibit miners from keeping private prompts, model responses, reasoning or research traces. Use a dedicated workspace with input/output logging, discount data sharing and external trace destinations disabled. Enrollment refuses a workspace with a configured destination, including a disabled destination. An unreadable setting requires another enrollment check. Enrollment refusal alone creates no violation finding. See the [stored-prompt check](#stored-prompt-check) for evidence and penalties.

**Check or withdraw funding.**

```bash
leadpoet collection-statement --mode live --wallet-name miner
leadpoet collection-revoke --mode live --wallet-name miner --registration-id REGISTRATION_ID
```

The live statement shows all active grants, the latest 50 registrations, the latest 100 jobs and up to 100 quote epochs. Each registration appears once. A job's `confirmed_miner_cost_microusd` is its known provider bill. An unresolved reservation is a hold. Join an accepted job's `quote_epoch` to `weight_targets[].epoch` to follow its reward. The epoch's `quote_microusd` is the earned target before pool scaling, and `target_microusd` is the scaled USD target when the state is signed. Withheld and forfeited work has a separate `logging_reward` entry. An epoch that includes settled usage on a failed or rejected job (migration 907) also reports `settled_usage_cost_microusd` and `settled_usage_target_microusd`; that target is already in `quote_microusd`, as it is in the signed quote.

Each epoch includes `payment.status`. `awaiting_signature` means the target has yet to be signed. `pending_receipt` means the settlement watcher has yet to verify that quote epoch. `confirmed` gives the observed `paid_alpha_rao` as a decimal string (one billion units per ALPHA), with the distribution epoch, finalized block hash and event index. The optional `marked_microusd_at_signed_price` values that payment at the quote's signed exchange rates. It does not measure cash sale proceeds. `unavailable` means the receipt could not establish the lab-only payment, including when a single UID also earned marketplace emissions. A missing receipt does not establish a zero payment.

During archive lag, the watcher can verify a recent payout boundary on the official live node. The earlier quote and validator reveal may still need historical state. When the boundary has an unambiguous positive emission for the signed recipient, a `pending_receipt` statement can show `observed_gross_alpha_rao` and its finalized block and event. The amount remains outside confirmed collection earnings until the full payment proof succeeds. The watcher retries the outstanding epoch and preserves existing receipts.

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

## Operator boundaries and traps

Migration 810 parks future standing DeepSeek Flash draws on `particle-ai/us/flex`. Migration 947 adds Flash's successor route, `cohere/fp8`, which new standing packs pin because the original route drops optional nested arrays from tool arguments. Registered Particle packs stay claimable, and the park flag and a cooldown on either route park every Flash draw. Kimi K3.1 Pro's new standing packs pin `baseten/fp8` for the same reason; its claim has no route filter. The original slots retain their rank, model, budget and history. An unissued draw on this unavailable route no longer protects funding from healthy lower ranks. Unregistered higher packs still require a native preview. Existing leases can finish, and provider cooldowns expire normally.

To reopen this exact route, check the pinned revision, training permission, strict zero-retention listing and price, then verify a successful operator-funded probe with the expected tool response, exposed reasoning and original provider receipt. The database owner can then update `collection_worker_limit.park_flash_flex` to `false` in a transaction holding the existing `collection_claim:finney:71` advisory lock. Use `true` to park it again. A later provider cooldown also removes unissued Flash draws from the rank floor for its duration. Keep real cooldowns and all signed limits in force.

Each original funding key has private totals for settled provider charges and unresolved reservations. Its request and receipt transactions update these totals, including when a late invoice arrives. The signed-cap check can use them to prove that a draw fits. It replays the original ledger when the totals are unavailable or inconclusive. After a selective database restore, rebuild these totals from the original records with migration 831 before reopening funded claims.

### Recovering single-turn evaluations

The ICP and GTM workers save verified HTTP 200 exchanges privately before writing the receipt. If settlement, grading or publication fails, use `WorkflowJournal(objects, batch_id, job_id).read_decision_exchange(request_id, request_hash)` with the original reservation from `collection_calls`. It checks the write-once `saved/decision-exchange.json` pointer, the job and request identity, and the original UTF-8 request and response hashes. Compare the response hash, generation ID and reported cost with the ledger when a receipt exists. Only the ledger establishes payment. Only the final decision artifact can supply a grade. For an unverified or interrupted response use the failure reader below.

For a standing vault call, the private decision exchange or generator response (`saved/wire-<request_id>.json`) also preserves the original signed POST receipt in `vault_receipt` when available. The pointer identifies the immutable response object. Verify the signature against the original vault identity and check the job, request, and both byte hashes before using it as evidence. This record can survive a failed ledger write. It never authorizes a payment, a replay, or training use.

For a P-panel or ranked job that stopped before a final artifact was saved, start with the original reservation. Use `WorkflowJournal(objects, batch_id, job_id).read_campaign_exchange(request_id, request_sha256)` for the exact turn, such as `eval-0`. The private `saved/wire-eval-0.json` pointer leads to the bound request, reply, observed cost if known, and any vault receipt. The reader checks the request and reply hashes. Verify any signature against the original trusted identity separately. A checkpoint alone never authorizes payment, a grade or a retry.

For a failed campaign with an artifact hash, follow it to the private interruption record. Each priced turn in `exchanges` keeps its own `vault_receipt` when available. Successful campaign results and replay inputs omit the signature. A missing checkpoint or signature on older evidence remains unknown.

### Recovering interrupted model calls

The collection worker stores failures from OpenRouter model and judge calls in the private workflow journal before recording the billing result. Use `WorkflowJournal(objects, batch_id, job_id).read_interrupted_call(request_id, request_hash)` from the private worker environment. Take both arguments from the original reservation in `collection_calls`. Launch review IDs include the attempt UUID and colon. The reader checks the write-once `saved/interrupted-<sha256 of request ID>.json` pointer's target, the reservation and the hashes of any retained bytes. A failed receipt write does not prevent recovery. Keep these records private.

`complete: false` means this record alone cannot verify the turn. Before a price lookup, the worker saves the POST as `unverified_response` for a model or `awaiting_cost` for a judge. That original stays unchanged even when the lookup succeeds. A reply whose bill could not be parsed can also have an `unverified_response` record. Check the ledger for the final cost and the separate verified artifact for the outcome.

If the worker loses the vault's reply after dispatch, there may be no receipt, provider ID or response bytes. The reservation stays unresolved. Keep it separate from a proven pre-dispatch refusal. Never resend the POST to fill a gap.

The original request is in `request_b64` unless it echoed a credential. Interpret `body_b64` using `body_state`.

- `received` preserves a complete HTTP body, including an empty one. This covers failed HTTP responses and rejected 200 responses without a saved exchange.
- `partial` preserves bytes observed before a direct transport failure. Even valid JSON here is incomplete.
- `unavailable`, `credential_withheld`, `over_limit` and `synthetic` have no recoverable original body. The vault can return a signed transport failure without partial bytes or substitute a refusal for a key echo.

The response hash follows the worker ledger, including empty-body and overflow sentinels. The reader does not authenticate signatures or settle charges. Use the existing receipt checks for billing. Never use a failed attempt for replay, grading or training. A missing record cannot prove that a call was free.

When a judge response needs a separate price lookup, the interruption reader retains the original as `awaiting_cost` before that lookup. It stays available even if the price later resolves.

For a priced, verified judge response, use the same reservation with `read_judge_response(request_id, request_hash)`. The private `saved/judge-response-<sha256 of request ID>.json` pointer retains the original request and response in `request_b64` and `body_b64`, including length-stopped and malformed verdicts. Here `complete: true` refers to the HTTP response. The recorded cost is the broker's observation. Check the ledger for settlement and the accepted judgment for the grade. Keep these originals out of replay and training.

For interrupted licensed research, start at the private `saved/research-interruption.json` pointer. Check each event against its hash before use. A `gateway_frame` references the worker input before admission. Its `saved/research-frame-<event index>.json` pointer uses the five-digit event position because rejected inputs can lack or repeat an action number. The frame digest covers the canonical decoded frame before credential and privacy filtering. Check `redactions` before comparing saved fields. If privacy inspection fails, only the digest and `privacy_scan_failed` remain. A frame, an admitted request and a paid provider call are separate facts.

Use the `gateway_request` ID to check for a reservation. A local catalog lookup or a refused request may have none. For an HTTP 200 body, call `read_research_response(request_id, request_hash)` with the original reservation. The `saved/research-response-<sha256 of request ID>.json` pointer retains the original bytes and available vault receipt before price readback or settlement. A complete body is explicitly unverified. The immediate cost can be absent, and a mismatched model can still have returned a complete body. Check the signed receipt, assignment and ledger separately. For transport errors, HTTP errors or withheld bodies use `read_interrupted_call`. Neither reader authorizes payment, training, publication or a second POST.

The worker tries to save the interruption pointer even when the event index cannot be written. If the frame was saved but its event failed, the interruption contains its reference in `unindexed_frame`. If storage itself is unavailable, use the original reservation and any surviving private artifacts for reconciliation. Never fill a gap by repeating a paid request.

If publication of the normal pointer failed, inspect the same reservation with `journal.unindexed_calls().read_interrupted_call(request_id, request_hash)`. For a judge, research, decision or campaign reply, use the matching response or exchange reader on `journal.unindexed_calls()`. The worker attempts a separate write-once `saved/<kind>.unindexed.json` reference only after verifying the original bytes. If the interruption artifact already includes an `unindexed` map, pass that map to `unindexed_calls` instead. The reader checks the exact private object path, digest and reservation and marks its result `unindexed: true`.

Normal readers never use these references. A lost acknowledgment can leave both pointers in storage. This does not turn one call into two. The recovery copy cannot establish payment, a grade, replay or training permission. An unavailable store or a hard stop during publication can leave neither pointer. Keep the gap explicit and never resend the call.

### Private participation watch

The gateway’s `leadpoet-collection-export.timer` runs the same private archive reader independently of billing and validator checks. It resumes the existing publication cursor, verifies original evidence and atomically advances the export index. The participation watcher reads its last successful result and flags stale exports after ten minutes. The publisher shares the gateway release lock during each pass. Install both the export service/timer and the matching watch service from one reviewed checkout. To roll back, first stop and drain the export timer/service, then restore the inline watcher.

The cumulative private export index has a 512 MiB memory-safety limit, separate from the 128 MiB limit on individual private inputs. Its v1 JSON bytes, digest and atomic publication remain stable. The writer serializes offers in order, and retention compresses and checks pinned data in chunks. The existing watch signal fires when the largest retained index reaches 384 MiB. At that point review actual growth, free space, and worker and trainer memory before increasing capacity or partitioning the index. A rejected oversized publication leaves the previous index intact.

A failed run's interruption and quarantine pointers are write-once. Every writer uses an S3 If-None-Match put, the bucket is versioned under Object Lock and the collection role cannot delete. Each pass therefore reuses pointers the verified index already holds and rereads only absent or unreadable ones, such as a quarantine that a provider callback writes after the run failed.

Setup before the first proof still reads all history on every pass: the whole index, every offer manifest, one roster digest page per 32 offers, and each failed run's absent pointers. On December 18, 2026 (808,000 runs, 90,900 manifests, 19,550 absent pointers) it took about 79 s of the 217 s proof window. Each pass now hashes the shared prompt once instead of twice per manifest (8.5 s saved). Held split checks run on the shared readers (3.3 s saved). The dedicated exporter checks failed-run pointers in four spawned worker processes (`lab_arena/collection_pointer_reads.py`; 28.8 s became 8.6 s). Workers read the same keys with the same results. If a worker fails or cannot start, every read repeats in-process. At the pass deadline, workers skip their queued reads. A change to `scripts/collection_export_snapshots.py` or `lab_arena/collection_judge.py` makes the next pass reread every roster with its rows, which took about 45 s more at 808,000 runs. Setup CPU still grows linearly with runs and offers. Replays of the December 18 state cloned to 3.2 million runs needed 6.8 GB of memory. Roster digests cost the database about 9 ms per page plus 49 ms per 1,000 jobs on every pass. The 512 MiB index limit is reached near 1.9 million runs.

A group rebuild reuses a released row only when the previous archive was built from the same Git tree of the whole checkout. Groups gain members only every half day to two days, so nearly every rebuild re-verifies its released rows from S3. Do not narrow this key to a code fingerprint. The row builder's static import closure spans 273 files and changed in 10 of 13 watch-runner releases on December 9 to 11, 2026. On December 11 such a fingerprint would have spared 24 of 439,652 re-proofs. A function-level fingerprint cannot be proven complete, because the builder calls methods on objects passed to it and loads code by path. Follow-up reviews can reuse the exporter's local copy only when the exact object key and content hash match. They still check the live ledger and mutable pointers. Only the exporter fills and rotates the cache.

The hourly private case map and both scheduled training downloads use the same export snapshot. Before publishing a private report, the worker archives that exact index and verifies the stored bytes. An hourly reference can disappear before the three-hour cleanup window opens. If verification or report upload fails, the last local report and downloads remain available. The watch checks the hash of each distinct local index named by the downloads and reports missing, unreadable or changed sources without exposing their identifiers.

Each export pass writes a complete index of about 150 MB to `watch/exports/snapshots`. `leadpoet-collection-snapshot-retention.timer` keeps that directory bounded. One hour after each pass finishes, the next pass scans all private JSON files, including the object cache, with up to eight readers. It also reads the snapshot from the first member of each current training download. Before each deletion batch it waits for any training refresh to finish, then takes the export lock and rechecks changed files and both download headers while holding both locks. An unreadable header stops cleanup. Each student's last successful download keeps its source index until that download is replaced. It keeps the current index, every index that was current in the last three hours and every index whose digest appears in a private JSON file under the collection directory, such as selection proofs, training freezes and case maps. It removes the other indexes, then archives each pinned index once to the Arena bucket at `collection/export-snapshots/<digest>.json.gz`. Before removal begins, the worker records which pinned indexes still need a verified archive. It does the same for references found during the final check. Pending indexes stay on disk across interruptions and failed uploads even when a new report or download replaces the reference. After verification, ordinary retention rules apply on the next pass. The participation watch reports failed or interrupted backups separately from disk usage and keeps the warning until a completed retry succeeds. Install the service and timer from the same reviewed checkout, and stop and drain the timer with the other watch units during a checkout release. The watch alerts when the snapshot directory holds over 40 GB. Run `python -m scripts.collection_snapshot_retention --help` for the preview command.

To recover a missing index, append `--restore SHA256` to the preview command with the 64 lowercase hex digits from the original proof or download. The worker checks the size, gzip integrity and SHA-256 before making the file visible. An identical file stays in place. A conflict stops recovery and preserves both copies. Restore leaves the current export pointer unchanged and never runs cleanup. The index lists the trajectory archives. It does not contain their contents.

Read `~/.local/share/leadpoet/collection/watch/status.json` on the gateway for current counts and block details. Read `journalctl -u leadpoet-collection-watch.service` for transitions, including an arm held while the worker reported success. The operator Mac runs `scripts/collection_watch_desktop.py` through launchd. Use `StartCalendarInterval` at minutes 0, 10, 20, 30, 40 and 50 so a missed check runs on wake. While disconnected, the private snapshot retains the last gateway observation and records the attempt time and a redacted failure reason. It sends changed states and stale or unavailable gateway reads to Notification Center and saves the latest private snapshot under `~/Library/Application Support/Leadpoet/collection-watch/latest.json`. For a first billed run, inspect its receipt and immutable artifact. For a review threshold, build the private review bundle. For a weight difference, follow the [validator verification checklist](arena_normal_validator_weights.md).

The private watch compares the last two complete UTC days of signed collection
targets. A day closes when the next day's first signed state appears. The
watch flags a drop of at least half and reports missing or inconsistent
history separately. The date is the quote date. Job starts and the later
chain distribution can fall on other dates.

If a funded preview persists for 15 minutes with no starts in the last
30 minutes, inspect admission, the spending limit and the worker journal.
Preview slots are candidates. The `exhausted` stage means supply is below
one worker wave. A small window can still run. The watch reports zero
remaining supply separately from this stage and from existing jobs in flight.
An empty preview with no approved refill
needs a workload decision. Neither alert changes authorization or pay.

When a reserve, dispatch or capacity read fails, the watch marks the last
complete forecast stale. Without one it reports `unknown`. Gross inventory
can prove a shortage during an outage, but cannot clear one. A confirmed
start ends an idle alert. Missing observations never count toward a new
15-minute idle warning.

The private watch identifies the latest paid quote when verified aggregate ALPHA
falls below 95% of its reference amount. It compares integer RAO before USD
conversion. This warning does not change payment, eligibility or job admission.
An empty epoch retains the last paid quote. Shared supplier amounts and unsettled
reviews have no separate verified collection total. Check individual miner statements
for differences that offset each other in the aggregate. When primary, Rizzo and Yuma
match but the fill is short, run `python -m scripts.collection_validator_lag` to see
which validators submitted an older epoch's weights. Copying by external
validators is expected and accepted; a shortfall it explains is not a fault. See
[Copied weights](arena_normal_validator_weights.md#copied-weights).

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

### Exporting full synthetic trajectories

Run `python -m scripts.collection_batch export --help`. The record format is owned by `scripts/collection_batch.py`.

Registered research programs, variants, local student imports and follow-up scheduling are described in the [operator guide](registered-sales-programs.md).

**Reasoning-off training lane.** A frozen arm's `reasoning_effort` applies to every generator call of its jobs; `none` sends `{"enabled": false}`. New C4 correction teachers that can turn reasoning off use `none`; `collection_programs.arm_efforts` names them and the routes that keep `low`. A C3 Inkling 2 Mini window selects `none` with `--student-reasoning-effort none`. Evaluation and pass-rate arms keep reasoning on. An exporter reads each row's requested effort from `experiment.reasoning_effort` (the frozen arm, re-derivable from the job's `batch_id` and `slot`), its model from `model`, and its reported reasoning tokens from `tokens.reasoning_tokens` (per call in `collection_call_usage`). Comparison batches without an experiment arm send the broker default, effort `low`. Standing C1 base draws on those off-capable routes (DeepSeek V4 Pro also on its scheduler reference route) run in the same training lane without refreezing their manifests: `collection_programs.draw_reasoning` sends `none`, except a reasoning-on control of about one draw in ten that keeps the arm's `low`, chosen by `sha256("<batch_id>:<slot>")` (first 32 bits) mod 10 == 0. The job's `experiment` records the requested effort and `reasoning_control`; control rows are evaluation-only (`reasoning_on_control_draw`). Draws a window ran before the lane keep the frozen arm's record, which exports still accept. `python -m scripts.c1_reasoning_lane_report` reads the per-teacher acceptance gap between off and on draws on the same windows. Its separate `task_quality` result reports the native pass rate on cases with graded off and on draws for the same frozen teacher arm. Each matched case has equal weight. The original technical-acceptance flag is diagnostic. Use `task_quality[teacher].families` for the grade floor. A training export keeps only rows whose reasoning total is exactly `0` from a non-`anthropic/` model (`collection_training_eligibility.training_export_exclusion`). Other rows stay in the private archive, marked in their own `training_export_exclusion` field and the export index's `training_export_exclusions`. They remain correction sources and pass-rate evidence; `training_exclusion` keeps meaning a row is unusable for anything. The final freeze puts them, and restatements built on them, under `diagnostics/`.

The [Dec 13 teacher review](https://github.com/leadpoet/Poet-26B/blob/9492f18/docs/decisions.md#2026-12-13--c1-reasoning-off-a-20-thinking-off-pass-floor-replaces-condition-2) requires a native pass rate of at least 20% per teacher and sandbox. Count every graded off draw, including cases without an on control. In the Dec 12 07:20 to Dec 13 23:02 UTC window, Flash P7 passed 218 of 5,554, Nemotron P9 passed 213 of 6,139 and Nemotron P10 passed 274 of 4,009. New freezes put these C1 base draws under `diagnostics/` with reason `c1_grade_floor`. Keep their original trajectories and grades for review. Update `C1_EVALUATION_ONLY` when a new matched review changes the decision. A partial reporting window alone never changes it.

To qualify a sandbox or prioritize a cohort within already frozen packs, the database owner
can populate `collection_selected_slots` with exact `(batch_id, slot)` pairs. Replace
the set in one transaction while holding the existing collection claim advisory lock.
Both the preview and the paid claim apply the selection. Consumed slots stay in the
selection and cannot claim again. An empty table restores normal scheduling.

For an exact, owner-approved collection window, Gavin and Pranav can use their
existing LabOperator sign-ins after the [queue priority access setup](collection-queue-access.md).

**Withdrawing staged offers.** Experiment inputs are content-addressed and shared: one split file can back thousands of offers. Withdraw staged pool offers only with `python -m scripts.withdraw_staged_offers --paid PILOT/paid --exports WATCH/exports BATCH...`, which previews the move. Add `--apply --to NEW_DIR` to move the offers, then only the inputs that no remaining offer reaches. Any `sha256:` digest in a remaining offer, or in an input it reaches, keeps that input in place. The command refuses offers that already have exported work. Never move a staging receipt's input list by hand: on 2026-12-09 that removed four shared splits and stopped all collection for over an hour.

### Cooldown reimbursement

Settled usage on failed or rejected standing jobs is credited by `scripts/907-pay-settled-usage-on-unfinished-jobs.sql`. Migration 960 keeps eligible calls in the retry sweep even when their jobs finished more than seven days ago. The original cutover still applies. If signing or capacity delayed a credit, a later sweep checks it against an open epoch. Signed quotes stay unchanged.

### Replenish a restricted queue

Through normal owner review and registration, opt in a fresh receipt by starting its
approved purpose with `auto-refill:`. Register its native offers first. Keep a spare window
of distinct, approved scenarios ready. A scope already applied, disabled, partially issued,
held or already selected cannot serve as a fresh window. Never relabel old approvals.
Workers share one reserve check per minute. A successful addition that leaves supply
below target shortens the next check to ten seconds. Each check verifies approvals again.

In the watch status, `reserve.unissued` counts all unissued first-priority slots, including
held work. `dispatch.preview_batches` counts batches the worker can inspect after filtering
retired rosters. Zero means none and null means unrestricted discovery. For a known set
of evaluation batches, `dispatch.wave_slot_ceiling` is the maximum across their current
waves. Canary, budget, tariff and lease checks can leave fewer places available.
`collection_panel_settled` reports phase times only for accepted jobs. Broker time
includes the provider, vault and receipt. Use independent scoring records for throughput.

The refill target covers the largest of one funded wave, 144 minutes at the
last half hour's pace, or 30 minutes at the last five minutes' pace. The burst
term can raise the velocity estimate by at most 25%. When a full evaluation
wave returns empty, the scheduler halves simultaneous previews of the same
selection down to one per shard. A change in eligible work or a successful
job restores the normal width. Each caller keeps its eight-probe limit.

### Read the private capacity report

Match the `observed_at` fields in the watch directory's `status.json` and
`capacity.json`. The status carries totals. The second file contains details
by batch, model and route. A missing or stale report means unknown.

- `preview_slots` counts first-priority opportunities passing native hints and
  worker filtering. It is an upper bound before signing, price, canary and
  lease checks. `preview_minutes` uses the faster of the five- and thirty-minute
  rates. No observed starts means no time estimate. `preview_shortfall` is a
  warning only. The native refill independently rechecks its own supply.
- `possible_overlap` flags a matching model and scenario in another accepted
  evaluation batch. Check protocol, revision, reasoning mode and the signed
  sampling plan before interpreting a match. Never transfer grades or retire
  slots from this flag. `panel_routes` describes frozen alternatives only.
  Each must pass its own selection, canary, privacy, capability and price gates.
- Review `held_failures` before any recovery decision. Resolve missing receipts
  against the original dispatch and bill. Preserve ambiguous attempts and all
  holds. A healthy independent batch may still proceed.
- `hour` groups jobs finished in the last hour and currently outstanding work.
  From migration 1134, `rewarded_microusd` includes payable job shares,
  interruptions and settled usage credits for that group. A later bill can
  change the figure while a job remains in the window. Read the signed
  quote and settlement receipt for the actual epoch and payment.
  Billed provider charges, recorded job rewards, unresolved reservations and
  pending reward caps are separate views of subnet money in micro-USD. They
  overlap. Held failure totals span the full affected batch and can overlap
  the hour as well. Never sum these views into a spend figure.

### Count paired benchmark completions offline

Use `python -m scripts.collection_score_progress plan.json grades.jsonl --as-of 2026-12-16T01:00:00Z`
on a single frozen [subskill QA v0.3](https://github.com/leadpoet/Poet-26B/tree/a08447687574cf7ae04e42242fecd840019aefdb/harness/subskill-qa)
export. The plan contains an offset-aware `started_at`, a list of `models`,
and `families` mapping each subskill to its list of distinct family IDs. Each
trusted grader row contains `model`, `subskill`, `family`, `variant` (`a` or `b`),
`request_id`, `status` and an offset-aware `finished_at`. Supply the current
adjudicated snapshot, excluding raw answers. Conflicting attempts require
reconciliation. The reader cannot authenticate input or authorize a run.

A family completes on the later final grade and passes only on two passes.
Missing or unresolved responses remain in the denominator. Rates use the last
hour or the elapsed run if shorter. The slowest remaining cell determines the
projection, assuming concurrent work at recent rates. A stalled cell makes it
unknown. The live collection counters cannot substitute for this export.

### Ranked prospecting spend

The $420 authorization applies to Claude inference and is cumulative: the earlier $0.029448 and the first public-action canaries' $1.011080 both count toward it. Review both verified Claude submissions and their miner bills before any proposal for the 70 remaining jobs (originally $408.10). The original full roster ceiling plus the amounts already spent exceeds $420, so those jobs need a new reviewed proposal that fits the remaining dollars.

## Related

Study notes that still hold traps: [email RL evaluation](email-rl-evaluation.md), [sales sandbox training](sales-sandbox-training.md), [prospecting campaign](prospecting-campaign.md), [company evidence lookup](company-evidence-lookup.md).

### Billing recovery windows

Install migration 1091 before upgrading the existing collection watcher.
Keep the same service, timer, state path and original account. The hourly
scan has first use of the lookup budget. Additional checks target five minutes,
30 minutes, two hours and 24 hours after the job finishes. They share the
same deadline and call limit. The timer and backlog can shift these times.
The hourly scan also catches late receipts and calls predating the upgrade.

Inspect the watcher's collection_billing output. An unavailable fast window
requires checking the migration and database permissions. A nonzero
escalated_persistent_unresolved count requires checking original account
access and exact billing evidence. The watcher keeps checking. Preserve
unknown costs and outstanding reservations. A generation lookup returning
404 alone cannot prove zero cost. Roll back the watcher code if necessary,
retaining its cursor and the compatible hourly database function.

With migration 1094, inspect `original_http_status` for the inference POST
and `generation_lookup_http` for the later billing GET. A GET 404 means
the account lookup found no record. Even an aged POST 403, 404 or 429
stays unpriced until the original provider supplies an exact bill.
The old refusal RPC can no longer create a settlement. Apply 1094 before
updating the watcher, preserve the cursor and leave 1094 installed if
the watcher rolls back. Earlier settlements are immutable and excluded
from pending scans. Investigate conflicting original bills separately.

For a private error audit, use the same journal's
`read_provider_error(request_id, request_sha256, vault_identity)` with
the independently verified historical identity. It authenticates the POST
and reports whether usage and a charge were present. It cannot authorize
a settlement, another request or a release. Keep the journal on its host.

Migration 1095 applies the same billing hold to unpriced 403 and 429
receipts as to other unknown charges. A failed refusal cannot satisfy a
two-slot canary. A release hold applies to a batch and model. It does
not authorize switching payer or bypassing a shared study or funding
limit. The existing 24-hour rule can change eligibility for up to three
aged jobs per arm, never the reservation or amount owed. The cooldown,
single probe, failed probe and systemic billing stops still apply.

Migration 1096 moves unissued slots with an unsettled charge to the
review count in the queue readers. The capacity monitor identifies them
as needing receipt reconciliation. An unaffected arm keeps its own
release decision. Native refill and dispatch still use the existing
release hints, selection, grant and claim checks. A lower queue depth
alone does not demonstrate a worker start.
