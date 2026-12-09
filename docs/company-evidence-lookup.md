# Company evidence lookup: a miner-funded task with no model

December 9, 2026 · Design for review. Nothing here is built or enabled.

## Why

Poet-26B's [ICP-fit replay](https://github.com/leadpoet/Poet-26B/blob/main/docs/icp-fit-route-benchmark.md)
needs the same public evidence for about 200 companies: firmographics, recent news, open roles and
tech stack. A [Deepline play](https://github.com/leadpoet/Poet-26B/pull/118) collects it for about
2.7 Deepline credits ($0.27) a company. Gavin asked for a subnet task, so that miners fund this
work as they fund sandbox and research work.

The existing `live_gtm_research` pool cannot run it as it stands:

| Gate | Today | Effect |
| --- | --- | --- |
| Signed consent | The research terms cover grounded sales research. New purposes need new consent (`lab_arena/collection_pool.py:154-160`) | Fixed lookups need their own signed text |
| Claim | The independent-payer claim joins the top OpenRouter key with the top Deepline key (`scripts/822-provider-scoped-research-funding.sql:199-222`) | A job with no model has no OpenRouter payer and is never claimed |
| Job row | `collection_jobs.openrouter_key_id`, `model` and `harness_commit` are NOT NULL (`scripts/720-*.sql:50-52`) | A Deepline-only job cannot be stored |
| Runner | `RemoteResearch` accepts only the champion or public-company agent, and fails with no generator decision (`lab_arena/collection_research.py:473-480`, `:590`) | No model means no decision |
| Cases and grant | Each case replays a past Arena run with its ICP, catalog and scorer (`collection_research.py:732-826`). `ResearchGrant` needs a `research-*` ID, a model, an ICP hash and hosts, and a process holds one grant (`collection_research_capture.py:100-125`, `:169-177`) | A list of domains fits neither |
| Tools | The gateway decision the vault relies on allows only three passive tools (`collection_vault.py:264-272`, `collection_research_capture.py:29`) | All four lookups are refused before the vault |

The vault itself accepts any Deepline tool (`lead_order_vault/vault.py:22`), so no vault release is
needed.

## Recommended shape: a source profile inside `live_gtm_research`

Script 827 added a public-scrape profile with its own signed text inside `live_gtm_research`,
leaving grants miners had already signed untouched (`collection_pool.py:183-187`,
`docs/locked-collection.md:238`). This design adds a second profile, `public-company-evidence-v1`, in
the same way. Compared with a new scope, it reuses every `'live_gtm_research'` literal in key room,
approval, reservation, ranked keys and miner statements. A new scope would need to patch each one
(`822:156`, `:247`, `:260`, script 827, `798:304`).

## What a job is

One job is one company and a fixed plan of four Deepline operations. The payloads match the
prebuilt plays the Poet play calls:

| Step | Operation | Payload |
| --- | --- | --- |
| info | `peopledatalabs_enrich_company` | `{"domain": D, "titlecase": true}` |
| news | `predictleads_company_news_events` | `{"company_id_or_domain": D, "limit": 100}` |
| jobs | `predictleads_company_job_openings` | `{"company_id_or_domain": D, "active_only": true, "page": 1, "limit": 100}` |
| tech | `predictleads_company_technology_detections` | `{"company_id_or_domain": D, "page": 1, "limit": 100}` |

- **Input:** a public company domain only. No ICP, person, contact or customer field. Scenario IDs
  are `evidence-<16 hex>`, derived from the domain and the plan hash.
- **No model.** The runner never chooses a tool or edits a payload.
- **One grant for a block.** A new grant schema, `collection.company-evidence-grant.v1`, covers the
  whole block: one slot for each domain, with its four exact request hashes. 200 domains are 800
  hashes, under the 1,000 limit (`collection_research_capture.py:150`). The broker refuses any request
  not in the grant.
- **Price:** a Dec 9 run billed 1 credit for a found company and a flat 0.56 for each PredictLeads
  call at any limit: 2.68 credits ($0.268). At 1.30x a job targets about $0.35. 200 companies come to
  about $54 of miner spend and $70 of reward value.

## Who pays and how it is verified

Miners fund the calls and do no work. The gateway runs the plan through the vault with the miner's
sealed Deepline key. The miner cannot change a request or a response. The response comes over TLS
from Deepline to the vault, and the vault signs a receipt for each paid call.

- **Accepted:** all four calls have a signed `outcome='response'` receipt with a distinct Deepline
  request ID and a settled cost (`798:285-299`). A provider "no result" counts as a response. A
  provider error (`tool_error`, `provider_costs.py:212-221`) does not, so an outage is never paid as
  "found nothing". The build must test that a People Data Labs miss still carries a request ID.
- **Incomplete:** a call's cost is uncertain, a receipt is missing, a call returned a provider error,
  or the lease expired. The job is `failed` with `quality.training_status='incomplete'`
  (`collection_research_pool.py:203-207`). An uncertain cost keeps its hold and is never rewarded
  (`collection_broker.py:607`). Interrupted-call reimbursement covers only `sales_sandbox`
  (script 866), so it stays unpaid.
- **Failed:** a refused key (401/402), an unpriced operation or a request outside the grant. A job is
  never retried automatically. The operator queues it again under a new assignment.
- **Reward:** `ceil(settled x rate_bps / 10000)` on accepted jobs, as today
  (`collection_pool.py:88-91`). The claim sets the job's registration to the Deepline payer, so the
  payee function's single-payer path returns the full target to that hotkey (`822:291-292`). That path
  skips the cross-provider receipt check, so the accept step must reconcile every receipt itself. The
  existing invariants stay: no target when cost exceeds the reservation or a provider ID repeats, and
  an assignment is immutable once leased (`758:72-79`, `:238-242`).
- **Late refunds:** a delayed exact readback of each Deepline request before epoch acceptance catches
  a call Deepline credited back after settlement.

## Cheap credits must not become profit

Reward is Deepline-reported credits at a fixed $0.10 (`provider_costs.py:16`, `:194`), not what the
miner paid. With no work to do, any discount above 23% (1 − 1/1.3), or free trial credits, would be
pure profit, and Sybil workspaces would multiply it. Lead orders refuse a policy unless the minimum
charge exceeds the premium plus the largest provider discount (`AGENTS.md`). This design needs the
same protection:

- **Payer price proof.** Each Deepline payer proves its per-credit price before claiming, as the
  public-scrape profile's verified payer tariff does (script 827:33-40, `collection_broker.py:1146-1159`).
  Reward follows the proven price, not the list price.
- **Rate against the largest discount.** The published rate must leave no margin at Deepline's largest
  known discount. Before launch, confirm Deepline's trial-credit, promo and volume discount policy.
- **A cap per coldkey** on accepted evidence jobs per epoch.
- **Own provider keys.** A workspace that brings its own People Data Labs or PredictLeads key bills 0
  credits and earns nothing. That is safe, but its data flows under the miner's own provider contract,
  so the terms must refuse it.

## Emission headroom

Research jobs count toward epoch liability (`822:213`). When targets exceed emissions, every miner's
pay scales down pro rata (`collection_pool.py:18-19`, `docs/arena_normal_validator_weights.md:678-679`).
Evidence jobs would dilute sandbox and research miners. Like lead orders, they draw only on the
unallocated burn share under their own cap, enforced in the claim and not only as a rollout limit.

## Changes, by layer

| Layer | Change | Where |
| --- | --- | --- |
| Profile and terms | `public-company-evidence-v1`, a Deepline-only signed text. It names the purpose (fixed company lookups for model evaluation), the four operations, public domains as the only input, delivery of raw results to Leadpoet, payer price proof, and no use of the miner's own provider keys. It states that the miner's Deepline workspace keeps request history | `lab_arena/collection_pool.py`, `collection_intake.terms()`, `standing_terms_for_scope` |
| Database | A patch migration in the `research_pool_patch` pattern (`798:10-37`): `openrouter_key_id` and `model` nullable for this profile only, with a check that keeps them required elsewhere. A Deepline-only claim branch that does not check OpenRouter room on reservation (`798:271`, `822:265`). Price approval without the OpenRouter join (`798:331`), scenario regex `evidence-*`. Payee and accept steps with full receipt reconciliation. Burn-share cap and per-coldkey cap in the claim | New `scripts/9xx-company-evidence-lookup.sql` |
| Vault gate | Allow exactly the four operations when the job's profile is `public-company-evidence-v1` and the request hash is in the grant | `lab_arena/collection_vault.py:264-272` |
| Grant | `collection.company-evidence-grant.v1`: approvals (delegated funding, source reuse, personal data; no zero-retention claim), payer selection, and one slot for each domain with its request hashes | `lab_arena/collection_research_capture.py` |
| Catalog and prices | One frozen catalog snapshot with the four tools under the company-only policy, hash pinned in the grant. Reservation uses the catalog price first (`provider_costs.py:736-744`). Each tool's price is pinned to the verified payer tariff. An unpriced call stays refused (`collection_broker.py:1160-1163`) | `deepline_catalog.py`, `provider_costs.py`, `operations.py` tool maps |
| Packs | `collection.evidence-lookup-pool.v1`: scenario, domain, plan hash, catalog hash, grant slot, expiry. The compiler takes a JSON list of public domains and refuses anything else | New `scripts/prepare_evidence_lookup_packs.py`, validator branch in `collection_research_pool.py` |
| Runner | `EvidenceLookupRunner` runs the four calls through `broker.deepline` and journals each request, response and receipt. It replaces `RemoteResearch` only for this profile | New `lab_arena/collection_evidence_lookup.py`, dispatch in `run_locked_collection.py` |
| Finish | `training_status` stays `accepted` or `code_rejected` (database constraint, script 785:18). A complete plan is `accepted`. The native checks for this profile are `complete_plan`, `receipts`, `privacy` and `catalog_match` | `collection_research_pool.py` |
| Capture and export | The research journal unchanged: every request, response and receipt as a readback-verified S3 event, sealed on finish or interruption. The export holds raw responses, receipts and costs in Poet's `poet-evidence-pack-v1` shape, so Poet's builder reads it unchanged. Responses stay in private lab storage | Exporter branch in `collection_research_pool.py` |
| CLI | `collection-terms` and `collection-register --task-scope live_gtm_research --source-profile public-company-evidence-v1 --fund-provider deepline` | `collection_cli.py` |
| Operations | An alert for an unreconciled bill or a late refund. Rollback: remove the grant and close the profile | Monitoring config, runbook |

Nothing changes for `sales_sandbox`, existing `live_gtm_research` grants, lead orders, Arena rounds,
scores or the validator's weight code. The weights pipeline ignores the scope a job came from
(`docs/arena_normal_validator_weights.md:665-680`).

## Data and rights

- **Inputs:** public company domains only. A partner's or customer's account list is not an input
  until that owner approves it.
- **The domain list is visible to miners.** It sits in each funder's Deepline request history. For
  Poet this reveals the benchmark's company set, so the companies must be treated as public and the
  benchmark's labels as the secret.
- **Outputs are not scrubbed.** The catalog's person-field rule checks payloads and schemas
  (`deepline_catalog.py:684`), not responses. Job and news bodies can carry names and emails. Raw
  responses stay in private lab storage, which includes Poet's private store, and never enter Git.
- **No-retention cannot be promised.** The miner's Deepline workspace keeps its history, as the
  public-scrape terms already say (`collection_pool.py:156-157`).
- 🔹 **Deepline's terms are the open question.** The output comes from the miner's Deepline account.
  Deepline licenses output for internal use, without sublicensing (`Poet-26B docs/legal-reads.md`).
  Delivery to Leadpoet may count as a transfer. Gavin accepted Leadpoet's own Deepline position on
  Nov 22 (signed LOI), and on Nov 19 allowed provider calls on miners' keys for lead orders. Neither
  covers this case directly.

## Funding reality

The repository records no funded Deepline research call yet (commit `fa3d3522`, Dec 8). This
profile earns nothing until a miner signs its terms and funds a Deepline key. Being Deepline-only
helps: a miner needs no OpenRouter key, and a $20 grant covers about 70 companies.

## Simpler alternative

Pay about $54 from Leadpoet's prepaid Deepline balance with the Poet play as it is. Leadpoet's own
Deepline position is accepted, so the rights question goes away. It costs less than the $70 of
emissions, needs no build, and can run today. The subnet route pays off only as a reusable lane for
repeated evidence collection.

## Rollout

1. **Approve this design** and the decisions below.
2. **Confirm Deepline's discount and trial policy**, and its answer on miner-key output if Gavin wants
   one.
3. **Build behind a flag** with no grant installed. Tests cover:
   - the Deepline-only claim and the nullable job columns;
   - payer price proof and the per-coldkey and burn-share caps;
   - grant hash refusal, a PDL miss with a request ID, and provider error versus no result;
   - uncertain cost, late refunds, receipt reconciliation, and export to Poet's pack schema.
4. **Shadow on five public domains** with Leadpoet's key and what-if rewards only: about $1.35 of
   Leadpoet's Deepline credit.
5. **Canary:** one miner grant and 10 public domains. Stop on any unreconciled bill, wrong route,
   missing receipt, unexpected person data in a payload, or a request outside the grant. Inspect
   every journal.
6. **The 200-company block** under its own grant and caps, then Poet's builder.

## Decisions for Gavin

1. Build the subnet lane at all, or take the simpler alternative for this block.
2. A source profile inside `live_gtm_research` (recommended) or a new scope.
3. Whether miner-funded Deepline output may come to Leadpoet under Deepline's terms, or needs
   Deepline's written OK first.
4. Public domains only as inputs, and the benchmark's company set treated as public.
5. A published rate set against Deepline's largest discount, plus caps per coldkey and on burn share.
6. About $1.35 of Leadpoet's Deepline credit for the shadow step.

## Known limits

- PredictLeads lists only roles open today, so older decision dates miss roles that have since closed.
  Poet's builder drops items dated after each decision date and marks that limit.
- A job proves Deepline answered, not that the answer is right. Accuracy belongs to the benchmark's
  reviewers.
- Size, estimated: four to seven days of build and test across SQL, broker, vault gate, grant, runner
  and exporter, plus review and a deploy.
