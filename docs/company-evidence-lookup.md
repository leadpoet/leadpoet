# Company evidence lookup: a miner-funded task with no model

December 9, 2026 · Built behind a closed gate. Nothing runs until an evidence grant is installed.

## Why

Poet-26B's ICP-fit replay needs the same public evidence for about 200 companies: firmographics,
recent news, open roles and tech stack. Gavin asked for this as a subnet task, so that miners fund
the Deepline calls and are repaid from emissions, instead of Leadpoet's own Deepline account paying.

## What a job is

One job is one public company domain and a fixed plan of four Deepline operations. No model runs.

| Step | Operation | Payload |
| --- | --- | --- |
| info | `peopledatalabs_enrich_company` | `{"domain": D, "titlecase": true}` |
| news | `predictleads_company_news_events` | `{"company_id_or_domain": D, "limit": 100}` |
| jobs | `predictleads_company_job_openings` | `{"company_id_or_domain": D, "active_only": true, "page": 1, "limit": 100}` |
| tech | `predictleads_company_technology_detections` | `{"company_id_or_domain": D, "page": 1, "limit": 100}` |

- Scenario IDs are `research-evidence-<16 hex>`, from `sha256(domain)`. The harness revision
  `EVIDENCE_LOOKUP_REV` comes from the plan hash.
- `scripts/prepare_evidence_lookup_packs.py` compiles a block of up to 250 public domains into one
  pack, one block grant (`collection.company-evidence-grant.v1`) and one index. The grant pins the
  exact request hash of every step for every domain. The compiler refuses IPs, localhost, URLs, emails,
  duplicates and a budget below the reserved plan cost.
- A Dec 9 run billed 1 credit for a found company and a flat 0.56 for each PredictLeads call:
  268,000 µUSD a company. At 1.30x a job targets about $0.35.

## How it fits the existing pool

The job runs inside `live_gtm_research` under the existing signed Deepline provider consent. That
consent already covers operator-run GTM research with tool use, a co-funder for the other provider,
and a target on verified provider costs. No new miner terms, profile or vault image are needed.

- **Claim, reservation, vault consume, bill and payees** were reused unchanged. A Postgres test drives
  them end to end. `collection_job_payees_v1` gives the whole target to the Deepline payer, because the
  generator cost is 0.
- **Migration 903** changes one predicate in `collection_verify_funding_v1`. Before it, that guard
  refused any accepted job without a paid OpenRouter call. Now it also accepts paid Deepline calls
  from the job's own Deepline key, only for a `pool-<64 hex>` batch with a `research-evidence-<16 hex>`
  scenario. Every keyed call still needs a signed vault receipt (798).
- **Vault gate** (`collection_vault.py`): under an evidence grant, a request is allowed only when its
  tool matches its step and its parameters hash is in the slot for the job's own scenario. The
  database consume refuses another scenario or batch. Ordinary research grants behave as before. The
  evidence module is imported only for an evidence grant.
- **Runner** (`collection_evidence_lookup.py`): runs the four calls in order through the broker and
  journals each one. A verified empty result or explicit provider miss inside HTTP 200 is `miss`.
  Pending, failed, malformed or conflicting replies stop the plan, even with a final bill.
  A non-200 reply, an uncertain cost, a budget refusal or a privacy refusal also stops it. The job is
  then incomplete and stays out of the export, but every settled call is still paid to its key owner
  (migration 907). A plan that settles at 0 closes as failed.
- **Privacy:** a populated `recruiter_data` field keeps the reply in private capture only.
  This includes a name without an email address. The exporter also checks older results.
- **Capture:** each raw Deepline reply, non-200 and refused replies included, is stored as a private
  artifact and linked under `saved/evidence-raw-<step>.json` before privacy checks and settlement.
  These links survive even if the research journal cannot be sealed.
- **Export:** the exporter rechecks each part against its approved request, private original,
  status, privacy checks and response hash. Accepted jobs export in Poet's `poet-evidence-pack-v1` shape, with parts
  `{status, error, result}` and costs, hashes and truncation flags under `provenance`.
- **Tools:** the two missing operations are registered with price hints of 1.0 and 0.56 credits.
  The frozen catalog price still comes first, and an unpriced call is still refused.

## Cost and fairness

- Leadpoet pays a fixed amount of emissions per accepted job, set by the block's grant. Miners cannot
  create jobs or choose domains. A miner with discounted Deepline credits earns more margin, but
  Leadpoet's cost per job stays the same. That is why this build drops the payer price proof the
  first draft proposed: that proof would have needed an attested vault release.
- Evidence jobs count toward epoch liability like research. A 200-company block is about $70 of
  targets. Keep blocks small until the shadow and canary results are in.

## Data and rights

- Inputs are public company domains only. A partner's or customer's account list needs that owner's OK.
- Each funder's Deepline history shows the domains, so the benchmark's company set is treated as public.
- Responses are not scrubbed. Raw replies stay in private lab storage and never enter Git.
- Deepline licenses output for internal use without sublicensing. On 2026-12-09 Gavin decided that
  miner-funded output may come to Leadpoet ("Yes, allowed"). That settles the licence question only:
  canary and live blocks still follow the rollout below and need their own spend OK, and inputs stay
  public company domains.

## Operating prerequisites

- An enrolled `live_gtm_research` OpenRouter payer. The claim still pairs one with the Deepline payer.
  It is charged nothing and earns nothing for these jobs.
- An enrolled Deepline payer. The repository records no funded Deepline research call yet.
- An installed evidence grant. No grant is installed by deploying this code.

## Rollout

1. Merge behind the closed gate and apply migration 903.
2. Shadow on five public domains with Leadpoet's key: about $1.35 of credit. This records real
   Deepline reply shapes as fixtures. The miss rules are untested against real replies until then.
3. Canary with one miner grant and 10 public domains. Stop on any unreconciled bill, missing receipt,
   request outside the grant, or unexpected person data in a payload.
4. Run the 200-company block, then Poet's `node/evidence_pack.py build`.

Rollback: remove the grant. Migration 903 only widens the guard for evidence scenarios, so leaving it
in place is safe.

## Known limits

- Reply shapes were checked on 2026-12-09 against 20 CLI calls on five domains and four calls made
  the gateway's way (raw intent). The end-to-end test uses those envelopes. Full replies stayed under
  the 2 MiB cap: the largest, Stripe's 100 open roles, was 845 KB.
- The shared privacy filter refuses any reply it would redact, and the job then stays out of the
  export (its settled calls are still paid). In the shadow run it fired on 1 of 20 replies: HubSpot's stock job text
  "let you in on a secret: there's…" reads as a `secret:` credential.
- PredictLeads lists only roles open today. Pages are capped at 100, and a full page is flagged
  `truncated`.
- A job proves Deepline answered, not that the answer is right.
