# Arena training data

For independently trained parameters, see the [offline miner adapter screen](../tools/miner_training/README.md).

## Decision

There is enough retained material to curate a first narrow **evidence-to-company
qualification** experiment. There is not yet a verified historical corpus for
imitating a complete research agent. Do not train on the diagnostic trajectory
events as if they were full conversations. Do not interpret an accepted execution,
a positive aggregate score, or a billing receipt as an independently verified good
training example.

The first experiment should use a single compatible scorer policy and company-level
labels with retained evidence. Keep negative, skipped, outside-slice and unverified
cases distinct. Start with a manually checked pilot, then measure held-out quality
before expanding it.

Capture, export and dataset preparation are owned by `lab_arena/runner.py`,
`lab_arena/broker.py`, `lab_arena/training_observations.py`,
`lab_arena/lab_arena_checkpoint.py`, `lab_arena/training_dataset.py`,
`scripts/export_arena_training.py`, `scripts/prepare_arena_training_dataset.py`,
`scripts/prepare_arena_agent_dataset.py` and `scripts/report_arena_training.py`,
with their rules pinned by `tests/lab_arena/training_*` (for example
`tests/lab_arena/training_dataset_test.py` and
`tests/lab_arena/training_export_test.py`). Never treat the
existence of an export file as proof it is eligible for training.

## Capture storage

Capture uses the existing private object store, immutable objects, deterministic
gzip, size limits and a separate S3 client with bounded timeouts and no SDK retries.
The October 17 production readback confirmed all four bucket public-access blocks,
enabled versioning and default AES256 encryption. The host role could not read the
bucket policy-status API; no policy was changed.

For a new lease capability such as `training_observation_optional_failure_tag`:
deploy readers before producers when possible. Old producers need no capability,
and old readers remain supported when their leases omit it. A rollback to an old
reader must first drain leases that advertised the new tag.

## Historical reconstruction

Compute a missing baseline archive hash from the validated immutable frozen source object
and label that origin; do not pretend the hash was recorded at execution time.

Do not recreate missing prompts from today's source, rerun a provider search and
call it the original evidence, expand a truncated diagnostic excerpt, or guess a
judge join by timestamp. Such material can support analysis, not exact replay.
Provider billing APIs can confirm model, timing, token usage and charge but do not
restore the missing prompt text.

The retained September 13 Supabase archive manifest covers 20,270,597 rows in
15 retired relations. The main dump is 6,006,835,409 bytes. Its 14,743 attested
execution-result rows are infrastructure operations (allocation, source catalog,
model/weight authority and settlement), **not 14,743 agent research runs**. Receipt
constraints exclude request/response bodies. Encrypted artifact envelopes remain
opaque without the original protected decryption path. No full restore or key
export was performed, and this archive is not counted as recoverable training
examples. Retain it unchanged.

## Training-use authorization and remaining restrictions

Leadpoet confirmed operator authorization on **2026-11-07** to use eligible Arena
reasoning and execution trajectories for **continued pretraining (CPT)** and
**supervised fine-tuning (SFT)** of its foundational Sales LLM. This covers the
intended use of miner, baseline and internal verifier/judge records. This purpose
is no longer TBD. The shared `TRAINING_PERMISSION` metadata records `confirmed`
with scope `operator_authorization_only`; it does not clear third-party source
content or every record.

The following restrictions remain:

- **Provider and source rights:** review the actual model, serving provider,
  route, applicable terms at collection/use, and any separate agreement for each
  selected input, output, reasoning trace and derived label. Readable reasoning,
  an open-weight license, paid access, and the capture whitelist do not by
  themselves establish training rights. Exclude unresolved or prohibited
  material from the training corpus until its use is established as permitted.
- **Miner rights:** Leadpoet, Inc. owns Arena run data for every past and future
  run, as the [submission terms](miner-model-submissions.md#terms) state.
  Submitted source stays under its AGPL-3.0 license. `consent.public_rerun`
  records the public rerun grant; do not change historical consent receipts.
- **Customer and privacy boundaries:** Leadpoet-generated Arena ICPs do not
  establish permission for unrelated customer requests, CRM data, personal data,
  licensed sources or confidential material that may occur in a trajectory.
  Such data needs its applicable permission and lawful basis. Preserve private
  storage, access controls, credential redaction, suppression and deletion
  obligations. A record without redaction markers is not proof of these rights.
- **Quality and distribution:** label/action review and held-out checks remain
  required. Capture, curation acceptance and this authorization do not make a
  dataset training-ready. The readiness report still returns `training_ready:
  false`. This metadata grants no public dataset redistribution right and starts
  no paid training job.

The November 7 public-terms review found concrete reasons to retain these
boundaries. [OpenRouter §§5–6](https://openrouter.ai/terms/) defer to upstream
model terms. [NEAR AI §4.2](https://near.ai/terms-of-service) restricts competing
model development and certain output-based training without a separate agreement.
[Nebius Token Factory §4](https://docs.nebius.com/legal/token-factory) restricts
using outputs to develop competing services. These are review flags for the
actual account/route agreement, not a finding that all Sales LLM training is
prohibited. Historical proprietary outputs also need their applicable terms
checked. This review does not establish route-specific or customer-contract
clearance.

Qualification, agent-step, full-thinking, internal-call, readiness and curation
exports share the same scoped permission record. The qualification, agent-step
and full-thinking CLI summaries also report its scope and unresolved record-rights
status. Their candidates and preserved raw records
remain separate from a rights-cleared training corpus; these tools do not perform
automated legal clearance. Earlier manifests are immutable evidence: rebuild
datasets from retained sources and redo exact-version curation, rather than
editing old `unconfirmed` manifests or claims of consent.
