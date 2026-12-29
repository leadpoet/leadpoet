# Agent Instructions

This file routes agents to the rules of the Subnet 71 (SN71) repository. `CLAUDE.md` is a byte-identical copy. A rule a machine can check belongs in a test or lint, not here. Prose is only for taste, non-obvious traps and boundaries outside the repo.

## Delivery

- Pranav authorizes routine OpenCrawl posts on his tasks. Other sends need approved text and recipient. Report reviews to the user; never start a Slack, Discord or email posting workflow from a review.
- Make the smallest durable change. New production dependencies need approval. Preserve user data, unrelated files and requested functionality unless removal is authorized.
- The owning task tests, pushes, merges and, where it applies, deploys and verifies live. Use the canonical controllers and shared release locks: `gw_restart.sh` on the gateway host for the gateway, `scripts/restart_arena_pair.py` with `--deployment-lock` for the Arena pair. Wait for a held lock, then check what is already live.
- Branch from the latest `origin/main` or continue the PR's branch. Never force-push or rewrite shared history. Report overlapping work to the task that owns it.
- Never track plans, audits, handoffs, dated reports or per-PR summaries. The PR description and GitHub issues are the record; git history is the archive. `tests/test_agent_docs_policy.py` blocks plan and archive folders, dated and unlinked docs, and caps this file.
- A collection choice made to test the model (teacher, grade floor, refill rule, dose) needs a [Poet-26B card](https://github.com/leadpoet/Poet-26B/blob/main/docs/experiment-method-2026-12-10.md#what-needs-a-card) first; name it in the PR.

## Verification

- Reproduce a bug with a failing regression test, then run the focused tests. Never weaken existing security, migration, billing, audit or release checks. CI (`.github/workflows/deploy-checks.yml`) adds `compileall`, `git diff --check`, file parity and the full suite.
- Round-trip changed Pydantic models through JSON. Scoring code never turns an exception into a silent score such as 0, None or -1.
- A deterministic fact, such as a file hash or a finalized payout, needs one independent reproducible check against authoritative evidence. Agreement with people needs genuine independent blind human ratings ([collection judging](docs/judge-output-spec.md)).
- Keep secrets out of source and diagnostics (`tests/test_repo_boundaries.py` scans tracked files). Use OnePatch only on request. Start monitors or schedules only when requested. Recursive searches of drive roots, user profiles, `.codex` or `AppData` need explicit scope.
- Paid validation runs on Leadpoet's keys under a stated cap that counts failed and pending calls; never on miner keys. Never induce failures in live miner jobs.
- Traps: two branches can claim the same migration number (`tests/lab_arena/test_lab_arena_migration_sql.py::test_arena_migrations_are_uniquely_numbered`); renumber yours. Miners sign `docs/tool-market-terms.md` and `docs/gamma-lead-orders-miner-terms.md` by hash, so any byte change is a new terms version (`tests/tool_market/tool_market_units_test.py::test_the_published_terms_hash_is_the_terms_file`).

## Arena

Preserve frozen sources, ICPs, scorers, policies, accepted judgments, provider costs, provenance, results, rewards and weights. Verify a baseline's source against its intended finalized prior champion before execution or publication. Resolve pending corrections before freezing its successor. Record incomplete work and provider failures distinctly from negative results. Keep original evidence, hashes, source, lease and receipt links, privacy, coverage rules and gaps. Apply separate checks for training eligibility, quality and permissions. Never fabricate historical evidence or pay to replay work solely to recreate proof. Weights reach the chain only through `lab_arena/weight_signer.py`.

Capture all experimental, collection, research, gateway and node traffic losslessly before post-hoc validation, privacy, length or scoring filters can reject or raise. Never gate capture behind opt-in flags on live or pilot lanes, overwrite a prior attempt in place, or drop failed, interrupted, HTTP 429, timed-out, length-stopped, pre-repair, escalated or code-rejected attempts; preserve full reasoning traces, tool payloads, provider usage/cost, deterministic interruption recovery pointers (`saved/`) and raw human reviews/edits in approved private/object storage alongside accepted runs, and keep training-eligibility filtering separate from raw capture and archival.

| Surface | Docs |
| --- | --- |
| Scoring | [Integrity and costs](docs/arena-score-integrity.md), [company quality](docs/arena-company-quality.md), [score scale](docs/arena_score_scale.md) |
| Training | [Capture](docs/arena_training_data.md), [curation](docs/arena-training-curation.md), [full thinking](docs/arena-full-thinking-policy.md), [decision logs](docs/arena-decision-logging.md) |
| Releases | [Arena runbook](lab_arena/RUNBOOK.md), [gateway](docs/gateway_git_deployment_runbook.md), [paired restart](docs/arena_paired_restart.md), [attested builds](docs/attested-release-isolation.md) |
| Weights | [Verification checklist](docs/v2_deployment_verification_checklist.md), [normal validator](docs/arena_normal_validator_weights.md) |
| Authority | [Production access](docs/production-access.md), [key boundaries](docs/arena-iam-key-boundaries.md), [recovery](docs/arena-disaster-recovery.md), [migrations](docs/arena-rds-migrations.md), [SSH hardening](docs/arena-ssh-hardening.md) |
| Collection | [Locked collection](docs/locked-collection.md), [tool market](docs/gamma-tool-market.md), [lead-order vault](docs/gamma-lead-order-vault.md) |

## Gamma lead orders

The owner boundaries are in [docs/gamma-lead-orders.md](docs/gamma-lead-orders.md) under "Boundaries"; `tests/lead_orders/` enforces the rest. `live` needs an owner-approved change to that section naming the release. Setting the mode to `off` is the rollback.
