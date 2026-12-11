# Sentry host observability (opt-in and non-authoritative)

Sentry is diagnostic only. Missing configuration, a missing SDK, collector
latency/outage, scrubber failure, or any SDK exception must not change startup,
restart, scoring, attestation, weight submission, finalization, or cleanup.
Export fails closed by dropping an event that cannot be scrubbed; application
behavior fails open by preserving the original result or exception.

Coverage, options, scrubbing, grouping and the CI boundary checks are owned by
`leadpoet_observability/sentry_bootstrap.py`,
`leadpoet_observability/sentry_scrubbing.py`,
`leadpoet_observability/sentry_operations.py`,
`tests/test_sentry_boundary_guard.py`, `tests/test_sentry_scrubbing.py` and
`tests/test_sentry_operations.py`.

## Restart and weight diagnostics

A failed restart requires timeout evidence for the
`restart.stage_deadline_exceeded` label. A long gap between ledger records can
include work from several stages. It preserves duration evidence but does not
prove a timeout; an otherwise unknown failure remains `restart.terminal_failure`.
A Sentry event, HTTP response, signed commitment, or restart-ready marker does
not prove a finalized chain reveal.

## Enabling on the normal validator

The normal Arena validator restart does not hydrate the legacy validator
Secrets Manager environment. Enabling its existing opt-in gate requires
`LEADPOET_SENTRY_ENABLED` and `LEADPOET_SENTRY_DSN` from the existing protected
Sentry source in its Arena operator environment before a separately authorized
canonical release. `LEADPOET_SENTRY_ENVIRONMENT` is optional; do not copy a
stale `LEADPOET_SENTRY_RELEASE`, since Arena derives its loaded source identity.
No new secret is required. Public validators with the gate unset stay inert.

## Read-only Codex API access

`LEADPOET_SENTRY_API_TOKEN` is an operator-only read credential stored in both
`leadpoet/prod/gateway/env` and `leadpoet/prod/validator/env`. It is separate
from the ingestion DSN. Restart hydration removes it from cached environment
files and runtime exports, so it does not enter gateway, validator,
worker, container, enclave, attestation, or weight paths.

The standard-library helper retrieves only the API token, DSN, and optional
project identifiers over read-only SSH; the token remains in process memory.
It sends a bounded Bearer-authenticated request to the Sentry API and emits an
allowlisted, re-scrubbed response. It never prints or persists the token and
does not support raw event bodies or a raw-token output mode. Run it from the
repository root:

```bash
# Securely read and validate the gateway copy without displaying it.
python3 scripts/query_sentry_api.py auth-check --secret-source gateway

# Bounded, redacted recent incident views.
python3 scripts/query_sentry_api.py issues --secret-source gateway \
  --stats-period 24h --limit 25
python3 scripts/query_sentry_api.py events --secret-source gateway \
  --stats-period 24h --limit 25

# Read-only fallback when the gateway host or secret is unavailable.
python3 scripts/query_sentry_api.py issues --secret-source validator \
  --stats-period 24h --limit 25
```

`--query` applies only to `issues`. Event listings use `--stats-period` and
`--limit`; inspect each event's `date_created` for the deployment window.
The helper rejects `--query` for other commands instead of silently ignoring it.

Codex may use this workflow for deployment checks, restart monitoring,
debugging, and post-deploy validation. Sentry results must be correlated with
gateway/validator logs and durable or on-chain evidence. They are observability
only and cannot replace exact-commit, attestation, PCR0, canonical-bundle,
finalization, `LastUpdate`, or vector-readback checks.

Never display the token through `aws`, `ssh`, `env`, `printenv`, `set -x`, an
inline command argument, verbose HTTP output, chat, logs, commits, or tests.

An operator configures or rotates both secret copies with one hidden prompt:

```bash
python3 scripts/configure_sentry_api_token.py --aws-profile leadpoet-lab
```

The utility preserves each document's existing format, creates a new immutable
Secrets Manager version through the named temporary local operator profile, verifies
that exact version is `AWSCURRENT`, retains the prior version for rollback, and
performs a constant-time readback comparison. It never places the token in a
command argument, SSH connection or local file. Both documents receive read-only
preflight checks before the first possible write. `--check` performs only those
checks. `--timeout-seconds` bounds each SDK connection/read timeout to 5–45
seconds. An error after a partial apply reports the completed target count;
inspect version stages before retrying. EC2/container credential providers are
rejected; the explicit existing recovery profile remains available when needed.
No gateway or validator restart is required
for `query_sentry_api.py`, because that helper reads Secrets Manager directly.
