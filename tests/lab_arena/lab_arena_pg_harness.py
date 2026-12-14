"""Disposable PostgreSQL for Lab Arena tests.

Prefers the repository's Docker harness (``_database_with_migrations`` from
``tests/postgres_migration_harness.py``), which is what CI runs.
When ``LAB_ARENA_PG_LOCAL=1`` is set, or Docker is unavailable, a local
PostgreSQL server (``initdb``/``pg_ctl``) is used instead with the same
Supabase shim, so the migration is exercised identically. Both paths yield
``(psycopg2, dsn)`` exactly like the Docker harness.
"""

from __future__ import annotations

import os
import re
import shutil
import socket
import subprocess
import tempfile
from pathlib import Path

import pytest

from tests.postgres_migration_harness import SCRIPTS, _database_with_migrations

LAB_ARENA_MIGRATION = "179-lab-arena-v1.sql"
LAB_ARENA_DAILY_COMPETITION_MIGRATION = "180-lab-arena-daily-competition.sql"
LAB_ARENA_SOURCE_SUBMISSIONS_MIGRATION = "181-lab-arena-source-submissions.sql"
LAB_ARENA_SOURCE_EXECUTION_MIGRATION = "182-lab-arena-source-execution.sql"
LAB_ARENA_MINER_REWARD_MIGRATION = "183-lab-arena-miner-reward-basis.sql"
LAB_ARENA_SCORING_ISOLATION_MIGRATION = "184-lab-arena-scoring-failure-isolation.sql"
LAB_ARENA_MINER_CREDENTIALS_MIGRATION = "185-lab-arena-miner-credentials.sql"
LAB_ARENA_PROMOTION_THRESHOLD_MIGRATION = "187-lab-arena-promotion-threshold.sql"
LAB_ARENA_BASELINE_PROMOTION_MIGRATION = "188-lab-arena-baseline-promotion.sql"
LAB_ARENA_NETWORK_SCOPE_MIGRATION = "189-lab-arena-round-network-scope.sql"
LAB_ARENA_RESTART_CLAIM_DRAIN_MIGRATION = "190-lab-arena-restart-claim-drain.sql"
LAB_ARENA_UPLOAD_RECOVERY_MIGRATION = "193-lab-arena-upload-recovery.sql"
LAB_ARENA_OPEN_SCORER_REFRESH_MIGRATION = "194-lab-arena-open-scorer-refresh.sql"
LAB_ARENA_REWARD_CHAIN_SCOPE_MIGRATION = "197-lab-arena-reward-chain-scope.sql"
LAB_ARENA_SOURCE_DISCLOSURE_MIGRATION = "199-lab-arena-source-disclosure-time.sql"
LAB_ARENA_NEXT_DAY_ICP_MIGRATION = "200-lab-arena-next-day-icp-disclosure.sql"
LAB_ARENA_ACCEPTED_WEIGHT_STATE_MIGRATION = "202-arena-accepted-weight-state.sql"
LAB_ARENA_RETIRED_INCENTIVE_BRIDGE_MIGRATION = "203-retire-legacy-incentive-weight-bridge.sql"
LAB_ARENA_OPTIONAL_SCRAPINGDOG_CREDENTIAL_MIGRATION = "205-lab-arena-optional-scrapingdog-credential.sql"
LAB_ARENA_COMBINED_PROVIDER_BUDGET_MIGRATION = "206-lab-arena-combined-provider-budget.sql"
LAB_ARENA_CODE_REVIEW_MIGRATION = "207-lab-arena-code-review.sql"
LAB_ARENA_VALIDATOR_SCORING_AUTHORITY_MIGRATION = "208-lab-arena-validator-scoring-authority.sql"
LAB_ARENA_UNCERTAIN_COST_ELIGIBILITY_MIGRATION = "209-lab-arena-uncertain-cost-eligibility.sql"
LAB_ARENA_COST_BACKFILL_RETIREMENT_MIGRATION = "294-lab-arena-retire-open-cost-backfill.sql"
LAB_ARENA_SCORE_PAYER_MIGRATION = "301-lab-arena-score-payer-boundary.sql"
LAB_ARENA_EXHAUSTED_PROVIDER_ISOLATION_MIGRATION = (
    "326-lab-arena-exhausted-provider-error-isolation.sql"
)
DEFAULT_MIGRATIONS = (
    LAB_ARENA_MIGRATION,
    LAB_ARENA_DAILY_COMPETITION_MIGRATION,
    LAB_ARENA_SOURCE_SUBMISSIONS_MIGRATION,
    LAB_ARENA_SOURCE_EXECUTION_MIGRATION,
    LAB_ARENA_MINER_REWARD_MIGRATION,
    LAB_ARENA_SCORING_ISOLATION_MIGRATION,
    LAB_ARENA_MINER_CREDENTIALS_MIGRATION,
    LAB_ARENA_PROMOTION_THRESHOLD_MIGRATION,
    LAB_ARENA_BASELINE_PROMOTION_MIGRATION,
    LAB_ARENA_NETWORK_SCOPE_MIGRATION,
    LAB_ARENA_RESTART_CLAIM_DRAIN_MIGRATION,
    LAB_ARENA_UPLOAD_RECOVERY_MIGRATION,
    LAB_ARENA_OPEN_SCORER_REFRESH_MIGRATION,
    LAB_ARENA_REWARD_CHAIN_SCOPE_MIGRATION,
    LAB_ARENA_SOURCE_DISCLOSURE_MIGRATION,
    LAB_ARENA_NEXT_DAY_ICP_MIGRATION,
    "201-lab-arena-daily-capacity.sql",
    LAB_ARENA_ACCEPTED_WEIGHT_STATE_MIGRATION,
    LAB_ARENA_RETIRED_INCENTIVE_BRIDGE_MIGRATION,
    LAB_ARENA_OPTIONAL_SCRAPINGDOG_CREDENTIAL_MIGRATION,
    LAB_ARENA_COMBINED_PROVIDER_BUDGET_MIGRATION,
    LAB_ARENA_CODE_REVIEW_MIGRATION,
    LAB_ARENA_VALIDATOR_SCORING_AUTHORITY_MIGRATION,
    LAB_ARENA_UNCERTAIN_COST_ELIGIBILITY_MIGRATION,
)
# Keep the historical default intact: several migration tests intentionally
# exercise intermediate schemas. PostgREST round tests need the current
# integrity, contact, and company-quality RPCs and their prerequisites.
POSTGREST_MIGRATIONS = DEFAULT_MIGRATIONS + (
    "211-lab-arena-owner-admission.sql",
    "212-lab-arena-accepted-judgment-cache.sql",
    "213-lab-arena-score-integrity.sql",
    "214-lab-arena-prior-credential-refusal.sql",
    "215-lab-arena-contacts.sql",
    "216-lab-arena-validator-participation.sql",
    "217-lab-arena-company-judgments.sql",
    "218-lab-arena-cross-provider-credential-refusal.sql",
    "221-lab-arena-participation-original-judgments.sql",
    "223-lab-arena-cancelled-call-late-settlement.sql",
    "225-lab-arena-openrouter-delayed-cost-reconciliation.sql",
    "227-lab-arena-champion-funding.sql",
    "228-lab-arena-hotkey-admission.sql",
    "229-lab-arena-successful-call-cost-eligibility.sql",
    "230-lab-arena-successful-call-cost-permissions.sql",
)

CURRENT_SERVICE_MIGRATIONS = POSTGREST_MIGRATIONS + (
    "236-lab-arena-score-submission-serialization.sql",
    "243-lab-arena-deepline-delayed-cost-reconciliation.sql",
    "245-lab-arena-deepline-credential-deferral-bypass.sql",
    "246-lab-arena-interrupted-deepline-cost-reconciliation.sql",
    "247-lab-arena-deepline-native-billing-identities.sql",
    "248-lab-arena-closed-scoring-reservation-admission.sql",
    "250-lab-arena-closed-scoring-billing-reconciliation.sql",
    "251-lab-arena-twenty-icp-promotion.sql",
    "254-lab-arena-baseline-cost-eligibility.sql",
    "255-lab-arena-parallel-twenty-icp-execution.sql",
    "258-lab-arena-queued-submission-replacement.sql",
    "262-lab-arena-one-replacement-attempt.sql",
    "263-lab-arena-code-review-recovery.sql",
    "274-lab-arena-run-quota-snapshot.sql",
    LAB_ARENA_COST_BACKFILL_RETIREMENT_MIGRATION,
    LAB_ARENA_SCORE_PAYER_MIGRATION,
    LAB_ARENA_EXHAUSTED_PROVIDER_ISOLATION_MIGRATION,
    "347-lab-arena-baseline-scored-first.sql",
    "349-lab-arena-scoring-effective-outcome.sql",
    "289-lab-arena-per-icp-cost-policy.sql",
    "292-lab-arena-null-final-score-publication.sql",
    "353-lab-arena-dynamic-benchmark-count.sql",
    "356-lab-arena-deadline-provider-retry-isolation.sql",
    "362-lab-arena-publication-aggregate-double.sql",
    "363-lab-arena-judgment-group-terminal-handoff.sql",
    "367-lab-arena-publication-eligibility-reuse.sql",
    "371-lab-arena-operator-hold-transition-guard.sql",
    "374-lab-arena-preserve-operator-pause-reason.sql",
    "391-lab-arena-verifier-provider-request-cache.sql",
    "392-lab-arena-judgment-cache-extended-lease.sql",
    "393-lab-arena-superseded-champion-funding.sql",
    "394-lab-arena-restart-expired-zero-call-drain.sql",
    "402-lab-arena-restart-expired-zero-call-execute-drain.sql",
    "403-lab-arena-credit-failure-retry.sql",
    "405-lab-arena-submission-duplicates.sql",
    "449-lab-arena-published-results-rank-view.sql",
    "464-lab-arena-public-read-index.sql",
    "465-lab-arena-partial-company-judgments.sql",
)

# Full current-service flows need the latest provider RPCs. Historical migration
# fixtures retain their original base and apply their own ordered upgrade tail.
CURRENT_PROVIDER_SERVICE_MIGRATIONS = CURRENT_SERVICE_MIGRATIONS + (
    "264-lab-arena-codex-cost-reconciliation.sql",
    "311-lab-arena-per-icp-closed-billing-reconciliation.sql",
    "312-lab-arena-temporary-hold-admission.sql",
    "314-lab-arena-openrouter-web-search-reservation.sql",
    "319-lab-arena-quota-sourcing-cost.sql",
    "321-lab-arena-confirmed-cost-admission.sql",
    "407-lab-arena-cost-run-lookup.sql",
    "408-lab-arena-cost-run-index.sql",
    "411-lab-arena-settlement-success-json-once.sql",
    "413-lab-arena-closed-openrouter-judge-billing.sql",
    "415-lab-arena-deepline-budget-only-exact-recovery.sql",
    "417-lab-arena-deepline-response-recovery.sql",
    "425-lab-arena-successful-deepline-cost-priority.sql",
    "426-lab-arena-deepline-response-missing-guard.sql",
    "432-lab-arena-closed-host-score-billing.sql",
    "434-lab-arena-validator-events.sql",
)

# Reward activation depends on the exact predecessor and day-authority seams.
# Keep this tail explicit so historical provider fixtures retain their schema.
CURRENT_REWARD_SERVICE_MIGRATIONS = CURRENT_PROVIDER_SERVICE_MIGRATIONS + (
    "342-lab-arena-reward-predecessor-barrier.sql",
    "377-lab-arena-monotonic-day-authority.sql",
    "428-lab-arena-reward-slots.sql",
    "429-lab-arena-cumulative-reward-pot.sql",
    "431-lab-arena-slot-decay.sql",
)


def current_service_database():
    """Current service schema; historical migration fixtures keep their bases."""
    from scripts.verify_arena_full_thinking_e2e import full_thinking_database

    database = full_thinking_database(production_order=True)
    try:
        psycopg2, dsn = next(database)
        with psycopg2.connect(**dsn) as connection, connection.cursor() as cursor:
            for migration in (
                "443-lab-arena-competition-publication-projection.sql",
                "575-lab-arena-score-host-continuation.sql",
                "576-lab-arena-champion-score-funding.sql",
                "577-lab-arena-judge-continuation-runner-handoff.sql",
                "578-lab-arena-closed-provider-ordered-candidate.sql",
                "579-lab-arena-close-covered-credit-candidates.sql",
                "581-lab-arena-judge-generation-drain.sql",
                "583-lab-arena-promotion-rpc-privileges.sql",
                "584-lab-arena-stage-quota-run-lookup.sql",
                "585-lab-arena-champion-baseline-reasoning.sql",
                "585-lab-arena-review-deadline-recovery.sql",
                "586-lab-arena-publication-restart-drain.sql",
                "587-lab-arena-atomic-review-restart-guard.sql",
                "588-lab-arena-qualifier-training-publication.sql",
                "589-lab-arena-company-quality-judgment-authority.sql",
                "590-lab-arena-closed-miner-binding-gate.sql",
                "591-lab-arena-legacy-baseline-reward-comparison.sql",
            ):
                cursor.execute((SCRIPTS / migration).read_text(encoding="utf-8"))
            cursor.execute((SCRIPTS / "668-lab-arena-content-addressed-score-checkpoint.sql").read_text(encoding="utf-8"))
            # Only the disposable authority fixture's unrelated seed is removed.
            cursor.execute("TRUNCATE public.lab_arena_rounds CASCADE")
        prepare_correction_reward_history_reads(lambda: psycopg2.connect(**dsn))
        yield psycopg2, dsn
    finally:
        database.close()


def current_total_emissions_service_database():
    """Current service fixture with the deployed total-emissions slot RPC."""
    database = current_service_database()
    try:
        psycopg2, dsn = next(database)
        with psycopg2.connect(**dsn) as connection, connection.cursor() as cursor:
            # 592 also carries a production-only October 29 data correction.
            # Its exact function patch is the guarded preimage for 681.
            source = (SCRIPTS / "592-arena-2026-10-29-authorized-champion.sql").read_text(
                encoding="utf-8"
            )
            patch = re.search(r"DO \$oct29_snapshot592\$.*?\$oct29_snapshot592\$;", source, re.S)
            assert patch is not None
            cursor.execute(patch.group())
            cursor.execute((SCRIPTS / "681-lab-arena-total-emissions-reward-slots.sql").read_text(
                encoding="utf-8"
            ))
        yield psycopg2, dsn
    finally:
        database.close()


def prepare_correction_reward_history_reads(connect):
    """Supply the exact additive696 reader to dated service fixtures.

    Install its empty receipt dependency when needed, without installing any
    correction capability or changing the historical activation/write RPCs.
    """
    connection = connect()
    try:
        with connection.cursor() as cursor:
            cursor.execute("SELECT to_regprocedure('public.lab_arena_correction_reward_history_v1(text,text,integer,integer,integer,boolean)')")
            if cursor.fetchone()[0]:
                return
            cursor.execute("SELECT nspacl::text,has_schema_privilege('lab_arena_owner',oid,'CREATE') FROM pg_namespace WHERE nspname='public'")
            schema_acl, had_create = cursor.fetchone()
            cursor.execute("SELECT to_regclass('public.lab_arena_scoring_supersessions')")
            if cursor.fetchone()[0] is None:
                migration = (SCRIPTS / '517-lab-arena-model-policy-supersession.sql').read_text()
                table_schema = migration[
                    migration.index('CREATE TABLE IF NOT EXISTS public.lab_arena_scoring_supersessions'):
                    migration.index('CREATE OR REPLACE FUNCTION public.lab_arena_supersede_role_model_v1')]
                cursor.execute("SELECT EXISTS(SELECT 1 FROM pg_roles WHERE rolname='leadpoet_parity_reader')")
                if not cursor.fetchone()[0]:
                    table_schema = table_schema.replace(',leadpoet_parity_reader;', ';')
                cursor.execute(table_schema)
            cursor.execute('ALTER TABLE public.lab_arena_scoring_supersessions ADD COLUMN IF NOT EXISTS recovery_doc JSONB')
            cursor.execute('GRANT CREATE ON SCHEMA public TO lab_arena_owner')
            migration = (SCRIPTS / '696-lab-arena-correction-reward-history.sql').read_text()
            cursor.execute(migration[
                migration.index('CREATE OR REPLACE FUNCTION public.lab_arena_correction_reward_history_v1'):
                migration.index('DO $activation696$')])
            if not had_create:
                cursor.execute('REVOKE CREATE ON SCHEMA public FROM lab_arena_owner')
            cursor.execute("SELECT nspacl::text FROM pg_namespace WHERE nspname='public'")
            assert cursor.fetchone()[0] == schema_acl, 'history reader fixture changed schema ACL'
        connection.commit()
    finally:
        connection.close()


def prepare_current_service_reads(connect, *, include_run_reads=True, include_round_reads=True):
    """Install additive read dependencies for current code on old test schemas.

    Historical migration fixtures keep their exact write RPCs, retry rules and
    indexes. The modern service nevertheless reads projections introduced by
    443, 449, 464, 474, 517, 541 and 627. Install only committed reader definitions and the
    revision-zero round column/view; do not apply their write migrations. This
    is an explicit integration-fixture boundary, never a production fallback.
    Existing readers, including later upgraded definitions, stay unchanged.
    Round-only projection tests can omit run readers on pre-227 schemas.
    """
    # Reward reads are mandatory even when the harness opts out of compact
    # round projections. Keep production's missing-capability failure intact.
    prepare_correction_reward_history_reads(connect)
    connection = connect()
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT to_regprocedure('public.lab_arena_execution_attempt_count(public.lab_arena_runs)'),"
                "to_regprocedure('public.lab_arena_public_execution_failure_reason_v1(public.lab_arena_runs)'),"
                "EXISTS(SELECT 1 FROM pg_attribute WHERE attrelid='public.lab_arena_rounds'::regclass "
                "AND attname='scoring_generation_floor' AND NOT attisdropped),"
                "to_regclass('public.lab_arena_published_results_v1'),"
                "to_regprocedure('public.lab_arena_public_configuration_v1(public.lab_arena_rounds)'),"
                "to_regprocedure('public.lab_arena_competition_publication_v1(public.lab_arena_rounds)'),"
                "to_regprocedure('public.lab_arena_latest_promoted_champion_v1(text,integer)'),"
                "to_regprocedure('public.lab_arena_latest_promoted_champion_v1(text,integer,text)'),"
                "to_regprocedure('public.lab_arena_correction_reward_history_v1(text,text,integer,integer,integer,boolean)')"
            )
            (attempt_reader, failure_reader, has_floor, results_view,
             configuration_reader, competition_reader, champion_reader,
             bounded_champion_reader, correction_history_reader) = cursor.fetchone()
            needs_bounded_champion_reader = champion_reader and not bounded_champion_reader
            if not include_run_reads:
                attempt_reader = failure_reader = True
            if results_view:
                cursor.execute(
                    "SELECT EXISTS(SELECT 1 FROM pg_attribute WHERE attrelid=%s::regclass "
                    "AND attname='scoring_generation_floor' AND NOT attisdropped)",
                    (results_view,),
                )
                view_has_floor = cursor.fetchone()[0]
            else:
                view_has_floor = True
            if (not needs_bounded_champion_reader and attempt_reader and failure_reader and (not include_round_reads or (
                    has_floor and results_view and view_has_floor and configuration_reader and competition_reader and correction_history_reader))):
                return

            cursor.execute("SELECT nspacl::text,has_schema_privilege('lab_arena_owner',oid,'CREATE') "
                           "FROM pg_namespace WHERE nspname='public'")
            schema_acl, had_create = cursor.fetchone()
            if needs_bounded_champion_reader:
                cursor.execute('GRANT CREATE ON SCHEMA public TO lab_arena_owner')
                migration = (SCRIPTS / '627-lab-arena-champion-baseline-freshness.sql').read_text()
                cursor.execute(migration[
                    migration.index('CREATE OR REPLACE FUNCTION public.lab_arena_latest_promoted_champion_v1('):
                    migration.index('DO $restore627$')
                ])
            if include_round_reads and not configuration_reader:
                cursor.execute('GRANT CREATE ON SCHEMA public TO lab_arena_owner')
                migration = (SCRIPTS / '464-lab-arena-public-read-index.sql').read_text()
                cursor.execute(migration[
                    migration.index('CREATE OR REPLACE FUNCTION public.lab_arena_public_configuration_v1'):
                    migration.index('DO $restore_create$')
                ])
            if include_round_reads and not competition_reader:
                cursor.execute((SCRIPTS / '443-lab-arena-competition-publication-projection.sql').read_text())
            if include_round_reads and not results_view:
                cursor.execute((SCRIPTS / '449-lab-arena-published-results-rank-view.sql').read_text())
                view_has_floor = False
            if not attempt_reader:
                cursor.execute("SELECT to_regclass('public.lab_arena_trajectory_events')")
                if cursor.fetchone()[0] is None:
                    cursor.execute((SCRIPTS / '365-lab-arena-trajectories.sql').read_text())
                cursor.execute('GRANT CREATE ON SCHEMA public TO lab_arena_owner')
                migration = (SCRIPTS / '474-lab-arena-host-interruption-execution-retries.sql').read_text()
                cursor.execute(migration[
                    migration.index('CREATE OR REPLACE FUNCTION public.lab_arena_execution_attempt_count'):
                    migration.index('CREATE OR REPLACE FUNCTION public.lab_arena__execute_assignment_calls_v1')
                ])
            if not failure_reader:
                cursor.execute('GRANT CREATE ON SCHEMA public TO lab_arena_owner')
                cursor.execute("SELECT to_regprocedure('public.lab_arena__execution_privacy_route_unavailable_v1(text)')")
                if cursor.fetchone()[0] is None:
                    migration = (SCRIPTS / '540-lab-arena-incomplete-participant-publication.sql').read_text()
                    cursor.execute(migration[
                        migration.index('CREATE OR REPLACE FUNCTION public.lab_arena__execution_privacy_route_unavailable_v1'):
                        migration.index('DO $preflight_lab_arena__participant_incomplete_reason_v1$')
                    ])
                cursor.execute((SCRIPTS / '541-lab-arena-public-execution-failure-reason.sql').read_text())
            migration = (SCRIPTS / '517-lab-arena-model-policy-supersession.sql').read_text()
            if include_round_reads and not has_floor:
                cursor.execute(migration[
                    migration.index('ALTER TABLE public.lab_arena_rounds ADD COLUMN'):
                    migration.index('-- Existing rows retain revision zero.')
                ])
            if include_round_reads and not view_has_floor:
                start = migration.index('DO $view517$')
                cursor.execute(migration[start:migration.index('DO $security517$', start)])
            if had_create:
                cursor.execute('GRANT CREATE ON SCHEMA public TO lab_arena_owner')
            else:
                cursor.execute('REVOKE CREATE ON SCHEMA public FROM lab_arena_owner')
            cursor.execute("SELECT nspacl::text FROM pg_namespace WHERE nspname='public'")
            assert cursor.fetchone()[0] == schema_acl, 'current-service read dependencies changed schema ACL'
        connection.commit()
    finally:
        connection.close()


def migrations_before(anchor: str) -> tuple[str, ...]:
    """Canonical migrations installed ahead of ``anchor``.

    The day-pinned rerun fixtures rebuild the schema as it stood on one
    historical date: a fixed prefix of the canonical list, then the migrations
    that round actually ran.  They used to express that prefix as
    ``CURRENT_SERVICE_MIGRATIONS[:-3]`` and assert the tail was still
    ``(294, 301, 326)`` -- so every migration appended afterwards moved the
    anchor and failed the whole family at fixture setup.  Naming the anchor
    keeps the historical order fixed however far the canonical list grows.
    """
    return CURRENT_SERVICE_MIGRATIONS[:CURRENT_SERVICE_MIGRATIONS.index(anchor)]


def prepare_historical_confirmation_bank(store, round_id: str, ref: str, digest: str):
    """Call the retired RPC only in tests pinned to a pre-251 schema."""
    transport = store._transport
    connection = transport._acquire()
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT public.lab_arena_prepare_confirmation_bank(%s, %s, %s)",
                (round_id, ref, digest),
            )
            row = cursor.fetchone()
        return row[0]
    finally:
        transport._release(connection)

_SHIM_SQL = """
CREATE SCHEMA IF NOT EXISTS extensions;
CREATE EXTENSION IF NOT EXISTS pgcrypto WITH SCHEMA extensions;
CREATE ROLE anon NOLOGIN;
CREATE ROLE authenticated NOLOGIN;
CREATE ROLE service_role NOLOGIN;
"""

_DAILY_SOURCE_SHIM_SQL = """
CREATE TABLE public.qualification_private_icp_sets (
  set_id BIGINT PRIMARY KEY,
  icps JSONB NOT NULL,
  active_from TIMESTAMPTZ,
  active_until TIMESTAMPTZ,
  is_active BOOLEAN NOT NULL DEFAULT FALSE
);
ALTER TABLE public.qualification_private_icp_sets ENABLE ROW LEVEL SECURITY;
REVOKE ALL ON TABLE public.qualification_private_icp_sets
  FROM PUBLIC, anon, authenticated;
"""


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def _server_bindir() -> Path | None:
    configured = os.environ.get("LAB_ARENA_PG_BINDIR")
    candidates = [Path(configured)] if configured else []
    which = shutil.which("postgres")
    if which:
        candidates.append(Path(which).parent)
    candidates.extend(
        sorted(Path("/opt/homebrew/opt").glob("postgresql@*/bin"), reverse=True)
    )
    candidates.extend(sorted(Path("/usr/lib/postgresql").glob("*/bin"), reverse=True))
    for candidate in candidates:
        if (candidate / "postgres").exists() and (candidate / "initdb").exists():
            return candidate
    return None


def _local_database(migrations):
    psycopg2 = pytest.importorskip("psycopg2")
    bindir = _server_bindir()
    if bindir is None:
        pytest.skip("no local PostgreSQL server binaries and Docker not used")
    datadir = Path(tempfile.mkdtemp(prefix="lab-arena-pg-"))
    sockdir = Path(tempfile.mkdtemp(prefix="/tmp/lapgs"))
    port = _free_port()
    # PostgreSQL 17 on macOS aborts with "postmaster became multithreaded
    # during startup" when the inherited locale environment loads threaded
    # frameworks, so the server runs under a scrubbed C-locale environment.
    env = {"PATH": "%s:/usr/bin:/bin" % bindir, "HOME": str(datadir), "LC_ALL": "C", "LANG": "C", "PGTZ": "UTC", "TZ": "UTC"}
    started = False
    try:
        # The test server runs with fsync off. Skip the initial disk flush
        # for this temporary directory, which we discard even on failure.
        subprocess.run(
            [str(bindir / "initdb"), "-D", str(datadir), "-U", "postgres",
             "--auth=trust", "--encoding=UTF8", "--no-sync"],
            check=True, capture_output=True, text=True, env=env, timeout=120,
        )
        subprocess.run(
            [
                str(bindir / "pg_ctl"), "-D", str(datadir), "-w", "-t", "60",
                "-l", str(datadir / "server.log"), "-o",
                "-p %d -c listen_addresses=127.0.0.1 -c unix_socket_directories=%s -c fsync=off" % (port, sockdir),
                "start",
            ],
            check=True, capture_output=True, text=True, env=env, timeout=90,
        )
        started = True
        dsn = {"host": "127.0.0.1", "port": port, "user": "postgres", "dbname": "postgres"}
        connection = psycopg2.connect(**dsn)
        connection.autocommit = True
        with connection.cursor() as cursor:
            cursor.execute(_SHIM_SQL)
            cursor.execute(_DAILY_SOURCE_SHIM_SQL)
            for migration in migrations:
                cursor.execute((SCRIPTS / migration).read_text(encoding="utf-8"))
        connection.close()
        yield psycopg2, dsn
    finally:
        if started:
            subprocess.run(
                [str(bindir / "pg_ctl"), "-D", str(datadir), "-w", "-t", "30", "-m", "immediate", "stop"],
                capture_output=True, text=True, env=env, timeout=60,
            )
        shutil.rmtree(datadir, ignore_errors=True)
        shutil.rmtree(sockdir, ignore_errors=True)


def database_with_lab_arena_migration(migrations=DEFAULT_MIGRATIONS):
    """Yield ``(psycopg2, dsn)`` for a disposable database with the migration applied."""

    use_local = os.environ.get("LAB_ARENA_PG_LOCAL") == "1" or shutil.which("docker") is None
    if use_local:
        yield from _local_database(migrations)
        return
    # The Docker harness polls pg_isready with short fixed timeouts; on a loaded
    # host that first poll can time out before the container answers. Retry the
    # whole start a bounded number of times so a slow Docker daemon is not
    # mistaken for a migration failure.
    last_error: BaseException | None = None
    for _attempt in range(3):
        generator = _database_with_migrations(
            migrations, setup_sql=_DAILY_SOURCE_SHIM_SQL
        )
        try:
            value = next(generator)
        except (subprocess.TimeoutExpired, pytest.fail.Exception) as exc:  # type: ignore[attr-defined]
            last_error = exc
            generator.close()
            continue
        try:
            yield value
        finally:
            generator.close()
        return
    raise RuntimeError("disposable PostgreSQL did not start after 3 attempts: %r" % (last_error,))
