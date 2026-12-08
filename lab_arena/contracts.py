"""Lab Arena V1 contracts: limits, request authentication, and stable I/O.

This module owns the Arena's canonical JSON and SHA-256 helpers. It performs
no I/O and has no dependency on validator attestation code.
"""

from __future__ import annotations

import base64
import hashlib
import dataclasses
import json
import math
import re
import secrets
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Public V1 constants (labarena.md section 1)
# ---------------------------------------------------------------------------

# Stage counts retain historical defaults for callers without a frozen round.
# DEFAULT_* values configure new rounds; each frozen round is its authority.
STAGE_1_ICP_COUNT = 10
STAGE_2_ICP_COUNT = 10
BENCHMARK_ICP_COUNT = STAGE_1_ICP_COUNT + STAGE_2_ICP_COUNT
DEFAULT_BENCHMARK_ICP_COUNT = 10
DEFAULT_PROMOTION_MARGIN = 5.0
MAX_BENCHMARK_ICP_COUNT = 100
FINALIST_COUNT = 10
MAX_CHALLENGERS = 256  # one entry per registered miner; each round pins its own admitted ceiling at or below this
DEFAULT_MAX_CHALLENGERS = MAX_CHALLENGERS  # one daily entry per miner, excluding the baseline
RUNNER_SLOT_CEILING = 251  # 250 verified proxies plus native; each round freezes its own cap
PROXY_EXECUTION_VERSION = "webshare_parallel_v1"
MAX_ATTEMPTS_PER_ASSIGNMENT = 2
LAB_ARENA_POOL_PERCENT = 30  # default share of total emissions for the king's pool; LAB_ARENA_POOL_PERCENT overrides it per round
# The pool is a share of total emissions, not of what remains after the other
# allocations (owner decision, 2026-09-03).
LAB_ARENA_POOL_BASIS = "total_emissions"
KING_POOL_SHARE_PERCENT_BY_WEEK = (100, 80, 60, 40, 20)
EPOCHS_PER_REWARD_WEEK = 140
ELIGIBILITY_MAX_EPOCHS = 45
# The host supplies these provider keys. Every bundle receives the same
# externally enforced call quota per provider and ICP attempt.
PROVIDERS = ("scrapingdog", "deepline", "openrouter")
LEGACY_CALL_QUOTAS_PER_ICP = {
    "scrapingdog": 30,
    "deepline": 30,
    "openrouter": 60,
}
OPENROUTER_200_CALL_QUOTAS_PER_ICP = {
    "scrapingdog": 30,
    "deepline": 30,
    "openrouter": 200,
}
ALL_PROVIDER_200_CALL_QUOTAS_PER_ICP = {provider: 200 for provider in PROVIDERS}
OPENROUTER_500_CALL_QUOTAS_PER_ICP = {
    "scrapingdog": 200,
    "deepline": 200,
    "openrouter": 500,
}
CALL_QUOTAS_PER_ICP = {
    "scrapingdog": 200,
    "deepline": 200,
    "openrouter": 2000,
}
DEEPLINE_BUDGET_ONLY_CALL_QUOTAS = {**CALL_QUOTAS_PER_ICP, "deepline": 0}
EXECUTION_CALL_QUOTA_PROFILES = (
    LEGACY_CALL_QUOTAS_PER_ICP,
    OPENROUTER_200_CALL_QUOTAS_PER_ICP,
    ALL_PROVIDER_200_CALL_QUOTAS_PER_ICP,
    OPENROUTER_500_CALL_QUOTAS_PER_ICP,
    CALL_QUOTAS_PER_ICP,
    DEEPLINE_BUDGET_ONLY_CALL_QUOTAS,
)
# Judge calls made while scoring one work item (one output on one ICP), using
# the same organizer-supplied provider accounts as bundle execution. Signed
# rounds retain the exact quota profile they froze at creation time.
LEGACY_SCORING_CALL_QUOTAS_PER_WORK_ITEM = {
    "scrapingdog": 150,
    "deepline": 40,
    "openrouter": 120,
}
SCORING_CALL_QUOTAS_PER_WORK_ITEM = {
    "scrapingdog": 2000,
    "deepline": 2000,
    "openrouter": 2000,
}
DEEPLINE_BUDGET_ONLY_SCORING_QUOTAS = {**SCORING_CALL_QUOTAS_PER_WORK_ITEM, "deepline": 0}
SCORING_CALL_QUOTA_PROFILES = (
    LEGACY_SCORING_CALL_QUOTAS_PER_WORK_ITEM,
    SCORING_CALL_QUOTAS_PER_WORK_ITEM,
    DEEPLINE_BUDGET_ONLY_SCORING_QUOTAS,
)
# Assignment kinds: a validator either executes a miner's model on one ICP or
# scores one output on one ICP with the Arena judge.
ASSIGNMENT_KINDS = ("execute", "score")
ICP_WALL_CLOCK_SECONDS = 300
# Keep the original identifiers and exact values stable for already-signed
# rounds. New rounds use a separate 60-minute profile; the 90-minute profile
# remains available only for explicit recovery.
CHECKPOINT_DEADLINE_POLICY = "atomic_checkpoint_45m_v1"
CHECKPOINT_WALL_CLOCK_SECONDS = 45 * 60
CHECKPOINT_LEASE_TTL_SECONDS = 3600
CHECKPOINT_60M_DEADLINE_POLICY = "atomic_checkpoint_60m_v1"
CHECKPOINT_60M_WALL_CLOCK_SECONDS = 60 * 60
CHECKPOINT_60M_LEASE_TTL_SECONDS = CHECKPOINT_60M_WALL_CLOCK_SECONDS + 15 * 60
DEFAULT_CHECKPOINT_DEADLINE_POLICY = CHECKPOINT_60M_DEADLINE_POLICY
CHECKPOINT_90M_DEADLINE_POLICY = "atomic_checkpoint_90m_v1"
CHECKPOINT_90M_WALL_CLOCK_SECONDS = 90 * 60
CHECKPOINT_90M_LEASE_TTL_SECONDS = CHECKPOINT_90M_WALL_CLOCK_SECONDS + 15 * 60
CHECKPOINT_DEADLINE_PROFILES = {
    CHECKPOINT_DEADLINE_POLICY: (
        CHECKPOINT_WALL_CLOCK_SECONDS,
        CHECKPOINT_LEASE_TTL_SECONDS,
    ),
    CHECKPOINT_60M_DEADLINE_POLICY: (
        CHECKPOINT_60M_WALL_CLOCK_SECONDS,
        CHECKPOINT_60M_LEASE_TTL_SECONDS,
    ),
    CHECKPOINT_90M_DEADLINE_POLICY: (
        CHECKPOINT_90M_WALL_CLOCK_SECONDS,
        CHECKPOINT_90M_LEASE_TTL_SECONDS,
    ),
}
CHECKPOINT_DEADLINE_POLICIES = tuple(CHECKPOINT_DEADLINE_PROFILES)
# Historical wire identity, retained for strict older validators. Baseline
# execution remains first; its judgments can continue alongside miner work.
# Complete legitimate baseline scoring still gates all final authority.
BASELINE_SCORED_FIRST_POLICY = "baseline_scored_first_v1"
# A judge run reads pages and calls several models per company against live
# providers; it gets its own wall clock, longer than a model's, under the same
# lease; provider calls refresh the lease while the judge is working.
# Five-company verification can exceed 15 minutes with healthy providers.
# New rounds allow 20 minutes without changing evidence, retry, or cost caps.
SCORING_WALL_CLOCK_SECONDS = 1200
# One lease covers the longest sandbox run, first-use source setup, and the
# small completion retry window. Provider calls renew it while work continues.
LEASE_TTL_SECONDS = 1500


def benchmark_icp_count(configuration: Optional[Mapping[str, Any]] = None) -> int:
    """Return the frozen total, or the historical total without round context."""

    if configuration is None or (
        "stage_1_icp_count" not in configuration
        and "stage_2_icp_count" not in configuration
    ):
        return BENCHMARK_ICP_COUNT
    if (
        "stage_1_icp_count" not in configuration
        or "stage_2_icp_count" not in configuration
    ):
        raise ArenaContractError("round stage ICP counts must be supplied together")
    first = configuration["stage_1_icp_count"]
    second = configuration["stage_2_icp_count"]
    if (
        type(first) is not int
        or type(second) is not int
        or first < 1
        or second < 1
        or first + second > MAX_BENCHMARK_ICP_COUNT
    ):
        raise ArenaContractError("round stage ICP counts are invalid")
    return first + second


def promotion_margin(configuration: Optional[Mapping[str, Any]] = None) -> float:
    """Return the round's frozen promotion margin; old rounds use one point."""

    if configuration is None:
        return 1.0
    margin = configuration.get("promotion_margin", 1.0)
    if (
        isinstance(margin, bool)
        or not isinstance(margin, (int, float))
        or not math.isfinite(float(margin))
        or not 0 <= margin <= 100
    ):
        raise ArenaContractError("round promotion margin is invalid")
    return float(margin)


def stage_positions(
    stage: int, configuration: Optional[Mapping[str, Any]] = None
) -> Tuple[int, ...]:
    """Return the positions in one execution stage."""

    total = benchmark_icp_count(configuration)
    stage_1 = (
        STAGE_1_ICP_COUNT
        if configuration is None or "stage_1_icp_count" not in configuration
        else configuration["stage_1_icp_count"]
    )
    if stage == 1:
        return tuple(range(stage_1))
    if stage == 2:
        return tuple(range(stage_1, total))
    raise ArenaContractError("stage must be 1 or 2")


def execution_positions(
    stage: int,
    policy: Optional[str] = None,
    configuration: Optional[Mapping[str, Any]] = None,
) -> Tuple[int, ...]:
    """Return positions assigned in a stage under its frozen sequence policy."""

    if policy == BASELINE_SCORED_FIRST_POLICY:
        if stage not in (1, 2):
            raise ArenaContractError("stage must be 1 or 2")
        return tuple(range(benchmark_icp_count(configuration)))
    if policy is None:
        return stage_positions(stage, configuration)
    raise ArenaContractError("execution sequence policy is unsupported")

# Signed request timestamp window (section 9.1).
REQUEST_TIMESTAMP_WINDOW_SECONDS = 300

# ---------------------------------------------------------------------------
# Schema versions and scopes
# ---------------------------------------------------------------------------

ARENA_CONTRACT_VERSION = "lab_arena.v1"
SIGNED_REQUEST_SCHEMA_VERSION = "leadpoet.lab_arena.signed_request.v1"
SIGNED_DOCUMENT_SCHEMA_VERSION = "leadpoet.lab_arena.signed_document.v1"
ROUND_CONFIGURATION_SCHEMA_VERSION = "leadpoet.lab_arena.round_configuration.v1"
SCORER_POLICY_SCHEMA_VERSION = "leadpoet.lab_arena.scorer_policy.v1"
SCORING_PLAN_SCHEMA_VERSION = "leadpoet.lab_arena.scoring_plan.v1"
RUN_RESULT_SCHEMA_VERSION = "leadpoet.lab_arena.run_result.v1"
CHECKPOINT_TRANSITION_SCHEMA_VERSION = 1
PUBLICATION_SCHEMA_VERSION = "leadpoet.lab_arena.publication.v1"
REWARD_BASIS_SCHEMA_VERSION = "leadpoet.lab_arena.reward_basis.v1"
REWARD_BASIS_V2_SCHEMA_VERSION = "leadpoet.lab_arena.reward_basis.v2"
OUTPUT_DOCUMENT_SCHEMA_VERSION = "leadpoet.lab_arena.output.v1"
CONTACT_OUTPUT_DOCUMENT_SCHEMA_VERSION = "leadpoet.lab_arena.output.v2"
SUBMISSION_SCHEMA_VERSION = "leadpoet.lab_arena.submission.v1"
PROVIDER_CALL_SCHEMA_VERSION = "leadpoet.lab_arena.provider_call.v1"
SUBMISSION_COSTS_SCHEMA_VERSION = "leadpoet.lab_arena.submission_costs.v1"
SUCCESSFUL_CALLS_COST_POLICY = "successful_calls_v1"
PER_ICP_SUCCESSFUL_CALLS_COST_POLICY = "successful_calls_per_icp_v1"
FLAT_PER_ICP_SUCCESSFUL_CALLS_COST_POLICY = "successful_calls_flat_per_icp_v1"
PER_ICP_SUCCESSFUL_CALLS_COST_POLICIES = (
    PER_ICP_SUCCESSFUL_CALLS_COST_POLICY, FLAT_PER_ICP_SUCCESSFUL_CALLS_COST_POLICY,
)
INFRASTRUCTURE_RETRY_COST_POLICY = "trusted_infrastructure_v1"
PER_ICP_POLICY_BUDGET_STOP_REASONS = frozenset(
    {"money_cap", "per_icp_quota", "stage_quota"}
)
PER_ICP_EXECUTION_CAP_MICROUSD = 4_000_000
PER_ICP_QUALIFIED_PAIR_CAP_MICROUSD = 800_000
FULL_THINKING_PER_ICP_CAP_MICROUSD = 6_000_000
SIGNING_KEY_DOCUMENT_SCHEMA_VERSION = "leadpoet.lab_arena.signing_key.v1"
JSON_SAFE_INTEGER_MAX = 9_007_199_254_740_991

SCOPE_CLAIM = "lab_arena.claim.v1"
SCOPE_COMPLETE = "lab_arena.complete.v1"
SCOPE_SUBMISSION_PRESIGN = "lab_arena.submission.presign.v1"
SCOPE_SUBMISSION_FINALIZE = "lab_arena.submission.finalize.v1"
SCOPE_SUBMISSION_CREDIT_RETRY = "lab_arena.submission.credit_retry.v1"
SCOPE_SUBMISSION_REVIEW = "lab_arena.submission.review.v1"
SCOPE_WEIGHT_STATE = "lab_arena.weight_state.v1"
SCOPE_VALIDATOR_EVENTS = "lab_arena.validator_events.v1"
REQUEST_SCOPES = frozenset(
    {
        SCOPE_CLAIM,
        SCOPE_COMPLETE,
        SCOPE_SUBMISSION_PRESIGN,
        SCOPE_SUBMISSION_FINALIZE,
        "lab_arena.collection.register.v1",
        "lab_arena.collection.revoke.v1",
        "lab_arena.collection.increase.v1",
        "lab_arena.collection.statement.v1",
        "lab_arena.collection.receipts.v1",
        "lab_arena.collection.decisionmodels_register.v1",
        "lab_arena.collection.decisionmodels_revoke.v1",
        "lab_arena.collection.decisionmodels_statement.v1",
        SCOPE_SUBMISSION_CREDIT_RETRY,
        SCOPE_SUBMISSION_REVIEW,
        SCOPE_WEIGHT_STATE,
        SCOPE_VALIDATOR_EVENTS,
    }
)

# ---------------------------------------------------------------------------
# Closed state vocabularies (section 11)
# ---------------------------------------------------------------------------

# Validators execute every stage and then score it: ``stageN_closed`` commits
# the scoring plan, ``stageN_scoring`` is the window in which validators claim
# scoring assignments, ``stageN_judged`` is that window closed with every
# assignment terminal, and the scored state is reached once the Arena has
# verified the breakdowns and recorded the per-run scores.
ROUND_STATUSES = (
    "open",
    "committed",
    "stage1",
    "stage1_closed",
    "stage1_scoring",
    "stage1_judged",
    "stage1_scored",
    "stage2",
    "stage2_closed",
    "stage2_scoring",
    "stage2_judged",
    "scored",
    "published",
    "cancelled",
)
ROUND_TRANSITIONS = {
    "open": ("committed", "cancelled"),
    "committed": ("stage1", "cancelled"),
    "stage1": ("stage1_closed", "cancelled"),
    "stage1_closed": ("stage1_scoring", "cancelled"),
    "stage1_scoring": ("stage1_judged", "cancelled"),
    "stage1_judged": ("stage1_scored", "cancelled"),
    "stage1_scored": ("stage2", "cancelled"),
    "stage2": ("stage2_closed", "cancelled"),
    "stage2_closed": ("stage2_scoring", "cancelled"),
    "stage2_scoring": ("stage2_judged", "cancelled"),
    "stage2_judged": ("scored", "cancelled"),
    "scored": ("published", "cancelled"),
    "published": (),
    "cancelled": (),
}
ATTEMPT_STATUSES = ("pending", "leased", "submitted", "accepted", "failed")
SUBMISSION_STATUSES = ("uploading", "accepted", "rejected", "frozen")
KING_OUTCOMES = ("crowned", "defended", "retained_ineligible", "no_king")
TERMINAL_CAUSES = (
    "accepted",
    "model_timeout",
    "invalid_output",
    "budget_exhausted",
    "credential_error",
    "model_error",
    "lease_expired",
    "worker_lost",
    "result_rejected",
    "provider_error",
    "stage_closed",
    # Scoring assignments: the judge failed or timed out (infrastructure).
    "judge_error",
    "judge_timeout",
)
# Causes that the miner caused. A crash, timeout, or invalid output still
# gets one confirmation attempt (another validator when there is one); a
# quota exhaustion does not, and a second failure stands as the zero.
MODEL_CAUSED_TERMINAL_CAUSES = frozenset(
    {"model_timeout", "invalid_output", "budget_exhausted", "credential_error", "model_error"}
)
SCORE_TERMINAL_CAUSES = ("accepted", "credential_error", "judge_error", "judge_timeout")
# Causes that infrastructure caused: a second attempt with a fresh per-ICP cap.
INFRASTRUCTURE_TERMINAL_CAUSES = frozenset({"lease_expired", "worker_lost", "result_rejected", "provider_error", "judge_error", "judge_timeout"})

# Why a run failed, one step finer than the terminal cause: which stage of the
# run raised, and which class of error it was. Both already travel on the
# completion request as ``failure_diagnostic`` (below) and are stored in the
# result document; naming them here lets the telemetry boundary export them
# too, so a repeated judge failure can be read without the database.
FAILURE_DIAGNOSTIC_STAGES = (
    "sandbox",
    "sandbox_output",
    "scoring_output",
    "scorer",
    "provider_call",
)
FAILURE_DIAGNOSTIC_ERROR_CLASSES = (
    "judge_timeout",
    "sandbox_output_error",
    "missing_output",
    "execution_output_invalid",
    "scoring_output_invalid",
    "judge_error",
    "provider_unavailable",
)

PROVIDER_CALL_STATES = ("reserved", "dispatched", "settled", "uncertain", "recovered", "refused")
LEDGER_ENTRY_KINDS = (
    "reservation",
    "dispatch",
    "settlement",
    "uncertain",
    "recovery",
    "refusal",
)

# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class ArenaContractError(ValueError):
    """A document violates an Arena contract. Always fail closed on it."""


class ArenaSignatureError(ArenaContractError):
    """A signature or signing-key binding failed verification."""


def canonical_json(value: Any) -> str:
    """Return stable JSON for Arena requests and results."""

    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ArenaContractError("value is not canonical JSON: %s" % exc) from exc


def sha256_bytes(value: bytes) -> str:
    if not isinstance(value, bytes):
        raise ArenaContractError("sha256 input must be bytes")
    return "sha256:" + hashlib.sha256(value).hexdigest()


def sha256_json(value: Any) -> str:
    # Joined training histories can be much larger than an individual request.
    # Hash the same canonical bytes without materializing the whole document.
    digest = hashlib.sha256()
    encoder = json.JSONEncoder(sort_keys=True, separators=(",", ":"),
                               ensure_ascii=False, allow_nan=False)
    # Schema-heavy inputs contain many tiny encoder fragments. Batch those
    # updates without reconstructing a large history or changing its bytes.
    buffer = bytearray()
    buffer_limit = 64 * 1024
    try:
        for chunk in encoder.iterencode(value):
            data = chunk.encode("utf-8")
            if buffer and len(buffer) + len(data) > buffer_limit:
                digest.update(buffer)
                buffer.clear()
            if len(data) >= buffer_limit:
                digest.update(data)
            else:
                buffer.extend(data)
        if buffer:
            digest.update(buffer)
    except UnicodeEncodeError:
        raise
    except (TypeError, ValueError) as exc:
        raise ArenaContractError("value is not canonical JSON: %s" % exc) from exc
    return "sha256:" + digest.hexdigest()


# ---------------------------------------------------------------------------
# Strict document limits (sections 6.1, 9.1, 14)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StrictLimits:
    max_depth: int = 12
    max_list_items: int = 512
    max_object_keys: int = 256
    max_string_bytes: int = 16_384
    max_total_bytes: int = 1_048_576
    max_abs_int: Optional[int] = 2 ** 53
    allow_control_characters_in_values: bool = False


REQUEST_LIMITS = StrictLimits(
    max_depth=10,
    max_list_items=256,
    max_object_keys=128,
    max_string_bytes=8_192,
    max_total_bytes=262_144,
)
# A provider frame carries one operation's parameters; the operation table
# allows chat contents of 32,000 characters (the judge sends page content),
# so the frame's structural limits must not undercut the table's own.
PROVIDER_FRAME_LIMITS = StrictLimits(
    max_depth=14,
    max_list_items=256,
    max_object_keys=256,
    max_string_bytes=131_072,
    max_total_bytes=1_100_000,
)
# Codex Responses frames can include a local namespace's JSON tool schemas.
# The additional envelope levels and 200-call top-level history are accepted
# only for that operation. Nested list fields retain their schema limits.
RESPONSES_PROVIDER_FRAME_LIMITS = dataclasses.replace(
    PROVIDER_FRAME_LIMITS,
    max_depth=26,
    max_list_items=768,
)
# Full-thinking continuations may replay one provider-generated string up to
# the existing operation request byte cap. Envelope/total limits do not change.
FULL_THINKING_MAX_STRING_BYTES = 1_000_000
FULL_THINKING_PROVIDER_FRAME_LIMITS = dataclasses.replace(
    PROVIDER_FRAME_LIMITS, max_string_bytes=FULL_THINKING_MAX_STRING_BYTES,
)
FULL_THINKING_RESPONSES_PROVIDER_FRAME_LIMITS = dataclasses.replace(
    RESPONSES_PROVIDER_FRAME_LIMITS, max_string_bytes=FULL_THINKING_MAX_STRING_BYTES,
)
OUTPUT_LIMITS = StrictLimits(
    max_depth=8,
    max_list_items=200,
    max_object_keys=64,
    max_string_bytes=4_096,
    max_total_bytes=524_288,
)
PUBLICATION_LIMITS = StrictLimits(
    max_depth=16,
    max_list_items=20_000,
    max_object_keys=512,
    max_string_bytes=65_536,
    max_total_bytes=64 * 1_048_576,
)
# A completion can contain the judge's accepted 2 MiB scoring output. Keep one
# small allowance for the signed request fields that wrap that output, including
# exactly two nesting levels for envelope.body.output. The output's own bound
# remains PUBLICATION_LIMITS and is validated separately by the service.
COMPLETION_REQUEST_LIMITS = StrictLimits(
    max_depth=PUBLICATION_LIMITS.max_depth + 2,
    max_list_items=20_000,
    max_object_keys=512,
    max_string_bytes=65_536,
    max_total_bytes=(2 * 1_048_576) + 65_536,
)

_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def _check_string(value: str, limits: StrictLimits, path: str, *, allow_control_characters: bool = False) -> None:
    if len(value.encode("utf-8", errors="surrogatepass")) > limits.max_string_bytes:
        raise ArenaContractError("string too long at %s" % path)
    if not allow_control_characters and _CONTROL_CHAR_RE.search(value):
        raise ArenaContractError("control character at %s" % path)
    if _SURROGATE_RE.search(value):
        raise ArenaContractError("unpaired surrogate at %s" % path)


def _check_value(value: Any, limits: StrictLimits, depth: int, path: str) -> None:
    if depth > limits.max_depth:
        raise ArenaContractError("document nesting exceeds %d at %s" % (limits.max_depth, path))
    if value is None or isinstance(value, bool):
        return
    if isinstance(value, int):
        if limits.max_abs_int is not None and abs(value) > limits.max_abs_int:
            raise ArenaContractError("integer out of range at %s" % path)
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ArenaContractError("non-finite number at %s" % path)
        return
    if isinstance(value, str):
        _check_string(value, limits, path, allow_control_characters=limits.allow_control_characters_in_values)
        return
    if isinstance(value, (list, tuple)):
        if len(value) > limits.max_list_items:
            raise ArenaContractError("list too long at %s" % path)
        for index, item in enumerate(value):
            _check_value(item, limits, depth + 1, "%s[%d]" % (path, index))
        return
    if isinstance(value, Mapping):
        if len(value) > limits.max_object_keys:
            raise ArenaContractError("object has too many keys at %s" % path)
        for key, item in value.items():
            if not isinstance(key, str):
                raise ArenaContractError("non-string key at %s" % path)
            _check_string(key, limits, path + "." + key)
            _check_value(item, limits, depth + 1, path + "." + key)
        return
    raise ArenaContractError("unsupported value type %s at %s" % (type(value).__name__, path))


def check_strict_document(value: Any, limits: StrictLimits = REQUEST_LIMITS) -> None:
    """Reject documents that exceed depth, size, list, string, or numeric limits.

    NaN, Infinity, unpaired surrogates, non-string keys and unsupported Python
    types all fail. Control characters fail in keys and, by default, values.
    The total canonical byte size is checked
    last so a huge document fails on structure before it is re-encoded.
    """

    _check_value(value, limits, 0, "$")
    encoded = canonical_json(value).encode("utf-8")
    if len(encoded) > limits.max_total_bytes:
        raise ArenaContractError("document exceeds %d bytes" % limits.max_total_bytes)


def require_only_keys(document: Mapping[str, Any], allowed: Iterable[str], *, path: str = "$") -> None:
    unknown = sorted(set(document) - set(allowed))
    if unknown:
        raise ArenaContractError("unknown fields at %s: %s" % (path, ", ".join(unknown)))


def require_keys(document: Mapping[str, Any], required: Iterable[str], *, path: str = "$") -> None:
    missing = sorted(set(required) - set(document))
    if missing:
        raise ArenaContractError("missing fields at %s: %s" % (path, ", ".join(missing)))


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------

SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
HEX32_RE = re.compile(r"^[0-9a-f]{32}$")
SS58_RE = re.compile(r"^[1-9A-HJ-NP-Za-km-z]{46,48}$")
ROUND_ID_RE = re.compile(r"^arena-[0-9]{4}-[0-9]{2}-[0-9]{2}(?:-[a-z0-9]{1,16})?$")
SUBMISSION_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")


def document_hash(document: Any) -> str:
    """Return ``sha256:<hex>`` over the canonical JSON encoding."""

    return sha256_json(document)


def hash_bytes(data: bytes) -> str:
    return sha256_bytes(data)


def require_sha256(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not SHA256_RE.match(value):
        raise ArenaContractError("%s must be a sha256 hash" % field_name)
    return value


def require_hotkey(value: Any, field_name: str = "hotkey") -> str:
    if not isinstance(value, str) or not SS58_RE.match(value):
        raise ArenaContractError("%s must be an SS58 address" % field_name)
    return value


def new_request_id() -> str:
    return secrets.token_hex(16)


# ---------------------------------------------------------------------------
# Signed hotkey request envelope (section 9.1)
# ---------------------------------------------------------------------------

SIGNED_REQUEST_FIELDS = (
    "schema_version",
    "scope",
    "round_id",
    "hotkey",
    "timestamp",
    "request_id",
    "body",
)


def signed_request_message(envelope: Mapping[str, Any]) -> str:
    """Canonical bytes a hotkey signs: the envelope without ``signature``."""

    payload = {key: envelope[key] for key in SIGNED_REQUEST_FIELDS}
    return canonical_json(payload)


def build_signed_request(
    *,
    scope: str,
    round_id: str,
    hotkey: str,
    body: Mapping[str, Any],
    timestamp: int,
    request_id: Optional[str] = None,
    sign_message: Any,
) -> Dict[str, Any]:
    """Build one signed request. ``sign_message(message: str) -> hex signature``."""

    if scope not in REQUEST_SCOPES:
        raise ArenaContractError("unknown request scope")
    envelope: Dict[str, Any] = {
        "schema_version": SIGNED_REQUEST_SCHEMA_VERSION,
        "scope": scope,
        "round_id": str(round_id),
        "hotkey": require_hotkey(hotkey),
        "timestamp": int(timestamp),
        "request_id": request_id or new_request_id(),
        "body": dict(body),
    }
    signature = sign_message(signed_request_message(envelope))
    if not isinstance(signature, str) or not signature:
        raise ArenaContractError("signer returned no signature")
    envelope["signature"] = signature if signature.startswith("0x") else "0x" + signature
    return envelope


def validate_signed_request(
    envelope: Any,
    *,
    expected_scope: str,
    now: int,
    verify_signature: Any,
    expected_round_id: Optional[str] = None,
    limits: Optional[StrictLimits] = None,
    window_seconds: int = REQUEST_TIMESTAMP_WINDOW_SECONDS,
) -> Dict[str, Any]:
    """Validate scope, window, shape, and signature. Returns the envelope.

    ``verify_signature(hotkey, signature_hex, message) -> bool`` is injected so
    this module performs no chain or crypto import of its own.
    """

    if limits is None:
        limits = COMPLETION_REQUEST_LIMITS if expected_scope == SCOPE_COMPLETE else REQUEST_LIMITS
    if not isinstance(envelope, Mapping):
        raise ArenaContractError("signed request must be an object")
    check_strict_document(envelope, limits)
    require_only_keys(envelope, SIGNED_REQUEST_FIELDS + ("signature",))
    require_keys(envelope, SIGNED_REQUEST_FIELDS + ("signature",))
    if envelope["schema_version"] != SIGNED_REQUEST_SCHEMA_VERSION:
        raise ArenaContractError("unsupported signed request schema")
    if envelope["scope"] != expected_scope or expected_scope not in REQUEST_SCOPES:
        raise ArenaContractError("request scope mismatch")
    if expected_round_id is not None and envelope["round_id"] != expected_round_id:
        raise ArenaContractError("request round mismatch")
    if not isinstance(envelope["round_id"], str) or not envelope["round_id"]:
        raise ArenaContractError("request round_id required")
    require_hotkey(envelope["hotkey"])
    timestamp = envelope["timestamp"]
    if isinstance(timestamp, bool) or not isinstance(timestamp, int):
        raise ArenaContractError("request timestamp must be an integer")
    if abs(int(now) - timestamp) > window_seconds:
        raise ArenaContractError("request timestamp outside window")
    request_id = envelope["request_id"]
    if not isinstance(request_id, str) or not HEX32_RE.match(request_id):
        raise ArenaContractError("request_id must be 32 hex characters")
    if not isinstance(envelope["body"], Mapping):
        raise ArenaContractError("request body must be an object")
    signature = envelope["signature"]
    if not isinstance(signature, str) or not re.match(r"^(0x)?[0-9a-f]{128}$", signature):
        raise ArenaContractError("signature must be 64 hex bytes")
    if not verify_signature(envelope["hotkey"], signature, signed_request_message(envelope)):
        raise ArenaSignatureError("request signature invalid")
    return dict(envelope)


def request_bytes_hash(envelope: Mapping[str, Any]) -> str:
    """Hash of the full signed request, used to detect request-id reuse."""

    return document_hash(envelope)


# ---------------------------------------------------------------------------
# Minimal declarative schema engine for Arena documents
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class F:
    """One field specification: ``kind`` is a closed vocabulary below."""

    name: str
    kind: str
    required: bool = True
    choices: Optional[Tuple[Any, ...]] = None
    minimum: Optional[int] = None
    maximum: Optional[int] = None
    fields: Optional[Tuple["F", ...]] = None  # for object / list[object]


_SCALAR_KINDS = {"str", "int", "bool", "float", "sha256", "hotkey", "hex", "iso8601", "any"}
_ISO8601_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z$")


def _check_scalar(spec: F, value: Any, path: str) -> Any:
    kind = spec.kind
    if kind == "any":
        return value
    if kind == "bool":
        if not isinstance(value, bool):
            raise ArenaContractError("%s must be a boolean" % path)
        return value
    if kind == "int":
        if isinstance(value, bool) or not isinstance(value, int):
            raise ArenaContractError("%s must be an integer" % path)
        if spec.minimum is not None and value < spec.minimum:
            raise ArenaContractError("%s below minimum %d" % (path, spec.minimum))
        if spec.maximum is not None and value > spec.maximum:
            raise ArenaContractError("%s above maximum %d" % (path, spec.maximum))
        return value
    if kind == "float":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ArenaContractError("%s must be a number" % path)
        number = float(value)
        if not math.isfinite(number):
            raise ArenaContractError("%s must be finite" % path)
        if spec.minimum is not None and number < spec.minimum:
            raise ArenaContractError("%s below minimum" % path)
        if spec.maximum is not None and number > spec.maximum:
            raise ArenaContractError("%s above maximum" % path)
        return number
    if not isinstance(value, str):
        raise ArenaContractError("%s must be a string" % path)
    if kind == "sha256":
        require_sha256(value, path)
    elif kind == "hotkey":
        require_hotkey(value, path)
    elif kind == "hex":
        if not re.match(r"^[0-9a-f]+$", value) or len(value) % 2:
            raise ArenaContractError("%s must be lowercase hex" % path)
    elif kind == "iso8601":
        if not _ISO8601_RE.match(value):
            raise ArenaContractError("%s must be an ISO-8601 UTC timestamp" % path)
    elif kind == "str":
        if spec.minimum is not None and len(value) < spec.minimum:
            raise ArenaContractError("%s too short" % path)
        if spec.maximum is not None and len(value) > spec.maximum:
            raise ArenaContractError("%s too long" % path)
    else:
        raise ArenaContractError("unknown scalar kind %s" % kind)
    if spec.choices is not None and value not in spec.choices:
        raise ArenaContractError("%s must be one of %s" % (path, ", ".join(map(str, spec.choices))))
    return value


def _check_field(spec: F, value: Any, path: str) -> Any:
    kind = spec.kind
    if kind in _SCALAR_KINDS:
        return _check_scalar(spec, value, path)
    if kind == "object":
        if not isinstance(value, Mapping):
            raise ArenaContractError("%s must be an object" % path)
        if spec.fields is None:
            return dict(value)
        return validate_document(value, spec.fields, path=path)
    if kind.startswith("list["):
        inner_kind = kind[5:-1]
        if not isinstance(value, (list, tuple)):
            raise ArenaContractError("%s must be a list" % path)
        if spec.minimum is not None and len(value) < spec.minimum:
            raise ArenaContractError("%s needs at least %d items" % (path, spec.minimum))
        if spec.maximum is not None and len(value) > spec.maximum:
            raise ArenaContractError("%s has too many items" % path)
        inner = F(spec.name, inner_kind, fields=spec.fields, choices=spec.choices)
        return [_check_field(inner, item, "%s[%d]" % (path, index)) for index, item in enumerate(value)]
    if kind == "map[int]":
        if not isinstance(value, Mapping):
            raise ArenaContractError("%s must be an object" % path)
        out: Dict[str, int] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ArenaContractError("%s keys must be strings" % path)
            out[key] = _check_scalar(F(key, "int", minimum=spec.minimum), item, path + "." + key)
        return out
    raise ArenaContractError("unknown field kind %s" % kind)


def validate_document(document: Any, fields: Sequence[F], *, path: str = "$") -> Dict[str, Any]:
    """Validate ``document`` against ``fields`` with unknown-field rejection."""

    if not isinstance(document, Mapping):
        raise ArenaContractError("%s must be an object" % path)
    names = [spec.name for spec in fields]
    require_only_keys(document, names, path=path)
    out: Dict[str, Any] = {}
    for spec in fields:
        if spec.name not in document:
            if spec.required:
                raise ArenaContractError("missing field %s.%s" % (path, spec.name))
            continue
        value = document[spec.name]
        if value is None and not spec.required:
            out[spec.name] = None
            continue
        out[spec.name] = _check_field(spec, value, path + "." + spec.name)
    return out


def hashed_document(document: Mapping[str, Any], hash_field: str) -> Dict[str, Any]:
    """Return a copy with ``hash_field`` set to the hash of the other fields."""

    body = {key: value for key, value in document.items() if key not in (hash_field, "signature")}
    out = dict(body)
    out[hash_field] = document_hash(body)
    return out


def verify_hashed_document(document: Mapping[str, Any], hash_field: str) -> str:
    body = {key: value for key, value in document.items() if key not in (hash_field, "signature")}
    expected = document_hash(body)
    if document.get(hash_field) != expected:
        raise ArenaContractError("%s does not match document contents" % hash_field)
    return expected


# ---------------------------------------------------------------------------
# Round configuration (section 5.1)
# ---------------------------------------------------------------------------

STAGE_SCHEDULE_FIELDS = (
    F("submission_open", "iso8601"),
    F("submission_cutoff", "iso8601"),
    F("benchmark_deadline", "iso8601"),
    F("stage_1_start", "iso8601"),
    F("stage_1_close", "iso8601"),
    F("stage_1_scoring_close", "iso8601"),
    F("stage_2_start", "iso8601"),
    F("stage_2_close", "iso8601"),
    F("final_scoring_close", "iso8601"),
    F("stage_3_start", "iso8601", required=False),
    F("stage_3_close", "iso8601", required=False),
    F("stage_3_scoring_close", "iso8601", required=False),
    F("publication_deadline", "iso8601"),
)

REWARD_CONSTANTS_FIELDS = (
    F("pool_percent", "int", minimum=0, maximum=100),
    F("pool_basis", "str", choices=(LAB_ARENA_POOL_BASIS,)),
    F("king_pool_share_percent_by_week", "list[int]", minimum=5, maximum=5),
    F("epochs_per_reward_week", "int", minimum=1),
    F("eligibility_max_epochs", "int", minimum=1),
)

ROUND_CONFIGURATION_FIELDS = (
    F("schema_version", "str", choices=(ROUND_CONFIGURATION_SCHEMA_VERSION,)),
    F("round_id", "str", minimum=6, maximum=64),
    F("mode", "str", choices=("shadow", "live")),
    # Added without changing the v1 document name so historical rows remain
    # readable.  The pair is optional only for legacy Finney/netuid 71 rows.
    F("network_name", "str", required=False, minimum=1, maximum=64),
    F("netuid", "int", required=False, minimum=1),
    F("rewards_enabled", "bool"),
    F("integrity_policy", "str", required=False, choices=("arena_integrity_v1",)),
    F("contact_policy", "str", required=False, choices=("contacts_v1",)),
    F("company_quality_policy", "str", required=False, choices=("company_quality_v1",)),
    F("company_judgment_policy", "str", required=False, choices=("company_judgment_v1",)),
    F("intent_details_policy", "str", required=False, choices=("intent_details_v1",)),
    # Optional only for rounds created before explicit benchmark disclosure.
    F(
        "benchmark_disclosure_policy",
        "str",
        required=False,
        choices=("after_scoring_day2_v1", "cutoff_public_v1"),
    ),
    F("schedule", "object", fields=STAGE_SCHEDULE_FIELDS),
    F("stage_1_icp_count", "int", minimum=1),
    F("stage_2_icp_count", "int", minimum=1),
    F("promotion_margin", "float", required=False, minimum=0, maximum=100),
    F("finalist_count", "int", minimum=1),
    F("max_challengers", "int", minimum=1),
    F("runner_slot_ceiling", "int", minimum=1),
    # New daily rounds can make both ten-ICP execution stages claimable before
    # stage-one scoring. Absence preserves every historical round's schedule.
    F("dispatch_window_policy", "str", required=False, choices=("late_predecessor_v1",)),
    F("parallel_twenty_icp_execution", "bool", required=False),
    F(
        "execution_sequence_policy",
        "str",
        required=False,
        choices=(BASELINE_SCORED_FIRST_POLICY,),
    ),
    F("max_attempts_per_assignment", "int", minimum=1, maximum=2),
    F("lease_ttl_seconds", "int", minimum=60),
    F("companies_per_icp", "int", minimum=1, maximum=50),
    F("providers", "list[str]", minimum=1, maximum=8),
    F("call_quotas", "object", fields=tuple(F(provider, "int", minimum=0 if provider == "deepline" else 1) for provider in PROVIDERS)),
    F("scoring_call_quotas", "object", fields=tuple(F(provider, "int", minimum=0 if provider == "deepline" else 1) for provider in PROVIDERS)),
    F("icp_wall_clock_seconds", "int", minimum=30),
    # An opted-in round freezes one common deadline and checkpoint protocol.
    # Absence preserves every previously signed round's execution behavior.
    F(
        "checkpoint_deadline_policy",
        "str",
        required=False,
        choices=CHECKPOINT_DEADLINE_POLICIES,
    ),
    F("scoring_wall_clock_seconds", "int", minimum=30),
    F("scorer_policy", "object"),
    F("deepline_catalog", "object", required=False),
    F("execution_cap_microusd", "int", minimum=1),
    # Legacy policies use a per-qualified-company allowance. Flat per-ICP
    # rounds retain this field as a one-company compatibility allowance only.
    # It is optional so historical configuration documents stay valid.
    F(
        "cost_per_company_microusd",
        "int",
        required=False,
        minimum=1,
        maximum=JSON_SAFE_INTEGER_MAX,
    ),
    # New rounds opt in explicitly. Absence preserves the historical rule,
    # including for a round that was already open when this field shipped.
    F(
        "sourcing_cost_eligibility_policy",
        "str",
        required=False,
        choices=(SUCCESSFUL_CALLS_COST_POLICY, *PER_ICP_SUCCESSFUL_CALLS_COST_POLICIES),
    ),
    F(
        "execution_icp_cap_microusd",
        "int",
        required=False,
        minimum=1,
        maximum=JSON_SAFE_INTEGER_MAX,
    ),
    F("infrastructure_retry_cost_policy", "str", required=False,
      choices=(INFRASTRUCTURE_RETRY_COST_POLICY,)),
    # Agent model calls reason and return readable reasoning. Absence keeps
    # every historical round's provider requests unchanged.
    F("reasoning_capture_policy", "str", required=False,
      choices=("full_generated_thinking_v1",)),
    F("training_minimum_icp_coverage_percent", "int", required=False,
      minimum=1, maximum=100),
    F("training_maximum_missing_reasoning_percent", "int", required=False,
      minimum=0, maximum=100),
    F("reasoning_route_registry", "object", required=False),
    F("judge_reasoning_route_registry", "object", required=False),
    F("judge_provider_routing", "object", required=False),
    F("baseline_reasoning_configuration", "object", required=False),
    F("reasoning_baseline_source_sha256", "sha256", required=False),
    F("reasoning_activation_status", "str", required=False, choices=("not_ready",)),
    F("reasoning_activation_reason", "str", required=False,
      choices=("registry_unavailable", "baseline_unready", "flat_policy_required")),
    F("scoring_cap_microusd", "int", minimum=1),
    F("scorer_image_digest", "sha256"),
    F("scorer_image_reference", "str", minimum=1, maximum=512),
    F("baseline_hotkey", "hotkey"),
    F("baseline_source_url", "str", minimum=8, maximum=2048),
    F("runner_hotkeys", "list[hotkey]", minimum=1, maximum=64),
    F("banned_hotkeys", "list[hotkey]", minimum=0, maximum=4096),
    F("reward_constants", "object", fields=REWARD_CONSTANTS_FIELDS),
)


def shadow_replay_baseline_source_matches(configuration: Mapping[str, Any]) -> bool:
    """Recognize only a private saved-output archive bound to its actual digest.

    This does not authorize creation: the service also requires the process's
    explicit pinned round. Live and reward-enabled sources keep the GitHub rule.
    """

    round_id = configuration.get("round_id")
    if (configuration.get("mode") != "shadow"
        or configuration.get("rewards_enabled") is not False
        or not isinstance(round_id, str) or ROUND_ID_RE.fullmatch(round_id) is None
        or round_id[16:17] != "-"):
        return False
    match = re.fullmatch(
        r"https://arena\.invalid/saved-output-replay/"
        r"(?:miner-score-route/(arena-[0-9]{4}-[0-9]{2}-[0-9]{2}(?:-[a-z0-9]{1,16})?)/)?"
        r"([0-9a-f]{64})\.tar\.gz",
        str(configuration.get("baseline_source_url") or ""),
    )
    return bool(
        match and match.group(1) != round_id
        and configuration.get("reasoning_baseline_source_sha256") == "sha256:" + match.group(2)
    )


def validate_round_configuration(document: Any) -> Dict[str, Any]:
    config = validate_document(document, ROUND_CONFIGURATION_FIELDS)
    from lab_arena import contact_policy, integrity, intent_details_policy, quality_policy
    is_integrity = integrity.enabled(config)
    has_contacts = contact_policy.enabled(config)
    has_quality = quality_policy.enabled(config)
    if config.get("company_judgment_policy") != config["scorer_policy"].get("company_judgment_policy"):
        raise ArenaContractError("company judgments require matching scorer policy")
    if config.get("company_judgment_policy") and (
        not is_integrity or has_contacts or has_quality
        or config["scorer_policy"].get("scoring_adapter_version") != "qualification_integrity_v2"
    ):
        raise ArenaContractError("company judgments require legacy company-only integrity policy")
    has_intent_details = intent_details_policy.enabled(config)
    checkpoint_profile = CHECKPOINT_DEADLINE_PROFILES.get(
        config.get("checkpoint_deadline_policy")
    )
    if checkpoint_profile is not None:
        expected_wall, expected_lease = checkpoint_profile
        if config["icp_wall_clock_seconds"] != expected_wall:
            raise ArenaContractError(
                "checkpoint deadline round must freeze its exact wall clock"
            )
        if config["lease_ttl_seconds"] != expected_lease:
            raise ArenaContractError(
                "checkpoint deadline round must freeze its full lease"
            )
    if has_quality and not is_integrity:
        raise ArenaContractError("company quality policy requires integrity policy")
    if has_quality != quality_policy.scorer_enabled(config["scorer_policy"]):
        raise ArenaContractError("company quality policy requires matching scorer policy")
    if has_contacts and not is_integrity:
        raise ArenaContractError("contact policy requires integrity policy")
    if has_intent_details and not is_integrity:
        raise ArenaContractError("intent details policy requires integrity policy")
    if has_intent_details != intent_details_policy.scorer_enabled(
        config["scorer_policy"]
    ):
        raise ArenaContractError(
            "intent details policy requires matching scorer policy"
        )
    expected_adapter = contact_policy.SCORING_ADAPTER if has_contacts else integrity.SCORING_ADAPTER
    if is_integrity:
        if config["scorer_policy"].get("scoring_adapter_version") != expected_adapter:
            raise ArenaContractError("integrity policy requires matching scorer adapter")
    elif contact_policy.integrity_adapter(config["scorer_policy"].get("scoring_adapter_version")):
        raise ArenaContractError("integrity scorer adapter requires matching round policy")
    if "cost_per_company_microusd" in config and config["cost_per_company_microusd"] is None:
        raise ArenaContractError("round cost-per-company cap cannot be null")
    if "promotion_margin" in config and config["promotion_margin"] is None:
        raise ArenaContractError("round promotion margin cannot be null")
    if (
        config.get("sourcing_cost_eligibility_policy")
        in PER_ICP_SUCCESSFUL_CALLS_COST_POLICIES
    ):
        if not is_integrity:
            raise ArenaContractError("per-ICP cost policy requires integrity receipts")
        full_thinking = config.get("reasoning_capture_policy") == "full_generated_thinking_v1"
        expected_icp_cap = (FULL_THINKING_PER_ICP_CAP_MICROUSD if full_thinking
                            else PER_ICP_EXECUTION_CAP_MICROUSD)
        expected_company_cap = (
            expected_icp_cap if config["sourcing_cost_eligibility_policy"]
            == FLAT_PER_ICP_SUCCESSFUL_CALLS_COST_POLICY
            else PER_ICP_QUALIFIED_PAIR_CAP_MICROUSD
        )
        if (
            config.get("execution_icp_cap_microusd")
            != expected_icp_cap
            or config.get("cost_per_company_microusd")
            != expected_company_cap
        ):
            raise ArenaContractError("per-ICP cost policy requires fixed cost limits")
    if (config.get("infrastructure_retry_cost_policy") is not None
        and config.get("sourcing_cost_eligibility_policy") not in PER_ICP_SUCCESSFUL_CALLS_COST_POLICIES):
        raise ArenaContractError("infrastructure retry cost policy requires per-ICP costs")
    capture_policy = config.get("reasoning_capture_policy")
    if "baseline_reasoning_configuration" in config:
        from lab_arena import baseline_reasoning
        try:
            baseline_reasoning.validate(config[baseline_reasoning.FIELD])
        except ValueError as exc:
            raise ArenaContractError("invalid baseline reasoning configuration") from exc
        if capture_policy != "full_generated_thinking_v1":
            raise ArenaContractError("separate baseline reasoning requires full thinking round")
    if "training_maximum_missing_reasoning_percent" in config:
        from lab_arena import training_coverage
        try:
            training_coverage.missing_reasoning_percent_from_configuration(config)
        except ValueError as exc:
            raise ArenaContractError("invalid missing reasoning token allowance") from exc
        if capture_policy != "full_generated_thinking_v1":
            raise ArenaContractError("missing reasoning allowance requires full thinking policy")
    if "training_minimum_icp_coverage_percent" in config:
        from lab_arena import training_coverage
        try:
            training_coverage.percent_from_configuration(config)
        except ValueError as exc:
            raise ArenaContractError("invalid training ICP coverage floor") from exc
        if capture_policy != "full_generated_thinking_v1":
            raise ArenaContractError("training ICP coverage requires full thinking policy")
    if ("reasoning_activation_status" in config) != ("reasoning_activation_reason" in config):
        raise ArenaContractError("reasoning activation status and reason are frozen together")
    if "reasoning_activation_status" in config and (
        config["reasoning_activation_status"] != "not_ready"
        or config["reasoning_activation_reason"] not in (
            "registry_unavailable", "baseline_unready", "flat_policy_required")
    ):
        raise ArenaContractError("invalid reasoning activation status")
    if "reasoning_activation_status" in config and capture_policy is not None:
        raise ArenaContractError("active full thinking cannot be marked not ready")
    if "reasoning_capture_policy" in config and capture_policy != "full_generated_thinking_v1":
        raise ArenaContractError("invalid full thinking policy")
    if capture_policy == "full_generated_thinking_v1":
        if ("reasoning_route_registry" not in config
            or "reasoning_baseline_source_sha256" not in config):
            raise ArenaContractError("full thinking policy requires a frozen route registry")
        if (not isinstance(config["reasoning_baseline_source_sha256"], str)
            or re.fullmatch(r"sha256:[0-9a-f]{64}", config["reasoning_baseline_source_sha256"]) is None):
            raise ArenaContractError("full thinking requires a baseline source digest")
        if re.fullmatch(
            r"https://github\.com/leadpoet/leadpoet-sales-agent/archive/[0-9a-f]{40}\.tar\.gz",
            config["baseline_source_url"],
        ) is None and not shadow_replay_baseline_source_matches(config):
            raise ArenaContractError("full thinking requires a pinned baseline source URL")
        if config.get("sourcing_cost_eligibility_policy") != FLAT_PER_ICP_SUCCESSFUL_CALLS_COST_POLICY:
            raise ArenaContractError("full thinking requires flat per-ICP cost policy")
        if config.get("execution_cap_microusd") != (
            FULL_THINKING_PER_ICP_CAP_MICROUSD * benchmark_icp_count(config)
        ):
            raise ArenaContractError("full thinking requires the fixed total execution cap")
        from lab_arena import reasoning_capture
        try:
            registry = reasoning_capture.validate_registry(config["reasoning_route_registry"])
            if not registry["approved_routes"] or registry["baseline_route"] is None:
                raise ValueError("no approved baseline route")
        except ValueError as exc:
            raise ArenaContractError("invalid full thinking route registry") from exc
    elif ("reasoning_route_registry" in config
          or "reasoning_baseline_source_sha256" in config):
        raise ArenaContractError("reasoning policy and route metadata must be frozen together")
    judge_policy = (config.get("scorer_policy") or {}).get("env_bindings", {}).get(
        JUDGE_REASONING_CAPTURE_BINDING)
    if judge_policy == "full_generated_thinking_v1":
        from lab_arena import reasoning_capture
        try:
            reasoning_capture.validate_judge_registry(
                config.get("judge_reasoning_route_registry", config.get("reasoning_route_registry")),
                config["scorer_policy"])
            if "judge_provider_routing" in config:
                reasoning_capture.validate_judge_provider_routing(
                    config["judge_provider_routing"],
                    config.get("judge_reasoning_route_registry", config.get("reasoning_route_registry")),
                    config["scorer_policy"])
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise ArenaContractError("judge thinking requires its frozen route registry") from exc
    elif "judge_reasoning_route_registry" in config or "judge_provider_routing" in config:
        raise ArenaContractError("judge reasoning policy and registry must be frozen together")
    if (
        "benchmark_disclosure_policy" in config
        and config["benchmark_disclosure_policy"] is None
    ):
        raise ArenaContractError("round benchmark disclosure policy cannot be null")
    if config.get("execution_sequence_policy") and config.get(
        "parallel_twenty_icp_execution"
    ):
        raise ArenaContractError(
            "baseline-first execution cannot use parallel twenty execution"
        )
    if ("network_name" in config) != ("netuid" in config):
        raise ArenaContractError("round network_name and netuid must be supplied together")
    if "network_name" not in config:
        config["network_name"] = "finney"
        config["netuid"] = 71
    if not ROUND_ID_RE.match(config["round_id"]):
        raise ArenaContractError("round_id has an invalid shape")
    benchmark_icp_count(config)
    if config["finalist_count"] != FINALIST_COUNT:
        raise ArenaContractError("the finalist count is a fixed public constant")
    if config["max_attempts_per_assignment"] != MAX_ATTEMPTS_PER_ASSIGNMENT:
        raise ArenaContractError("attempt limit is a fixed public constant")
    if config["runner_slot_ceiling"] > RUNNER_SLOT_CEILING:
        raise ArenaContractError("runner slot ceiling exceeds the public constant")
    if config["max_challengers"] > MAX_CHALLENGERS:
        raise ArenaContractError("max challengers exceeds the public constant")
    call_quotas = dict(config["call_quotas"])
    if tuple(config["providers"]) != PROVIDERS or not any(
        call_quotas == dict(profile) or call_quotas == {**profile, "deepline": 0}
        for profile in EXECUTION_CALL_QUOTA_PROFILES
    ):
        raise ArenaContractError("providers and call quotas are fixed public constants")
    scoring_call_quotas = dict(config["scoring_call_quotas"])
    if not any(
        scoring_call_quotas == dict(profile) or scoring_call_quotas == {**profile, "deepline": 0}
        for profile in SCORING_CALL_QUOTA_PROFILES
    ):
        raise ArenaContractError("scoring call quotas are fixed public constants")
    catalog = config.get("deepline_catalog")
    if catalog is not None:
        from lab_arena.deepline_catalog import CatalogError, validate_catalog
        try:
            catalog = validate_catalog(catalog)
        except CatalogError as exc:
            raise ArenaContractError("invalid Deepline catalog") from exc
        if catalog["allow_people"] != (config.get("contact_policy") == "contacts_v1"):
            raise ArenaContractError("Deepline catalog must match the round contact policy")
    if call_quotas["deepline"] == 0 or scoring_call_quotas["deepline"] == 0:
        if catalog is None or config.get("sourcing_cost_eligibility_policy") not in PER_ICP_SUCCESSFUL_CALLS_COST_POLICIES:
            raise ArenaContractError("budget-only Deepline requires a frozen catalog and per-ICP cost policy")
    if not config["scorer_image_reference"].endswith("@" + config["scorer_image_digest"]):
        raise ArenaContractError("scorer image reference must pin the scorer image digest")
    if not config["baseline_source_url"].startswith("https://"):
        raise ArenaContractError("baseline source URL must use https")
    rewards = config["reward_constants"]
    # ``pool_percent`` is the one adjustable reward setting (LAB_ARENA_POOL_PERCENT,
    # 0..100 by the field bounds); the decay, week length, and window are fixed.
    if (
        rewards["pool_basis"] != LAB_ARENA_POOL_BASIS
        or tuple(rewards["king_pool_share_percent_by_week"]) != KING_POOL_SHARE_PERCENT_BY_WEEK
        or rewards["epochs_per_reward_week"] != EPOCHS_PER_REWARD_WEEK
        or rewards["eligibility_max_epochs"] != ELIGIBILITY_MAX_EPOCHS
    ):
        raise ArenaContractError("reward decay constants are fixed public constants")
    if len(set(config["runner_hotkeys"])) != len(config["runner_hotkeys"]):
        raise ArenaContractError("runner hotkeys have duplicates")
    if len(set(config["banned_hotkeys"])) != len(config["banned_hotkeys"]):
        raise ArenaContractError("banned hotkeys have duplicates")
    if set(config["runner_hotkeys"]) & set(config["banned_hotkeys"]):
        raise ArenaContractError("a banned hotkey cannot run Arena work")
    schedule = config["schedule"]
    ordered = [schedule[spec.name] for spec in STAGE_SCHEDULE_FIELDS if spec.name in schedule]
    if ordered != sorted(ordered) or len(set(ordered)) != len(ordered):
        raise ArenaContractError("stage schedule must be strictly increasing")
    return config


SUBMISSION_COST_PROVIDER_FIELDS = (
    F("kind", "str", choices=ASSIGNMENT_KINDS),
    F("provider", "str", choices=PROVIDERS),
    F("settled_microusd", "int", minimum=0, maximum=JSON_SAFE_INTEGER_MAX),
    F("reserved_or_uncertain_microusd", "int", minimum=0, maximum=JSON_SAFE_INTEGER_MAX),
    F("inflight_calls", "int", minimum=0, maximum=JSON_SAFE_INTEGER_MAX),
    F("uncertain_calls", "int", minimum=0, maximum=JSON_SAFE_INTEGER_MAX),
    F("refused_calls", "int", minimum=0, maximum=JSON_SAFE_INTEGER_MAX),
    F("call_count", "int", minimum=0, maximum=JSON_SAFE_INTEGER_MAX),
    # Optional only for compatibility with the pre-policy aggregate RPC.
    F("successful_microusd", "int", required=False, minimum=0, maximum=JSON_SAFE_INTEGER_MAX),
    F("successful_calls", "int", required=False, minimum=0, maximum=JSON_SAFE_INTEGER_MAX),
    F("success_unresolved_microusd", "int", required=False, minimum=0, maximum=JSON_SAFE_INTEGER_MAX),
    F("success_unresolved_calls", "int", required=False, minimum=0, maximum=JSON_SAFE_INTEGER_MAX),
)

SUBMISSION_COSTS_FIELDS = (
    F("schema_version", "str", choices=(SUBMISSION_COSTS_SCHEMA_VERSION,)),
    F("submission_id", "str", minimum=1, maximum=128),
    F(
        "providers",
        "list[object]",
        minimum=0,
        maximum=len(ASSIGNMENT_KINDS) * len(PROVIDERS),
        fields=SUBMISSION_COST_PROVIDER_FIELDS,
    ),
)


def validate_submission_costs(document: Any) -> Dict[str, Any]:
    """Validate the bounded, aggregate-only submission cost RPC result."""

    costs = validate_document(document, SUBMISSION_COSTS_FIELDS)
    seen = set()
    for row in costs["providers"]:
        key = (row["kind"], row["provider"])
        if key in seen:
            raise ArenaContractError("submission costs contain a duplicate provider row")
        seen.add(key)
        if row["inflight_calls"] + row["uncertain_calls"] > row["call_count"]:
            raise ArenaContractError("submission cost terminal counters exceed call count")
        if row["refused_calls"] > row["call_count"]:
            raise ArenaContractError("submission cost refused calls exceed call count")
        policy_keys = {
            "successful_microusd",
            "successful_calls",
            "success_unresolved_microusd",
            "success_unresolved_calls",
        }
        present_policy_keys = policy_keys.intersection(row)
        if present_policy_keys and present_policy_keys != policy_keys:
            raise ArenaContractError("submission successful-call costs are incomplete")
        if present_policy_keys and (
            row["successful_calls"] + row["success_unresolved_calls"]
            > row["call_count"]
        ):
            raise ArenaContractError("submission successful-call counters exceed call count")
    for kind in ASSIGNMENT_KINDS:
        matching = [row for row in costs["providers"] if row["kind"] == kind]
        for key in (
            "settled_microusd",
            "reserved_or_uncertain_microusd",
            "inflight_calls",
            "uncertain_calls",
            "refused_calls",
            "call_count",
            "successful_microusd",
            "successful_calls",
            "success_unresolved_microusd",
            "success_unresolved_calls",
        ):
            if sum(int(row.get(key, 0)) for row in matching) > JSON_SAFE_INTEGER_MAX:
                raise ArenaContractError("submission cost aggregate exceeds safe integer range")
    return costs


# ---------------------------------------------------------------------------
# Benchmark generation attempt log
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Submission body
# ---------------------------------------------------------------------------

SUBMISSION_CONSENT_FIELDS = (
    F("public_rerun", "bool"),
)
SUBMISSION_CREDIT_RETRY_BODY_FIELDS = (
    F("submission_id", "str", minimum=1, maximum=64),
)
CREDIT_RETRY_STATUSES = frozenset({"queued", "replayed", "no_eligible"})
CREDIT_RETRY_REASONS = frozenset({
    "invalid_request_hash", "submission_unavailable", "stage_unavailable",
    "deadline_unavailable", "deadline_passed", "benchmark_unavailable",
    "no_proved_failures",
})


def validate_submission_credit_retry_body(body: Any) -> Dict[str, Any]:
    document = validate_document(body, SUBMISSION_CREDIT_RETRY_BODY_FIELDS)
    if not SUBMISSION_ID_RE.fullmatch(document["submission_id"]):
        raise ArenaContractError("submission_id has an invalid shape")
    return document


def validate_credit_retry_result(value: Any) -> Dict[str, Any]:
    """Return only the bounded public receipt, never private run evidence."""
    if not isinstance(value, Mapping):
        raise ArenaContractError("credit retry result invalid")
    status, count = value.get("status"), value.get("requeued_count")
    if (
        not isinstance(status, str) or status not in CREDIT_RETRY_STATUSES
        or type(count) is not int or not 0 <= count <= 20
        or (status == "no_eligible" and count != 0)
        or (status != "no_eligible" and count == 0)
    ):
        raise ArenaContractError("credit retry result invalid")
    result = {"status": status, "requeued_count": count}
    if status == "no_eligible":
        reason = value.get("reason")
        if not isinstance(reason, str) or reason not in CREDIT_RETRY_REASONS:
            raise ArenaContractError("credit retry reason invalid")
        result["reason"] = reason
    return result

SUBMISSION_PRESIGN_BODY_FIELDS = (
    F("source_size_bytes", "int", minimum=1, maximum=10 * 1024 * 1024),
    F("source_content_md5", "str", required=False, minimum=24, maximum=24),
    F("consent", "object", fields=SUBMISSION_CONSENT_FIELDS),
)
SUBMISSION_FINALIZE_BODY_FIELDS = (
    F("submission_id", "str", minimum=1, maximum=64),
    F("source_ref", "str", minimum=1, maximum=512),
    F("source_size_bytes", "int", minimum=1, maximum=10 * 1024 * 1024),
    F("credentials", "object", fields=(
        F("openrouter_api_key", "str", minimum=16, maximum=4096),
        F("openrouter_management_key", "str", minimum=16, maximum=4096),
        F("deepline_api_key", "str", minimum=16, maximum=4096),
        F("scrapingdog_api_key", "str", required=False, minimum=16, maximum=4096),
    )),
)


def validate_source_content_md5(value: Any) -> str:
    """Return one canonical base64-encoded 128-bit transport checksum."""

    if not isinstance(value, str):
        raise ArenaContractError("source_content_md5 must be base64 MD5")
    try:
        decoded = base64.b64decode(value, validate=True)
    except (ValueError, TypeError):
        raise ArenaContractError("source_content_md5 must be base64 MD5") from None
    if len(decoded) != 16 or base64.b64encode(decoded).decode("ascii") != value:
        raise ArenaContractError("source_content_md5 must be base64 MD5")
    return value


def validate_submission_presign_body(body: Any) -> Dict[str, Any]:
    """Validate transport facts before the Arena permits one source upload."""

    document = validate_document(body, SUBMISSION_PRESIGN_BODY_FIELDS)
    checksum = document.get("source_content_md5")
    if checksum is not None:
        validate_source_content_md5(checksum)
    consent = document["consent"]
    if consent.get("public_rerun") is not True:
        raise ArenaContractError("public_rerun consent must be true")
    return document


def validate_submission_finalize_body(body: Any) -> Dict[str, Any]:
    """Validate the facts repeated after the source upload."""

    document = validate_document(body, SUBMISSION_FINALIZE_BODY_FIELDS)
    if document["credentials"].get("scrapingdog_api_key") is None and (
        "scrapingdog_api_key" in document["credentials"]
    ):
        raise ArenaContractError("$.credentials.scrapingdog_api_key must be a string")
    if not SUBMISSION_ID_RE.match(document["submission_id"]):
        raise ArenaContractError("submission_id has an invalid shape")
    if not re.match(r"^arena/[A-Za-z0-9._:-]{1,64}/sources/[A-Za-z0-9._:-]{1,64}\.tar\.gz$", document["source_ref"]):
        raise ArenaContractError("source_ref has an invalid shape")
    return document


# ---------------------------------------------------------------------------
# Scorer policy and scoring plan (section 12.1)
# ---------------------------------------------------------------------------

SCORE_NORMALIZATION_BINDING = "ARENA_SCORE_NORMALIZATION"
AVAILABLE_INTENT_CAP_NORMALIZATION = "available_intent_cap_v1"
FIT_FP_CLASSIFICATION_BINDING = "ARENA_FIT_FP_CLASSIFICATION"
FIT_RECEIPT_AUTHORITY = "company_fit_receipt_v1"
PROVIDER_OBSERVATION_HANDOFF_BINDING = "ARENA_PROVIDER_OBSERVATION_HANDOFF"
AUTHENTICATED_PROVIDER_OBSERVATION_HANDOFF = "authenticated_first_observed_v1"
JUDGE_REASONING_CAPTURE_BINDING = "ARENA_JUDGE_REASONING_CAPTURE_POLICY"
JUDGE_PROVIDER_ROUTES_BINDING = "ARENA_JUDGE_PROVIDER_ROUTES"
JUDGE_REQUEST_OPTIONS_BINDING = "ARENA_JUDGE_REQUEST_OPTIONS"
JUDGE_REASONING_EXCEPTIONS_BINDING = "ARENA_JUDGE_REASONING_EXCEPTIONS"


def validate_judge_request_option(option: Any, *, model: str,
                                  industry_model: Optional[str]) -> None:
    """Validate existing model options and the optional frozen industry ceiling."""
    fields = {"reasoning", "max_output_tokens"}
    if not isinstance(option, dict) or set(option) not in (fields, fields | {"industry_max_output_tokens"}):
        raise ValueError("invalid judge request option")
    maximum, mode = option["max_output_tokens"], option["reasoning"]
    if type(maximum) is not int or not 1 <= maximum <= 32768 or not isinstance(mode, dict):
        raise ValueError("invalid judge request option")
    if not ((set(mode) == {"effort"} and mode["effort"] in {"minimal", "low", "medium", "high", "xhigh", "max"})
            or (set(mode) == {"enabled"} and mode["enabled"] is True)
            or (set(mode) == {"max_tokens"} and type(mode["max_tokens"]) is int and 1 <= mode["max_tokens"] < maximum)):
        raise ValueError("invalid judge request option")
    if "industry_max_output_tokens" in option:
        industry_maximum = option["industry_max_output_tokens"]
        if (not industry_model or model != industry_model or type(industry_maximum) is not int
                or not maximum < industry_maximum <= 32768):
            raise ValueError("invalid industry judge output ceiling")


def judge_request_max_output_tokens(option: Mapping[str, Any], *, model: str,
                                    industry_model: Optional[str], operation_id: str,
                                    parameters: Optional[Mapping[str, Any]] = None,
                                    role: Optional[str] = None) -> int:
    """Select one frozen ceiling for preparation, broker admission and registry checks.

    Only registry validation supplies a trusted policy role. Dispatch identifies
    the native tool-free industry packet, never a caller role or schema name alone.
    Existing options without the extra field retain their exact model ceiling.
    """
    validate_judge_request_option(option, model=model, industry_model=industry_model)
    maximum = option["max_output_tokens"]
    if "industry_max_output_tokens" not in option or operation_id != "openrouter.chat":
        return maximum
    if role is not None:
        return option["industry_max_output_tokens"] if role == "industry_evidence_review" else maximum
    try:
        if not isinstance(parameters, Mapping) or parameters.get("model") != industry_model or parameters.get("tools"):
            return maximum
        fmt = parameters["response_format"]
        declaration, schema = fmt["json_schema"], fmt["json_schema"]["schema"]
        if declaration.get("name") != "industry_proposal":
            return maximum
        messages = parameters["messages"]
        if (not isinstance(messages, list) or len(messages) < 3
                or messages[0].get("role") != "system"
                or any(message.get("role") != "user" for message in messages[1:])):
            return maximum
        metadata = json.loads(messages[1]["content"])
        if (set(metadata["criterion"]) != {"industry", "subindustry", "product_service"}
                or set(metadata["company_locator"]) != {"name", "website", "linkedin"}
                or any(not isinstance(value, str) for section in ("criterion", "company_locator")
                       for value in metadata[section].values())
                or not isinstance(metadata["evaluation_date"], str)):
            return maximum
        pages = []
        for message in messages[2:]:
            sources = json.loads(message["content"])["untrusted_source_pages"]
            if not isinstance(sources, list) or not sources:
                return maximum
            pages.extend(sources)
        if any(not isinstance(page["source_id"], str) or not page["source_id"]
               or not isinstance(page["source_url"], str) or not page["source_url"].startswith("https://")
               or not isinstance(page["spans"], list) or not page["spans"] for page in pages):
            return maximum
        from copy import deepcopy
        from qualification.scoring.industry_classification import SCHEMA, prepare
        source_shapes, offsets, prefixes = {}, {}, set()
        for page in pages:
            source_id = page["source_id"]
            if source_id in source_shapes and source_shapes[source_id]["source_url"] != page["source_url"]:
                return maximum
            source_shapes[source_id] = {"source_id": source_id, "source_url": page["source_url"],
                                        "body": page["spans"][0]["text"]}
            for span in page["spans"]:
                match = re.fullmatch(r"([0-9a-f]{16}):([A-Za-z0-9_.-]{1,120}):(0|[1-9][0-9]*):(0|[1-9][0-9]*)", span["span_id"])
                if (not match or match[2] != source_id or int(match[3]) != offsets.get(source_id, 0)
                        or int(match[4]) - int(match[3]) != len(span["text"].encode("utf-8"))):
                    return maximum
                offsets[source_id] = int(match[4])
                prefixes.add(match[1])
        if len(prefixes) != 1:
            return maximum
        # Reuse native date, locator, source-ID and absolute-URL checks with
        # one retained span per source. Do not rebuild the packet digest or
        # source authority: the native resolver remains the grounding gate.
        prepare(metadata["criterion"], metadata["company_locator"], list(source_shapes.values()),
                evaluation_date=metadata["evaluation_date"])
        spans = [span for page in pages for span in page["spans"]]
        ids = [span["span_id"] for span in spans]
        if (not ids or len(ids) != len(set(ids))
                or any(not isinstance(span["span_id"], str) or not span["span_id"]
                       or not isinstance(span["text"], str) or not span["text"] for span in spans)):
            return maximum
        # This module is pure schema/packet code: no scorer runtime, provider
        # client or environment is imported. Reuse its native schema rather
        # than maintaining a second industry response validator here.
        expected = deepcopy(SCHEMA)
        if "research_query" in schema["properties"]:
            expected["properties"]["research_query"] = {"type": "string", "maxLength": 300}
            expected["required"].append("research_query")
        # The reviewed facts-before-verdict request may tighten this string.
        if (schema["properties"]["reason"].get("minLength") == 1
                and "minLength" not in expected["properties"]["reason"]):
            expected["properties"]["reason"]["minLength"] = 1
        expected["properties"]["evidence_span_ids"]["items"]["enum"] = ids
        if fmt != {"type": "json_schema", "json_schema": {
                "name": "industry_proposal", "strict": True, "schema": expected}}:
            return maximum
        return option["industry_max_output_tokens"]
    except (KeyError, TypeError, ValueError, AttributeError):
        # A malformed packet cannot grant the larger frozen allowance. It
        # retains the model ceiling, which the broker checks before spending.
        return maximum


def validate_judge_reasoning_exceptions(raw: Any, models: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """Only the quality-gated proprietary industry workflow may lack full text.

    This grants no route approval. Sol retains its existing host routing; every
    other frozen model still requires its exact reviewed reasoning route.
    """
    try:
        exceptions = json.loads(raw)
        model = "openai/gpt-6.1-sol"
        allowed_roles = (["industry_evidence_review"],
                         ["industry_evidence_review", "industry_research_controller"])
        if not isinstance(exceptions, dict) or set(exceptions) != {model}:
            raise ValueError
        entry = exceptions[model]
        if (not isinstance(entry, dict) or set(entry) != {"roles", "reason"}
                or entry["roles"] not in allowed_roles or not isinstance(entry["reason"], str)
                or re.fullmatch(r"[a-z][a-z0-9_]{1,79}", entry["reason"]) is None):
            raise ValueError
        if models is not None and sorted(role for role, value in models.items() if value == model) != entry["roles"]:
            raise ValueError
        return exceptions
    except (TypeError, ValueError, KeyError, AttributeError):
        raise ArenaContractError("invalid frozen judge reasoning exceptions") from None


def judge_reasoning_exceptions(policy: Mapping[str, Any]) -> Dict[str, Any]:
    bindings = policy.get("env_bindings") or {}
    raw = bindings.get(JUDGE_REASONING_EXCEPTIONS_BINDING)
    if raw is None:
        return {}
    if bindings.get(JUDGE_REASONING_CAPTURE_BINDING) != "full_generated_thinking_v1":
        raise ArenaContractError("judge reasoning exceptions require frozen thinking policy")
    return validate_judge_reasoning_exceptions(raw, policy.get("judge_models") or {})

SCORER_POLICY_FIELDS = (
    F("schema_version", "str", choices=(SCORER_POLICY_SCHEMA_VERSION,)),
    F("scoring_adapter_version", "str", minimum=1, maximum=64),
    F("company_quality_policy", "str", required=False, choices=("company_quality_v1",)),
    F("company_judgment_policy", "str", required=False, choices=("company_judgment_v1",)),
    F("signal_judgment_policy", "str", required=False, choices=("signal_judgment_v1",)),
    F("evidence_judgment_policy", "str", required=False, choices=("evidence_judgment_v2",)),
    F("intent_details_policy", "str", required=False, choices=("intent_details_v1",)),
    F("fp_penalty_points", "float", minimum=0, maximum=10),
    F("fp_unverified_primary_penalty_points", "float", minimum=0, maximum=10),
    F("fp_penalty_icp_floor", "float", minimum=-100, maximum=0),
    F("company_cap_rule", "str", choices=("icp_max_companies",)),
    F("max_scored_companies", "int", minimum=0, maximum=50),
    F("judge_models", "object"),
    F("provider_profile", "str", minimum=1, maximum=64),
    F("pre_slice_rule", "str", choices=("first_n_model_order",)),
    F("employee_bucket_rule", "str", choices=("lab_relaxed_buckets",)),
    F("env_bindings", "object"),
)


def validate_scorer_policy(document: Any) -> Dict[str, Any]:
    policy = validate_document(document, SCORER_POLICY_FIELDS)
    if policy.get("signal_judgment_policy") and policy.get("company_judgment_policy") != "company_judgment_v1":
        raise ArenaContractError("signal judgments require company judgment reuse")
    if policy.get("evidence_judgment_policy") and policy.get("signal_judgment_policy") != "signal_judgment_v1":
        raise ArenaContractError("evidence judgments require signal judgment reuse")
    if policy.get("company_judgment_policy") and (policy.get("company_quality_policy") or policy["scoring_adapter_version"] != "qualification_integrity_v2"):
        raise ArenaContractError("legacy company judgments require company-only integrity scoring")
    if policy.get("company_quality_policy") and policy["scoring_adapter_version"] not in ("qualification_integrity_v2", "qualification_contacts_v3"):
        raise ArenaContractError("company quality requires integrity scoring")
    if policy.get("company_quality_policy") and policy["max_scored_companies"] != 0:
        raise ArenaContractError("company quality requires scoring all assigned company slots")
    if (
        policy.get("intent_details_policy")
        and policy["scoring_adapter_version"]
        not in ("qualification_integrity_v2", "qualification_contacts_v3")
    ):
        raise ArenaContractError("intent details requires integrity scoring")
    for key, value in policy["env_bindings"].items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise ArenaContractError("env_bindings must map strings to strings")
    from qualification import company_input_contract
    if company_input_contract.BINDING in policy["env_bindings"]:
        if policy["env_bindings"][company_input_contract.BINDING] != company_input_contract.POLICY:
            raise ArenaContractError("unsupported Arena company input contract")
    evidence_policy = policy.get("evidence_judgment_policy", "")
    if policy["env_bindings"].get("ARENA_EVIDENCE_JUDGMENT_POLICY", evidence_policy) != evidence_policy:
        raise ArenaContractError("evidence reuse binding differs from frozen policy")
    capture = policy["env_bindings"].get(JUDGE_REASONING_CAPTURE_BINDING)
    routes_raw = policy["env_bindings"].get(JUDGE_PROVIDER_ROUTES_BINDING)
    exceptions = judge_reasoning_exceptions(policy)
    full_models = None
    if capture is not None or routes_raw is not None:
        if capture != "full_generated_thinking_v1" or not routes_raw:
            raise ArenaContractError("judge thinking requires a frozen policy and provider routes")
        required_roles = {
            "company_fit_reverification", "intent_signal_judge", "intent_details_review",
            "intent_three_stage_stage3", "intent_fetched_evidence", "role_batch_check",
            "industry_evidence_review",
        }
        if (not required_roles <= set(policy["judge_models"])
                or any(not isinstance(v, str) or not v.strip() for v in policy["judge_models"].values())):
            raise ArenaContractError("judge thinking requires every frozen model role")
        full_models = set(policy["judge_models"].values()) - set(exceptions)
        try:
            routes = json.loads(routes_raw)
        except (TypeError, ValueError):
            raise ArenaContractError("invalid judge provider routes") from None
        if (not isinstance(routes, dict) or set(routes) != full_models
                or any(not isinstance(v, str) or not v.strip() or len(v) > 128 for v in routes.values())):
            raise ArenaContractError("judge provider routes must cover the frozen model roles")
    options_raw = policy["env_bindings"].get(JUDGE_REQUEST_OPTIONS_BINDING)
    if options_raw is not None:
        try:
            options = json.loads(options_raw)
            if capture != "full_generated_thinking_v1" or not isinstance(options, dict) or set(options) != full_models:
                raise ValueError
            for model, option in options.items():
                validate_judge_request_option(option, model=model,
                    industry_model=policy["judge_models"].get("industry_evidence_review"))
        except (TypeError, ValueError, KeyError):
            raise ArenaContractError("invalid frozen judge request options") from None
    if SCORE_NORMALIZATION_BINDING in policy["env_bindings"]:
        if policy["env_bindings"][SCORE_NORMALIZATION_BINDING] != AVAILABLE_INTENT_CAP_NORMALIZATION:
            raise ArenaContractError("unsupported score normalization")
        if policy["scoring_adapter_version"] not in ("qualification_integrity_v2", "qualification_contacts_v3"):
            raise ArenaContractError("intent score normalization requires integrity scoring")
    if FIT_FP_CLASSIFICATION_BINDING in policy["env_bindings"]:
        if policy["env_bindings"][FIT_FP_CLASSIFICATION_BINDING] != FIT_RECEIPT_AUTHORITY:
            raise ArenaContractError("unsupported fit FP classification")
        if policy["scoring_adapter_version"] not in ("qualification_integrity_v2", "qualification_contacts_v3"):
            raise ArenaContractError("fit receipt FP classification requires integrity scoring")
    if PROVIDER_OBSERVATION_HANDOFF_BINDING in policy["env_bindings"]:
        if (
            policy["env_bindings"][PROVIDER_OBSERVATION_HANDOFF_BINDING]
            != AUTHENTICATED_PROVIDER_OBSERVATION_HANDOFF
        ):
            raise ArenaContractError("unsupported provider observation handoff")
        if not policy.get("intent_details_policy"):
            raise ArenaContractError(
                "provider observation handoff requires intent details"
            )
    return policy


# One work item per accepted run. Plain row identifiers link it to the output.
SCORING_WORK_ITEM_FIELDS = (
    F("scored_run_id", "str", minimum=1, maximum=128),
    F("icp_position", "int", minimum=0, maximum=MAX_BENCHMARK_ICP_COUNT - 1),
    F("submission_id", "str", minimum=1, maximum=64),
    F("output_ref", "str", minimum=1, maximum=512),
)

SCORING_PLAN_FIELDS = (
    F("schema_version", "str", choices=(SCORING_PLAN_SCHEMA_VERSION,)),
    F("round_id", "str", minimum=6, maximum=64),
    F("stage", "int", minimum=1, maximum=2),
    F(
        "execution_sequence_policy",
        "str",
        required=False,
        choices=(BASELINE_SCORED_FIRST_POLICY,),
    ),
    F("work_items", "list[object]", fields=SCORING_WORK_ITEM_FIELDS, minimum=0, maximum=MAX_BENCHMARK_ICP_COUNT * (MAX_CHALLENGERS + 1)),
    F("incomplete_rows", "list[object]", required=False, fields=(
        F("submission_id", "str", minimum=1, maximum=64),
        F("icp_position", "int", minimum=0, maximum=MAX_BENCHMARK_ICP_COUNT - 1),
        F("cause", "str", choices=TERMINAL_CAUSES),
    ), minimum=0, maximum=MAX_BENCHMARK_ICP_COUNT * (MAX_CHALLENGERS + 1)),
    F("zero_rows", "list[object]", fields=(
        F("submission_id", "str", minimum=1, maximum=64),
        F("icp_position", "int", minimum=0, maximum=MAX_BENCHMARK_ICP_COUNT - 1),
        F("cause", "str", choices=TERMINAL_CAUSES),
    ), minimum=0, maximum=MAX_BENCHMARK_ICP_COUNT * (MAX_CHALLENGERS + 1)),
)


def validate_scoring_plan(document: Any, configuration: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    plan = validate_document(document, SCORING_PLAN_FIELDS)
    positions = set(
        execution_positions(
            int(plan["stage"]), plan.get("execution_sequence_policy"), configuration
        )
    )
    seen_runs: set = set()
    seen_positions: set = set()
    for item in plan["work_items"]:
        position_key = (item["submission_id"], int(item["icp_position"]))
        if int(item["icp_position"]) not in positions:
            raise ArenaContractError("work item is outside its stage")
        if item["scored_run_id"] in seen_runs or position_key in seen_positions:
            raise ArenaContractError("duplicate work item")
        seen_runs.add(item["scored_run_id"])
        seen_positions.add(position_key)
    for item in list(plan["zero_rows"]) + list(plan.get("incomplete_rows") or []):
        position_key = (item["submission_id"], int(item["icp_position"]))
        if int(item["icp_position"]) not in positions or position_key in seen_positions:
            raise ArenaContractError("zero row is duplicate or outside its stage")
        seen_positions.add(position_key)
    return plan


# ---------------------------------------------------------------------------
# Run result
# ---------------------------------------------------------------------------

CHECKPOINT_TRANSITION_REASONS = (
    "unchanged",
    "rejected",
    "unresolved",
    "changed_accepted",
    "missing_accepted",
    "mixed",
)
CHECKPOINT_TRANSITION_FIELDS = (
    F("schema_version", "int", choices=(CHECKPOINT_TRANSITION_SCHEMA_VERSION,)),
    F("event", "str", choices=("checkpoint_transition",)),
    F("reason", "str", choices=CHECKPOINT_TRANSITION_REASONS),
    F("checkpoint_count", "int", minimum=0, maximum=5),
    F("final_count", "int", minimum=0, maximum=5),
    F("rejected_count", "int", minimum=0, maximum=5),
    F("unresolved_count", "int", minimum=0, maximum=5),
    F("changed_count", "int", minimum=0, maximum=5),
    F("missing_count", "int", minimum=0, maximum=5),
    F("checkpoint_sha256", "sha256"),
    F("final_sha256", "sha256"),
)


def validate_checkpoint_transition(document: Any) -> Dict[str, Any]:
    """Validate one payload-free, informational model checkpoint summary."""

    result = validate_document(document, CHECKPOINT_TRANSITION_FIELDS)
    reductions = {
        "rejected": result["rejected_count"],
        "unresolved": result["unresolved_count"],
        "changed_accepted": result["changed_count"],
        "missing_accepted": result["missing_count"],
    }
    removed_count = sum(reductions.values())
    if result["checkpoint_count"] != result["final_count"] + removed_count:
        raise ArenaContractError("checkpoint transition counts do not balance")
    active_reasons = [reason for reason, count in reductions.items() if count]
    expected_reason = (
        "unchanged"
        if not active_reasons
        else active_reasons[0]
        if len(active_reasons) == 1
        else "mixed"
    )
    if result["reason"] != expected_reason:
        raise ArenaContractError("checkpoint transition reason does not match counts")
    same_hash = result["checkpoint_sha256"] == result["final_sha256"]
    if same_hash != (removed_count == 0):
        raise ArenaContractError("checkpoint transition hashes do not match counts")
    return result


RUN_RESULT_FIELDS = (
    F("schema_version", "str", choices=(RUN_RESULT_SCHEMA_VERSION,)),
    # The completion RPC stamps this binding for failed partial judgments.
    F("company_judgment_completion_request_hash", "sha256", required=False),
    # The gateway overwrites this bounded diagnostic after its accepted replay.
    F("company_judgment_consumed_indexes", "list[int]", minimum=0, maximum=5, required=False),
    F(
        "resource_summary",
        "object",
        fields=(
            F("wall_seconds", "float", minimum=0),
            F("cpu_seconds", "float", minimum=0),
            F("max_rss_bytes", "int", minimum=0),
            F("stdout_bytes", "int", minimum=0),
            F("stderr_bytes", "int", minimum=0),
            F("provider_call_count", "int", minimum=0),
            # Refusal visibility is diagnostic; these counters do not set scores.
            F("provider_refusal_count", "int", minimum=0, required=False),
            F("provider_local_refusal_count", "int", minimum=0, required=False),
            F("provider_unresolved_failure_count", "int", minimum=0, required=False),
            F("worker_observations", "object", required=False, fields=(
                F("status", "str", choices=("stored", "unavailable")),
                F("observation_count", "int", minimum=0),
                F("local_refusal_count", "int", minimum=0),
                F("complete", "bool"),
                F("payload_sha256", "sha256", required=False),
            )),
            # Optional audit metadata, never an identity/admission requirement.
            F("validator_source_commit", "str", maximum=64, required=False),
            F("validator_source_origin", "str", maximum=32, required=False),
            F("validator_source_dirty", "str", maximum=16, required=False),
            F("gateway_claim_source_commit", "str", maximum=64, required=False),
            F("grading_image_digest", "sha256", required=False),
            F("grading_image_reference", "str", minimum=1, maximum=512, required=False),
            F("runtime_image_digest", "sha256", required=False),
            F("runtime_image_reference", "str", minimum=1, maximum=512, required=False),
            F("web_egress", "object", required=False, fields=(
                F("policy_version", "str", choices=(PROXY_EXECUTION_VERSION,)),
                F("worker_slot", "int", minimum=0, maximum=250),
                F("exit_fingerprint", "str", minimum=16, maximum=16),
                F("connection_count", "int", minimum=0),
                F("upload_bytes", "int", minimum=0),
                F("download_bytes", "int", minimum=0),
                F("failure_count", "int", minimum=0),
                F("active_limit_rejection_count", "int", minimum=0, required=False),
                F("total_limit_rejection_count", "int", minimum=0, required=False),
                F("byte_limit_rejection_count", "int", minimum=0, required=False),
                F("cleanup_block_rejection_count", "int", minimum=0, required=False),
            )),
        ),
    ),
    F("started_at", "iso8601"),
    F("finished_at", "iso8601"),
    F("terminal_status", "str", choices=("accepted", "model_timeout", "invalid_output", "budget_exhausted", "credential_error", "model_error", "provider_error", "judge_error", "judge_timeout")),
    F(
        "checkpoint_transition",
        "object",
        required=False,
        fields=CHECKPOINT_TRANSITION_FIELDS,
    ),
    F(
        "failure_diagnostic",
        "object",
        required=False,
        fields=(
            F("stage", "str", choices=FAILURE_DIAGNOSTIC_STAGES),
            F("error_class", "str", choices=FAILURE_DIAGNOSTIC_ERROR_CLASSES),
            F(
                "reason",
                "str",
                required=False,
                choices=(
                    "source_blocked",
                    "malformed_response",
                    "invalid_final_checkpoint",
                    "no_valid_checkpoint",
                    "invalid_json",
                    "output_schema_mismatch",
                    "output_contract_violation",
                    "provider_error",
                    "provider_credit_exhausted",
                    "provider_authentication_failed",
                    "admission_budget_interrupted",
                    "unexpected_verifier_error",
                    "unknown",
                ),
            ),
        ),
    ),
)


def validate_run_result(document: Any) -> Dict[str, Any]:
    """Validate the small worker result carried by an authenticated completion."""

    result = validate_document(document, RUN_RESULT_FIELDS)
    if "checkpoint_transition" in result:
        result["checkpoint_transition"] = validate_checkpoint_transition(
            result["checkpoint_transition"]
        )
    return result


# ---------------------------------------------------------------------------
# Reward basis (section 13.4)
# ---------------------------------------------------------------------------

REWARD_BASIS_FIELDS = (
    F("schema_version", "str", choices=(REWARD_BASIS_SCHEMA_VERSION,)),
    F("round_id", "str", minimum=6, maximum=64),
    F("published_at", "iso8601"),
    F("effective_reward_epoch", "int", minimum=0),
    F("king_hotkey", "str", maximum=48),
    F("king_outcome", "str", choices=KING_OUTCOMES),
    F("king_start_epoch", "int", minimum=0),
    F("reward_constants", "object", fields=REWARD_CONSTANTS_FIELDS),
    # Historical bases omit this field and retain their original full share.
    # New bases sign either the full factor or the one-time account-fallback
    # factor; no other multiplier is valid.
    F(
        "champion_reward_factor_ppm",
        "int",
        required=False,
        choices=(500_000, 1_000_000),
    ),
    F("reward_basis_hash", "sha256", required=False),
    F("signature", "object", required=False),
)

REWARD_BASIS_V2_FIELDS = (
    F("schema_version", "str", choices=(REWARD_BASIS_V2_SCHEMA_VERSION,)),
) + REWARD_BASIS_FIELDS[1:] + (
    F("slot_policy", "object"),
    F("reward_slots", "any"),
)


def validate_reward_basis(document: Any) -> Dict[str, Any]:
    is_v2 = isinstance(document, Mapping) and document.get("schema_version") == REWARD_BASIS_V2_SCHEMA_VERSION
    basis = validate_document(document, REWARD_BASIS_V2_FIELDS if is_v2 else REWARD_BASIS_FIELDS)
    if basis["king_outcome"] == "no_king":
        if basis["king_hotkey"] != "":
            raise ArenaContractError("no_king outcome cannot name a king")
    else:
        require_hotkey(basis["king_hotkey"], "king_hotkey")
    if is_v2:
        # One slot validator serves the gateway, host validator and signer.
        from leadpoet_canonical.lab_arena_rewards import (
            LabArenaRewardError,
            validate_reward_basis as validate_canonical_reward_basis,
        )
        try:
            validate_canonical_reward_basis(basis)
        except LabArenaRewardError as exc:
            raise ArenaContractError(str(exc)) from exc
    if "reward_basis_hash" in basis:
        verify_hashed_document(basis, "reward_basis_hash")
    return basis


def finalize_reward_basis(document: Mapping[str, Any]) -> Dict[str, Any]:
    unsigned = {k: v for k, v in document.items() if k not in ("reward_basis_hash", "signature")}
    validate_reward_basis(unsigned)
    return hashed_document(unsigned, "reward_basis_hash")


# ---------------------------------------------------------------------------
# Provider call identity
# ---------------------------------------------------------------------------

def provider_call_identity(
    *,
    assignment_id: str,
    attempt: int,
    icp_position: int,
    action_sequence: int,
    operation_id: str,
    request_hash: str,
) -> str:
    """Worker-owned call identity; the model supplies no identity field.

    The identity is per attempt: a retried attempt is its own run with its own
    lease, quota, and ledger lineage, so its calls never collide with the
    entries of the attempt it replaces.
    """

    return document_hash(
        {
            "call": PROVIDER_CALL_SCHEMA_VERSION,
            "assignment_id": str(assignment_id),
            "attempt": int(attempt),
            "icp_position": int(icp_position),
            "action_sequence": int(action_sequence),
            "operation_id": str(operation_id),
            "request_hash": require_sha256(request_hash, "request_hash"),
        }
    )
