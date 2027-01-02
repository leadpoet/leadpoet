"""Production wiring from the environment for the service, runner, and admin
entrypoints (labarena.md sections 4, 15.1, 16). Imported lazily by the
scripts so ``--help`` and the boundary tests never touch AWS, the chain, or
Supabase. Secret values are read from the environment and passed into
objects that never print them.
"""

from __future__ import annotations

import atexit
import base64
import json
import os
import re
import shlex
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from lab_arena import broker as broker_module, chain as chain_module, code_review, contracts, images, reasoning_capture, runtime, scorer_image_access, scoring_provider_compat, signing, training_capture, training_coverage
from lab_arena.api import create_app
from lab_arena.credentials import CredentialManager
from lab_arena.service import (
    DEFAULT_BASELINE_SOURCE_URL,
    DEFAULT_STAGE_MINUTES,
    ArenaService,
    RoundDefaults,
    S3ObjectStore,
    ServiceConfig,
    ServiceError,
)
from lab_arena.source_bundle import MAX_SOURCE_ARCHIVE_BYTES
from lab_arena import collection_logging
from lab_arena import collection_rewards
from lab_arena.store import ArenaStore, PostgrestTransport
from lab_arena.submission_runtime import SubmissionProviderKeys
from lab_arena.code_review_runtime import SubmissionCodeReviewer
from lab_arena.review_route_preflight import ReviewRoutePreflight
from lab_arena.runtime_host import parallel_memory_capacity, prepare_scoring_host
from lab_arena.scoring_startup import prepare_validator_scoring


_DIRECT_URLOPEN = urllib.request.build_opener(urllib.request.ProxyHandler({})).open


def _required(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ServiceError("environment %s is required" % name, 500)
    return value


def _baseline_source_url_from_environment(mode: str) -> str:
    """Pin live daily rounds while allowing explicit shadow candidates."""

    configured = os.environ.get("LAB_ARENA_BASELINE_SOURCE_URL", "").strip()
    if configured and not configured.startswith("https://"):
        raise ServiceError("LAB_ARENA_BASELINE_SOURCE_URL must use https", 500)
    if mode == "live" and configured and configured != DEFAULT_BASELINE_SOURCE_URL:
        raise ServiceError("LAB_ARENA_BASELINE_SOURCE_URL is not the promoted lab source", 500)
    return configured or DEFAULT_BASELINE_SOURCE_URL


def baseline_promoter_from_environment():
    """Repository-scoped host Git access; no credential enters a miner run."""

    from lab_arena.promotion import GitPromoter

    environment = {}
    repository = "https://github.com/leadpoet/leadpoet-sales-agent.git"
    key_path = os.environ.get("LAB_ARENA_GIT_SSH_KEY_PATH", "").strip()
    token = os.environ.get("LAB_ARENA_GITHUB_TOKEN", "").strip()
    if key_path and token:
        raise ServiceError("promotion_credentials_ambiguous", 500)
    if key_path:
        key = Path(key_path)
        if not key.is_absolute() or key.is_symlink() or not key.is_file():
            raise ServiceError("promotion_ssh_key_invalid", 500)
        if key.stat().st_mode & 0o077:
            raise ServiceError("promotion_ssh_key_permissions_invalid", 500)
        repository = "git@github.com:leadpoet/leadpoet-sales-agent.git"
        environment["GIT_SSH_COMMAND"] = (
            "ssh -i %s -o IdentitiesOnly=yes -o BatchMode=yes "
            "-o StrictHostKeyChecking=yes -o ConnectTimeout=15"
        ) % shlex.quote(str(key))
    elif token:
        authorization = base64.b64encode(
            ("x-access-token:" + token).encode("utf-8")
        ).decode("ascii")
        environment.update({
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
            "GIT_CONFIG_VALUE_0": "Authorization: Basic " + authorization,
        })
    work_dir = os.environ.get("LAB_ARENA_PROMOTION_WORK_DIR", "").strip()
    return GitPromoter(
        repository,
        work_dir or Path.home() / ".cache" / "leadpoet" / "arena-promotion.git",
        git_environment=environment,
    )


def fetch_public_source_archive(url: str, max_bytes: int) -> bytes:
    """Download one public HTTPS archive without credentials or proxy state."""

    if not str(url).startswith("https://"):
        raise ServiceError("baseline source URL must use https", 500)
    limit = min(int(max_bytes), MAX_SOURCE_ARCHIVE_BYTES)
    request = urllib.request.Request(
        str(url), headers={"Accept": "application/gzip, application/octet-stream"}
    )
    try:
        with _DIRECT_URLOPEN(request, timeout=60.0) as response:
            if int(getattr(response, "status", 200)) != 200:
                raise ServiceError("baseline source download failed", 503)
            final_url = str(getattr(response, "geturl", lambda: url)())
            if not final_url.startswith("https://"):
                raise ServiceError("baseline source redirect must use https", 500)
            declared = response.headers.get("Content-Length")
            if declared is not None and int(declared) > limit:
                raise ServiceError("baseline source archive is too large", 500)
            data = response.read(limit + 1)
    except ServiceError:
        raise
    except Exception as exc:
        raise ServiceError("baseline source download failed", 503) from exc
    if not 1 <= len(data) <= limit:
        raise ServiceError("baseline source archive is too large", 500)
    return data


class ChainReadsAdapter:
    """The service's chain reads over ``ArenaChain`` plus the epoch cutover."""

    def __init__(self, arena_chain: chain_module.ArenaChain) -> None:
        self._chain = arena_chain
        self._cutover = None

    def finalized_head(self):
        return self._chain.finalized_head()

    def metagraph(self, finalized: bool = True, *, refresh: bool = False):
        if refresh:
            return self._chain.metagraph(finalized=finalized, refresh=True)
        return self._chain.metagraph(finalized=finalized)

    def metagraph_at(self, block: int):
        return self._chain.metagraph_at(block)

    def current_settlement_epoch(self) -> int:
        if self._cutover is None:
            self._cutover = chain_module.load_arena_cutover()
        # Read the five scheduler fields in one `state_queryStorageAt` instead
        # of one RPC each. Every chain call on this adapter runs under the
        # single `_SerializedClient` lock, so each extra round-trip here is
        # time every other chain read on the process waits for. This is the
        # hottest chain read the service has: `public_current` calls it on
        # every `GET /arena/v1/current`. `read_subnet_epoch_snapshot` pins the
        # batch to the same reference hash as the per-field loop, and falls
        # back to that loop when the client or node lacks the batch RPC.
        return chain_module.current_settlement_epoch(
            self._chain, self._cutover, batch_storage=True
        )

    def muse_boundary_age(self, start: int):
        from Leadpoet.utils.subnet_epoch import read_subnet_epoch_snapshot
        from datetime import datetime, timezone

        head = self._chain.finalized_head()
        digest = self._chain.finalized_block_hash(start, head=head)
        boundary = read_subnet_epoch_snapshot(self._chain.epoch_subtensor(), netuid=71, block_hash=digest)
        if boundary.current_block != start or boundary.last_epoch_block != start:
            raise ValueError("incorrect Muse review boundary")
        opened = datetime.fromisoformat(boundary.observed_at.replace("Z", "+00:00"))
        return head.number - start, int(datetime.now(timezone.utc).timestamp()) - int(opened.timestamp())

    def accepted_weight_epoch_scope(self) -> Mapping[str, Any]:
        """Current finalized epoch bounds used to prevent premature snapshots."""

        if self._cutover is None:
            self._cutover = chain_module.load_arena_cutover()
        snapshot = chain_module.finalized_epoch_snapshot(self._chain)
        return {
            "genesis_hash": snapshot.network_genesis_hash,
            "epoch": int(snapshot.settlement_epoch_id(self._cutover)),
            "valid_from_block": int(snapshot.last_epoch_block),
            "valid_until_block": int(snapshot.next_epoch_block) - 1,
        }

    def hotkeys_owned_by_same_coldkey(self, hotkey: str) -> List[str]:
        snapshot = self._chain.metagraph()
        uid = chain_module.uid_for_hotkey(snapshot, hotkey)
        if uid is None:
            return []
        return chain_module.hotkeys_owned_by_coldkey(snapshot, snapshot.coldkeys[uid])

    def uid_for_hotkey(self, hotkey: str) -> Optional[int]:
        return chain_module.uid_for_hotkey(self._chain.metagraph(), hotkey)

    def validator_permit_hotkeys(self) -> List[str]:
        snapshot = self._chain.metagraph()
        return [hotkey for hotkey, permit in zip(snapshot.hotkeys, snapshot.validator_permit) if permit]


def banned_hotkeys_from_environment() -> List[str]:
    """Operator-provided ban snapshot: a JSON list at LAB_ARENA_BANNED_HOTKEYS_PATH."""

    path = os.environ.get("LAB_ARENA_BANNED_HOTKEYS_PATH", "").strip()
    if not path:
        return []
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(document, list):
        raise ServiceError("banned hotkeys snapshot must be a JSON list", 500)
    return [str(item) for item in document]


def _daily_cutoff_hour_from_environment() -> Optional[int]:
    """LAB_ARENA_DAILY_CUTOFF_UTC: each daily cutoff hour (0..23), default 00:00 UTC."""

    raw = os.environ.get("LAB_ARENA_DAILY_CUTOFF_UTC", "0").strip() or "0"
    if raw.lower() == "disabled":
        return None
    try:
        value = int(raw)
    except ValueError:
        raise ServiceError("LAB_ARENA_DAILY_CUTOFF_UTC must be an integer hour", 500) from None
    if value < 0 or value > 23:
        raise ServiceError("LAB_ARENA_DAILY_CUTOFF_UTC must be between 0 and 23", 500)
    return value


def _stage_minutes_from_environment(
    *, mode: str, network_name: str, netuid: int, rewards_enabled: bool
) -> Mapping[str, int]:
    """Read a complete, testnet-only stage schedule override."""

    raw = os.environ.get("LAB_ARENA_STAGE_MINUTES", "").strip()
    defaults = dict(DEFAULT_STAGE_MINUTES)
    if not raw:
        return defaults
    if (
        mode != "shadow"
        or network_name != "test"
        or int(netuid) != 401
        or rewards_enabled
    ):
        raise ServiceError(
            "LAB_ARENA_STAGE_MINUTES is allowed only for reward-disabled shadow testnet 401",
            500,
        )
    try:
        document = json.loads(raw)
    except (TypeError, ValueError):
        raise ServiceError("LAB_ARENA_STAGE_MINUTES must be valid JSON", 500) from None
    if not isinstance(document, dict) or set(document) != set(defaults):
        raise ServiceError(
            "LAB_ARENA_STAGE_MINUTES must contain every stage and no extra stages",
            500,
        )
    schedule: dict[str, int] = {}
    for name, maximum in defaults.items():
        value = document[name]
        if (
            not isinstance(value, int)
            or isinstance(value, bool)
            or value < 1
            or value > maximum
        ):
            raise ServiceError(
                "LAB_ARENA_STAGE_MINUTES values must be positive integers within native bounds",
                500,
            )
        schedule[name] = value
    return schedule


def _pool_percent_from_environment() -> int:
    """The king's pool as a percent of total emissions: LAB_ARENA_POOL_PERCENT, default 30, integer 0..100."""

    raw = os.environ.get("LAB_ARENA_POOL_PERCENT", "").strip()
    if not raw:
        return int(contracts.LAB_ARENA_POOL_PERCENT)
    try:
        value = int(raw)
    except ValueError as exc:
        raise ServiceError("LAB_ARENA_POOL_PERCENT must be an integer percent", 500) from exc
    if not 0 <= value <= 100:
        raise ServiceError("LAB_ARENA_POOL_PERCENT must be within 0..100", 500)
    return value


def _benchmark_icp_count_from_environment() -> int:
    raw = os.environ.get("LAB_ARENA_BENCHMARK_ICP_COUNT", "").strip()
    try:
        value = int(raw) if raw else contracts.DEFAULT_BENCHMARK_ICP_COUNT
    except ValueError:
        raise ServiceError("LAB_ARENA_BENCHMARK_ICP_COUNT must be an integer", 500) from None
    if not 2 <= value <= contracts.MAX_BENCHMARK_ICP_COUNT:
        raise ServiceError("LAB_ARENA_BENCHMARK_ICP_COUNT must be within 2..100", 500)
    return value


def _promotion_margin_from_environment() -> float:
    raw = os.environ.get("LAB_ARENA_PROMOTION_MARGIN", "").strip()
    try:
        value = float(raw) if raw else contracts.DEFAULT_PROMOTION_MARGIN
    except ValueError:
        raise ServiceError("LAB_ARENA_PROMOTION_MARGIN must be a number", 500) from None
    if not 0 <= value <= 100:
        raise ServiceError("LAB_ARENA_PROMOTION_MARGIN must be within 0..100", 500)
    return value


def _training_coverage_from_environment() -> int:
    raw = os.environ.get("LAB_ARENA_TRAINING_MINIMUM_ICP_COVERAGE_PERCENT", "").strip()
    try:
        value = int(raw) if raw else training_coverage.NEW_ROUND_PERCENT
        return training_coverage.percent_from_configuration({training_coverage.SETTING: value})
    except ValueError:
        raise ServiceError("LAB_ARENA_TRAINING_MINIMUM_ICP_COVERAGE_PERCENT must be an integer within 1..100", 500) from None


def _missing_reasoning_from_environment() -> int:
    raw = os.environ.get("LAB_ARENA_TRAINING_MAXIMUM_MISSING_REASONING_PERCENT", "").strip()
    try:
        value = int(raw) if raw else training_coverage.NEW_MISSING_REASONING_PERCENT
        return training_coverage.missing_reasoning_percent_from_configuration(
            {training_coverage.MISSING_REASONING_SETTING: value})
    except ValueError:
        raise ServiceError("LAB_ARENA_TRAINING_MAXIMUM_MISSING_REASONING_PERCENT must be an integer within 0..100", 500) from None


def _rewards_enabled_from_environment() -> bool:
    """Freeze LAB_ARENA_REWARDS_ENABLED into each new live round."""

    raw = os.environ.get("LAB_ARENA_REWARDS_ENABLED", "false").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ServiceError("LAB_ARENA_REWARDS_ENABLED must be true or false", 500)


def _weekly_slot_decay_enabled_from_environment() -> bool:
    """Roll out parsing to validators before issuing the new signed tenure."""
    raw = os.environ.get("LAB_ARENA_WEEKLY_SLOT_DECAY_ENABLED", "false").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ServiceError("LAB_ARENA_WEEKLY_SLOT_DECAY_ENABLED must be true or false", 500)


def _max_challengers_from_environment() -> int:
    """LAB_ARENA_MAX_CHALLENGERS: the admitted challenger ceiling per round, 1..MAX_CHALLENGERS."""

    raw = os.environ.get("LAB_ARENA_MAX_CHALLENGERS", "").strip()
    if not raw:
        return contracts.DEFAULT_MAX_CHALLENGERS
    try:
        value = int(raw)
    except ValueError:
        raise ServiceError("LAB_ARENA_MAX_CHALLENGERS must be an integer", 500) from None
    if value < 1 or value > contracts.MAX_CHALLENGERS:
        raise ServiceError("LAB_ARENA_MAX_CHALLENGERS must be between 1 and %d" % contracts.MAX_CHALLENGERS, 500)
    return value


def _runner_hotkeys_from_environment() -> tuple[str, ...]:
    runners = tuple(
        item.strip()
        for item in os.environ.get("LAB_ARENA_RUNNER_HOTKEYS", "").split(",")
        if item.strip()
    )
    if not runners:
        raise ServiceError("environment LAB_ARENA_RUNNER_HOTKEYS is required", 500)
    return runners


def _max_image_bytes_from_environment() -> int:
    """LAB_ARENA_MAX_IMAGE_BYTES: compressed size ceiling of the trusted scorer."""

    raw = os.environ.get("LAB_ARENA_MAX_IMAGE_BYTES", "").strip()
    if not raw:
        return images.DEFAULT_MAX_IMAGE_BYTES
    try:
        value = int(raw)
    except ValueError:
        raise ServiceError("LAB_ARENA_MAX_IMAGE_BYTES must be an integer", 500) from None
    if value < 1:
        raise ServiceError("LAB_ARENA_MAX_IMAGE_BYTES must be positive", 500)
    return value


def _openrouter_shared_concurrency_from_environment() -> int:
    raw = os.environ.get("LAB_ARENA_OPENROUTER_MAX_CONCURRENCY", "").strip()
    if not raw:
        return broker_module.OPENROUTER_SHARED_GATE_DEFAULT_MAX
    try:
        value = int(raw)
    except ValueError:
        raise ServiceError(
            "LAB_ARENA_OPENROUTER_MAX_CONCURRENCY must be an integer", 500
        ) from None
    if not 1 <= value <= broker_module.OPENROUTER_SHARED_GATE_MAX:
        raise ServiceError(
            "LAB_ARENA_OPENROUTER_MAX_CONCURRENCY must be from 1 to 200", 500
        )
    return value


def registry_client_from_environment() -> images.RegistryClient:
    """Create the read-only client for the organizer's trusted scorer image."""

    repository = os.environ.get("LAB_ARENA_REGISTRY_REPOSITORY", "").strip()
    username = os.environ.get("LAB_ARENA_REGISTRY_USERNAME", "").strip()
    password = os.environ.get("LAB_ARENA_REGISTRY_PASSWORD", "")
    registry_host = images.parse_repository(repository)[0] if repository else ""
    ecr_match = re.fullmatch(
        r"([0-9]{12})\.dkr\.ecr\.([a-z0-9-]+)\.amazonaws\.com", registry_host
    )
    ecr_credentials = None
    ecr_expires_at = 0.0

    def credentials_for(host: str):
        nonlocal ecr_credentials, ecr_expires_at
        if username and password and registry_host and host == registry_host:
            return (username, password)
        if ecr_match and host == registry_host:
            if ecr_credentials is None or time.time() >= ecr_expires_at - 300:
                import boto3

                response = boto3.client("ecr", region_name=ecr_match.group(2)).get_authorization_token(
                    registryIds=[ecr_match.group(1)]
                )
                authorization = (response.get("authorizationData") or [])[0]
                decoded = base64.b64decode(str(authorization["authorizationToken"]), validate=True).decode("utf-8")
                ecr_credentials = tuple(decoded.split(":", 1))
                expires_at = authorization.get("expiresAt")
                ecr_expires_at = float(expires_at.timestamp()) if hasattr(expires_at, "timestamp") else float(expires_at or 0)
                if len(ecr_credentials) != 2 or not all(ecr_credentials):
                    raise ServiceError("ECR authorization token is invalid", 500)
            return ecr_credentials
        return None

    return images.RegistryClient(credentials=credentials_for)


def _shadow_replay_score_compat_round_id(
    service: ArenaService, round_row: Mapping[str, Any],
) -> Optional[str]:
    """Bind host-funded compatibility routing to one frozen replay source."""

    configuration = round_row.get("configuration_doc") or {}
    replay = getattr(service, "_saved_output_replay", None)
    if not isinstance(configuration, Mapping) or not isinstance(replay, Mapping):
        return None
    round_id = round_row.get("round_id")
    archive_hash = replay.get("archive_hash")
    if (
        not isinstance(round_id, str)
        or service.config.mode != "shadow"
        or service.config.pinned_round_id != round_id
        or service.config.defaults.rewards_enabled is not False
        or service.config.defaults.baseline_source_url
        != configuration.get("baseline_source_url")
        or configuration.get("mode") != "shadow"
        or configuration.get("rewards_enabled") is not False
        or replay.get("score_provider_route")
        != scoring_provider_compat.COMPATIBILITY_VERSION
        or not isinstance(replay.get("source_round"), str)
        or contracts.ROUND_ID_RE.fullmatch(replay["source_round"]) is None
        or not isinstance(archive_hash, str)
        or re.fullmatch(r"sha256:[0-9a-f]{64}", archive_hash) is None
        or configuration.get("baseline_source_url")
        != (
            scoring_provider_compat.SHADOW_REPLAY_ROUTE_PREFIX
            + replay["source_round"] + "/"
            + archive_hash.removeprefix("sha256:") + ".tar.gz"
        )
    ):
        return None
    return round_id


def build_service_from_environment(mode: str):
    """Construct the production service and its FastAPI app from the environment."""

    supabase_url = _required("LAB_ARENA_SUPABASE_URL")
    service_key = os.environ.get("LAB_ARENA_SERVICE_KEY", "").strip()
    if not service_key:
        raise ServiceError("environment LAB_ARENA_SERVICE_KEY is required", 500)
    transport = PostgrestTransport(
        supabase_url,
        service_key=service_key,
    )
    store = ArenaStore(transport)
    objects = S3ObjectStore(
        _required("LAB_ARENA_BUCKET"),
        region_name=os.environ.get("AWS_REGION"),
        prefix=os.environ.get("LAB_ARENA_OBJECT_PREFIX", ""),
    )
    chain_config = chain_module.ArenaChainConfig(endpoint=_required("LAB_ARENA_CHAIN_ENDPOINT"), netuid=int(os.environ.get("LAB_ARENA_NETUID", "71")), network_name=os.environ.get("LAB_ARENA_NETWORK", "finney"), request_timeout_seconds=int(os.environ.get("LAB_ARENA_CHAIN_TIMEOUT_SECONDS", "30")))
    arena_chain = chain_module.ArenaChain(chain_config, chain_module.connect_substrate(chain_config))
    atexit.register(arena_chain.close)  # the websocket threads would otherwise hold the process open at exit
    chain_reads = ChainReadsAdapter(arena_chain)
    provider_keys = {
        "openrouter": _required("LAB_ARENA_OPENROUTER_API_KEY"),
        "scrapingdog": _required("LAB_ARENA_SCRAPINGDOG_API_KEY"),
        "deepline": _required("LAB_ARENA_DEEPLINE_API_KEY"),
    }
    # Use the same private bucket/prefix with a separate, short I/O budget.
    # Evidence failure must not hold a provider request for the SDK's default
    # network retries. Embedded object stores retain their existing contract.
    capture_objects = objects
    if getattr(objects, "_client", None) is not None:
        try:
            import boto3
            from botocore.config import Config

            capture_objects = S3ObjectStore(
                _required("LAB_ARENA_BUCKET"),
                prefix=os.environ.get("LAB_ARENA_OBJECT_PREFIX", ""),
                client=boto3.client(
                    "s3", region_name=os.environ.get("AWS_REGION"),
                    config=Config(
                        signature_version="s3v4", connect_timeout=0.5,
                        read_timeout=0.5,
                        retries={"total_max_attempts": 1, "mode": "standard"},
                    ),
                ),
            )
        except Exception:
            capture_objects = None
    request_capture = training_capture.RequestCapture(capture_objects)
    from lab_arena.internal_capture import InternalCapture

    internal_capture = InternalCapture(capture_objects)

    def capture_provider_request(document, *, secrets=()):
        return request_capture.prepare(document, secrets=(*provider_keys.values(), *secrets))
    credential_key_id = os.environ.get("LAB_ARENA_CREDENTIAL_KMS_KEY_ID", "").strip()
    # A missing miner vault must not interrupt baseline rebenchmarking. New
    # miner admission fails closed until the vault is configured.
    credential_manager = CredentialManager(kms_key_id=credential_key_id) if credential_key_id else None
    submission_keys = SubmissionProviderKeys(
        store=store, credentials=credential_manager, organizer_keys=provider_keys
    )
    runners = _runner_hotkeys_from_environment()
    # The trusted scorer remains an organizer-owned internal image. Miner and
    # baseline agents enter as source archives and need no registry account.
    registry = registry_client_from_environment()
    image_rules = images.ImageRules(max_image_bytes=_max_image_bytes_from_environment())
    try:
        scorer = images.resolve_image(registry, images.parse_reference(_required("LAB_ARENA_SCORER_IMAGE")), image_rules)
    except images.ImageError as exc:
        raise ServiceError("scorer_image_unresolved:%s" % exc.rule_id, 500) from exc
    finally:
        registry.close()
    trusted_repository = os.environ.get("LAB_ARENA_REGISTRY_REPOSITORY", "").strip()
    try:
        image_access = (
            scorer_image_access.ecr_provider_from_repository(
                trusted_repository, rules=image_rules
            )
            if trusted_repository
            else None
        )
    except scorer_image_access.ScorerImageAccessError:
        raise ServiceError("scorer_image_access_configuration_invalid", 500) from None
    rewards_enabled = _rewards_enabled_from_environment()
    defaults = RoundDefaults(
        runner_hotkeys=runners,
        # Each eligible validator derives its declaration from its own proxy
        # inventory. The gateway publishes one common maximum for all of them.
        runner_slot_ceiling=contracts.RUNNER_SLOT_CEILING,
        benchmark_icp_count=_benchmark_icp_count_from_environment(),
        promotion_margin=_promotion_margin_from_environment(),
        parallel_twenty_icp_execution=True,
        per_icp_cost_policy=True,
        flat_per_icp_cost_policy=True,
        baseline_hotkey=_required("LAB_ARENA_BASELINE_HOTKEY"),
        baseline_source_url=_baseline_source_url_from_environment(mode),
        max_challengers=_max_challengers_from_environment(),
        stage_minutes=_stage_minutes_from_environment(
            mode=mode,
            network_name=chain_config.network_name,
            netuid=chain_config.netuid,
            rewards_enabled=rewards_enabled,
        ),
        daily_cutoff_hour_utc=_daily_cutoff_hour_from_environment(),
        scorer_image_digest=scorer.image_digest,
        scorer_image_reference=str(scorer.reference),
        pool_percent=_pool_percent_from_environment(),
        rewards_enabled=rewards_enabled,
        integrity_from=os.environ.get("LAB_ARENA_INTEGRITY_FROM") or None,
        # Contacts are retired for new competition rounds. Frozen historical
        # configurations still select their original contact scorer.
        contacts_from=None,
        company_quality_from=os.environ.get("LAB_ARENA_COMPANY_QUALITY_FROM") or None,
        company_judgment_from=os.environ.get("LAB_ARENA_COMPANY_JUDGMENT_FROM") or None,
        signal_judgment_from=os.environ.get("LAB_ARENA_SIGNAL_JUDGMENT_FROM") or None,
        evidence_judgment_cache=True,
        intent_details_from=os.environ.get("LAB_ARENA_INTENT_DETAILS_FROM") or None,
        reasoning_capture_from=os.environ.get("LAB_ARENA_REASONING_CAPTURE_FROM") or None,
        training_minimum_icp_coverage_percent=_training_coverage_from_environment(),
        training_maximum_missing_reasoning_percent=_missing_reasoning_from_environment(),
        reasoning_baseline_source_sha256=os.environ.get("LAB_ARENA_REASONING_BASELINE_SOURCE_SHA256") or None,
        reasoning_baseline_source_url=os.environ.get("LAB_ARENA_REASONING_BASELINE_SOURCE_URL") or None,
        benchmark_disclosure_from=os.environ.get("LAB_ARENA_BENCHMARK_DISCLOSURE_FROM") or None,
        execution_sequence_from=os.environ.get(
            "LAB_ARENA_EXECUTION_SEQUENCE_FROM"
        ) or "2026-09-22T00:00:00Z",
    )

    # The catalog is organizer-held runtime state. It is not published in a
    # round and the baseline model never becomes an allowlist for miners.
    price_table = broker_module.fetch_openrouter_price_table()
    openrouter_shared_gate = broker_module.OpenRouterSharedGate(
        _openrouter_shared_concurrency_from_environment()
    )

    def key_for(provider: str) -> str:
        """Return one organizer-supplied key by provider name."""

        secret = provider_keys.get(provider)
        if not secret:
            raise broker_module.BrokerError("broker_unavailable")
        return secret

    def broker_factory(service: ArenaService, round_row: Mapping[str, Any]) -> broker_module.Broker:
        host_shadow_route_round_id = _shadow_replay_score_compat_round_id(
            service, round_row,
        )
        configuration = round_row.get("configuration_doc") or {}
        replay = getattr(service, "_saved_output_replay", None)
        route_requested = (
            isinstance(replay, Mapping)
            and replay.get("score_provider_route")
            == scoring_provider_compat.COMPATIBILITY_VERSION
        )
        frozen_route_marker = (
            isinstance(configuration, Mapping)
            and str(configuration.get("baseline_source_url") or "").startswith(
                scoring_provider_compat.SHADOW_REPLAY_ROUTE_PREFIX
            )
        )
        if (route_requested or frozen_route_marker) and host_shadow_route_round_id is None:
            raise broker_module.BrokerError("broker_unavailable")
        # Preserve the frozen role map: only newly opted-in industry review
        # uses its bounded regional route. Old rounds keep their own routing.
        judge_models = dict((configuration.get("scorer_policy") or {}).get("judge_models") or {})
        return broker_module.Broker(
            store=store, key_for=key_for, judge_models=judge_models,
            price_table=price_table, transport=broker_module.HttpxProviderTransport(),
            capture_request=capture_provider_request,
            lease_ttl_seconds=int(round_row["configuration_doc"]["lease_ttl_seconds"]),
            credential_for=submission_keys.credential_for,
            funding_source_for=submission_keys.funding_source_for,
            provider_funding_source_for=(
                submission_keys.provider_funding_source_for
            ),
            champion_score_for=submission_keys.champion_score_for,
            retry_miner_credential_for=(
                submission_keys.retry_miner_credential_for
            ),
            mark_provider_fallback=submission_keys.mark_provider_fallback,
            provider_restart_required_for=(
                submission_keys.provider_restart_required_for
            ),
            openrouter_shared_gate=openrouter_shared_gate,
            host_shadow_score_compat_round_id=host_shadow_route_round_id,
            host_shadow_score_compat_source_round_id=(
                replay["source_round"] if host_shadow_route_round_id else None
            ),
        )

    def deepline_catalog_source(*, allow_people: bool = False) -> Mapping[str, Any]:
        # Discovery is organizer-owned and happens once per frozen round. No
        # submitted code receives credentials or chooses the upstream URL.
        from lab_arena.deepline_catalog import fetch_catalog
        import httpx
        with httpx.Client(timeout=30.0, follow_redirects=False) as client:
            def read_json(url: str, headers: Mapping[str, str]) -> Mapping[str, Any]:
                with client.stream("GET", url, headers={
                    "Authorization": "Bearer " + provider_keys["deepline"],
                    **dict(headers),
                }) as response:
                    response.raise_for_status()
                    chunks = []
                    size = 0
                    for chunk in response.iter_bytes():
                        size += len(chunk)
                        if size > 32 * 1024 * 1024:
                            raise ServiceError("deepline_catalog_too_large", 503)
                        chunks.append(chunk)
                    document = json.loads(b"".join(chunks))
                    if not isinstance(document, dict):
                        raise ServiceError("deepline_catalog_invalid", 503)
                    return document
            return fetch_catalog(read_json=read_json, allow_people=allow_people)

    def daily_icp_source(*, set_id: int, active_at: datetime) -> Mapping[str, Any]:
        del active_at  # the database function uses its own UTC statement time
        return store.current_daily_icp_set(set_id)

    # The current paid reviewer must not start against a database that lacks
    # atomic route selection and both bounded recovery reservation policies.
    store.code_review_schema(require_refusal_fallback=True, require_invalid_review_budget=True,
                             require_prospective_primary=True, require_prospective_alternate=True)
    store.submission_replacement_schema(require_per_round_cutoff=True)
    def market_payout_store():
        # Validate the same service scope and supplier policy as the buying path.
        # Only invoked by collection issuance when tool-market live mode is on.
        from lab_arena.tool_market.config import load_config
        from lab_arena.tool_market.store import ToolMarketStore
        if not load_config().enabled:
            raise ValueError("tool market disabled")
        return ToolMarketStore(transport)

    logging_bans = collection_logging.BannedHotkeys(store.collection_logging_banned_hotkeys)

    def banned_hotkeys() -> List[str]:
        # The operator's file plus every hotkey caught storing prompts.
        return sorted({*banned_hotkeys_from_environment(), *logging_bans()})

    config = ServiceConfig(
        mode=mode, store=store, object_store=objects, training_object_store=capture_objects, signer=None, chain=chain_reads, verify_signature=chain_module.verify_hotkey_signature,
        daily_icp_source=daily_icp_source,
        deepline_catalog_source=deepline_catalog_source,
        # Approved routes are pinned locally and never inferred from a live catalog.
        reasoning_registry_source=reasoning_capture.load_registry,
        banned_hotkeys_source=banned_hotkeys, broker_factory=broker_factory, defaults=defaults,
        baseline_source_fetcher=fetch_public_source_archive,
        credential_manager=credential_manager,
        code_reviewer=SubmissionCodeReviewer(
            store=store, objects=objects, credential_for=submission_keys.code_review_key,
            price_table=price_table, transport=broker_module.HttpxProviderTransport(),
            similarity_references_for=lambda row: service.submission_similarity_references(row),
            capture=internal_capture,
            prospective_primary_model=code_review.PROSPECTIVE_REVIEW_MODEL,
            prospective_alternate_model=code_review.PROSPECTIVE_ALTERNATE_MODEL,
        ),
        review_route_preflight=ReviewRoutePreflight(),
        network_name=chain_config.network_name,
        netuid=chain_config.netuid,
        collection_emission_valuation=lambda block: collection_rewards.emission_valuation(arena_chain, block),
        market_payout_store=(market_payout_store if mode == "live" and
                             os.environ.get("LEADPOET_TOOL_MARKET_MODE", "").strip() == "live" else None),
        weekly_slot_decay_enabled=_weekly_slot_decay_enabled_from_environment(),
        scorer_image_access=image_access,
        reward_signer_factory=lambda: signing.KmsSigner(_required("LAB_ARENA_SIGNING_KEY_ID"), region_name=os.environ.get("AWS_REGION")),
        baseline_promoter_factory=baseline_promoter_from_environment,
        accepted_burn_hotkey=(
            os.environ.get("LAB_ARENA_BURN_HOTKEY", "").strip()
            or os.environ.get("EXPECTED_BURN_TARGET_HOTKEY", "").strip()
            or (
                "5FNVgRnrxMibhcBGEAaajGrYjsaCn441a5HuGUBUNnxEBLo9"
                if chain_config.network_name != "test" else ""
            )
        ),
        # The canonical gateway env and restart controls live here across
        # releases. Root operator commands and the ec2-user driver must share
        # the same inode; Path.home() would split their lock namespaces.
        publication_lock_dir=Path(os.environ.get(
            "LAB_ARENA_PUBLICATION_LOCK_DIR",
            "/home/ec2-user/.config/leadpoet",
        )),
    )
    service = ArenaService(config)
    app = create_app(service)
    return service, app


def _report_proxy_exclusions(inventory, operational_logger):
    for excluded in inventory.excluded_workers:
        print("Arena proxy worker excluded: %s" % excluded.diagnostic, flush=True)
        if operational_logger is not None:
            fields = {"phase": "proxy_preflight", "reason": "proxy_worker_excluded",
                      "operation": excluded.operation_code,
                      "error_class": "ProxyWorkerPreflightError"}
            if excluded.http_status is not None:
                fields["http_status"] = excluded.http_status
            operational_logger.emit("validator.error", fields)


def build_runner_from_environment(args, *, keypair=None, operational_logger=None):
    # Keep the CLI readiness check and real scoring setup on the same path.
    # This runs only inside the retryable scoring loop, never the weight loop.
    round_id = str(getattr(args, "round_id", "") or "").strip() or None
    if round_id is not None and contracts.ROUND_ID_RE.fullmatch(round_id) is None:
        raise ServiceError("round_id_invalid", 400)
    from lab_arena import runner as runner_module
    from lab_arena.proxy_workers import ProxyWorkerPool

    startup = prepare_validator_scoring(
        args,
        environment=os.environ,
        prepare_host=prepare_scoring_host,
        memory_capacity=parallel_memory_capacity,
    )
    proxy_pool = ProxyWorkerPool(startup.verified_proxies)
    print("Arena proxy workers verified: proxies=%d; execution_slots=%d; native_coordinator=1" % (
        startup.verified_proxies.webshare_worker_count, startup.parallelism), flush=True)
    _report_proxy_exclusions(startup.verified_proxies, operational_logger)

    if keypair is None:
        from bittensor_wallet import Wallet

        wallet_arguments = {"name": args.wallet_name, "hotkey": args.hotkey_name}
        wallet_path = str(getattr(args, "wallet_path", "") or "").strip()
        if wallet_path:
            wallet_arguments["path"] = wallet_path
        wallet = Wallet(**wallet_arguments)
        keypair = wallet.hotkey
    runner_root = Path(args.work_dir).absolute()
    sandbox_work = runner_root / "sandboxes"
    runs_work = runner_root / "runs"
    config = runtime.RuntimeConfig(runsc_path=Path(args.runsc_path), work_dir=sandbox_work)
    sandbox_runtime = runtime.RunscRuntime(config)
    identity = runner_module.RunnerIdentity(hotkey=keypair.ss58_address, sign=lambda message: keypair.sign(message.encode("utf-8")).hex())
    # Only the common trusted Python/scorer image is materialized. Miner code
    # arrives as a bounded source archive under its active execution lease.
    from lab_arena.cache_retention import workspace_cache_lock

    # Keep this shared lease until the runner closes. Maintenance needs the
    # exclusive lease before it can remove reproducible cache entries.
    cache_lock = workspace_cache_lock(runner_root, exclusive=False)
    try:
        cache = runner_module.ImageCache(runner_root / "images", runner_module.registry_image_exporter(registry_client_from_environment()))
        api = runner_module.HttpArenaApiClient(args.api_base_url)
        source_cache = runner_module.SourceCache(
            runner_root / "sources", api.source
        )
        runner_config = runner_module.RunnerConfig(
            round_id=round_id, identity=identity, api=api, sandbox_runtime=sandbox_runtime, image_cache=cache, source_cache=source_cache,
            work_dir=runs_work, workspace_cache_lock=cache_lock, max_parallel_runs=startup.parallelism, proxy_worker_pool=proxy_pool,
            claim_poll_seconds=max(5, int(getattr(args, "poll_seconds", 30))),
            operational_logger=operational_logger,
        )
        if round_id is not None:
            api.round(round_id)
            runner_config.evaluation_date = round_id.replace("arena-", "")[:10]
        runner = runner_module.Runner(runner_config)
        if operational_logger is not None:
            usable, quarantined = runner._capacity_snapshot()
            fields = {"phase": "scoring_setup", "ready_slots": startup.parallelism,
                      "proxy_count": startup.verified_proxies.webshare_worker_count,
                      "usable_slots": usable, "quarantined_slots": quarantined}
            operational_logger.state(scoring_state="ready", progress=True,
                                     ready_slots=startup.parallelism, proxy_count=fields["proxy_count"],
                                     usable_slots=usable, quarantined_slots=quarantined)
            operational_logger.emit("validator.ready", fields)
        return runner
    except BaseException:
        cache_lock.close()
        raise
