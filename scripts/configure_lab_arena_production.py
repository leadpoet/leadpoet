#!/usr/bin/env python3
"""Safely prepare or apply the fixed Lab Arena production environment.

Secret documents are read and changed locally with a named temporary operator
profile. Documents and scoped keys stay in memory and never travel through SSH.
Only runner-wallet operations use SSH. The fixed validator credential KMS guard
also permits its existing explicitly selected IAM role session.
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

GATEWAY_HOST = "ec2-user@52.91.135.79"
VALIDATOR_HOST = "ec2-user@leadpoet-validator-ssm"
GATEWAY_SECRET = "leadpoet/prod/gateway/env"
VALIDATOR_SECRET = "leadpoet/prod/validator/env"
RANKED_HARNESS_KEY = "LAB_ARENA_RANKED_HARNESS"
RANKED_HARNESS_PATH = (
    "/home/ec2-user/.local/share/leadpoet/collection/pilot/paid/"
    "experiment-inputs/ranked-prospecting/"
    "eb6e0f79399c87782ad12f0c1749a2e66efb9736/harness/campaign-fixtures"
)
P_PANEL_HARNESS_KEY = "LAB_ARENA_P_PANEL_HARNESS"
P_PANEL_HARNESS_PATH = (
    "/home/ec2-user/.local/share/leadpoet/collection/pilot/paid/"
    "experiment-inputs/p-panel/"
    "72ed44fa16d32900b12ee345972a1f7391830255"
)
DEFAULT_SSH_KEY = Path.home() / ".ssh" / "leadpoet-2026-07-28.pem"
AUTH_ENV = "LEADPOET_LAB_ARENA_PRODUCTION_APPLY"
KNOWN_ACCOUNTS = frozenset({"187445349696", "493765492819"})
IAM_ACCOUNT = "493765492819"
VALIDATOR_IAM_ROLE = "leadpoet-validator-s3-cloudwatch-role"
VALIDATOR_IAM_POLICY = "leadpoet-research-lab-kms-sign-and-trace"
VALIDATOR_IAM_ROLE_ARN = f"arn:aws:iam::{IAM_ACCOUNT}:role/{VALIDATOR_IAM_ROLE}"
LAB_ARENA_CREDENTIAL_KMS_KEY_ARN = (
    "arn:aws:kms:us-east-1:493765492819:key/"
    "ef29d954-deb5-4f3e-89fe-a193338624d1"
)
LAB_ARENA_CREDENTIAL_KMS_PURPOSE = "leadpoet_lab_arena_miner_runtime_credential"
LAB_ARENA_CREDENTIAL_DENY_SID = "DenyLabArenaMinerCredentialDecrypt"
SECRET_ROLES = frozenset({
    "weekly_slot_decay_only", "standing_vault_only", "collection_mode_only",
    "correction_terms_only", "openrouter_concurrency_only", "scorer_image_only",
    "benchmark_disclosure_only", "contacts_from_only", "company_quality_from_only",
    "intent_details_from_only", "company_judgment_from_only", "signal_judgment_from_only",
    "reasoning_capture_from_only", "contacts_generation_only", "gateway",
    "miner_credentials", "testnet_proxy", "validator", "ranked_harness_only",
    "p_panel_harness_only",
})
KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DIGEST_REFERENCE_RE = re.compile(
    r"(?=.{1,512}\Z)(?=[^\s\x00-\x1f\x7f]+\Z)[^/@\s]+/[^@\s]+@sha256:[0-9a-f]{64}\Z"
)


class ConfigurationError(RuntimeError):
    pass


def _gateway_iam_session(*, profile="leadpoet-lab"):
    try:
        from scripts.gateway_iam_session import gateway_iam_session
        return gateway_iam_session(profile=profile)
    except Exception:
        raise ConfigurationError("gateway IAM authority is unavailable") from None


def _policy_hash(document: Mapping[str, object]) -> str:
    encoded = json.dumps(document, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def _credential_deny_statement() -> dict[str, object]:
    return {
        "Sid": LAB_ARENA_CREDENTIAL_DENY_SID,
        "Effect": "Deny",
        "Action": ["kms:Decrypt", "kms:ReEncryptFrom"],
        "Resource": LAB_ARENA_CREDENTIAL_KMS_KEY_ARN,
        "Condition": {
            "StringEquals": {
                "kms:EncryptionContext:purpose": LAB_ARENA_CREDENTIAL_KMS_PURPOSE
            }
        },
    }


def _policy_with_credential_deny(document: object) -> tuple[dict[str, object], bool]:
    if not isinstance(document, Mapping) or set(document) != {"Version", "Statement"}:
        raise ConfigurationError("validator IAM policy document is invalid")
    if document.get("Version") != "2012-10-17":
        raise ConfigurationError("validator IAM policy version is invalid")
    raw_statements = document.get("Statement")
    statements = [raw_statements] if isinstance(raw_statements, Mapping) else raw_statements
    if (
        not isinstance(statements, list)
        or not statements
        or any(not isinstance(item, Mapping) for item in statements)
    ):
        raise ConfigurationError("validator IAM policy statements are invalid")
    desired = copy.deepcopy(dict(document))
    desired["Statement"] = copy.deepcopy(statements)
    expected = _credential_deny_statement()
    existing = [
        item
        for item in desired["Statement"]
        if item.get("Sid") == LAB_ARENA_CREDENTIAL_DENY_SID
    ]
    if existing:
        if len(existing) != 1 or existing[0] != expected:
            raise ConfigurationError("validator Arena credential deny differs")
        return desired, False
    desired["Statement"].append(expected)
    return desired, True


def _validator_policy_document(iam) -> dict[str, object]:
    role = iam.get_role(RoleName=VALIDATOR_IAM_ROLE).get("Role", {})
    if str(role.get("Arn") or "") != VALIDATOR_IAM_ROLE_ARN:
        raise ConfigurationError("validator IAM role identity differs")
    names: list[str] = []
    marker = ""
    while True:
        request = {"RoleName": VALIDATOR_IAM_ROLE}
        if marker:
            request["Marker"] = marker
        response = iam.list_role_policies(**request)
        rows = response.get("PolicyNames", [])
        if not isinstance(rows, list) or any(not isinstance(name, str) for name in rows):
            raise ConfigurationError("validator IAM policy inventory is invalid")
        names.extend(rows)
        if not response.get("IsTruncated"):
            break
        marker = str(response.get("Marker") or "")
        if not marker:
            raise ConfigurationError("validator IAM policy inventory is invalid")
    if names.count(VALIDATOR_IAM_POLICY) != 1:
        raise ConfigurationError("validator IAM policy identity differs")
    document = iam.get_role_policy(
        RoleName=VALIDATOR_IAM_ROLE, PolicyName=VALIDATOR_IAM_POLICY
    ).get("PolicyDocument")
    if not isinstance(document, Mapping):
        raise ConfigurationError("validator IAM policy document is invalid")
    return copy.deepcopy(dict(document))


def _configure_validator_credential_kms_guard(*, apply: bool, profile="leadpoet-lab") -> dict[str, object]:
    from scripts.gateway_iam_session import AWS_CLIENT_CONFIG, validate_gateway_iam_identity

    session = _gateway_iam_session(profile=profile)
    sts = session.client("sts", region_name="us-east-1", config=AWS_CLIENT_CONFIG)
    identity = sts.get_caller_identity()
    try:
        validate_gateway_iam_identity(identity)
    except Exception:
        raise ConfigurationError("gateway IAM caller identity differs") from None
    iam = session.client("iam", region_name="us-east-1", config=AWS_CLIENT_CONFIG)
    before = _validator_policy_document(iam)
    desired, changed = _policy_with_credential_deny(before)
    result: dict[str, object] = {
        "ok": True,
        "mode": "apply" if apply else "check",
        "account": IAM_ACCOUNT,
        "role": VALIDATOR_IAM_ROLE,
        "policy": VALIDATOR_IAM_POLICY,
        "prior_document_hash": _policy_hash(before),
        "desired_document_hash": _policy_hash(desired),
        "changed": changed,
        "applied": False,
    }
    if not changed or not apply:
        return result
    current = _validator_policy_document(iam)
    if current != before:
        raise ConfigurationError("validator IAM policy changed before write")
    iam.put_role_policy(
        RoleName=VALIDATOR_IAM_ROLE,
        PolicyName=VALIDATOR_IAM_POLICY,
        PolicyDocument=json.dumps(desired, separators=(",", ":")),
    )
    after = _validator_policy_document(iam)
    if after != desired:
        raise ConfigurationError("validator IAM policy post-write differs")
    result["applied"] = True
    result["readback_document_hash"] = _policy_hash(after)
    return result


def configure_validator_credential_kms_guard(*, apply: bool, profile="leadpoet-lab") -> dict[str, object]:
    try:
        return _configure_validator_credential_kms_guard(apply=apply, profile=profile)
    except ConfigurationError:
        raise
    except Exception:
        raise ConfigurationError("validator IAM guard operation failed") from None


def _dotenv_key(line: str) -> str:
    candidate = line.strip()
    if not candidate or candidate.startswith("#"):
        return ""
    if candidate.startswith("export "):
        candidate = candidate[7:].strip()
    key = candidate.partition("=")[0].strip()
    return key if KEY_RE.fullmatch(key) else ""


def update_document(raw: str, updates: Mapping[str, str]) -> tuple[str, str]:
    """Merge values while retaining the source JSON or dotenv format."""
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        parsed = None
    if isinstance(parsed, dict):
        parsed.update(updates)
        return json.dumps(parsed, separators=(",", ":")), "json"
    if parsed is not None:
        raise ConfigurationError("secret document JSON must be an object")

    pending = dict(updates)
    lines: list[str] = []
    for line in raw.replace("\x00", "\n").splitlines():
        key = _dotenv_key(line)
        if key in pending:
            lines.append("export %s=%s" % (key, shlex.quote(pending.pop(key))))
        else:
            lines.append(line)
    for key, value in pending.items():
        lines.append("export %s=%s" % (key, shlex.quote(value)))
    return "\n".join(lines) + "\n", "dotenv"


def _required_alias(values: Mapping[str, str], name: str) -> str:
    value = str(values.get(name) or "").strip()
    if not value:
        raise ConfigurationError("required existing value is missing: %s" % name)
    return value


def _validate_scorer_image(image: str) -> str:
    """Validate a registry-qualified image pinned to a sha256 digest.

    Keep this bounded syntax check dependency-free. The service performs the
    authoritative registry resolution and image validation on startup.
    """
    if not isinstance(image, str) or not _DIGEST_REFERENCE_RE.fullmatch(image):
        raise ConfigurationError("scorer image must be a valid sha256 digest reference")
    return image


def _validate_benchmark_disclosure_from(value: str) -> str:
    """Validate the optional timezone-aware benchmark disclosure timestamp."""
    if not isinstance(value, str):
        raise ConfigurationError(
            "benchmark disclosure timestamp must be an ISO timestamp"
        )
    if value == "":
        return value
    if any(ch in value for ch in "\r\n\x00"):
        raise ConfigurationError(
            "benchmark disclosure timestamp contains a forbidden character"
        )
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ConfigurationError(
            "benchmark disclosure timestamp must be a valid ISO timestamp"
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ConfigurationError(
            "benchmark disclosure timestamp must include a timezone"
        )
    return normalized


def _validate_contacts_from(value: str, *, label: str = "contact") -> str:
    """Validate the optional timezone-aware contact activation timestamp."""
    if not isinstance(value, str):
        raise ConfigurationError(f"{label} activation timestamp must be an ISO timestamp")
    if value == "":
        return value
    if any(ch in value for ch in "\r\n\x00"):
        raise ConfigurationError(f"{label} activation timestamp contains a forbidden character")
    normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ConfigurationError(
            f"{label} activation timestamp must be a valid ISO timestamp"
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ConfigurationError(f"{label} activation timestamp must include a timezone")
    return normalized


def gateway_updates(values: Mapping[str, str], args: argparse.Namespace, service_key: str) -> dict[str, str]:
    _validate_service_key(service_key)
    return {
        "LAB_ARENA_MODE": "live",
        "LAB_ARENA_REWARDS_ENABLED": "false",
        "LAB_ARENA_OPENROUTER_API_KEY": _required_alias(values, "OPENROUTER_API_KEY"),
        "LAB_ARENA_SCRAPINGDOG_API_KEY": _required_alias(values, "SCRAPINGDOG_API_KEY"),
        "LAB_ARENA_DEEPLINE_API_KEY": _required_alias(values, "DEEPLINE_API_KEY"),
        "LAB_ARENA_SUPABASE_URL": _required_alias(values, "SUPABASE_URL"),
        "LAB_ARENA_SERVICE_KEY": service_key,
        "LAB_ARENA_BUCKET": args.bucket,
        "LAB_ARENA_SCORER_IMAGE": args.scorer_image,
        "LAB_ARENA_RUNNER_HOTKEYS": args.runner_hotkey,
        "LAB_ARENA_BASELINE_HOTKEY": args.baseline_hotkey,
        "LAB_ARENA_CHAIN_ENDPOINT": args.chain_endpoint,
        "LAB_ARENA_DAILY_CUTOFF_UTC": str(args.daily_cutoff_utc),
    }


def _registry_repository(image: str) -> str:
    image_name = image.split("@", 1)[0]
    last = image_name.rsplit("/", 1)[-1]
    if ":" in last:
        image_name = image_name.rsplit(":", 1)[0]
    return image_name


def gateway_nonsecret_updates(args: argparse.Namespace) -> dict[str, str]:
    image_name = _registry_repository(args.scorer_image)
    return {
        "LAB_ARENA_MODE": "live",
        "LAB_ARENA_REWARDS_ENABLED": "false",
        "LAB_ARENA_BUCKET": args.bucket,
        "LAB_ARENA_SCORER_IMAGE": args.scorer_image,
        "LAB_ARENA_REGISTRY_REPOSITORY": image_name,
        "LAB_ARENA_RUNNER_HOTKEYS": args.runner_hotkey,
        "LAB_ARENA_BASELINE_HOTKEY": args.baseline_hotkey,
        "LAB_ARENA_CHAIN_ENDPOINT": args.chain_endpoint,
        "LAB_ARENA_DAILY_CUTOFF_UTC": str(args.daily_cutoff_utc),
    }


def validator_updates(args: argparse.Namespace) -> dict[str, str]:
    return {
        "LAB_ARENA_MODE": "live",
        "LAB_ARENA_REWARDS_ENABLED": "false",
        "LAB_ARENA_API_BASE_URL": args.api_base_url,
        "LAB_ARENA_CHAIN_ENDPOINT": args.chain_endpoint,
        "LAB_ARENA_SIGNING_KEY_HASH": args.arena_signing_key_hash,
        "LAB_ARENA_NETWORK": args.network,
        "LAB_ARENA_NETUID": str(args.netuid),
        "LAB_ARENA_REGISTRY_REPOSITORY": _registry_repository(args.scorer_image),
        "LAB_ARENA_VALIDATOR_STATE_DIR": "/var/lib/leadpoet/arena-validator",
        "LAB_ARENA_RUNNER_WORK_DIR": "/var/lib/lab-arena/runner",
        "LAB_ARENA_RUNSC_PATH": "/usr/local/bin/runsc",
        "LAB_ARENA_HOTKEY_ENVELOPE": "/home/ec2-user/.config/leadpoet/validator-hotkey-envelope-v2.json",
    }


def _validate_service_key(service_key: str) -> None:
    if not service_key.startswith("sb_secret_") or any(ch.isspace() for ch in service_key):
        raise ConfigurationError("scoped service key is malformed")


def _configure_secret_request(request, *, client, account):
    """Apply the existing bounded request protocol with local operator authority."""
    def fail(code):
        raise ConfigurationError(code)

    if account not in request["allowed_accounts"]:
        fail("account_not_allowed")
    secret_id = request["secret_id"]
    if secret_id not in {GATEWAY_SECRET, VALIDATOR_SECRET}:
        fail("secret_scope_invalid")

    def get(secret_id, version_id=""):
        kwargs = {"SecretId": secret_id}
        if version_id:
            kwargs["VersionId"] = version_id
        try:
            value = client.get_secret_value(**kwargs)
        except Exception:
            fail("aws_command_failed")
        try:
            return str(value["VersionId"]), str(value["SecretString"])
        except Exception:
            fail("secret_read_invalid")

    before_id, raw = get(secret_id)

    def key_of(line):
        value = line.strip()
        if value.startswith("export "):
            value = value[7:].strip()
        key = value.partition("=")[0].strip()
        return key if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) else ""

    try:
        values = json.loads(raw)
    except Exception:
        values = None
    occurrences = {}
    if isinstance(values, dict):
        document_format = "json"
        occurrences = {str(key): 1 for key in values}
    else:
        if values is not None:
            fail("secret_document_invalid")
        document_format = "dotenv"
        values = {}
        for line in raw.replace("\x00", "\n").splitlines():
            key = key_of(line)
            if not key:
                continue
            value = line.strip()
            if value.startswith("export "):
                value = value[7:].strip()
            raw_value = value.split("=", 1)[1]
            occurrences[key] = occurrences.get(key, 0) + 1
            if key in values and values[key] != raw_value:
                fail("secret_document_conflicting_duplicate")
            values[key] = raw_value

    updates = dict(request["updates"])
    if (request["role"] == "ranked_harness_only"
            or RANKED_HARNESS_KEY in updates
            or RANKED_HARNESS_KEY in (request.get("aliases") or {}).values()):
        if (
            request["role"] != "ranked_harness_only"
            or secret_id != GATEWAY_SECRET
            or set(updates) != {RANKED_HARNESS_KEY}
            or request.get("aliases")
            or request.get("service_key")
        ):
            fail("ranked_harness_scope_invalid")
        if updates[RANKED_HARNESS_KEY] != RANKED_HARNESS_PATH:
            fail("ranked_harness_path_invalid")
    if (request["role"] == "p_panel_harness_only"
            or P_PANEL_HARNESS_KEY in updates
            or P_PANEL_HARNESS_KEY in (request.get("aliases") or {}).values()):
        if (
            request["role"] != "p_panel_harness_only"
            or secret_id != GATEWAY_SECRET
            or set(updates) != {P_PANEL_HARNESS_KEY}
            or request.get("aliases")
            or request.get("service_key")
        ):
            fail("p_panel_harness_scope_invalid")
        if updates[P_PANEL_HARNESS_KEY] != P_PANEL_HARNESS_PATH:
            fail("p_panel_harness_path_invalid")
    if (request["role"] == "weekly_slot_decay_only"
            or "LAB_ARENA_WEEKLY_SLOT_DECAY_ENABLED" in updates
            or "LAB_ARENA_WEEKLY_SLOT_DECAY_ENABLED" in (request.get("aliases") or {}).values()):
        if (
            request["role"] != "weekly_slot_decay_only"
            or secret_id != GATEWAY_SECRET
            or set(updates) != {"LAB_ARENA_WEEKLY_SLOT_DECAY_ENABLED"}
            or request.get("aliases")
            or request.get("service_key")
        ):
            fail("weekly_slot_decay_scope_invalid")
        value = updates["LAB_ARENA_WEEKLY_SLOT_DECAY_ENABLED"]
        if not isinstance(value, str) or value not in {"true", "false"}:
            fail("weekly_slot_decay_invalid")
    registry_key = "LEADPOET_TOOL_REGISTRY_DIR"
    standing_vault_keys = {"LAB_ARENA_STANDING_VAULT", "LEAD_ORDER_VAULT_CALLER_TOKEN", registry_key}
    if (request["role"] == "standing_vault_only" or standing_vault_keys.intersection(updates)
            or standing_vault_keys.intersection((request.get("aliases") or {}).values())):
        flag = updates.get("LAB_ARENA_STANDING_VAULT")
        token = updates.get("LEAD_ORDER_VAULT_CALLER_TOKEN")
        if (
            request["role"] != "standing_vault_only"
            or secret_id != GATEWAY_SECRET
            or request.get("aliases")
            or request.get("service_key")
            or (flag == "0" and set(updates) != {"LAB_ARENA_STANDING_VAULT"})
            or (flag == "1" and set(updates) not in (standing_vault_keys, standing_vault_keys - {registry_key}))
            or (registry_key in updates and updates[registry_key] != "/var/lib/leadpoet/tool-registry")
            or flag not in {"0", "1"}
            or (flag == "1" and (not isinstance(token, str)
                                 or re.fullmatch(r"[A-Za-z0-9_-]{32,512}", token) is None))
        ):
            fail("standing_vault_scope_invalid")
    if request["role"] == "collection_mode_only" or "LAB_ARENA_COLLECTION_MODE" in updates:
        if (request["role"] != "collection_mode_only" or secret_id != GATEWAY_SECRET or
                set(updates) != {"LAB_ARENA_COLLECTION_MODE"} or request.get("aliases") or request.get("service_key")
                or updates["LAB_ARENA_COLLECTION_MODE"] not in {"off", "pilot", "live"}):
            fail("collection_mode_scope_invalid")
    correction_settings = {"LAB_ARENA_CORRECTION_TERMS_SHA256", "LAB_ARENA_LIVE_CORRECTION_TERMS_SHA256"}
    if request["role"] == "correction_terms_only" or correction_settings.intersection(updates):
        from lab_arena import contracts
        from lab_arena.collection_intake import CORRECTION_TERMS, LIVE_CORRECTION_TERMS
        if (request["role"] != "correction_terms_only" or secret_id != GATEWAY_SECRET
                or len(updates) != 1 or not set(updates) <= correction_settings or request.get("aliases") or request.get("service_key")):
            fail("correction_terms_scope_invalid")
        setting = next(iter(updates))
        legal_text = LIVE_CORRECTION_TERMS if setting == "LAB_ARENA_LIVE_CORRECTION_TERMS_SHA256" else CORRECTION_TERMS
        if updates[setting] not in {"off", contracts.hash_bytes(legal_text.encode())}:
            fail("correction_terms_scope_invalid")

    if request["role"] == "openrouter_concurrency_only":
        if (
            secret_id != "leadpoet/prod/gateway/env"
            or set(updates) != {"LAB_ARENA_OPENROUTER_MAX_CONCURRENCY"}
            or request.get("aliases")
            or request.get("service_key")
        ):
            fail("openrouter_concurrency_scope_invalid")
        value = updates["LAB_ARENA_OPENROUTER_MAX_CONCURRENCY"]
        if not isinstance(value, str) or not re.fullmatch(r"(?:[1-9]|[1-9][0-9]|1[0-9][0-9]|200)", value):
            fail("openrouter_concurrency_invalid")
    if request["role"] == "scorer_image_only":
        if set(updates) != {"LAB_ARENA_SCORER_IMAGE"} or request.get("aliases") or request.get("service_key"):
            fail("scorer_image_scope_invalid")
    if request["role"] == "benchmark_disclosure_only":
        if (
            set(updates) != {"LAB_ARENA_BENCHMARK_DISCLOSURE_FROM"}
            or request.get("aliases")
            or request.get("service_key")
        ):
            fail("benchmark_disclosure_scope_invalid")
        value = updates["LAB_ARENA_BENCHMARK_DISCLOSURE_FROM"]
        if not isinstance(value, str) or any(ch in value for ch in "\r\n\x00"):
            fail("benchmark_disclosure_timestamp_invalid")
        if value.endswith("Z"):
            value = value[:-1] + "+00:00"
        if value:
            try:
                parsed = datetime.fromisoformat(value)
            except ValueError:
                fail("benchmark_disclosure_timestamp_invalid")
            if parsed.tzinfo is None or parsed.utcoffset() is None:
                fail("benchmark_disclosure_timestamp_invalid")
        updates["LAB_ARENA_BENCHMARK_DISCLOSURE_FROM"] = value
    if request["role"] in (
        "contacts_from_only", "company_quality_from_only", "intent_details_from_only",
        "company_judgment_from_only", "signal_judgment_from_only", "reasoning_capture_from_only",
    ):
        activation_key = {
            "contacts_from_only": "LAB_ARENA_CONTACTS_FROM",
            "company_quality_from_only": "LAB_ARENA_COMPANY_QUALITY_FROM",
            "company_judgment_from_only": "LAB_ARENA_COMPANY_JUDGMENT_FROM",
            "signal_judgment_from_only": "LAB_ARENA_SIGNAL_JUDGMENT_FROM",
            "intent_details_from_only": "LAB_ARENA_INTENT_DETAILS_FROM",
            "reasoning_capture_from_only": "LAB_ARENA_REASONING_CAPTURE_FROM",
        }[request["role"]]
        activation_error = request["role"][:-5]
        if (
            set(updates) != ({activation_key, "LAB_ARENA_REASONING_BASELINE_SOURCE_SHA256", "LAB_ARENA_REASONING_BASELINE_SOURCE_URL"}
                             if request["role"] == "reasoning_capture_from_only" and updates.get(activation_key)
                             else {activation_key})
            or request.get("aliases")
            or request.get("service_key")
            or (request["role"] in {"company_judgment_from_only", "signal_judgment_from_only"}
                and secret_id != "leadpoet/prod/gateway/env")
        ):
            fail(activation_error + "_scope_invalid")
        value = updates[activation_key]
        if not isinstance(value, str) or any(ch in value for ch in "\r\n\x00"):
            fail(activation_error + "_timestamp_invalid")
        if value.endswith("Z"):
            value = value[:-1] + "+00:00"
        if value:
            try:
                parsed = datetime.fromisoformat(value)
            except ValueError:
                fail(activation_error + "_timestamp_invalid")
            if parsed.tzinfo is None or parsed.utcoffset() is None:
                fail(activation_error + "_timestamp_invalid")
        updates[activation_key] = value
        if request["role"] == "reasoning_capture_from_only":
            digest = updates.get("LAB_ARENA_REASONING_BASELINE_SOURCE_SHA256", "")
            source_url = updates.get("LAB_ARENA_REASONING_BASELINE_SOURCE_URL", "")
            if value and (not isinstance(digest, str)
                          or re.fullmatch(r"sha256:[0-9a-f]{64}", digest) is None):
                fail("reasoning_baseline_source_sha256_invalid")
            if value and (not isinstance(source_url, str)
                          or re.fullmatch(r"https://github\.com/leadpoet/leadpoet-sales-agent/archive/[0-9a-f]{40}\.tar\.gz", source_url) is None):
                fail("reasoning_baseline_source_url_invalid")
            if not value:
                updates["LAB_ARENA_REASONING_BASELINE_SOURCE_SHA256"] = ""
                updates["LAB_ARENA_REASONING_BASELINE_SOURCE_URL"] = ""
    if request["role"] == "contacts_generation_only":
        if (
            set(updates) != {"LAB_ARENA_CONTACTS_GENERATION_ENABLED"}
            or request.get("aliases")
            or request.get("service_key")
        ):
            fail("contacts_generation_scope_invalid")
        if updates["LAB_ARENA_CONTACTS_GENERATION_ENABLED"] not in {"true", "false"}:
            fail("contacts_generation_scope_invalid")
    if request["role"] in ("gateway", "miner_credentials"):
        for source, target in request["aliases"].items():
            raw_value = str(values.get(source) or "").strip()
            try:
                parts = shlex.split("VALUE=" + raw_value, comments=True, posix=True)
            except ValueError:
                fail("required_existing_value_invalid")
            if len(parts) != 1 or not parts[0].startswith("VALUE="):
                fail("required_existing_value_invalid")
            value = parts[0].split("=", 1)[1]
            if not value.strip():
                fail("required_existing_value_missing")
            updates[target] = value
    if request["role"] == "gateway":
        service_key = str(request.get("service_key") or "")
        if not service_key.startswith("sb_secret_") or any(ch.isspace() for ch in service_key):
            fail("service_key_malformed")
        updates["LAB_ARENA_SERVICE_KEY"] = service_key
    if request["role"] not in SECRET_ROLES:
        fail("secret_role_invalid")

    for key in updates:
        if occurrences.get(key, 0) > 1:
            fail("target_key_duplicate")

    if document_format == "json":
        merged = dict(values)
        merged.update(updates)
        updated = json.dumps(merged, separators=(",", ":"))
    else:
        pending = dict(updates)
        lines = []
        for line in raw.replace("\x00", "\n").splitlines():
            key = key_of(line)
            if key in pending:
                lines.append("export %s=%s" % (key, shlex.quote(pending.pop(key))))
            else:
                lines.append(line)
        for key, value in pending.items():
            lines.append("export %s=%s" % (key, shlex.quote(str(value))))
        updated = "\n".join(lines) + "\n"

    print_result = {"ok": True, "account": account, "format": document_format,
                    "changed_keys": sorted(updates), "applied": False,
                    "before_version": before_id}
    if updated == raw:
        print_result["unchanged"] = True
        return print_result
    if not request["apply"]:
        return print_result
    candidate = str(uuid.uuid4())
    current_id, current_raw = get(secret_id)
    if current_id != before_id or current_raw != raw:
        fail("version_race")
    try:
        client.put_secret_value(SecretId=secret_id, ClientRequestToken=candidate,
                                VersionStages=["AWSCURRENT"], SecretString=updated)
    except Exception:
        fail("aws_command_failed")
    after_id, after_raw = get(secret_id)
    if after_id != candidate or after_raw != updated:
        fail("post_apply_mismatch")
    print_result.update({"applied": True, "after_version": candidate})
    return print_result



_RUNNER_WALLET_REMOTE = r'''
import contextlib, json, os, stat, sys
from pathlib import Path
from bittensor_wallet import Keypair, Wallet

root = Path("/var/lib/lab-arena/runner-wallets")
wallet_dir = root / "arena_runner"
hotkeys_dir = wallet_dir / "hotkeys"
hotkey_file = hotkeys_dir / "default"
for path in (root.parent, root, wallet_dir, hotkeys_dir, hotkey_file):
    if path.is_symlink():
        print(json.dumps({"ok": False, "code": "runner_wallet_symlink"}))
        raise SystemExit(1)
exists = hotkey_file.is_file()
if not exists and not bool(int(sys.argv[1])):
    print(json.dumps({"ok": True, "exists": False, "created": False}))
    raise SystemExit(0)
if not exists:
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    wallet_dir.mkdir(mode=0o700, exist_ok=True)
    hotkeys_dir.mkdir(mode=0o700, exist_ok=True)
    os.chmod(root, 0o700)
    os.chmod(wallet_dir, 0o700)
    os.chmod(hotkeys_dir, 0o700)
    with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        wallet = Wallet(path=str(root), name="arena_runner", hotkey="default")
        wallet.set_hotkey(
            Keypair.create_from_mnemonic(Keypair.generate_mnemonic()),
            encrypt=False, overwrite=False,
        )
    if not hotkey_file.is_file() or hotkey_file.is_symlink():
        print(json.dumps({"ok": False, "code": "runner_wallet_create_failed"}))
        raise SystemExit(1)
    os.chmod(hotkey_file, 0o600)
else:
    metadata = hotkey_file.stat()
    mode = stat.S_IMODE(metadata.st_mode)
    if metadata.st_uid != 0 or mode != 0o600:
        print(json.dumps({"ok": False, "code": "runner_wallet_permissions"}))
        raise SystemExit(1)
for directory in (root, wallet_dir, hotkeys_dir):
    metadata = directory.stat()
    if metadata.st_uid != 0 or stat.S_IMODE(metadata.st_mode) != 0o700:
        print(json.dumps({"ok": False, "code": "runner_wallet_permissions"}))
        raise SystemExit(1)
with open(os.devnull, "w") as sink, contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
    wallet = Wallet(path=str(root), name="arena_runner", hotkey="default")
    address = wallet.hotkey.ss58_address
print(json.dumps({"ok": True, "exists": True, "created": not exists,
                  "ss58_address": address}, separators=(",", ":")))
'''


_ACCOUNT_REMOTE = r'''
import json, subprocess, sys
result = subprocess.run(
    ["aws", "sts", "get-caller-identity", "--output", "json"],
    text=True, capture_output=True, check=False,
)
if result.returncode:
    print(json.dumps({"ok": False, "code": "account_check_failed"}))
    raise SystemExit(1)
try:
    account = str(json.loads(result.stdout)["Account"])
except Exception:
    print(json.dumps({"ok": False, "code": "account_check_invalid"}))
    raise SystemExit(1)
if account not in json.loads(sys.argv[1]):
    print(json.dumps({"ok": False, "code": "account_not_allowed"}))
    raise SystemExit(1)
print(json.dumps({"ok": True, "account": account}, separators=(",", ":")))
'''


def _read_fd(fd: int, label: str = "scoped service key") -> str:
    with os.fdopen(os.dup(fd), "r", encoding="utf-8") as handle:
        value = handle.read().strip()
    if not value:
        raise ConfigurationError("%s input is empty" % label)
    return value


def _configure_secret(request, *, profile="leadpoet-lab"):
    try:
        from scripts.production_secret_operator import secret_operator_client
        client, account = secret_operator_client(profile=profile)
        return _configure_secret_request(request, client=client, account=account)
    except ConfigurationError:
        raise
    except Exception:
        raise ConfigurationError("secret operator operation failed") from None


def _prepare_runner_wallet(host: str, key: Path, *, apply: bool) -> dict[str, object]:
    result = subprocess.run(
        ["ssh", "-i", str(key), "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
         "-o", "ConnectTimeout=15", host,
         "sudo /home/ec2-user/venv311/bin/python3 -c " + shlex.quote(_RUNNER_WALLET_REMOTE) + " " + ("1" if apply else "0")],
        text=True, capture_output=True, check=False, timeout=60,
    )
    if result.returncode != 0:
        try:
            code = json.loads(result.stdout).get("code", "runner_wallet_failed")
        except Exception:
            code = "runner_wallet_failed"
        raise ConfigurationError("runner wallet: %s" % code)
    try:
        response = json.loads(result.stdout)
    except ValueError as exc:
        raise ConfigurationError("runner wallet response is invalid") from exc
    return response


def _check_remote_account(host: str, key: Path, allowed_accounts: Sequence[str]) -> dict[str, object]:
    command = "python3 -c %s %s" % (
        shlex.quote(_ACCOUNT_REMOTE), shlex.quote(json.dumps(list(allowed_accounts)))
    )
    result = subprocess.run(
        ["ssh", "-i", str(key), "-o", "BatchMode=yes", "-o", "IdentitiesOnly=yes",
         "-o", "ConnectTimeout=15", host, command],
        text=True, capture_output=True, check=False, timeout=30,
    )
    if result.returncode != 0:
        try:
            code = json.loads(result.stdout).get("code", "account_check_failed")
        except Exception:
            code = "account_check_failed"
        raise ConfigurationError("validator account: %s" % code)
    return json.loads(result.stdout)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check or apply Lab Arena production environment")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="check only (the default)")
    mode.add_argument("--apply", action="store_true", help="apply after an authorized check")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--correction-terms", metavar="TERMS_SHA256_OR_OFF", help="pin the correction pilot terms to this digest, or close that scope")
    scope.add_argument("--live-correction-terms", metavar="TERMS_SHA256_OR_OFF", help="publish or withdraw only the separately reviewed compensated correction contract")
    scope.add_argument("--collection-mode", choices=("off", "pilot", "live"), help="configure only the mainnet gateway's funded collection enrollment mode")
    scope.add_argument("--prepare-runner", action="store_true", help="inspect or create the dedicated host-only runner signer")
    scope.add_argument("--miner-credentials-only", action="store_true", help="inspect or configure only the gateway Arena miner KMS key")
    scope.add_argument("--testnet-proxy", choices=("enabled", "disabled"), default=None, help="configure only the fixed testnet gateway route; does not start a service or change mainnet")
    scope.add_argument("--scorer-image-only", action="store_true", help="configure only the gateway scorer image")
    scope.add_argument("--ranked-harness", action="store_true", help="configure only the pinned ranked prospecting harness")
    scope.add_argument("--p-panel-harness", action="store_true", help="configure only the staged P-panel Poet tree")
    scope.add_argument("--openrouter-max-concurrency", type=int, choices=range(1, 201), default=None, help="configure only the gateway OpenRouter shared concurrency; activate with the canonical gateway restart")
    scope.add_argument("--validator-credential-kms-guard", action="store_true", help="check or add the exact validator deny using temporary AWS operator authority")
    scope.add_argument("--benchmark-disclosure-from", default=None, metavar="TIMESTAMP", help="set or clear the future benchmark disclosure timestamp")
    scope.add_argument("--contacts-from", default=None, metavar="TIMESTAMP", help="set or clear the future contact activation timestamp")
    scope.add_argument("--company-quality-from", default=None, metavar="TIMESTAMP", help="set or clear company quality activation for future submission periods")
    scope.add_argument("--company-judgment-from", default=None, metavar="TIMESTAMP", help="set or clear company judgment reuse activation for future rounds without changing grading")
    scope.add_argument("--signal-judgment-from", default=None, metavar="TIMESTAMP", help="set or clear signal judgment reuse for future rounds without changing grading")
    scope.add_argument("--intent-details-from", default=None, metavar="TIMESTAMP", help="set or clear intent details activation for future submission periods")
    scope.add_argument("--reasoning-capture-from", default=None, metavar="TIMESTAMP", help="set or clear agent reasoning capture for rounds whose intake opens at or after this time")
    parser.add_argument("--reasoning-baseline-source-sha256", default=None, metavar="SHA256", help="tested baseline archive digest required for reasoning activation")
    parser.add_argument("--reasoning-baseline-source-url", default=None, metavar="URL", help="immutable baseline commit archive URL required for reasoning activation")
    scope.add_argument("--contacts-generation", choices=("enabled", "disabled"), default=None, help="enable or disable contact ICP generation")
    scope.add_argument("--weekly-slot-decay", choices=("enabled", "disabled"), default=None, help="configure only gateway weekly slot decay; activate with the canonical gateway restart")
    scope.add_argument("--standing-vault", choices=("enabled", "disabled"), default=None, help="configure only the gateway standing-vault flag and its existing vault caller credential; activate with the canonical gateway restart")
    authority = parser.add_mutually_exclusive_group()
    authority.add_argument("--aws-profile", default=None, help="named temporary operator profile for secret configuration or IAM guard (default: leadpoet-lab)")
    authority.add_argument("--aws-instance-role", action="store_true", help="use the host IAM role credential chain for the validator IAM guard only")
    parser.add_argument("--miner-credential-kms-key-id", default=None, help="override the miner KMS key; an empty value disables admission during staged deployment")
    parser.add_argument("--service-key-fd", type=int, help="inherited descriptor containing only the scoped service key")
    parser.add_argument("--tool-registry", action="store_true",
                        help="configure the dedicated policy directory with --standing-vault enabled")
    parser.add_argument("--vault-caller-token-fd", type=int, help="inherited descriptor containing only the existing lead-order vault caller token; required by --standing-vault enabled")
    parser.add_argument("--ssh-key", type=Path, default=Path(os.getenv("LEADPOET_LAB_ARENA_SSH_KEY") or DEFAULT_SSH_KEY))
    parser.add_argument("--gateway-host", default=GATEWAY_HOST)
    parser.add_argument("--validator-host", default=VALIDATOR_HOST)
    parser.add_argument("--allowed-account", action="append", required=True)
    parser.add_argument("--bucket")
    parser.add_argument("--scorer-image")
    parser.add_argument("--runner-hotkey")
    parser.add_argument("--baseline-hotkey")
    parser.add_argument("--chain-endpoint")
    parser.add_argument("--api-base-url")
    parser.add_argument("--arena-signing-key-hash")
    parser.add_argument("--network", default="finney")
    parser.add_argument("--netuid", type=int, default=71)
    parser.add_argument("--daily-cutoff-utc", type=int, default=0)
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if args.aws_instance_role and not args.validator_credential_kms_guard:
        raise ConfigurationError("instance role authority requires --validator-credential-kms-guard")
    accounts = set(args.allowed_account)
    if not accounts or not accounts <= KNOWN_ACCOUNTS:
        raise ConfigurationError("allowed account must be in the repository allowlist")
    if args.apply and os.getenv(AUTH_ENV) != "1":
        raise ConfigurationError("--apply requires %s=1" % AUTH_ENV)
    if not 0 <= args.daily_cutoff_utc <= 23:
        raise ConfigurationError("--daily-cutoff-utc must be between 0 and 23")
    if args.benchmark_disclosure_from is not None:
        _validate_benchmark_disclosure_from(args.benchmark_disclosure_from)
    if getattr(args, "contacts_from", None) is not None:
        _validate_contacts_from(args.contacts_from)
    if getattr(args, "company_quality_from", None) is not None:
        _validate_contacts_from(args.company_quality_from, label="company quality")
    if getattr(args, "company_judgment_from", None) is not None:
        _validate_contacts_from(args.company_judgment_from, label="company judgment")
    if getattr(args, "signal_judgment_from", None) is not None:
        _validate_contacts_from(args.signal_judgment_from, label="signal judgment")
    if getattr(args, "intent_details_from", None) is not None:
        _validate_contacts_from(args.intent_details_from, label="intent details")
    if getattr(args, "reasoning_capture_from", None) is not None:
        _validate_contacts_from(args.reasoning_capture_from, label="reasoning capture")
        if args.reasoning_capture_from and (
            args.reasoning_baseline_source_sha256 is None
            or re.fullmatch(r"sha256:[0-9a-f]{64}", args.reasoning_baseline_source_sha256) is None
        ):
            raise ConfigurationError("reasoning activation requires a tested baseline source sha256")
        if args.reasoning_capture_from and (
            args.reasoning_baseline_source_url is None
            or re.fullmatch(r"https://github\.com/leadpoet/leadpoet-sales-agent/archive/[0-9a-f]{40}\.tar\.gz", args.reasoning_baseline_source_url) is None
        ):
            raise ConfigurationError("reasoning activation requires a pinned baseline source URL")
        if args.apply and args.reasoning_capture_from:
            from lab_arena import reasoning_capture
            try:
                registry = reasoning_capture.load_registry()
            except (OSError, TypeError, ValueError) as exc:
                raise ConfigurationError("approved reasoning route registry is unavailable") from exc
            if not registry["approved_routes"] or registry["baseline_route"] is None:
                raise ConfigurationError("approved baseline reasoning route is unavailable")
    elif (getattr(args, "reasoning_baseline_source_sha256", None) is not None
          or getattr(args, "reasoning_baseline_source_url", None) is not None):
        raise ConfigurationError("baseline source URL and sha256 require --reasoning-capture-from")
    if args.prepare_runner and not args.ssh_key.is_file():
        raise ConfigurationError("SSH key does not exist")
    narrow_scope = (
        args.prepare_runner
        or args.miner_credentials_only
        or getattr(args, "collection_mode", None) is not None
        or getattr(args, "correction_terms", None) is not None
        or getattr(args, "live_correction_terms", None) is not None
        or args.testnet_proxy is not None
        or args.scorer_image_only
        or args.ranked_harness
        or getattr(args, "p_panel_harness", False)
        or args.openrouter_max_concurrency is not None
        or args.validator_credential_kms_guard
        or args.benchmark_disclosure_from is not None
        or getattr(args, "contacts_from", None) is not None
        or getattr(args, "company_quality_from", None) is not None
        or getattr(args, "company_judgment_from", None) is not None
        or getattr(args, "signal_judgment_from", None) is not None
        or getattr(args, "intent_details_from", None) is not None
        or getattr(args, "reasoning_capture_from", None) is not None
        or getattr(args, "contacts_generation", None) is not None
        or getattr(args, "weekly_slot_decay", None) is not None
        or getattr(args, "standing_vault", None) is not None
    )
    standing_vault = getattr(args, "standing_vault", None)
    if getattr(args, "tool_registry", False) and standing_vault != "enabled":
        raise ConfigurationError("--tool-registry requires --standing-vault enabled")
    token_fd = getattr(args, "vault_caller_token_fd", None)
    if (standing_vault == "enabled") != (token_fd is not None):
        raise ConfigurationError("--vault-caller-token-fd is required by, and only accepted with, --standing-vault enabled")
    if args.validator_credential_kms_guard and accounts != {IAM_ACCOUNT}:
        raise ConfigurationError("validator IAM guard requires the exact production account")
    if args.miner_credential_kms_key_id is not None and not args.miner_credentials_only:
        raise ConfigurationError("--miner-credential-kms-key-id requires --miner-credentials-only")
    if args.scorer_image_only:
        _validate_scorer_image(str(args.scorer_image or ""))
    if not narrow_scope and args.service_key_fd is None:
        raise ConfigurationError("--service-key-fd is required for configuration")
    for name in (() if narrow_scope else ("bucket", "scorer_image", "runner_hotkey", "baseline_hotkey", "chain_endpoint", "api_base_url", "arena_signing_key_hash")):
        raw_value = getattr(args, name)
        value = str(raw_value or "")
        if not value.strip() or any(ch in value for ch in "\r\n\x00"):
            raise ConfigurationError("invalid argument: %s" % name)
    for host in (args.gateway_host, args.validator_host):
        if host.startswith("-") or any(ch in host for ch in "\r\n\x00"):
            raise ConfigurationError("invalid SSH host")


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        _validate_args(args)
        if args.validator_credential_kms_guard:
            result = configure_validator_credential_kms_guard(apply=args.apply, profile=None if args.aws_instance_role else (args.aws_profile or "leadpoet-lab"))
            print(json.dumps(result, separators=(",", ":")))
            return 0
        if args.testnet_proxy is not None:
            request = {
                "secret_id": GATEWAY_SECRET, "allowed_accounts": args.allowed_account,
                "apply": args.apply, "role": "testnet_proxy", "aliases": {},
                "updates": {"LAB_ARENA_TESTNET_ENABLED": "true" if args.testnet_proxy == "enabled" else "false"},
            }
            result = _configure_secret(request, profile=args.aws_profile or "leadpoet-lab")
            print(json.dumps({"ok": True, "targets": [result]}, separators=(",", ":")))
            return 0
        if args.scorer_image_only:
            request = {
                "secret_id": GATEWAY_SECRET, "allowed_accounts": args.allowed_account,
                "apply": args.apply, "role": "scorer_image_only", "aliases": {},
                "updates": {"LAB_ARENA_SCORER_IMAGE": args.scorer_image},
            }
            result = _configure_secret(request, profile=args.aws_profile or "leadpoet-lab")
            print(json.dumps({"ok": True, "targets": [result]}, separators=(",", ":")))
            return 0
        if args.ranked_harness:
            request = {
                "secret_id": GATEWAY_SECRET, "allowed_accounts": args.allowed_account,
                "apply": args.apply, "role": "ranked_harness_only", "aliases": {},
                "updates": {RANKED_HARNESS_KEY: RANKED_HARNESS_PATH},
            }
            result = _configure_secret(request, profile=args.aws_profile or "leadpoet-lab")
            print(json.dumps({"ok": True, "targets": [result]}, separators=(",", ":")))
            return 0
        if getattr(args, "p_panel_harness", False):
            request = {
                "secret_id": GATEWAY_SECRET, "allowed_accounts": args.allowed_account,
                "apply": args.apply, "role": "p_panel_harness_only", "aliases": {},
                "updates": {P_PANEL_HARNESS_KEY: P_PANEL_HARNESS_PATH},
            }
            result = _configure_secret(request, profile=args.aws_profile or "leadpoet-lab")
            print(json.dumps({"ok": True, "targets": [result]}, separators=(",", ":")))
            return 0
        if args.correction_terms is not None or args.live_correction_terms is not None:
            from lab_arena import contracts
            from lab_arena.collection_intake import CORRECTION_TERMS, LIVE_CORRECTION_TERMS

            if args.live_correction_terms is not None:
                setting, value, text = "LAB_ARENA_LIVE_CORRECTION_TERMS_SHA256", args.live_correction_terms, LIVE_CORRECTION_TERMS
            else:
                setting, value, text = "LAB_ARENA_CORRECTION_TERMS_SHA256", args.correction_terms, CORRECTION_TERMS
            if value not in ("off", contracts.hash_bytes(text.encode())):
                raise ConfigurationError("expected the approved correction terms digest or off")
            request = {"secret_id": GATEWAY_SECRET, "allowed_accounts": args.allowed_account,
                       "apply": args.apply, "role": "correction_terms_only", "aliases": {},
                       "updates": {setting: value}}
            result = _configure_secret(request, profile=args.aws_profile or "leadpoet-lab")
            print(json.dumps({"ok": True, "targets": [result]}, separators=(",", ":")))
            return 0
        if args.collection_mode is not None:
            request = {"secret_id": GATEWAY_SECRET, "allowed_accounts": args.allowed_account,
                       "apply": args.apply, "role": "collection_mode_only", "aliases": {},
                       "updates": {"LAB_ARENA_COLLECTION_MODE": args.collection_mode}}
            result = _configure_secret(request, profile=args.aws_profile or "leadpoet-lab")
            print(json.dumps({"ok": True, "targets": [result]}, separators=(",", ":")))
            return 0
        if args.openrouter_max_concurrency is not None:
            request = {
                "secret_id": GATEWAY_SECRET, "allowed_accounts": args.allowed_account,
                "apply": args.apply, "role": "openrouter_concurrency_only", "aliases": {},
                "updates": {
                    "LAB_ARENA_OPENROUTER_MAX_CONCURRENCY": str(args.openrouter_max_concurrency),
                },
            }
            result = _configure_secret(request, profile=args.aws_profile or "leadpoet-lab")
            print(json.dumps({"ok": True, "targets": [result]}, separators=(",", ":")))
            return 0
        if args.benchmark_disclosure_from is not None:
            request = {
                "secret_id": GATEWAY_SECRET, "allowed_accounts": args.allowed_account,
                "apply": args.apply, "role": "benchmark_disclosure_only", "aliases": {},
                "updates": {
                    "LAB_ARENA_BENCHMARK_DISCLOSURE_FROM": _validate_benchmark_disclosure_from(
                        args.benchmark_disclosure_from
                    )
                },
            }
            result = _configure_secret(request, profile=args.aws_profile or "leadpoet-lab")
            print(json.dumps({"ok": True, "targets": [result]}, separators=(",", ":")))
            return 0
        if (
            args.contacts_from is not None
            or args.company_quality_from is not None
            or args.company_judgment_from is not None
            or args.signal_judgment_from is not None
            or args.intent_details_from is not None
            or args.reasoning_capture_from is not None
        ):
            quality_activation = args.company_quality_from is not None
            intent_details_activation = args.intent_details_from is not None
            if args.reasoning_capture_from is not None:
                role = "reasoning_capture_from_only"
                key = "LAB_ARENA_REASONING_CAPTURE_FROM"
                value = args.reasoning_capture_from
                label = "reasoning capture"
            elif args.signal_judgment_from is not None:
                role = "signal_judgment_from_only"
                key = "LAB_ARENA_SIGNAL_JUDGMENT_FROM"
                value = args.signal_judgment_from
                label = "signal judgment"
            elif args.company_judgment_from is not None:
                role = "company_judgment_from_only"
                key = "LAB_ARENA_COMPANY_JUDGMENT_FROM"
                value = args.company_judgment_from
                label = "company judgment"
            elif intent_details_activation:
                role = "intent_details_from_only"
                key = "LAB_ARENA_INTENT_DETAILS_FROM"
                value = args.intent_details_from
                label = "intent details"
            elif quality_activation:
                role = "company_quality_from_only"
                key = "LAB_ARENA_COMPANY_QUALITY_FROM"
                value = args.company_quality_from
                label = "company quality"
            else:
                role = "contacts_from_only"
                key = "LAB_ARENA_CONTACTS_FROM"
                value = args.contacts_from
                label = "contact"
            request = {
                "secret_id": GATEWAY_SECRET, "allowed_accounts": args.allowed_account,
                "apply": args.apply,
                "role": role,
                "aliases": {},
                "updates": {
                    key:
                    _validate_contacts_from(
                        value,
                        label=label,
                    )
                },
            }
            if role == "reasoning_capture_from_only" and value:
                request["updates"]["LAB_ARENA_REASONING_BASELINE_SOURCE_SHA256"] = (
                    args.reasoning_baseline_source_sha256
                )
                request["updates"]["LAB_ARENA_REASONING_BASELINE_SOURCE_URL"] = (
                    args.reasoning_baseline_source_url
                )
            result = _configure_secret(request, profile=args.aws_profile or "leadpoet-lab")
            print(json.dumps({"ok": True, "targets": [result]}, separators=(",", ":")))
            return 0
        if args.standing_vault is not None:
            updates = {"LAB_ARENA_STANDING_VAULT": "1" if args.standing_vault == "enabled" else "0"}
            if args.standing_vault == "enabled":
                updates["LEAD_ORDER_VAULT_CALLER_TOKEN"] = _read_fd(args.vault_caller_token_fd, "vault caller token")
                if args.tool_registry:
                    updates["LEADPOET_TOOL_REGISTRY_DIR"] = "/var/lib/leadpoet/tool-registry"
            request = {
                "secret_id": GATEWAY_SECRET, "allowed_accounts": args.allowed_account,
                "apply": args.apply, "role": "standing_vault_only", "aliases": {},
                "updates": updates,
            }
            result = _configure_secret(request, profile=args.aws_profile or "leadpoet-lab")
            print(json.dumps({"ok": True, "targets": [result]}, separators=(",", ":")))
            return 0
        if args.weekly_slot_decay is not None:
            request = {
                "secret_id": GATEWAY_SECRET, "allowed_accounts": args.allowed_account,
                "apply": args.apply, "role": "weekly_slot_decay_only", "aliases": {},
                "updates": {
                    "LAB_ARENA_WEEKLY_SLOT_DECAY_ENABLED": (
                        "true" if args.weekly_slot_decay == "enabled" else "false"
                    )
                },
            }
            result = _configure_secret(request, profile=args.aws_profile or "leadpoet-lab")
            print(json.dumps({"ok": True, "targets": [result]}, separators=(",", ":")))
            return 0
        if args.contacts_generation is not None:
            request = {
                "secret_id": GATEWAY_SECRET, "allowed_accounts": args.allowed_account,
                "apply": args.apply, "role": "contacts_generation_only", "aliases": {},
                "updates": {
                    "LAB_ARENA_CONTACTS_GENERATION_ENABLED": (
                        "true" if args.contacts_generation == "enabled" else "false"
                    )
                },
            }
            result = _configure_secret(request, profile=args.aws_profile or "leadpoet-lab")
            print(json.dumps({"ok": True, "targets": [result]}, separators=(",", ":")))
            return 0
        if args.miner_credentials_only:
            request = {
                "secret_id": GATEWAY_SECRET, "allowed_accounts": args.allowed_account,
                "apply": args.apply, "role": "miner_credentials", "updates": {},
                "aliases": {},
            }
            if args.miner_credential_kms_key_id is not None:
                request["aliases"] = {}
                request["updates"] = {"LAB_ARENA_CREDENTIAL_KMS_KEY_ID": args.miner_credential_kms_key_id}
            result = _configure_secret(request, profile=args.aws_profile or "leadpoet-lab")
            print(json.dumps({"ok": True, "targets": [result]}, separators=(",", ":")))
            return 0
        if args.prepare_runner:
            account = _check_remote_account(
                args.validator_host, args.ssh_key, args.allowed_account
            )
            runner_wallet = _prepare_runner_wallet(
                args.validator_host, args.ssh_key, apply=args.apply
            )
            print(json.dumps({
                "ok": True,
                "mode": "apply" if args.apply else "check",
                "account": account,
                "runner_wallet": runner_wallet,
            }, separators=(",", ":")))
            return 0
        service_key = _read_fd(args.service_key_fd)
        _validate_service_key(service_key)
        gateway = gateway_nonsecret_updates(args)
        requests = [
            (args.gateway_host, {
                "secret_id": GATEWAY_SECRET, "allowed_accounts": args.allowed_account,
                "apply": args.apply, "role": "gateway", "updates": gateway,
                "service_key": service_key,
                "aliases": {"OPENROUTER_API_KEY": "LAB_ARENA_OPENROUTER_API_KEY",
                            "SCRAPINGDOG_API_KEY": "LAB_ARENA_SCRAPINGDOG_API_KEY",
                            "DEEPLINE_API_KEY": "LAB_ARENA_DEEPLINE_API_KEY",
                            "SUPABASE_URL": "LAB_ARENA_SUPABASE_URL"},
            }),
            (args.validator_host, {
                "secret_id": VALIDATOR_SECRET, "allowed_accounts": args.allowed_account,
                "apply": args.apply, "role": "validator",
                "updates": validator_updates(args), "aliases": {},
            }),
        ]
        # Both read-only preflights must pass before the first possible write.
        preflight = []
        for host, request in requests:
            probe = dict(request)
            probe["apply"] = False
            preflight.append(_configure_secret(probe, profile=args.aws_profile or "leadpoet-lab"))
        results = preflight
        if args.apply:
            results = []
            for host, request in requests:
                try:
                    results.append(_configure_secret(request, profile=args.aws_profile or "leadpoet-lab"))
                except Exception as exc:
                    raise ConfigurationError(
                        "apply failed after %d target(s); inspect version stages before retry: %s"
                        % (len(results), exc)
                    ) from exc
        print(json.dumps({"ok": True, "mode": "apply" if args.apply else "check", "targets": results}, separators=(",", ":")))
        return 0
    except (ConfigurationError, subprocess.TimeoutExpired) as exc:
        print("configuration failed: %s" % exc, file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
