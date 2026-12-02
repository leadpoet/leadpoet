"""Whether an OpenRouter workspace keeps or forwards the prompts sent through it.

A miner's signed consent says they will turn off input and output logging,
data sharing and trace broadcast on the key they fund. These rules read
OpenRouter's own answers, so the gateway and the vault refuse the same
workspaces. Answer shapes were recorded from the live API on December 1 2026.

Dependency-free: the vault image copies this file.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Optional

WORKSPACE_URL = "https://openrouter.ai/api/v1/workspaces/{workspace_id}"
# Without ``workspace_id`` this list comes back empty for every account.
DESTINATIONS_URL = "https://openrouter.ai/api/v1/observability/destinations?workspace_id={workspace_id}"
CONTENT_URL = "https://openrouter.ai/api/v1/generation/content"

LOGGING_ENABLED = "openrouter_logging_enabled"
DATA_SHARING_ENABLED = "openrouter_data_sharing_enabled"
TRACE_DESTINATION_PRESENT = "openrouter_trace_destination_present"

_WORKSPACE_ID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")
# ``is_observability_broadcast_enabled`` is not read: it stays true after the
# last destination is deleted, so the destination list decides instead.
_SWITCHES = (
    ("is_observability_io_logging_enabled", LOGGING_ENABLED),
    ("is_data_discount_logging_enabled", DATA_SHARING_ENABLED),
)

STORED, CLEAN, PENDING, UNKNOWN = "stored", "clean", "pending", "unknown"
_NOT_STORED = "Content not available for this generation"


class Unreadable(ValueError):
    """OpenRouter's answer is not the recorded shape, so nothing is proved."""


def workspace_id(key: Any) -> str:
    """The workspace a key belongs to, from OpenRouter's answer about that key."""

    value = key.get("workspace_id") if isinstance(key, Mapping) else None
    if not isinstance(value, str) or _WORKSPACE_ID.fullmatch(value) is None:
        raise Unreadable("workspace_id")
    return value


def refusal(expected_workspace: str, workspace: Any, destinations: Any) -> Optional[str]:
    """Why this workspace may not fund work, or None when it keeps nothing.

    Any trace destination refuses, switched on or not: one click turns it on,
    and no later call can show that it was.
    """

    data = workspace.get("data") if isinstance(workspace, Mapping) else None
    if not isinstance(data, Mapping) or data.get("id") != expected_workspace:
        raise Unreadable("workspace")
    for field, code in _SWITCHES:
        if data.get(field) is True:
            return code
        if data.get(field) is not False:
            raise Unreadable(field)
    rows = destinations.get("data") if isinstance(destinations, Mapping) else None
    total = destinations.get("total_count") if isinstance(destinations, Mapping) else None
    if not isinstance(rows, list) or type(total) is not int or total < 0:
        raise Unreadable("destinations")
    return TRACE_DESTINATION_PRESENT if rows or total else None


def content_verdict(status: int, document: Any) -> str:
    """What OpenRouter's stored-content read says about one generation.

    ``stored`` needs the prompt or the reply itself in the answer. ``clean``
    is only OpenRouter's exact not-stored answer. A generation OpenRouter has
    not written yet is ``pending``; anything else proves nothing.
    """

    document = document if isinstance(document, Mapping) else {}
    if status == 200:
        data = document.get("data")
        if isinstance(data, Mapping) and (data.get("input") is not None or data.get("output") is not None):
            return STORED
        return UNKNOWN
    error = document.get("error")
    message = error.get("message") if isinstance(error, Mapping) else None
    if status != 404 or not isinstance(message, str):
        return UNKNOWN
    if message == _NOT_STORED:
        return CLEAN
    if message.startswith("Generation ") and message.endswith(" not found"):
        return PENDING
    return UNKNOWN


__all__ = [
    "CLEAN", "CONTENT_URL", "DATA_SHARING_ENABLED", "DESTINATIONS_URL", "LOGGING_ENABLED", "PENDING", "STORED",
    "TRACE_DESTINATION_PRESENT", "UNKNOWN", "Unreadable", "WORKSPACE_URL", "content_verdict", "refusal",
    "workspace_id",
]
