"""Frozen public metadata for the December 4 ranked comparison.

No prompts, tool payloads, trajectories, credentials, or vault state are
loaded by this module. Receipt and mutation checks belong in offline tests.
"""

from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path


SCHEMA = "leadpoet.claude-ranked-campaign-inputs.v1"
SOURCE_REQUEST = "outputs/claude-prospecting-evaluation-request-2026-12-04.json"
RUNNER_SHA256 = "db153a4c366b942c8996110e5f7956b5db1bbc7bf2ae47d2b2bfedccf78c5390"
HARNESS_COMMIT = "eb6e0f79399c87782ad12f0c1749a2e66efb9736"
ACTION_SCHEMA_SHA256 = "96b4f941250690bf0e468f80cb60da01082422de56fc4129bd8fa29345f192e1"
STRICT_ACTION_SCHEMA_SHA256 = "9291be1d219cab6138074de229995ae12fec60c2230db2565f98202149e8c6bf"
MANIFEST_SHA256 = "36e5e9913ab2cf18694df467e3831c7730f37dc5ae57fb7f366846f367436808"
CASES_SHA256 = "1fb92349986bb5588f914841cda5ed26bae7f91514692a048f9584c602e1e49f"

# Accepted leads from the 36 archived Mini ranked receipts, in manifest order.
# Both initial-message and public-brief hashes were matched before extracting counts.
# Report-only reference. Never include these answers in an offer or model input.
MINI_RANKED_ACCEPTED = (
    1, 2, 1, 2, 0, 2, 1, 2, 0, 2, 0, 2, 1, 0, 1, 0, 1, 1,
    2, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1,
)


@dataclass(frozen=True, slots=True)
class RankedCase:
    ordinal: int
    market: str
    seed: int
    lookup_budget: int
    public_brief_sha256: str
    ranked_initial_messages_sha256: str


def _load() -> tuple[RankedCase, ...]:
    payload = json.loads(Path(__file__).with_name("ranked_cases.json").read_text(encoding="utf-8"))
    identity = {"schema": SCHEMA, "source_request": SOURCE_REQUEST,
                "runner_sha256": RUNNER_SHA256, "harness_commit": HARNESS_COMMIT,
                "action_schema_sha256": ACTION_SCHEMA_SHA256, "manifest_sha256": MANIFEST_SHA256}
    if any(payload.get(key) != value for key, value in identity.items()):
        raise ValueError("ranked campaign source identity changed")
    rows = payload.get("cases")
    if not isinstance(rows, list) or len(rows) != 36:
        raise ValueError("ranked campaign must contain 36 cases")
    fields = {"market", "seed", "lookup_budget", "public_brief_sha256", "ranked_initial_messages_sha256"}
    canonical = json.dumps(rows, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(canonical).hexdigest() != CASES_SHA256:
        raise ValueError("ranked campaign roster digest changed")
    records = []
    seen = set()
    for ordinal, row in enumerate(rows, 1):
        if set(row) != fields or (row["market"], row["seed"]) in seen:
            raise ValueError("ranked campaign case identity changed")
        seen.add((row["market"], row["seed"]))
        records.append(RankedCase(ordinal, **row))
    if len({record.market for record in records}) != 14:
        raise ValueError("ranked campaign market count changed")
    return tuple(records)


_CASES = _load()
_bounded_hashes = json.loads(Path(__file__).with_name("ranked_bounded_inputs.json").read_bytes())
if hashlib.sha256(json.dumps(_bounded_hashes, separators=(",", ":")).encode()).hexdigest() != (
        "c7a412610936923f623d37eb7c6b4a671cd8733124ee519bceaa43522d114697"):
    raise ValueError("bounded-action input hashes changed")
_BOUNDED_CASES = tuple(replace(case, ranked_initial_messages_sha256=value)
                       for case, value in zip(_CASES, _bounded_hashes, strict=True))


def cases(bounded_actions=False) -> tuple[RankedCase, ...]:
    """Return the immutable 1-based roster in frozen source order."""

    return _BOUNDED_CASES if bounded_actions else _CASES
