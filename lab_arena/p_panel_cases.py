"""Poet's four sandbox P panels as one evaluation-only family: units, pinned Poet tree and engine.

The component gap read (Poet-26B `docs/component-gap-read.md`) compares a frontier model with
untuned Inkling-2-Mini on heldout-P8, V3-BRIEF-REVIEW-DEV, contact-P9 and contact-P10. Each unit is
one native world from Poet's `harness/gtm-tasks` at `HARNESS_COMMIT`. The model acts through a
strict JSON action schema instead of native tool calls, because the evaluation lane carries text
only. `p_panel_engine.py` runs the pinned Poet code in its own isolated process; the worker and
the gateway call the same engine, so the request the gateway authorizes is the one the worker
built.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

HARNESS_COMMIT = "72ed44fa16d32900b12ee345972a1f7391830255"
CASES_SHA256 = "2a6e3680e2a7a341af52faf07c4f9855d79cb21d94bae71acd7a5eb20e8a1493"
ENGINE_SHA256 = "88eeb3c094b596549fafe6d220c9186e965f6db3728114b7328af9701408fadb"
PANELS = ("heldout-P8", "V3-BRIEF-REVIEW-DEV", "contact-P9", "contact-P10")
SCENARIO_PREFIX = {"heldout-P8": "PH8", "V3-BRIEF-REVIEW-DEV": "PBR", "contact-P9": "PC9", "contact-P10": "PC10"}
MAX_TURNS = 64
HARNESS_ENV = "LAB_ARENA_P_PANEL_HARNESS"
ENGINE_TIMEOUT_SECONDS = 120
_HERE = Path(__file__).resolve().parent
ENGINE = _HERE / "p_panel_engine.py"
CASES = _HERE / "p_panel_cases.json"


class PPanelError(RuntimeError):
    pass


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@lru_cache(maxsize=1)
def manifest() -> dict[str, Any]:
    raw = CASES.read_bytes()
    if _sha256(raw) != CASES_SHA256 or _sha256(ENGINE.read_bytes()) != ENGINE_SHA256:
        raise PPanelError("P-panel cases or engine differ from the pinned release")
    data = json.loads(raw)
    if data.get("harness_commit") != HARNESS_COMMIT or [c["unit"] for c in data["cases"]] != _expected_units():
        raise PPanelError("P-panel manifest differs from its commit or unit order")
    return data


def _expected_units() -> list[str]:
    seeds = range(40000000, 40000200)
    return ([f"heldout-P8:{s}" for s in seeds] + [f"V3-BRIEF-REVIEW-DEV:{i}" for i in range(200)]
            + [f"contact-P9:{s}" for s in seeds] + [f"contact-P10:{s}" for s in seeds])


def parse_unit(unit: str) -> tuple[str, int]:
    panel, _, seed = str(unit).rpartition(":")
    if panel not in PANELS or not seed.isdigit():
        raise PPanelError("not a P-panel unit")
    return panel, int(seed)


def scenario_id(unit: str) -> str:
    panel, seed = parse_unit(unit)
    return f"{SCENARIO_PREFIX[panel]}-s{seed + 1 if panel == 'V3-BRIEF-REVIEW-DEV' else seed}"


def units() -> list[str]:
    return [case["unit"] for case in manifest()["cases"]]


def price_check_units() -> list[str]:
    """Ten units per panel: the lowest SHA-256 of the UTF-8 unit ID, ties by unit ID (Poet frozen list)."""
    chosen = []
    for panel in PANELS:
        ranked = sorted((u for u in units() if parse_unit(u)[0] == panel),
                        key=lambda u: (_sha256(u.encode("utf-8")), u))
        chosen.extend(ranked[:10])
    return chosen


@lru_cache(maxsize=1)
def _by_unit() -> dict[str, dict[str, Any]]:
    return {case["unit"]: case for case in manifest()["cases"]}


def case(unit: str) -> dict[str, Any]:
    found = _by_unit().get(unit)
    if found is None:
        raise PPanelError("unregistered P-panel unit")
    return found


@lru_cache(maxsize=1)
def by_initial_hash() -> dict[str, str]:
    return {case["initial_messages_sha256"]: case["unit"] for case in manifest()["cases"]}


def action_schema_hashes() -> frozenset[str]:
    return frozenset(case["action_schema_sha256"] for case in manifest()["cases"])


def harness_root(inputs: str | os.PathLike | None = None) -> Path:
    """Worker: `<inputs>/p-panel/<commit>`. Gateway: the directory named by LAB_ARENA_P_PANEL_HARNESS."""
    if inputs is not None:
        return Path(inputs) / "p-panel" / HARNESS_COMMIT
    path = os.environ.get(HARNESS_ENV)
    if not path:
        raise PPanelError("p_panel_gateway_fixture_unavailable")
    return Path(path)


def engine(root: str | os.PathLike, request: dict[str, Any]) -> dict[str, Any]:
    """Run the pinned engine on the staged tree in a fresh isolated interpreter."""
    manifest()
    body = json.dumps({**request, "files": manifest()["files"]}, ensure_ascii=False)
    try:
        done = subprocess.run([sys.executable, "-I", "-S", "-B", str(ENGINE), str(root)], input=body,
                              capture_output=True, text=True, timeout=ENGINE_TIMEOUT_SECONDS, check=False)
    except subprocess.TimeoutExpired as exc:
        raise PPanelError("p_panel_engine_timeout") from exc
    try:
        answer = json.loads(done.stdout)
    except ValueError as exc:
        raise PPanelError("p_panel_engine_failed") from exc
    if done.returncode != 0 or not isinstance(answer, dict) or "error" in answer:
        raise PPanelError("p_panel_engine_refused: " + str(answer.get("error") if isinstance(answer, dict) else ""))
    return answer


def advance(root, unit: str, contents: list[str], *, end: str | None = None) -> dict[str, Any]:
    registered = case(unit)
    answer = engine(root, {"op": "advance", "unit": unit, "contents": list(contents),
                           **({"end": end} if end is not None else {})})
    if any(answer.get(key) != registered[key]
           for key in ("unit", "task_sha256", "initial_messages_sha256", "action_schema_sha256")):
        raise PPanelError("engine opening differs from the registered unit")
    return answer


__all__ = ["HARNESS_COMMIT", "MAX_TURNS", "PANELS", "PPanelError", "action_schema_hashes", "advance",
           "by_initial_hash", "case", "engine", "harness_root", "manifest", "parse_unit",
           "price_check_units", "scenario_id", "units"]
