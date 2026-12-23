"""Poet's four sandbox P panels as one evaluation-only family: units, pinned Poet tree and engine.

The component gap read (Poet-26B `docs/component-gap-read.md`) compares a frontier model with
untuned Inkling-2-Mini on heldout-P8, V3-BRIEF-REVIEW-DEV, contact-P9 and contact-P10. Each unit is
one native world from Poet's `harness/gtm-tasks` at `HARNESS_COMMIT`. The model acts through a
strict JSON action schema instead of native tool calls, because the evaluation lane carries text
only. `p_panel_engine.py` runs the pinned Poet code in its own isolated process; the worker and
the gateway call the same engine, so the request the gateway authorizes is the one the worker
built.

Two action protocols run on the same tree, units and tasks. v1 (`p_panel_engine.py`,
`p_panel_cases.json`) writes a call as {"name", "arguments"}; v2 (`p_panel_engine_v2.py`,
`p_panel_cases_v2.json`) keys each call by its tool's name, so a provider that decodes the sorted
schema strictly names the tool before any argument. Every function takes the protocol, "v1" by
default; a stage's protocol comes from `collection_p_panel_spec.stage_protocol`.

A third protocol, "clear", keeps v1's action format and serves authored contact cases on Poet's clear
desk (`p_panel_engine_clear.py`, `p_panel_cases_clear.json`) for the reference reads of cards
contact-independent-v1 and contact-independent-v2. It has its own pinned Poet tree, staged beside the
other one, and its tasks are a private `tasks.jsonl` staged beside both as `<its SHA-256>.jsonl`. This
repository holds only that digest and each case's digests, never a case. No card is registered yet:
the manifest lists no tasks and no cases, so nothing can run under "clear".
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any

HARNESS_COMMIT = "72ed44fa16d32900b12ee345972a1f7391830255"
CASES_SHA256 = "2a6e3680e2a7a341af52faf07c4f9855d79cb21d94bae71acd7a5eb20e8a1493"
ENGINE_SHA256 = "88eeb3c094b596549fafe6d220c9186e965f6db3728114b7328af9701408fadb"
CASES_V2_SHA256 = "f11a1510506bfdad140bbbde0532ffbb6382eebff121e8348c7c4fd6187ea947"
ENGINE_V2_SHA256 = "f4c65b037b23418622c00c511392aa286699ef5f9ae0ab947d062e4c38b6e1a3"
CLEAR_HARNESS_COMMIT = "a313358165fbb69ee641b9c799f432f1b0fc6665"
# Separate pin for the reviewed, currently unregistered Card 2 candidate (board 5380).
# Only an exact, independently authorized release of that bank can bind the four stages.
CONTACT_V1_REGISTRY_SHA256 = "07150384bb3b5a0ccf1139743d2caac24f482bef36f2c07f4ab1dd08f2049ef5"
CASES_CLEAR_SHA256 = "89316c457415ccdbca39b1cb4886962f0fea25d1e4492b60b0d18a2115793b6e"
ENGINE_CLEAR_SHA256 = "d1425ff8c5b995d374fff012c0f3d8bc141095144c6bf77131ae2f0d5bf34df6"
PROTOCOLS = ("v1", "v2", "clear")
ACTION_PROTOCOLS = {"v1": "p_panel_json_actions_v1", "v2": "p_panel_json_actions_v2",
                    "clear": "p_panel_json_actions_v1_clear_desk"}
# The `edition` of the World `contact_authored.desk("clear")` serves at CLEAR_HARNESS_COMMIT.
CLEAR_DESK = "contact-desk-plain-complete.v3"
# A clear-desk unit is `<card>:<case ID>`. The two cards share case IDs, so the slot name carries the card.
CLEAR_SCENARIO_PREFIX = {"contact-independent-v1": "CI1", "contact-independent-v2": "CI2"}
CLEAR_CASE_ID = re.compile(r"[A-Z]-P(?:9|10)-[0-9]{3}")
PANELS = ("heldout-P8", "V3-BRIEF-REVIEW-DEV", "contact-P9", "contact-P10")
SCENARIO_PREFIX = {"heldout-P8": "PH8", "V3-BRIEF-REVIEW-DEV": "PBR", "contact-P9": "PC9", "contact-P10": "PC10"}
MAX_TURNS = 64
HARNESS_ENV = "LAB_ARENA_P_PANEL_HARNESS"
ENGINE_TIMEOUT_SECONDS = 120
_HERE = Path(__file__).resolve().parent
ENGINE = _HERE / "p_panel_engine.py"
CASES = _HERE / "p_panel_cases.json"
ENGINE_V2 = _HERE / "p_panel_engine_v2.py"
CASES_V2 = _HERE / "p_panel_cases_v2.json"
ENGINE_CLEAR = _HERE / "p_panel_engine_clear.py"
CASES_CLEAR = _HERE / "p_panel_cases_clear.json"
REPLAY_RUNNER = _HERE / "p_panel_replay_runner.py"
REPLAY_RUNNER_SHA256 = "537e43b843564adc6f83ec18cb3d48bab8e1df3d7f174ac8201e031b37898847"


class PPanelError(RuntimeError):
    pass


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pins(protocol: str = "v1") -> tuple[str, str]:
    """A protocol's pinned (cases_sha256, engine_sha256)."""
    if protocol == "v1":
        return CASES_SHA256, ENGINE_SHA256
    if protocol == "v2":
        return CASES_V2_SHA256, ENGINE_V2_SHA256
    if protocol == "clear":
        return CASES_CLEAR_SHA256, ENGINE_CLEAR_SHA256
    raise PPanelError("unknown P-panel action protocol")


def harness_commit(protocol: str = "v1") -> str:
    """The Poet revision a protocol's tree is pinned to."""
    pins(protocol)
    return CLEAR_HARNESS_COMMIT if protocol == "clear" else HARNESS_COMMIT


def _engine_path(protocol: str) -> Path:
    pins(protocol)
    return {"v1": ENGINE, "v2": ENGINE_V2, "clear": ENGINE_CLEAR}[protocol]


def _cases_path(protocol: str) -> Path:
    pins(protocol)
    return {"v1": CASES, "v2": CASES_V2, "clear": CASES_CLEAR}[protocol]


@lru_cache(maxsize=4)
def manifest(protocol: str = "v1") -> dict[str, Any]:
    cases_pin, engine_pin = pins(protocol)
    raw = _cases_path(protocol).read_bytes()
    # v2 and the clear desk run v1's code as well, so v1's engine stays pinned under every protocol.
    if (_sha256(raw) != cases_pin or _sha256(ENGINE.read_bytes()) != ENGINE_SHA256
            or _sha256(_engine_path(protocol).read_bytes()) != engine_pin):
        raise PPanelError("P-panel cases or engine differ from the pinned release")
    data = json.loads(raw)
    if protocol == "clear":
        return _checked_clear(data)
    if data.get("harness_commit") != HARNESS_COMMIT or [c["unit"] for c in data["cases"]] != _expected_units():
        raise PPanelError("P-panel manifest differs from its commit or unit order")
    if protocol != "v1":
        first = manifest()
        if (data.get("action_protocol") != ACTION_PROTOCOLS[protocol] or data.get("files") != first["files"]
                or [c["task_sha256"] for c in data["cases"]] != [c["task_sha256"] for c in first["cases"]]):
            raise PPanelError("P-panel manifest differs from the v1 tree or tasks")
    return data


def _checked_clear(data: dict[str, Any]) -> dict[str, Any]:
    """The clear-desk manifest: one tasks.jsonl digest per registered card, and cases of those cards only."""
    tasks, listed = data.get("tasks_sha256"), [case["unit"] for case in data["cases"]]
    if (data.get("harness_commit") != CLEAR_HARNESS_COMMIT or data.get("desk") != CLEAR_DESK
            or data.get("action_protocol") != ACTION_PROTOCOLS["clear"] or not isinstance(tasks, dict)
            or any(not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None
                   for digest in tasks.values())
            or len(set(listed)) != len(listed) or {_clear_unit(unit)[0] for unit in listed} != set(tasks)
            or any(case.get("scenario_id") != scenario_id(case["unit"]) for case in data["cases"])):
        raise PPanelError("clear-desk manifest differs from its commit, desk or registered cards")
    return data


def _clear_unit(unit: str) -> tuple[str, str]:
    card, _, case_id = str(unit).partition(":")
    if card not in CLEAR_SCENARIO_PREFIX or CLEAR_CASE_ID.fullmatch(case_id) is None:
        raise PPanelError("not a clear-desk unit")
    return card, case_id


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
    if str(unit).partition(":")[0] in CLEAR_SCENARIO_PREFIX:
        card, case_id = _clear_unit(unit)
        return f"{CLEAR_SCENARIO_PREFIX[card]}-{case_id}"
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


@lru_cache(maxsize=4)
def _by_unit(protocol: str = "v1") -> dict[str, dict[str, Any]]:
    return {case["unit"]: case for case in manifest(protocol)["cases"]}


def case(unit: str, protocol: str = "v1") -> dict[str, Any]:
    found = _by_unit(protocol).get(unit)
    if found is None:
        raise PPanelError("unregistered P-panel unit")
    return found


@lru_cache(maxsize=1)
def by_initial_hash() -> dict[str, tuple[str, str]]:
    """Every registered opening digest, under every protocol: digest -> (unit, protocol)."""
    found: dict[str, tuple[str, str]] = {}
    for protocol in PROTOCOLS:
        for case in manifest(protocol)["cases"]:
            if found.setdefault(case["initial_messages_sha256"], (case["unit"], protocol)) != (case["unit"], protocol):
                raise PPanelError("P-panel opening digest registered twice")
    return found


@lru_cache(maxsize=1)
def action_schema_hashes() -> dict[str, str]:
    """Every registered action schema digest and the one protocol it belongs to."""
    found: dict[str, str] = {}
    for protocol in PROTOCOLS:
        for case in manifest(protocol)["cases"]:
            if found.setdefault(case["action_schema_sha256"], protocol) != protocol:
                raise PPanelError("P-panel action schema shared by two protocols")
    return found


def tree_root(root: str | os.PathLike, protocol: str = "v1") -> Path:
    """The protocol's tree. The worker and gateway name the v1 tree; the clear desk's stands beside it."""
    root = Path(root)
    return root.with_name(CLEAR_HARNESS_COMMIT) if protocol == "clear" and root.name == HARNESS_COMMIT else root


def task_row(root: str | os.PathLike, unit: str) -> dict[str, Any]:
    """The unit's row of its card's staged tasks.jsonl, read only while the whole file matches its registered digest."""
    card, case_id = _clear_unit(unit)
    expected = manifest("clear")["tasks_sha256"].get(card)
    if expected is None:
        raise PPanelError("clear-desk card has no registered tasks")
    try:
        raw = Path(root).with_name(expected + ".jsonl").read_bytes()
    except OSError:
        raise PPanelError("clear-desk tasks are not staged") from None
    if _sha256(raw) != expected:
        raise PPanelError("clear-desk tasks differ from their registered digest")
    found = [row for row in map(json.loads, raw.splitlines()) if row.get("case_id") == case_id]
    if len(found) != 1:
        raise PPanelError("clear-desk tasks hold no single row for the unit")
    if found[0].get("desk") != CLEAR_DESK:
        raise PPanelError("clear-desk task was cut for another desk")
    return found[0]


def harness_root(inputs: str | os.PathLike | None = None) -> Path:
    """Worker: `<inputs>/p-panel/<commit>`. Gateway: the directory named by LAB_ARENA_P_PANEL_HARNESS."""
    if inputs is not None:
        return Path(inputs) / "p-panel" / HARNESS_COMMIT
    path = os.environ.get(HARNESS_ENV)
    if not path:
        raise PPanelError("p_panel_gateway_fixture_unavailable")
    return Path(path)


def engine(root: str | os.PathLike, request: dict[str, Any], protocol: str = "v1") -> dict[str, Any]:
    """Run the protocol's pinned engine on the staged tree in a fresh isolated interpreter."""
    request = {**request, "files": manifest(protocol)["files"]}
    if protocol == "clear":
        # The engine is told its rows; it never opens the task file. ASCII keeps them exact under any locale.
        request["rows"] = [task_row(root, unit) for unit in request.get("units") or [request["unit"]]]
        root = tree_root(root, protocol)
    body = json.dumps(request, ensure_ascii=protocol == "clear")
    try:
        done = subprocess.run([sys.executable, "-I", "-S", "-B", str(_engine_path(protocol)), str(root)], input=body,
                              capture_output=True, text=True, timeout=ENGINE_TIMEOUT_SECONDS, check=False)
    except subprocess.TimeoutExpired as exc:
        raise PPanelError("p_panel_engine_timeout") from exc
    return _answer(done.stdout, done.returncode)


def _answer(payload, returncode=0):
    try:
        answer = json.loads(payload)
    except ValueError as exc:
        raise PPanelError("p_panel_engine_failed") from exc
    if returncode != 0 or not isinstance(answer, dict) or "error" in answer:
        raise PPanelError("p_panel_engine_refused: " + str(answer.get("error") if isinstance(answer, dict) else ""))
    return answer


def _validate_advance(registered, answer):
    if any(answer.get(key) != registered[key]
           for key in ("unit", "task_sha256", "initial_messages_sha256", "action_schema_sha256")):
        raise PPanelError("engine opening differs from the registered unit")
    return answer


def _replay_turn(child, data):
    """Bound the entire pipe exchange, including a stalled write or partial response."""
    expired = threading.Event()

    def timeout():
        expired.set()
        child.kill()

    timer = threading.Timer(ENGINE_TIMEOUT_SECONDS, timeout)
    timer.start()
    try:
        child.stdin.write(data)
        child.stdin.flush()
        line = child.stdout.readline()
    except OSError as exc:
        raise PPanelError("p_panel_engine_timeout" if expired.is_set() else "p_panel_engine_failed") from exc
    finally:
        timer.cancel()
        timer.join()
    if expired.is_set():
        raise PPanelError("p_panel_engine_timeout")
    if not line.endswith("\n"):
        raise PPanelError("p_panel_engine_failed")
    return _answer(line)


@contextmanager
def replay_session(root: str | os.PathLike, protocol: str = "v1"):
    """Share imports within one replay only. Each turn rebuilds the world from its history."""
    if protocol == "clear":
        yield advance  # A desk case takes a few turns, so each one runs in its own engine process.
        return
    files = manifest(protocol)["files"]
    # A cached manifest may predate a checkout change. v2 also executes v1.
    if (_sha256(ENGINE.read_bytes()) != ENGINE_SHA256
            or (protocol == "v2" and _sha256(ENGINE_V2.read_bytes()) != ENGINE_V2_SHA256)):
        raise PPanelError("P-panel engine differs from the pinned release")
    if _sha256(REPLAY_RUNNER.read_bytes()) != REPLAY_RUNNER_SHA256:
        raise PPanelError("P-panel replay runner differs from the pinned release")
    expected_root, expected_protocol = root, protocol
    command = [sys.executable, "-I", "-S", "-B", str(REPLAY_RUNNER), str(root), protocol]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, text=True) as child:
        def step(root, unit, contents, *, end=None, protocol="v1"):
            if root != expected_root or protocol != expected_protocol:
                raise PPanelError("replay changed engine or harness")
            registered = case(unit, protocol)
            request = {"unit": unit, "contents": contents, "end": end, "files": files}
            answer = _replay_turn(child, json.dumps(request) + "\n")
            return _validate_advance(registered, answer)

        try:
            yield step
            # A result is final only after the isolated engine exits cleanly.
            child.stdin.close()
            if child.wait(timeout=ENGINE_TIMEOUT_SECONDS) or child.stdout.read():
                raise PPanelError("p_panel_engine_failed")
        except subprocess.TimeoutExpired as exc:
            raise PPanelError("p_panel_engine_timeout") from exc
        finally:
            child.kill()


def advance(root, unit: str, contents: list[str], *, end: str | None = None, protocol: str = "v1") -> dict[str, Any]:
    registered = case(unit, protocol)
    answer = engine(root, {"op": "advance", "unit": unit, "contents": list(contents),
                           **({"end": end} if end is not None else {})}, protocol)
    _validate_advance(registered, answer)
    if protocol == "clear" and answer["state"] == "terminal" and answer["reference_row"]["desk_served"] != CLEAR_DESK:
        raise PPanelError("the desk served is not the clear desk")
    return answer


__all__ = ["ACTION_PROTOCOLS", "CLEAR_DESK", "CLEAR_HARNESS_COMMIT", "HARNESS_COMMIT", "MAX_TURNS", "PANELS",
           "PPanelError", "PROTOCOLS",
           "action_schema_hashes", "advance", "by_initial_hash", "case", "engine", "harness_commit", "harness_root",
           "manifest", "parse_unit", "pins", "price_check_units", "replay_session", "scenario_id", "task_row",
           "tree_root", "units"]
