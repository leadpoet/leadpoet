"""Repository-wide boundaries that AGENTS.md used to state in prose."""

from __future__ import annotations

import ast
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

SECRET = re.compile(
    r"AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----|sk-or-v1-[0-9a-f]{20,}|sk-ant-[A-Za-z0-9_-]{20,}"
    r"|ghp_[A-Za-z0-9]{36}|github_pat_[A-Za-z0-9_]{30,}|xox[abp]-[0-9A-Za-z-]{10,}|sk_live_[0-9A-Za-z]{16,}"
)
FAKE_SECRETS = {"AKIAABCDEFGHIJKLMNOP"}  # Scrubber fixture in tests/test_sentry_scrubbing.py.

# Weights reach the chain only through the signed-state path; nothing else builds a weight extrinsic.
WEIGHT_CALLS = {"set_weights", "commit_weights", "reveal_weights", "commit_crv3_weights",
                "commit_timelocked_weights", "commit_timelocked_mechanism_weights",
                "encode_commit_timelocked_call"}
WEIGHT_PATH = {"lab_arena/weight_signer.py", "leadpoet_canonical/hotkey_authority_v2.py"}


def _tracked(*patterns):
    try:
        out = subprocess.run(["git", "ls-files", "-z", *patterns], cwd=ROOT, check=True,
                             capture_output=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [p for p in out.decode().split("\0") if p and (ROOT / p).is_file()]


def _is_fake(value):
    tail = value.split("-")[-1].split("_")[-1]
    return value in FAKE_SECRETS or len(set(tail)) <= 2


def test_no_secret_shaped_values_are_tracked():
    found = []
    for path in _tracked():
        try:
            text = (ROOT / path).read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        found += [f"{path}: {m.group(0)[:12]}..." for m in SECRET.finditer(text) if not _is_fake(m.group(0))]
    assert not found, f"secret-shaped values are tracked (use placeholders): {found}"


def _weight_references(tree):
    for node in ast.walk(tree):
        name = (node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name)
                else node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None)
        if name in WEIGHT_CALLS:
            yield node.lineno


def test_only_the_signed_state_path_builds_weight_extrinsics():
    offenders = []
    for path in _tracked("*.py"):
        if path.startswith("tests/") or path in WEIGHT_PATH:
            continue
        try:
            tree = ast.parse((ROOT / path).read_bytes(), filename=path)
        except SyntaxError:
            continue
        offenders += [f"{path}:{line}" for line in _weight_references(tree)]
    assert not offenders, f"manual weight calls outside {sorted(WEIGHT_PATH)}: {offenders}"


def test_lead_order_lane_weights_are_not_wired_into_weight_submission():
    # docs/gamma-lead-orders.md "Boundaries": wiring the lane into the signer is a separate reviewed change.
    offenders = []
    for path in _tracked("*.py"):
        if path.startswith(("tests/", "lab_arena/lead_orders/")):
            continue
        text = (ROOT / path).read_text(encoding="utf-8", errors="replace")
        if "merge_lane_weights" in text or "lead_orders.weights" in text or "lead_orders import weights" in text:
            offenders.append(path)
    assert not offenders, f"lead-order lane weights reached weight submission: {offenders}"
