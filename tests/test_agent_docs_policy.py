"""Keep agent-facing prose small, linked and checkable.

Git history is the archive for plans, audits and dated reports, so none of them are tracked.
A new rule belongs in a test or lint; prose is only for taste, traps and outside boundaries.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ROUTER = ("AGENTS.md", "CLAUDE.md")
ROUTER_MAX_LINES = 45
ROUTER_MAX_BYTES = 5500

# Directory names that hold living plans, archives or scratch. Fixtures read by tests may
# keep such a name only when listed here.
BANNED_DIRS = {
    "plan", "plans", "archive", "archives", "notes", "report", "reports", "research_notes",
    "handoff", "handoffs", "scratch", "draft", "drafts", "history", "evidence", "audit", "audits",
}
FIXTURE_DIRS = ("docs/evidence/full-thinking/",)  # Read by tests/lab_arena full-thinking tests.

# A dated or plan-like name marks a one-off document, not a standing one.
BANNED_NAME = re.compile(
    r"(20\d{6}|\d{6}\b|(^|[-_])(plan|handoff|history|archive|backlog|followup|scratch|notes|audit)([-_.]|$))",
    re.IGNORECASE,
)
ROOT_MARKDOWN = {"README.md", "AGENTS.md", "CLAUDE.md", "TELEMETRY.md"}
# Markdown outside docs/ that is not a README. Each must be linked from the router or a doc.
OTHER_MARKDOWN = {"lab_arena/RUNBOOK.md", "gateway/observability/HOST_METRICS.md"}

LINK = re.compile(r"\]\(([^)\s#]+)(?:#[^)\s]*)?\)")
BACKTICK = re.compile(r"`([^`\s]+)`")


def _tracked() -> list[str]:
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout")
    return [p for p in out.decode().split("\0") if p and (ROOT / p).exists()]


def _markdown() -> list[str]:
    return [p for p in _tracked() if p.endswith(".md")]


def test_router_files_are_identical_and_small():
    agents, claude = ((ROOT / name).read_bytes() for name in ROUTER)
    assert agents == claude, "AGENTS.md and CLAUDE.md must be byte-identical"
    assert len(agents.splitlines()) <= ROUTER_MAX_LINES, "router grew; move rules into tests"
    assert len(agents) <= ROUTER_MAX_BYTES, "router grew; move rules into tests"


def test_no_tracked_plan_archive_or_scratch_folders():
    bad = [
        p for p in _tracked()
        if not p.startswith(FIXTURE_DIRS) and BANNED_DIRS & {part.lower() for part in p.split("/")[:-1]}
    ]
    assert not bad, f"plans, archives and reports live in git history, not the tree: {bad[:10]}"


def test_markdown_is_standing_documentation_in_known_places():
    misplaced, dated = [], []
    for path in _markdown():
        name = path.rsplit("/", 1)[-1]
        if path.startswith(FIXTURE_DIRS) or path.startswith("tests/fixtures/"):
            continue
        if "/" not in path:
            if path not in ROOT_MARKDOWN:
                misplaced.append(path)
        elif not (path.startswith("docs/") or name == "README.md" or path in OTHER_MARKDOWN):
            misplaced.append(path)
        if BANNED_NAME.search(name.removesuffix(".md")):
            dated.append(path)
    assert not misplaced, f"markdown outside root/docs/README: {misplaced}"
    assert not dated, f"dated or plan-like docs belong in an issue or PR: {dated}"


def test_every_doc_is_linked_from_somewhere():
    tracked = _tracked()
    texts = {}
    for path in tracked:
        if path.endswith((".md", ".py", ".yml", ".yaml", ".sh", ".toml", ".cfg", ".json")) or "Dockerfile" in path:
            try:
                texts[path] = (ROOT / path).read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
    orphans = []
    for doc in _markdown():
        if "/" not in doc or doc.startswith(FIXTURE_DIRS) or doc.startswith("tests/fixtures/"):
            continue
        name = doc.rsplit("/", 1)[-1]
        needle = doc if name == "README.md" else name
        if not any(needle in text for path, text in texts.items() if path != doc):
            orphans.append(doc)
    assert not orphans, f"docs nothing links to: {orphans}"


def test_relative_markdown_links_resolve():
    broken = []
    for doc in _markdown():
        if doc.startswith(FIXTURE_DIRS):
            continue
        base = (ROOT / doc).parent
        for target in LINK.findall((ROOT / doc).read_text(encoding="utf-8")):
            if "://" in target or target.startswith("mailto:"):
                continue
            if not (base / target).exists():
                broken.append(f"{doc} -> {target}")
    assert not broken, f"broken relative links: {broken}"


def test_router_names_real_files_and_symbols():
    text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    missing = []
    for token in BACKTICK.findall(text):
        path, _, symbol = token.partition("::")
        if not re.search(r"\.(py|md|sh|yml|yaml|sql|json)$", path) or path.startswith(("$", "~", "<")):
            continue
        if not (ROOT / path).exists():
            missing.append(token)
        elif symbol and not re.search(
            rf"^\s*(?:async\s+)?(?:def|class)\s+{re.escape(symbol)}\b|^{re.escape(symbol)}\s*=",
            (ROOT / path).read_text(encoding="utf-8"), re.MULTILINE,
        ):
            missing.append(token)
    assert not missing, f"router points at names that do not exist: {missing}"
