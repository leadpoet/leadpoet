"""Keep agent guidance reachable and plans out of the tracked tree."""

from __future__ import annotations

import posixpath
import re
import subprocess
from functools import cache
from pathlib import Path, PurePosixPath
from urllib.parse import unquote

import pytest

ROOT = Path(__file__).resolve().parents[1]
ROUTER = ("AGENTS.md", "CLAUDE.md")
ROUTER_MAX_LINES = 45
ROUTER_MAX_BYTES = 6000

# Directory names that hold living plans, archives or scratch. Fixtures read by tests may
# keep such a name only when listed here.
BANNED_DIRS = {
    "plan", "plans", "archive", "archives", "notes", "report", "reports", "research_notes",
    "handoff", "handoffs", "scratch", "draft", "drafts", "history", "evidence", "audit", "audits",
}
PROOFS = "docs/evidence/full-thinking"

# A dated or plan-like name marks a one-off document, not a standing one.
BANNED_NAME = re.compile(
    r"20\d{2}[-_]?\d{2}[-_]?\d{2}|\d{6}\b|(^|[._-])"
    r"(plans?|handoffs?|history|archives?|backlog|followup|scratch|notes|audits?)([-_.]|$)",
    re.IGNORECASE,
)
ROOT_MARKDOWN = {"README.md", "AGENTS.md", "CLAUDE.md", "TELEMETRY.md"}
# Markdown outside docs/ that is not a README. Each must be linked from the router or a doc.
OTHER_MARKDOWN = {"lab_arena/RUNBOOK.md", "gateway/observability/HOST_METRICS.md"}

FORMATS = {".md", ".mdx", ".markdown", ".mdc", ".mdown", ".mkd", ".rules"}
EVAL_INPUTS = {f"tools/agent_eval/{name}" for name in ("system.txt", "skill.txt", "guidance.txt", "hints.json")}
RULE_FILES = {".cursorrules", ".windsurfrules", ".clinerules", ".roorules"}
LINK = re.compile(r"\]\(<?([^\s)#>]+)(?:#[^\s)>]*)?>?\)")
BACKTICK = re.compile(r"`([^`\s]+)`")


@cache
def _tracked() -> list[str]:
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    return subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")[:-1]


def _document(path):
    p = PurePosixPath(path.lower())
    return p.suffix in FORMATS or p.name in RULE_FILES or path in EVAL_INPUTS


def _banned_folder(path):
    parent = PurePosixPath(path).parent
    if str(parent) == PROOFS and path.endswith((".json", ".txt")):
        return False
    return any(part.lower().lstrip(".") in BANNED_DIRS for part in parent.parts)


def test_router_files_are_identical_and_small():
    agents, claude = ((ROOT / name).read_bytes() for name in ROUTER)
    assert agents == claude, "AGENTS.md and CLAUDE.md must be byte-identical"
    assert len(agents.splitlines()) <= ROUTER_MAX_LINES, "router grew; move rules into tests"
    assert len(agents) <= ROUTER_MAX_BYTES, "router grew; move rules into tests"


@pytest.mark.parametrize("path", (
    "docs/gamma-lead-orders-miner-terms.md",
    "docs/tool-market-terms.md",
    "lab_arena/base_skill_approval_pins.json",
    "lab_arena/p_panel_cases_v2.json",
    "lab_arena/p_panel_engine.py",
    "lab_arena/p_panel_replay_runner.py",
    "qualification/scoring/competition.py",
    "qualification/scoring/prompts/default.py",
    "tests/fixtures/arena_reviewer/frozen_brand_investigator.py.txt",
))
def test_windows_checkout_preserves_signed_and_frozen_bytes(path):
    assert path in _tracked() and (ROOT / path).is_file(), f"missing pinned input: {path}"
    checked_out = subprocess.check_output(
        ["git", "-c", "core.autocrlf=true", "cat-file", "--filters", ":" + path], cwd=ROOT
    )
    committed = subprocess.check_output(["git", "cat-file", "blob", ":" + path], cwd=ROOT)
    assert checked_out == committed, f"Git would rewrite pinned bytes: {path}"
    assert checked_out == (ROOT / path).read_bytes(), f"Check local edits or use a fresh checkout: {path}"


def test_no_tracked_plan_archive_or_scratch_folders():
    bad = [p for p in _tracked() if _banned_folder(p)]
    assert not bad, f"plans, archives and reports live in git history, not the tree: {bad[:10]}"


def test_markdown_is_standing_documentation_in_known_places():
    misplaced, dated = [], []
    for path in filter(_document, _tracked()):
        name = path.rsplit("/", 1)[-1]
        if not (
            path in ROOT_MARKDOWN or path in OTHER_MARKDOWN or path in EVAL_INPUTS
            or name in {"README.md", "SKILL.md"} or name.lower() in RULE_FILES
            or path.startswith(("docs/", "tests/fixtures/", ".cursor/rules/", ".github/instructions/"))
        ):
            misplaced.append(path)
        if BANNED_NAME.search(PurePosixPath(name).stem):
            dated.append(path)
    assert not misplaced, f"markdown outside root/docs/README: {misplaced}"
    assert not dated, f"dated or plan-like docs belong in an issue or PR: {dated}"


def _links(doc, text):
    # Examples and comments are not navigable links.
    text = re.sub(r"(?ms)^ {0,3}(`{3,}|~{3,}).*?^ {0,3}\1\s*$|<!--.*?-->|`[^`\n]*`", "", text)
    for target in LINK.findall(text):
        if "://" not in target and not target.startswith("mailto:"):
            yield posixpath.normpath(posixpath.join(posixpath.dirname(doc), unquote(target)))


def _unreachable(graph):
    reached = set()
    todo = [ROUTER[0]]
    while todo:
        doc = todo.pop()
        if doc in graph and doc not in reached:
            reached.add(doc)
            todo.extend(graph[doc])
    return graph.keys() - reached - set(ROUTER)


def test_relative_links_resolve_and_every_doc_is_reachable_from_the_router():
    tracked = set(_tracked())
    graph = {}
    for doc in filter(_document, tracked):
        assert (ROOT / doc).is_file(), f"missing tracked document: {doc}"
        graph[doc] = set(_links(doc, (ROOT / doc).read_text(encoding="utf-8")))
    broken = [f"{doc} -> {target}" for doc, targets in graph.items() for target in targets
              if target not in tracked and not any(p.startswith(target + "/") for p in tracked)]
    assert not broken, f"broken or untracked relative links: {sorted(broken)}"
    missing = _unreachable(graph)
    assert not missing, f"no Markdown link path from AGENTS.md: {sorted(missing)}"


def test_policy_covers_editor_rules_and_does_not_count_mentions_or_cycles():
    assert all(map(_banned_folder, ("a/.Plans/x", "archive/x.py", f"{PROOFS}/plans/x.json")))
    assert not _banned_folder("tests/test_plan.py")
    assert all(map(_document, (".cursorrules", "a/SKILL.md", "a.MDX", "rules/x.mdc", "x.markdown")))
    sample = "b.md [read](<docs/a.md#why>) `[b](b.md)`\n```\n[b](b.md)\n```"
    links = set(_links("AGENTS.md", sample))
    assert links == {"docs/a.md"}
    graph = {"AGENTS.md": links, "docs/a.md": set(), "b.md": {"c.md"}, "c.md": {"b.md"}}
    assert _unreachable(graph) == {"b.md", "c.md"}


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
