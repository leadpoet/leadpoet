"""Best-effort source identity for private Arena runtime audit records."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path
from typing import Dict


_COMMIT_RE = re.compile(r"[0-9a-f]{40}\Z")
_UNKNOWN = {
    "validator_source_commit": "unknown",
    "validator_source_origin": "unknown",
    "validator_source_dirty": "unknown",
}


def source_metadata(module_file: str) -> Dict[str, str]:
    """Identify the checkout that loaded the runner, never the current directory.

    A release archive carries its exact committed source in `.release-commit`.
    A developer checkout uses its HEAD and records whether local changes mean
    those source bytes may differ. Failure to inspect is audit-only.
    """

    try:
        root = Path(module_file).resolve().parent.parent
        marker = root / ".release-commit"
        if marker.exists() or marker.is_symlink():
            if not marker.is_file() or marker.is_symlink() or marker.stat().st_size > 128:
                return dict(_UNKNOWN)
            commit = marker.read_text(encoding="ascii").strip()
            if not _COMMIT_RE.fullmatch(commit):
                return dict(_UNKNOWN)
            return {
                "validator_source_commit": commit,
                "validator_source_origin": "release_marker",
                "validator_source_dirty": "unknown",
            }

        # A restart can serve an exact, strictly verified Git archive while
        # the canonical checkout changes. Its controller binds this process
        # to the verified archive root and commit without adding an extra file
        # that would weaken the strict Git-tree check.
        archive_root = os.environ.get("LAB_ARENA_RELEASE_ROOT", "")
        archive_commit = os.environ.get("LAB_ARENA_RELEASE_COMMIT", "")
        if archive_root and Path(archive_root).resolve() == root and _COMMIT_RE.fullmatch(archive_commit):
            return {
                "validator_source_commit": archive_commit,
                "validator_source_origin": "verified_archive_environment",
                "validator_source_dirty": "unknown",
            }

        commit = _checkout_head(root)
        if commit is None:
            return dict(_UNKNOWN)
        try:
            status = _git(root, "status", "--porcelain=v1", "--untracked-files=normal")
        except (OSError, UnicodeError, ValueError, subprocess.TimeoutExpired):
            dirty = "unknown"
        else:
            dirty = (
                "unknown" if status.returncode
                else "dirty" if status.stdout else "clean"
            )
        return {
            "validator_source_commit": commit,
            "validator_source_origin": "git_checkout",
            "validator_source_dirty": dirty,
        }
    except (OSError, UnicodeError, ValueError, subprocess.TimeoutExpired):
        return dict(_UNKNOWN)


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    # Ignore inherited Git routing variables so -C remains authoritative.
    git_env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    return subprocess.run(
        ["git", "--no-optional-locks", "-C", str(root), *args],
        capture_output=True,
        text=True,
        timeout=2,
        check=False,
        env=git_env,
    )


def _checkout_head(root: Path) -> str | None:
    """HEAD of the Git checkout rooted exactly at root, or None."""
    top_level = _git(root, "rev-parse", "--show-toplevel")
    if top_level.returncode or Path(top_level.stdout.strip()).resolve() != root:
        return None
    head = _git(root, "rev-parse", "--verify", "HEAD^{commit}")
    commit = head.stdout.strip()
    if head.returncode or not _COMMIT_RE.fullmatch(commit):
        return None
    return commit


def checkout_moved(module_file: str = __file__, loaded: Dict[str, str] | None = None) -> bool:
    """Whether the Git checkout this process loaded from now has a different HEAD.

    A process keeps the modules it has imported, and imports the rest from the
    files on disk. A release that moves the checkout under a running process can
    therefore mix two commits. A release marker or verified archive does not move,
    and an unreadable checkout counts as unmoved.
    """
    loaded = SOURCE_METADATA if loaded is None else loaded
    if loaded.get("validator_source_origin") != "git_checkout":
        return False
    try:
        current = _checkout_head(Path(module_file).resolve().parent.parent)
    except (OSError, UnicodeError, ValueError, subprocess.TimeoutExpired):
        return False
    return current is not None and current != loaded["validator_source_commit"]


def commit_or_unknown(value: object) -> str:
    """Project an optional audit SHA without trusting arbitrary lease text."""

    return value if isinstance(value, str) and _COMMIT_RE.fullmatch(value) else "unknown"


# One process snapshot. A later checkout update cannot rewrite this process's
# audit identity; a release process takes a fresh snapshot on import.
SOURCE_METADATA = source_metadata(__file__)
