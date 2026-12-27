"""Run focused pytest cases from a clean Windows checkout on WSL's own filesystem.

    python scripts/run_wsl_pytest.py --distro Ubuntu-22.04 tests/lab_arena/bounded_io_test.py -q

The Linux interpreter needs the project's test dependencies. Git history,
untracked files and local environments are absent from the snapshot. Use a
normal checkout for Git-dependent tests and the full release checks.
"""

import argparse
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]

# WSL receives one local Git stream. Keep imports, collection and test writes
# off /mnt/c. Pass pytest arguments separately, without shell interpolation.
_RUN = """
import subprocess, sys, tempfile
with tempfile.TemporaryDirectory(prefix="leadpoet-tests-", dir="/tmp") as root:
    subprocess.run(["tar", "-xf", "-", "--no-same-owner"], cwd=root, check=True)
    # tar can stop at the end marker before consuming Git's final padding.
    while sys.stdin.buffer.read(65536):
        pass
    result = subprocess.run([sys.executable, "-m", "pytest", *sys.argv[1:]],
                            cwd=root, stdin=subprocess.DEVNULL)
sys.exit(result.returncode)
"""


def _git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT).strip()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--distro", help="WSL distribution, defaults to the configured one")
    parser.add_argument("target", help="Repository-relative test path or node ID with forward slashes")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="Additional pytest arguments")
    args = parser.parse_args(argv)
    revision = _git("rev-parse", "--verify", "HEAD").decode("ascii")
    if _git("status", "--porcelain", "--untracked-files=normal"):
        parser.error("Tests run on committed files only. Use a clean worktree or run pytest directly.")
    print(f"WSL pytest on committed files at {revision} (no Git history)", flush=True)
    wsl = ["wsl.exe"]
    if args.distro:
        wsl.extend(["--distribution", args.distro])
    command = [*wsl, "--cd", "~", "--exec", "python3", "-c", _RUN, args.target, *args.args]
    with subprocess.Popen(["git", "archive", "--format=tar", revision], cwd=ROOT, stdout=subprocess.PIPE) as archive:
        with archive.stdout:
            result = subprocess.run(command, stdin=archive.stdout)
        archive_status = archive.wait()
    return result.returncode or archive_status


if __name__ == "__main__":
    raise SystemExit(main())
