"""Exercise the installed dispatcher's normal entry point using an isolated systemd stand-in."""
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_earlier_shard_can_start_again_while_its_peer_drains(tmp_path):
    environment = {**os.environ, "CHECK_DIR": str(tmp_path)}
    program = r"""
    set -eu
    source "$1"
    unitctl() {
        if [[ "$1" == is-active ]]; then [[ ! -e "$CHECK_DIR/drain" ]]; return; fi
        [[ "$1" == start && "$#" == 2 ]] || return 1
        if [[ "$2" == *'@1.service' ]]; then
            touch "$CHECK_DIR/peer-started"
            for _ in {1..200}; do [[ -e "$CHECK_DIR/again" ]] && return 0; sleep .01; done
            return 1
        fi
        if [[ -e "$CHECK_DIR/first" ]]; then
            touch "$CHECK_DIR/again" "$CHECK_DIR/drain"
        else
            touch "$CHECK_DIR/first"
            for _ in {1..200}; do [[ -e "$CHECK_DIR/peer-started" ]] && return 0; sleep .01; done
            return 1
        fi
    }
    pause() { sleep .01; }
    start_shards leadpoet-collection-shard@0.service leadpoet-collection-shard@1.service
    test -e "$CHECK_DIR/again"
    """
    subprocess.run(["bash", "-c", program, "test", str(ROOT / "deploy/leadpoet-collection-shard-loop")],
                   env=environment, timeout=6, check=True)


def test_stopped_timer_and_invalid_units_cannot_start_work(tmp_path):
    script = ROOT / "deploy/leadpoet-collection-shard-loop"
    program = r"""
    set -eu
    source "$1"
    unitctl() { [[ "$1" == start ]] && touch "$2.started"; return 1; }
    pause() { return 0; }
    start_shards leadpoet-collection-shard@0.service
    ! start_shards another.service
    ! start_shards
    """
    subprocess.run(["bash", "-c", program, "test", str(script)], cwd=tmp_path, timeout=3, check=True)
    assert not list(tmp_path.glob("*.started"))
