"""Exercise the pin-only restart control flow with a deterministic service manager."""

from pathlib import Path
import subprocess


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "restart_collection_research_pin.sh"
SHA = "a" * 40
OTHER = "b" * 40
CONTROLLER = "c" * 64


def run_guard(tmp_path, *, serving=SHA, checkout=SHA, states=("inactive",), release_exit=0, moved=False):
    events = tmp_path / "events"
    sequence = tmp_path / "retention"
    sequence.write_text("\n".join(states) + "\n")
    script = r"""
source "$1"
check_host() { :; }
check_controller() { :; }
public_commit() {
    if [[ "$moved" == 1 && -f "$events" ]] && grep -qx export-stop "$events"; then
        echo "$other"
    else
        echo "$served"
    fi
}
git() {
    case "$*" in
        *"rev-parse HEAD") echo "$checked_out" ;;
        *"status --porcelain"*) : ;;
        *" fetch "*|*" merge-base "*) : ;;
        *) return 1 ;;
    esac
}
retention_state() {
    local s
    s=$(head -1 "$sequence")
    echo "retention-${s:-inactive}" >> "$events"
    tail -n +2 "$sequence" > "$sequence.tmp"
    mv "$sequence.tmp" "$sequence"
    echo "${s:-inactive}"
}
sleep() { :; }
check_claim_guard() { echo guard >> "$events"; }
export_ready() { return 0; }
export_idle() { return 0; }
control_export() { echo "export-$1" >> "$events"; }
canonical_restart() { echo "controller-$1" >> "$events"; return "$release_exit"; }
controller_owns_lock() { return 1; }
pin_restart "$candidate" "$controller" "$instance"
"""
    env = dict(served=serving, checked_out=checkout, candidate=SHA, controller=CONTROLLER,
               instance="i-" + "0" * 17, moved=str(int(moved)), other=OTHER, release_exit=str(release_exit), events=str(events), sequence=str(sequence),
               PATH="/usr/bin:/bin", HOME=str(tmp_path))
    result = subprocess.run(["bash", "-c", script, "test", str(SCRIPT)], env=env,
                            capture_output=True, text=True, timeout=10)
    return result.returncode, events.read_text().splitlines() if events.exists() else []


def test_changed_pin_at_same_commit_reaches_canonical_restart(tmp_path):
    result, events = run_guard(tmp_path)
    assert result == 0
    assert events.count("controller-" + SHA) == 1
    assert events.index("export-stop") < events.index("controller-" + SHA) < events.index("export-start")


def test_retention_transitions_finish_before_export_pause(tmp_path):
    result, events = run_guard(tmp_path, states=("activating", "active", "reloading", "deactivating", "inactive"))
    assert result == 0
    assert events.index("retention-inactive") < events.index("export-stop")
    assert events.count("controller-" + SHA) == 1


def test_another_serving_revision_cannot_be_replaced(tmp_path):
    for checked_out, served in ((OTHER, OTHER), (SHA, OTHER), (OTHER, SHA)):
        result, events = run_guard(tmp_path, checkout=checked_out, serving=served)
        assert result != 0
        assert "export-stop" not in events


def test_unknown_retention_state_keeps_export_running(tmp_path):
    result, events = run_guard(tmp_path, states=("failed",))
    assert result != 0
    assert "export-stop" not in events


def test_failed_controller_restores_export_timer(tmp_path):
    result, events = run_guard(tmp_path, release_exit=19)
    assert result == 19
    assert events[-1] == "export-start"


def test_revision_change_during_export_drain_restores_timer_without_restart(tmp_path):
    result, events = run_guard(tmp_path, moved=True)
    assert result != 0
    assert "export-start" in events
    assert "controller-" + SHA not in events
