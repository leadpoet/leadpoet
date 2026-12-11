#!/usr/bin/env bash
# Called by the research operator after verifying and promoting a single grant pin.
# A pin change at the same Git revision still requires the canonical gateway restart.
set -euo pipefail

check_host() {
    [[ "$(id -un)" == ec2-user ]]
    [[ "$(cat /sys/class/dmi/id/board_asset_tag)" == "$1" ]]
}

check_controller() {
    local measured
    measured=$(sha256sum "$HOME/gw_restart.sh")
    [[ "${measured%% *}" == "$1" ]]
    cmp -s "$HOME/gw_restart.sh" "$HOME/leadpoet_repo/gw_restart.sh"
}

public_commit() {
    curl -fsS --connect-timeout 5 --max-time 15 https://gateway.subnet71.com/build-info |
        python3 -c 'import json,sys; print(json.load(sys.stdin)["git_commit"])'
}

retention_state() {
    systemctl show leadpoet-collection-snapshot-retention.service --property=ActiveState --value
}

check_claim_guard() {
    (cd "$HOME/leadpoet_repo" &&
        "$HOME/venv311/bin/python3" -B scripts/lab_arena_restart_claim_guard.py state \
            --environment-file "$HOME/.config/leadpoet/gateway.env" --candidate "$1" \
            --invocation "gateway-$(date +%s)-$$") |
        python3 -c 'import json,sys; s=json.load(sys.stdin); sys.exit(0 if all(s[k] is False for k in ("guard_present","paused","operator_paused")) else 1)'
}

export_ready() {
    systemctl is-active --quiet leadpoet-collection-export.timer || return 1
    local unit
    unit=$(systemctl show leadpoet-collection-export.service -p ExecStart --value) || return 1
    [[ "$unit" == *gateway-restart.lock* && "$unit" == *--export-only* ]]
}

control_export() { sudo -n systemctl "$1" leadpoet-collection-export.timer; }

export_idle() {
    local main control
    main=$(systemctl show leadpoet-collection-export.service -p MainPID --value) || return 1
    control=$(systemctl show leadpoet-collection-export.service -p ControlPID --value) || return 1
    [[ "$main:$control" == 0:0 ]]
}

canonical_restart() { exec /bin/bash "$HOME/gw_restart.sh" --commit "$1"; }

controller_owns_lock() {
    [[ "$(readlink "/proc/$1/fd/9" 2>/dev/null || true)" == "$HOME/.config/leadpoet/gateway-restart.lock" ]] &&
        grep -q 'FLOCK.*WRITE' "/proc/$1/fdinfo/9" 2>/dev/null
}

pin_restart() {
    local candidate=$1 controller_digest=$2 instance=$3 repo="$HOME/leadpoet_repo"
    local old current state deadline controller dirty
    [[ "$candidate" =~ ^[0-9a-f]{40}$ && "$controller_digest" =~ ^[0-9a-f]{64}$ && "$instance" =~ ^i-[0-9a-f]{17}$ ]]
    check_host "$instance"
    check_controller "$controller_digest"
    dirty=$(git -C "$repo" status --porcelain --untracked-files=no)
    [[ -z "$dirty" ]]
    old=$(git -C "$repo" rev-parse HEAD)
    current=$(public_commit)
    if [[ "$old" != "$candidate" || "$current" != "$candidate" ]]; then
        echo 'Pin-only activation requires the checked-out and serving revisions to match the approved commit.' >&2
        return 9
    fi
    git -C "$repo" -c credential.helper= fetch -q --no-tags https://github.com/leadpoet/leadpoet.git refs/heads/main
    git -C "$repo" merge-base --is-ancestor "$candidate" FETCH_HEAD

    deadline=$((SECONDS + 1800))
    while true; do
        state=$(retention_state)
        case "$state" in
            inactive) break ;;
            activating|active|reloading|deactivating)
                if (( SECONDS >= deadline )); then return 75; fi
                sleep 10 ;;
            *) echo 'Inspect snapshot-retention before activating the pin.' >&2; return 75 ;;
        esac
    done

    # A release can complete while the retention service drains.
    if [[ "$(git -C "$repo" rev-parse HEAD)" != "$candidate" || "$(public_commit)" != "$candidate" ]]; then
        echo 'Serving revision moved during the pin-only activation.' >&2
        return 9
    fi
    check_claim_guard "$candidate"
    export_ready || return 75
    trap 'control_export start' EXIT
    control_export stop
    deadline=$((SECONDS + 340))
    until export_idle; do
        if (( SECONDS >= deadline )); then return 75; fi
        sleep 2
    done
    # An independent release may have finished while an export was still active.
    if [[ "$(git -C "$repo" rev-parse HEAD)" != "$candidate" || "$(public_commit)" != "$candidate" ]]; then
        echo 'Serving revision moved during the pin-only activation.' >&2
        return 9
    fi
    check_controller "$controller_digest"
    echo "Native export reader completed; starting the canonical gateway controller"
    canonical_restart "$candidate" &
    controller=$!
    while kill -0 "$controller" 2>/dev/null; do
        if controller_owns_lock "$controller"; then
            control_export start
            trap - EXIT
            break
        fi
        sleep 1
    done
    wait "$controller"
}

if [[ "${BASH_SOURCE[0]:-}" == "$0" || "${BASH_SOURCE[0]:-}" == "" ]]; then
    umask 077
    pin_restart "$@"
fi
