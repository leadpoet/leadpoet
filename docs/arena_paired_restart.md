# Paired normal-Arena restart

Use `python3 -B -m scripts.restart_arena_pair` from a clean checkout of the
exact current `origin/main`. Pass `--commit`, explicit SSH `--gateway` and
`--validator` targets, `--identity`, a new private `--logs` directory, and the
same shared `--deployment-lock` used by the deployment owner. Do not run this
alongside another deployment. The canonical scripts retain their epoch,
source, wallet, process, host-lock, readiness and rollback checks.

The gateway must already have the exact committed `gw_restart.sh` bytes
installed by its canonical controller. The paired command checks its hash,
owner, mode and type before starting. A controller that lacks paired support
is refused before deployment. First installation needs one ordinary canonical
controller installation at a safe time. For a confirmed predecessor preparation
fault, pass `--bootstrap-controller-commit <installed-full-sha>` to run the exact
candidate's full canonical bootstrap with an explicit paired guard under the
same deployment lock. This installs only through successful canonical startup;
it does not pre-install or shorten the controller. An application-only subsequent
release can use the pair if its controller bytes are unchanged.

Guard, permit and readiness behaviour are owned by `scripts/restart_arena_pair.py`
and `tests/test_arena_paired_restart.py`. Validator readiness proves loop setup,
not successful sandbox execution or a finalized weight transaction. Those remain
separate production checks.

A failure before gateway destruction keeps the canonical owner's abort
behavior. After gateway activation, any validator preflight, restart,
rollback, renewal, readiness or authorization failure leaves the exact guard
retained. No failure path releases another owner, clears an operator hold,
restarts again, or forces expiry. Inspect the private canonical logs and the
existing guard state before exact-owner recovery; do not rerun with a fresh
owner or clear the guard. A lost release response is ambiguous and requires
readback before any next action. No service credentials leave the gateway.
