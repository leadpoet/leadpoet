"""Training eligibility corrections for previously released, immutable sandbox records."""

# In the initial V3 desks, the charter header used facts from a different RNG
# draw than the roster and grader. Replaying all original 0..199 training
# ordinals in every presentation certified exactly the two draws below. Later
# ordinals generate fresh facts even when their case-pattern numbers repeat.
ORIGINAL_DESKS = {
    "P9": ("sha256:dbd16488760b192b79e2762b9fa1f967c8b37a8a6d58d5928e0d40fb425a53d0", 145),
    "P10": ("sha256:9d68e74d091899fc613453b7a941050421cc7994f34979e55442c8662c338936", 8),
}
DESK_CONFLICT = "retired_desk_policy_state_conflict"


def training_exclusion(program, scenario_id):
    """Return a diagnostic reason independently of the original payment and task grade."""
    family = (program or {}).get("sandbox")
    reviewed = ORIGINAL_DESKS.get(family)
    if reviewed and program.get("registry_sha256") == reviewed[0]:
        for band in (1, 2, 3):
            if scenario_id == f"{family}-s{band * 10_000_000 + reviewed[1]}":
                return None
        return DESK_CONFLICT
    return None
