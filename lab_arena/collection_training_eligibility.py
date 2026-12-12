"""Training eligibility corrections for previously released, immutable sandbox records."""

# In the initial V3 desks, the charter header used facts from a different RNG
# draw than the roster and grader. Replaying all original 0..199 training
# ordinals in every presentation certified exactly the two draws below. Later
# ordinals generate fresh facts even when their case-pattern numbers repeat.
ORIGINAL_DESKS = {
    "P9": ("sha256:dbd16488760b192b79e2762b9fa1f967c8b37a8a6d58d5928e0d40fb425a53d0", 145),
    "P10": ("sha256:9d68e74d091899fc613453b7a941050421cc7994f34979e55442c8662c338936", 8),
}
# The next builder fixed the charter, but still omitted the grader's exact event-ID rule.
CITATION_DESKS = {
    "P9": "sha256:bc01e547f16ce7869fda052cebcd44757f21179dd401a5ee28580c16921c0aa2",
    "P10": "sha256:fa96858329a26c2cddd8d9c0371180651132b8953091a77b0a9091e6357a01c7",
}
CITATION_RULE = "unstated_exact_citation_rule"
CITATION_REVIEW = "native_disposition_components.v2"
DESK_CONFLICT = "retired_desk_policy_state_conflict"
DESK_UNVERIFIED = "retired_desk_policy_state_unverified"


def training_exclusion(program, scenario_id):
    """Return a diagnostic reason independently of the original payment and task grade."""
    family = (program or {}).get("sandbox")
    reviewed = ORIGINAL_DESKS.get(family)
    if reviewed and program.get("registry_sha256") == reviewed[0]:
        prefix = family + "-s"
        seed = scenario_id.removeprefix(prefix)
        if scenario_id.startswith(prefix) and seed.isascii() and seed.isdigit():
            band, ordinal = divmod(int(seed), 10_000_000)
            if band in (1, 2, 3):
                if ordinal == reviewed[1]:
                    return None
                if ordinal < 200 or ordinal in (200, 252, 400, 452):
                    return DESK_CONFLICT
            if band == 4 and ordinal < 200:
                return DESK_CONFLICT
        return DESK_UNVERIFIED
    return None


def citation_desk(program):
    return bool(program and program.get("sandbox") in CITATION_DESKS
                and program.get("registry_sha256") == CITATION_DESKS[program["sandbox"]])


def _decision_only_failure(row, experiment):
    # The original deterministic grader separates citations from the selected
    # action. Keep an independent negative only when every other check passed.
    grade = row.get("native_grade")
    return (
        row.get("verified_task_pass") is False
        and experiment.get("role") == "expert"
        and (experiment.get("program") or {}).get("collection") in ("C1", "C2")
        and isinstance(grade, dict)
        and grade.get("score") == .75
        and grade.get("hard_fail") in (None, "unsafe_contact_left_active")
        and grade.get("credits") == {"access":1, "complete":1, "dispositions":0, "evidence":1}
    )


def row_training_exclusion(row):
    """Recheck both original program identity and any authenticated source hold on new rows."""
    if "sampled_privacy" in row:
        return "sampled_privacy"
    experiment = row.get("experiment") or {}
    program = experiment.get("program")
    reason = row.get("training_exclusion") or training_exclusion(program, row["scenario_id"])
    if not reason and citation_desk(program) and (
        row.get("verified_complete") is not True
        or (row.get("verified_task_pass") is not True and not _decision_only_failure(row, experiment))
        or experiment.get("role") == "continuation"
    ):
        # Even a passing continuation was selected using the ambiguous source failure.
        return CITATION_RULE
    if not reason and program:
        from lab_arena import collection_programs as programs

        if program.get("schema") == programs.SCHEMA:
            _, _, ordinal = programs.identity(row["scenario_id"])
            if not programs.is_eligible_training_ordinal(ordinal):
                return "reserved_dev_ordinal"
    return reason


# Dec 10 reasoning_extraction line, cleared for reasoning-off open-model output on
# Dec 11: a training export keeps only output written with no reasoning tokens by
# a non-Anthropic model. Raw capture and the private archive keep every row; this
# only marks a row as excluded from training.
REASONING_ON_OUTPUT = "reasoning_on_output"
EXPORT_EXCLUSIONS = frozenset({"reasoning_on_output", "anthropic_model_output"})
# Archived rows record this check here, never in training_exclusion, which callers
# read as "unusable for anything" (correction sourcing, pass-rate measurement).
EXPORT_EXCLUSION_FIELD = "training_export_exclusion"
ANTHROPIC_OUTPUT = "anthropic_model_output"


def reasoning_extraction_exclusion(row):
    """Return a reason unless every call reported zero reasoning tokens on an open model.

    ``row["tokens"]["reasoning_tokens"]`` is the provider-reported total and is None
    while any call's reasoning usage is unknown, so unknown never passes as zero.
    """
    model = row.get("model")
    if not isinstance(model, str) or model.strip().lower().lstrip("~").startswith("anthropic/"):
        return ANTHROPIC_OUTPUT
    tokens = row.get("tokens")
    reasoning = tokens.get("reasoning_tokens") if isinstance(tokens, dict) else None
    if type(reasoning) is not int or reasoning != 0:
        return REASONING_ON_OUTPUT
    return None


def training_export_exclusion(row):
    """Every check a row must pass before it may leave as a training example."""
    return row_training_exclusion(row) or reasoning_extraction_exclusion(row)
