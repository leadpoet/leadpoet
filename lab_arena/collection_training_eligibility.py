"""Training eligibility corrections for previously released, immutable sandbox records."""

import json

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
# A C1 base draw chosen as the lane's reasoning-on control is evaluation-only even if
# its provider reported no reasoning tokens.
REASONING_CONTROL = "reasoning_on_control_draw"
# Dec 13 C1 review. These teacher/family pairs fell below 20% on native off-mode
# grades. Keep the assessment fixed across freezes until a new review clears it.
C1_GRADE_FLOOR = "c1_grade_floor"
C1_EVALUATION_ONLY = frozenset({
    ("deepseek/deepseek-v4.1-flash-1017", "P7"),
    ("nvidia/nemotron-3.5-super-vl", "P9"),
    ("nvidia/nemotron-3.5-super-vl", "P10"),
})
EXPORT_EXCLUSIONS = frozenset({"reasoning_on_output", "anthropic_model_output", REASONING_CONTROL, C1_GRADE_FLOOR})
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
    experiment = row.get("experiment")
    # Only an exact False marks a lane draw that requested reasoning off.
    if isinstance(experiment, dict) and experiment.get("reasoning_control", False) is not False:
        return REASONING_CONTROL
    tokens = row.get("tokens")
    reasoning = tokens.get("reasoning_tokens") if isinstance(tokens, dict) else None
    if type(reasoning) is not int or reasoning != 0:
        return REASONING_ON_OUTPUT
    return None


def training_export_exclusion(row):
    """Every check a row must pass before it may leave as a training example."""
    reason = row_training_exclusion(row) or reasoning_extraction_exclusion(row)
    if reason:
        return reason
    experiment = row.get("experiment") or {}
    program = experiment.get("program") or {}
    if (program.get("collection") == "C1" and program.get("variant") == "base"
            and experiment.get("reasoning_control") is False and experiment.get("reasoning_effort") == "none"
            and (row["model"], program.get("sandbox")) in C1_EVALUATION_ONLY):
        return C1_GRADE_FLOOR
    return None


# The student side of a correction pair is only ever the rejected action or the context
# before it. It stays usable with its reasoning text stripped, because a dispreferred or
# context input carries no reasoning signal to imitate.
REASONING_KEYS = ("reasoning", "reasoning_content", "reasoning_details")
STUDENT_IS_EXPERT = "student_is_expert"
STUDENT_ACTION_TIE = "student_action_tie"


def strip_reasoning(message):
    """Return an assistant message with only its final action text and tool calls."""
    if not isinstance(message, dict) or message.get("role") != "assistant":
        return message
    out = {k: v for k, v in message.items() if k not in REASONING_KEYS}
    content = out.get("content")
    if isinstance(content, str) and content.lstrip().startswith("<think>"):
        out["content"] = content.split("</think>", 1)[1].lstrip() if "</think>" in content else ""
    return out


def strip_pair_reasoning(pair):
    """Strip student reasoning from every context input and the rejected action."""
    return dict(pair, context=[strip_reasoning(m) for m in pair["context"]],
                rejected=strip_reasoning(pair["rejected"]))


def _action(message):
    message = strip_reasoning(message) or {}
    content = message.get("content") or ""
    calls = []
    for call in message.get("tool_calls") or ():
        function = call.get("function") if isinstance(call, dict) else None
        if not isinstance(function, dict):
            calls.append(call)
            continue
        arguments = function.get("arguments")
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                pass
        calls.append([function.get("name"), arguments])
    return [content.strip() if isinstance(content, str) else content, calls]


def student_side_flip(pair):
    """Return a reason when the student's own action would be the chosen target."""
    student = pair.get("student_model")
    if not isinstance(student, str) or str(pair.get("expert_model") or "").lower() == student.lower():
        return STUDENT_IS_EXPERT
    if _action(pair["chosen"]) == _action(pair["rejected"]):
        return STUDENT_ACTION_TIE
    return None
