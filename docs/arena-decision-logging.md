# Arena decision summaries

Models can call `lab_arena_checkpoint.log_decision()` to record concise,
model-written explanations in the existing private trajectory table. The
baseline attaches these summaries to its existing research and final-output
calls. No extra model call, database table, provider credential, or validator
environment setting is required.

Each `runtime.decision` contains:

- `objective`: the immediate research goal.
- `decision`: `investigate`, `accept`, `reject`, `defer`, or `finish`.
- `evidence`: up to five references to already observed evidence; empty is valid.
- `rationale`: a short disclosed explanation of the choice.
- `next_action`: what the model intends to do next.
- `candidate`: an optional candidate name or domain.
- `source: model_reported`, a host sequence, and the last allocated provider
  action sequence. These help order the record; they do not prove the model's
  explanation or establish causality between concurrent calls.

Text fields are limited to 500 characters each and the complete JSON control
frame to 4 KiB, including escaped characters. Each execution retains up to 63
regular summaries and one reserved final `finish` summary. The runtime applies
the existing trajectory redaction rules. Do not
send hidden reasoning, credentials, full pages, or explanations invented after
the fact. These are model reports, not verified facts or access to a model's
internal reasoning.

The helper never dispatches a provider call or consumes provider quota. Capture
is best effort: its boolean result is not a research result and must not
trigger a research retry. Limits and buffering are owned by `lab_arena/lab_arena_checkpoint.py`,
`lab_arena/runner.py` and `tests/lab_arena/decision_capture_test.py`.

## Runtime source versions

Validator source-version fields (`validator_source_commit`, `validator_source_origin`,
`validator_source_dirty`) are reported audit metadata, not cryptographic
attestation or an eligibility check. Archive releases report dirty state as
`unknown`: the marker alone does not prove that files are unchanged.

`gateway_claim_source_commit` records the gateway process that served the
lease. It is not the version of a later gateway that accepts completion.
Scoring start events also contain `scorer_image_reference`, the existing
frozen image digest. The host validator SHA must not be treated as the
scorer container's source commit.

A reused judgment is not a new validator execution. For an existing
`cached_run_result.v1` result, follow `source_score_run_id` to the original
run's metadata. This preserves the actual executing validator identity and
does not claim a new execution for a cache hit.
