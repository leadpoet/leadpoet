# Full generated thinking policy

Enforcement is selected per round; existing rounds keep their frozen settings.
The policy name is `full_generated_thinking_v1`. Registry validation, frozen token
and ICP rules, the per-ICP cost limit and activation are owned by
`lab_arena/reasoning_capture.py`, `lab_arena/training_coverage.py`, `lab_arena/service.py`
and their tests, including `tests/lab_arena/reasoning_capture_test.py` and
`tests/lab_arena/full_thinking_round_test.py`.

## Admission rule

Allow a model only through a tested provider and API that emit generated
thinking text. Preserve the caller's explicit enabled reasoning controls.
A summary, encrypted state, token counter, or explanation requested after the
answer is not a substitute. “Full” means the
provider's unsummarized generated text; it does not mean access to neural state
or a guarantee that the text explains every internal computation.

Country of origin and open/closed weights do not decide admission. Actual route
behavior does. Catalog capability flags alone do not grant approval.

## Reviewed route registry

The runtime source is `lab_arena/reasoning_models.json`. Read its
`approved_routes` for the current exact model/API/provider list. Historical
rounds retain their frozen registry, provider defaults and baseline.

The evidence files in `docs/evidence/full-thinking/` contain synthetic fixtures
or sanitized verification reports with hashes of private raw artifacts.

## Reading captured calls

Do not count a call as high effort from the registry or `reasoning_capture.mode`;
use the saved outbound `reasoning.effort` or `reasoning_effort`. Budget and
enabled controls remain separate and do not imply an effort level. Requested
controls do not prove that the provider generated or exposed reasoning text.

Explicitly reported zero reasoning tokens prove a no-thinking completed turn,
including a note plus a tool call or a direct answer. Missing usage is unknown,
not zero.

This verifies the provider-visible trajectory. It does not prove that Arena
observed every local function or web request inside a miner's agent. The
stored-data check verifies what was returned, delivered, and retained; it does
not prove written thinking faithfully caused a decision or that a long trace is
good training data. If identical text appears in both a full-text field and a
summary field, the strict export conservatively excludes that ambiguous alias.

## Baseline

At baseline freeze, a future round adopts the latest completed champion's
source commit, digest, and funding owner together. A change in capture policy
must not substitute a different baseline model. The baseline also freezes the
champion's original capture policy and route registry in
`baseline_reasoning_configuration`. An empty object preserves a champion that
won before full-thinking activation; it does not grant strict full-thinking
training eligibility.

## Known limit

The enhanced source-review check is still tied to full-thinking activation. An
independent shadow/enforce review, including the baseline, is not implemented or
enabled: the current baseline is created after intake review and is excluded
from the review claim and miner-key funding path.
