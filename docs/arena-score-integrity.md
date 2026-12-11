# Arena score integrity

The opt-in `arena_integrity_v1` round policy uses the
`qualification_integrity_v2` scorer adapter. The policy is saved with each round;
historical rounds retain their existing scorer and publication rules.
Scoring, cost-eligibility and promotion behaviour are owned by `lab_arena/integrity.py`,
`lab_arena/scoring.py` and their tests, including `tests/lab_arena/test_integrity_round.py`,
`tests/lab_arena/cost_eligibility_test.py` and `tests/lab_arena/flat_per_icp_cost_test.py`.

## Why the rules are shaped this way

- Multiple articles about one signal do not earn repeated chances or breadth
  credit. Different genuine requested signals may use the same publisher.
- Infrastructure exhaustion is incomplete judging, not an invented company zero.
- An exhausted judge error or timeout leaves the affected ICP unscored. The
  submission has no comparable final score and cannot win on a smaller set of
  ICPs. Accepted sibling scores remain intact. Publication requires proof that
  the judge attempts are exhausted or the frozen deadline has passed, with no
  accepted result or active recovery left. A completed investigation that cannot
  prove a company qualifies still produces a valid zero, including when optional
  source pages are missing (404/410). Provider outages remain retryable.
- An exact native OpenRouter zero-data-retention route refusal means the selected
  provider route is unavailable. It is not a credential, funding, or model-quality
  failure. The original model and strict provider `deny` and `zdr: true` policy
  remain in force. No available route means provider blocked and not evaluated;
  it never creates a zero-quality score.
- Never change the policy of a round already committed.
- An empirical false-negative rate still requires labeled real evidence; passing
  synthetic date cases does not measure that rate.

## Verifier and judge release standard

Ship a verifier or judge change only when it shows a measured net accuracy
improvement on fresh end-to-end checks with negative controls. Make no
company-specific exceptions. Changes apply prospectively through a frozen policy;
never rescore history. Interpret criteria faithfully, and do not trade
unsupported approvals for fewer rejections.
