# Arena company quality

`company_quality_policy: "company_quality_v1"` is an opt-in, frozen round
policy. It requires `arena_integrity_v1` and can run with or without
`contacts_v1`. Historical rounds retain their output contract, arithmetic
aggregation, judgments, budgets, and promotion behavior.

Output, verification, deduplication and scoring are owned by `lab_arena/contracts.py`
(`validate_scorer_policy`), `lab_arena/scoring.py` and their tests, including
`tests/test_arena_company_quality_policy.py`, `tests/test_arena_company_quality_verification.py`,
`tests/lab_arena/company_judgments_test.py` and `tests/lab_arena/company_quality_round_test.py`.

## Why the rules are shaped this way

The cache stores the intrinsic company verdict before list-dependent duplicate
penalties. The gateway recomputes company indexes, identity deduplication and
qualification for every destination list. A company judged as a duplicate in
one output can therefore qualify when it appears alone in another output.
Each participant retains its own sourcing costs and output. Cache material
is private to the gateway and authorized scoring leases.

Quality v1 retains the current `max_scored_companies=0` setting: judge all
eligible companies within the buyer's assigned company count. A smaller
operator scoring cap is rejected when validating the new policy, before a
round opens. This prevents list-dependent unjudged slots from entering the
shared cache as company rejections. Historical policy settings are unchanged.

The completeness factor multiplies each buyer request's existing score by the
fraction of requested companies that qualify. The existing score already divides
total company quality by the requested
count. This additional completeness factor rewards delivery of the full request.
Missing, rejected and duplicate companies do not count toward completeness.
Adding invalid rows cannot improve the score.

## Activation and rollback

1. Install existing migrations through 216, then
   `scripts/217-lab-arena-company-judgments.sql`.
2. Deploy matching gateway, validator and scorer code/image through the
   existing release process. The quality capability probe must pass.
3. Use `scripts/configure_lab_arena_production.py --company-quality-from`
   to set `LAB_ARENA_COMPANY_QUALITY_FROM` to an explicit future timestamp with
   timezone, alongside a compatible `LAB_ARENA_INTEGRITY_FROM`. It applies to
   **submission-open time**, so the contract is announced before intake.
4. Verify a new round publishes the quality marker and matching scorer policy;
   run a complete controlled round through saved results and publication.

The activation variable is unset by default. Removing it stops new quality
rounds; already-created quality rounds must finish with their frozen rules.
Never downgrade an active round or rewrite historical accepted judgments.

See [emitted-claim controls](../tests/fixtures/admission_emitted_claims/README.md).
Automated cases use controlled provider responses. They verify contract and
flow behavior; they do not estimate a real-world false-negative rate.
