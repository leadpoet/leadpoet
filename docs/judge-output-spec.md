# Collection judgments, version 1.0

The verdict wire contract, review, controls and claim reuse are owned by `lab_arena/collection_judge.py` (`validate_verdict`), `lab_arena/collection_judge_review.py`, `lab_arena/collection_controls.py`, `scripts/collection_review.py` and `scripts/collection_claims.py`. The human-agreement policy those enforce:

## Disclosure boundaries

Routes used with a miner's credentials must protect reference materials from disclosure to the account holder. All judge text stays outside generator rows. Private claim-reader data is excluded from model prompts and exported training rows.

## Preparing private controls

For every scenario family, preserve a real, versioned known-good example already checked against the world state, and a plausible known-bad example with an independently established error (e.g. a contradicted price) that still passes the structural graders. A trusted reviewer records the expected accept/reject label and their rationale *before* the batch is run. `collection_controls.planted_case()` takes the original packet, reviewed label, rationale, reviewer, and source digest. An unmodified failed code check never suffices as a judge control.

## Qualification and split evidence

The trusted reviewer rates the 50 blind cases and signs the recorded marks. For each judge, at least 85% of accept decisions and at least 85% of scores on each rubric dimension must match the human marks. A stricter frozen batch agreement threshold also applies. The report also checks ordinary runs, model coverage, control labels, drift and inter-judge agreement. Identify the independent source of each control. Only designate a control as human-authored when that provenance is documented.

A second, independently authorized operator may approve the exact panel after those gates pass. Use `python -m scripts.collection_review qualify --bundle BUNDLE --receipt RECEIPT --reviewer-public-key REVIEWER_PUB --approver NAME --approver-private-key APPROVER_KEY --attestation APPROVAL` on the offline approval machine. Deploy only the public trust keys. The review and qualification keys must differ. The default approval is for correction research. Add `--allow-live` only for an explicit decision to use the measured panel for compensated collection. Supplying that attestation to `collection_batch prices --qualification APPROVAL` binds its hash to the approved price schedule. The live batch names that exact `panel_qualification_sha256`. Changing the panel, prompt or reviewed evidence requires fresh approval. Existing prospective cutover and payment checks also apply.
