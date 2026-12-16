# Email RL draft rosters

Rosters, routes and receipt digests are owned by [`lab_arena/email_rl_requests.json`](../lab_arena/email_rl_requests.json), `scripts/911-email-rl-evaluation-rosters.sql`, `scripts/923-email-rl-reasoning-off-rosters.sql`, `scripts/926-canary-provider-refusal.sql` and `scripts/928-email-rl-mistral-low-roster.sql`, and checked by `tests/lab_arena/collection_email_rl_test.py`. Why the arms look the way they do:

- **Output tokens:** 800, as the briefs specify, for Mini with reasoning off.
  Reasoning-default arms keep their GTM ceilings (Kimi 2,048; Mistral, Flash and
  Luna 4,096), because a length-stopped canary cannot be retried.
- **Kimi and Mistral (923):** on the 2026-12-10 canaries both 911 arms spent 99%
  of their ceiling on reasoning and stopped on length, so neither 911 roster can
  release its remainder. `kimi_off` and `mistral_off` run the same Poet cells
  with reasoning off at 800 tokens. The 911 rosters keep their paid history.
- **Mistral low (928):** Mistral rejects reasoning off for Mistral-Large-4
  (error 3051: effort must be low, medium or high), so the `mistral_off` canary
  failed with HTTP 400 and that roster stays held. `mistral_low` reasons at low
  effort with a 2,048-token ceiling. The vault admits reasoning that is on only
  above 1,024 tokens. Its scores reflect light reasoning, not reasoning off.
- **GLM-5.3:** it has no strict-ZDR evaluation route, so Mistral-Large-4 runs in
  its place.
- **Mistral arm dropped (2026-12-11):** both `mistral_low` canaries spent 2,047
  of 2,048 tokens on reasoning and stopped on length. On the same two briefs at
  8,192 tokens, one stopped after 5,276 reasoning tokens and the other still
  hit the ceiling. Mistral-Large-4 can neither turn reasoning off nor bound it
  under the $0.05 job cap, so the GLM-5.3 cell has no evaluation arm. The 911,
  923 and 928 Mistral rosters stay held with their paid history; none can
  release a remainder.
- **Kimi-off stopped at 239 jobs (2026-12-11):** one call lost its reply
  (HTTP status 0, no generation ID), so its bill is unknown. Migration 877
  keeps that reservation until an exact charge is proved, and the release gate
  holds the roster meanwhile. The money gate stays unchanged: the 227 accepted
  drafts are the Kimi-off arm. If the provider's billing later proves that
  call's charge, settle it at that amount and the remaining 361 slots resume.
- **Sol synthetic evaluation (2026-12-15):** Gavin removed the strict retention
  requirement for synthetic benchmarks. The December 11 hold ends only for the
  frozen Sol closed-evaluation batch in migration 911. Azure may retain requests
  for safety review. The frozen provider policy stays intact, including denial
  of data collection. An unknown retention tier still blocks admission. Verify
  the digest against `collection_email_rl.SOL_SAFETY_BATCH` before attributing
  this exception. No real messages, training targets or additional slots qualify.
- **Canaries:** slot 0 is the cell's Poet canary brief and slot 1 is the next
  brief. The remaining slots stay shut until both canaries settle `accepted`
  with verified bills. Since migration 926, one canary may instead be an
  unbilled OpenRouter 403 or 429 refusal, if the other passed on the same model.
  A live slot runs only once, so without this a rate limit would hold the roster
  for good.
