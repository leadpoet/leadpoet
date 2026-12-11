# Email RL draft rosters

Rosters, routes and receipt digests are owned by [`lab_arena/email_rl_requests.json`](../lab_arena/email_rl_requests.json), `scripts/911-email-rl-evaluation-rosters.sql`, `scripts/923-email-rl-reasoning-off-rosters.sql` and `scripts/926-canary-provider-refusal.sql`, and checked by `tests/lab_arena/collection_email_rl_test.py`. Why the arms look the way they do:

- **Output tokens:** 800, as the briefs specify, for Mini with reasoning off.
  Reasoning-default arms keep their GTM ceilings (Kimi 2,048; Mistral, Flash and
  Luna 4,096), because a length-stopped canary cannot be retried.
- **Kimi and Mistral (923):** on the 2026-12-10 canaries both 911 arms spent 99%
  of their ceiling on reasoning and stopped on length, so neither 911 roster can
  release its remainder. `kimi_off` and `mistral_off` run the same Poet cells
  with reasoning off at 800 tokens. The 911 rosters keep their paid history.
- **GLM-5.3:** it has no strict-ZDR evaluation route, so Mistral-Large-4 runs in
  its place.
- **Canaries:** slot 0 is the cell's Poet canary brief and slot 1 is the next
  brief. The remaining slots stay shut until both canaries settle `accepted`
  with verified bills. Since migration 926, one canary may instead be an
  unbilled OpenRouter 403 or 429 refusal, if the other passed on the same model.
  A live slot runs only once, so without this a rate limit would hold the roster
  for good.
