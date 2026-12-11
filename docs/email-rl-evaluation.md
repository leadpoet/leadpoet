# Email RL draft rosters (Migrations 911, 923 and 928)

Nine `evaluation_chat_v1` rosters run the Poet-26B email RL briefs
(`node/email_rl_briefs.py`, commit `36e6e911`) through the attested vault. Each
roster holds one model. Each request is a single-turn chat that returns strict
JSON `{subject, body, sources}`.

The prompts stay private. Git holds only
[`lab_arena/email_rl_requests.json`](../lab_arena/email_rl_requests.json): the
block digests, each cell's canary brief, and the SHA-256 of every frozen request
in slot order. The gateway admits only those exact hashes, and only at turn 0. The
hash names its cell, and the gateway binds the lease to that cell's roster
(`collection_consume_evaluation_request_v1`), so one model may run in two cells.

| Cell | Block | Model (route) | Slots | Batch |
| --- | --- | --- | --- | --- |
| `mini` | anchors | `thinkingmachines/inkling-2-mini`, reasoning off (`primeintellect/flex`) | 600 | `pool-05fada4d…b648` |
| `kimi` | anchors | `moonshotai/kimi-k3.1-pro` (`deepinfra/bf16`) | 600 | `pool-7c66c7cf…95d8` |
| `mistral` | anchors | `mistralai/mistral-large-4-0` (`mistral/zdr`), standing in for `z-ai/glm-5.3` | 600 | `pool-e7594d5d…0be8` |
| `flash` | anchors | `deepseek/deepseek-v4.1-flash-1017` (`particle-ai/us/flex`) | 600 | `pool-2340ce2d…ac8a` |
| `luna` | closed_eval | `openai/gpt-6-luna` (`azure`) | 200 | `pool-50646742…0721` |
| `sol` | closed_eval | `openai/gpt-6.2-sol` (`azure`) | 200 | `pool-3b82e915…7bb9` |
| `kimi_off` (923) | anchors | `moonshotai/kimi-k3.1-pro`, reasoning off (`deepinfra/bf16`) | 600 | `pool-3b1bbafe…d00c` |
| `mistral_off` (923) | anchors | `mistralai/mistral-large-4-0`, reasoning off (`mistral/zdr`), for `z-ai/glm-5.3` | 600 | `pool-2d4a19a7…e877` |
| `mistral_low` (928) | anchors | `mistralai/mistral-large-4-0`, low reasoning, 2,048 tokens (`mistral/zdr`), for `z-ai/glm-5.3` | 600 | `pool-34538f54…d031` |

- **Briefs:** anchors cover all 600 briefs (`ER-s1..600`). `closed_eval` covers
  only the 200 validation and test briefs (`ER-s401..600`), so the closed models
  never see a training brief. Every job is `evaluation_only`. Closed-model
  outputs are never training targets.
- **Cost:** each job is capped at 50,000 micro-USD and settled at 1.30× the
  verified actual cost.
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
- **Reasoning off:** the Mini, `kimi_off` and `mistral_off` requests need vault
  build `e92cac25` (#1772), live since the 2026-12-10 Mini canary.
- **Canaries:** slot 0 is the cell's Poet canary brief and slot 1 is the next
  brief. The remaining slots stay shut until both canaries settle `accepted`
  with verified bills. Since migration 926, one canary may instead be an
  unbilled OpenRouter 403 or 429 refusal, if the other passed on the same model.
  A live slot runs only once, so without this a rate limit would hold the roster
  for good.

## Operator commands

```sh
# Install each verified Poet block where the worker reads experiment inputs.
python -m scripts.prepare_collection_experiment email-rl install-inputs --block anchors \
  --block-dir "$POET_PRIVATE/email-rl/blocks/anchors" --directory "$EXPERIMENT_INPUTS"
python -m scripts.prepare_collection_experiment email-rl install-inputs --block closed_eval \
  --block-dir "$POET_PRIVATE/email-rl/blocks/closed_eval" --directory "$EXPERIMENT_INPUTS"

# For each cell: write receipts, stage the manifest, then prioritize only the canary.
python -m scripts.prepare_collection_experiment email-rl plan --roster kimi --canary --receipt "$PRIVATE/email-rl-kimi-canary.json"
python -m scripts.prepare_collection_experiment email-rl plan --roster kimi --receipt "$PRIVATE/email-rl-kimi-remainder.json"
python -m scripts.prepare_collection_experiment email-rl stage --roster kimi \
  --batch pool-7c66c7cfc67336663eb7595e9ed78bc7fa06423b1b76293692bdb21c038995d8 --directory "$OFFERS"
python -m scripts.queue_priority --receipt "$PRIVATE/email-rl-kimi-canary.json" --local-port "$PORT" --ca-file "$CA" --apply

# Export every job, failed attempts included, for Poet ingest before any filtering.
python -m scripts.prepare_collection_experiment email-rl attempts --roster kimi --out "$PRIVATE/email-rl-kimi-attempts.jsonl"
```

Migration 911 pins twelve receipt digests, 923 pins four and 928 pins two (one canary and one
remainder per cell). `tests/lab_arena/collection_email_rl_test.py` checks those digests.
