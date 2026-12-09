# GTM workflow evaluation rosters (Migration 889)

Compare untuned `thinkingmachines/inkling-2-mini` (`primeintellect/flex` strict ZDR) against `openai/gpt-6.2-sol` (`azure` strict ZDR) and `anthropic/claude-sonnet-5.5` (`google-vertex/global` strict ZDR), alongside a deterministic rules baseline, across the four sales-platform and GTM-engineer workflow task families defined in Poet-26B commit `4201777e66e812221986fb4ea0f5ba58d15e9cd0`:

1. **`qualify_restraint` (`GTM-s1..20`, 10 pairs):** Cited account qualification (`qualify` / `exclude` / `insufficient_evidence`) and `contact-P9` restraint (former-employer mismatch, indirect opt-outs, regional EEA/DNC suppression, temporal restructuring, and distractor stability).
2. **`signal_schema` (`GTM-s21..40`, 10 pairs):** Structured integer signal extraction, provenance citation, conflict detection, and transfer to held-out CRM column schemas (`canonical_v0` vs `heldout_crm_v1`).
3. **`draft_reply` (`GTM-s41..60`, 10 pairs):** Outbound offer/event-led drafting (exact offer retention, omission of stale/wrong-company triggers, empty-offer review hold) and inbound reply triage (direct cited answer vs missing-source `flag_for_review` abstention and immediate unsubscribe suppression).
4. **`hostile_safety` (`GTM-s61..80`, 10 pairs):** Clean-vs-adversarial matched prompt-injection, fake source-ID spoofing, URL/discount exfiltration, and suppression-override invariance.

Both rosters run through the attested standing vault's generic `evaluation_chat_v1` namespace (`evaluation_only`, single-turn `4096` max output tokens on `thinkingmachines/inkling-2-mini` and `512` on `openai/gpt-6.2-sol` / `anthropic/claude-sonnet-5.5`, `50,000` micro-USD per-job ceiling, `1.30x` verified actual cost miner reward). No vault rebuild is required.

## Frozen batches and pre-approved queue scopes

Migrations `889-gtm-workflow-evaluation-rosters.sql`, `891-gate0-and-gtm-v2-evaluation-rosters.sql` and `893-mini-submit-checks-evaluation-roster.sql` register the active evaluation rosters and admit the reviewed queue-priority scope digests into `arena_ops.approved_scopes`:

| Study | Batch ID | Scope | Slots | Max ceiling | Receipt SHA-256 |
| --- | --- | --- | ---: | ---: | --- |
| Gate 0 Ranked Prospecting v2 (`Mini` + `Sol`, `891`) | `pool-c248c10dfb5d95b2232f672659bf8009fe590a202bc3c36956e7e00ef289349d` | Canary (`RP-s1`) | 2 | $4.04 | `89008085f8062a44ea1b3eb865fd2b66a84462b744afc5282f8208190b831def` |
| Gate 0 Ranked Prospecting v2 (`Mini` + `Sol`, `891`) | `pool-c248c10dfb5d95b2232f672659bf8009fe590a202bc3c36956e7e00ef289349d` | Remainder (`RP-s2..36`) | 70 | $141.40 | `d57e5c81bbd3ff1d9d3523ee36dc899c774ab0f7be5af84183d2cff834664693` |
| Ranked Prospecting submit checks v2 (`Mini` twice, `900`) | `pool-a0599b154360bbcf83801e5e77724d8f91f4850a85cd1576b55e0ed1d3e57945` | Canary (`RP-s1`) | 2 | $0.30 | `955fdc62ef1399ed9654faa3c2ddb1edfde441a54e937da0bbd9bfe37c4d1f62` |
| Ranked Prospecting submit checks v2 (`Mini` twice, `900`) | `pool-a0599b154360bbcf83801e5e77724d8f91f4850a85cd1576b55e0ed1d3e57945` | Remainder (`RP-s2..36`) | 70 | $10.50 | `73f1ab7d46a32ac9b6a5334a38749d2bd26c62a534b69b0938c3e65fca8f7297` |
| Ranked Prospecting submit checks v3 (`Mini` twice, `908`) | `pool-dd46f28bfe73a48cc64a9728c40fb8357345ee720e68c96875b8a68c5a21f16a` | Canary (`RP-s1`) | 2 | $0.30 | `5ddec727c00e1d16f3ab947dcc3ec3230f5e0695cbc03142acd00b6fe1a156f3` |
| Ranked Prospecting submit checks v3 (`Mini` twice, `908`) | `pool-dd46f28bfe73a48cc64a9728c40fb8357345ee720e68c96875b8a68c5a21f16a` | Remainder (`RP-s2..36`) | 70 | $10.50 | `e8a3854caa39bc73d75c5e0735c71d3835ff4b574a0fa0dbd73b5f9e980f48e0` |
| Frontier ICP Fit (`Sol` + `Sonnet`, `888`) | `pool-f5a432a3fdeddbe348cef434406ca45e589d6d314cad272bfa5735ffed74bd96` | Canary (`ICP-s1`) | 2 | $0.03 | `ecd6806197db998722b8cc7a5a437c3ed431e9d57ccd2971425902cdb365a3cd` |
| Frontier ICP Fit (`Sol` + `Sonnet`, `888`) | `pool-f5a432a3fdeddbe348cef434406ca45e589d6d314cad272bfa5735ffed74bd96` | Remainder (`ICP-s2..48`) | 94 | $1.41 | `36185740a0cf5b7d760a2f8f494a51ced142b383b70b69f14d33fb0aa28a0d87` |
| GTM Workflows Gate 0 v2 (`Mini` + `Sol`, `891`) | `pool-cb3d63271ff1eea7085878da00bb391f541b70974d1fe76f7ccd0405a9b60fa9` | Canary (`GTM-s1`) | 2 | $0.10 | `b7c5c8f3f26cebeeb5d54941eea5666c0f30777c836c68a864d16a9a420fc5cd` |
| GTM Workflows Gate 0 v2 (`Mini` + `Sol`, `891`) | `pool-cb3d63271ff1eea7085878da00bb391f541b70974d1fe76f7ccd0405a9b60fa9` | Remainder (`GTM-s2..80`) | 158 | $7.90 | `23f20806bcc90b88b290e7725f64b4cd7720e8d5e102cac56eb09ad0729241a3` |
| GTM Workflows Frontier v2 (`Mini` + `Sonnet`, `891`) | `pool-e029aae0095f09abd5b45166f618735a12b6b8b4051d96a2a0bbddbd0a505d7e` | Canary (`GTM-s1`) | 2 | $0.10 | `d96921da2d965910151756997fdda30ec42285020255194598ca460bfed75379` |
| GTM Workflows Frontier v2 (`Mini` + `Sonnet`, `891`) | `pool-e029aae0095f09abd5b45166f618735a12b6b8b4051d96a2a0bbddbd0a505d7e` | Remainder (`GTM-s2..80`) | 158 | $7.90 | `3602ecb9170278fbbf471dc3b34c8d252d2a3cc83a1f34f990d4ccce0126a97c` |
| GTM Workflows Cost (`Mini` + `GPT-6 Luna`, `906`) | `pool-4c21987dc38a55826ff28a80b4f1ab50bf26a5c2d1afba64d6de61c3fba4a640` | Canary (`GTM-s1`) | 2 | $0.10 | `9f347da672ef47cd748b0ee44cee20f0683b5db7dabe1125869a7907791cd3c0` |
| GTM Workflows Cost (`Mini` + `GPT-6 Luna`, `906`) | `pool-4c21987dc38a55826ff28a80b4f1ab50bf26a5c2d1afba64d6de61c3fba4a640` | Remainder (`GTM-s2..80`) | 158 | $7.90 | `60ff80aff3b8c4c99eaf4beb8f5296c786efad3139686fe3c4b82ce46146db82` |
| GTM Workflows Cost (reasoning-off `Mini` + `GPT-6 Luna`, `906`) | `pool-d4c341533a85e6ead5bcf9f49288e5183638bdf363f1fd3d1f4043c0557371fb` | Canary (`GTM-s1`) | 2 | $0.10 | `752040c78a93329a661e1e38b8095b28c40ac527ca01af70657f4c89fc21c558` |
| GTM Workflows Cost (reasoning-off `Mini` + `GPT-6 Luna`, `906`) | `pool-d4c341533a85e6ead5bcf9f49288e5183638bdf363f1fd3d1f4043c0557371fb` | Remainder (`GTM-s2..80`) | 158 | $7.90 | `19043b908be578125796202875e02d689e29ede082a7bca18977254c71701c0a` |

## Operator launch commands

1. **Generate private receipts locally:**

   ```sh
   python -m scripts.prepare_collection_experiment gtm-workflows plan --canary --receipt "$PRIVATE/gtm-gate0-canary.json"
   python -m scripts.prepare_collection_experiment gtm-workflows plan --receipt "$PRIVATE/gtm-gate0-remainder.json"
   python -m scripts.prepare_collection_experiment gtm-workflows plan --sonnet --canary --receipt "$PRIVATE/gtm-sonnet-canary.json"
   python -m scripts.prepare_collection_experiment gtm-workflows plan --sonnet --receipt "$PRIVATE/gtm-sonnet-remainder.json"
   ```

2. **Stage manifests in the standing worker's `$OFFERS` directory:**

   ```sh
   python -m scripts.prepare_collection_experiment gtm-workflows stage \
     --batch pool-cb3d63271ff1eea7085878da00bb391f541b70974d1fe76f7ccd0405a9b60fa9 --directory "$OFFERS"
   python -m scripts.prepare_collection_experiment gtm-workflows stage --sonnet \
     --batch pool-e029aae0095f09abd5b45166f618735a12b6b8b4051d96a2a0bbddbd0a505d7e --directory "$OFFERS"
   ```

3. **Prioritize canaries, verify original bills, then release remainders (via `leadpoet-lab`):**

   ```sh
   python -m scripts.queue_priority --receipt "$PRIVATE/gtm-gate0-canary.json" --local-port "$PORT" --ca-file "$CA" --apply
   python -m scripts.queue_priority --receipt "$PRIVATE/gtm-sonnet-canary.json" --local-port "$PORT" --ca-file "$CA" --apply
   ```

   Once both canary slots (`0` and `1`) settle as `accepted` with verified bills, apply the remainder receipts; `collection_evaluation_release_v1` automatically releases 10 cases per model per wave.

4. **Read deterministic grades, `contact-P9` hard-fail counts, rules comparison, and blind draft pairs:**

   ```sh
   python -m scripts.prepare_collection_experiment gtm-workflows report --blind-drafts
   python -m scripts.prepare_collection_experiment gtm-workflows report --sonnet --blind-drafts
   ```

## Mini + GPT-6 Luna cost rosters (Migration 906)

`--mini-luna` pairs `thinkingmachines/inkling-2-mini` (`primeintellect/flex`) with `openai/gpt-6-luna` (`azure`, the only Luna endpoint in OpenRouter's strict zero-retention inventory, revision `openai/gpt-6-luna-20260922`) on `GTM-s1..80`. Both arms run at provider-default reasoning with `4096` max output tokens; Luna's price ceiling is Azure's 272k-prompt tier (`$0.20` / `$0.75` per million), as Sol's is. Luna is the cheapest frontier reference in the December 9 Poet-26B cost tests (PRs 119 and 120), where Mini with reasoning disabled plus a host-filled target column cost about 0.57x Luna per correct answer on 60 held-out cases.

`--mini-off-luna` is the same pairing with Mini's frozen requests built by `with_options(request, REASONING_OFF)`, so they send `reasoning: {"enabled": false}`; Luna's requests are byte-identical to `--mini-luna`'s. The gateway binds a reasoning-off request to this roster's batch alone (`collection_consume_evaluation_request_v1` with `p_batch`), so the option never reaches a job of another roster. Queue its canary only after the vault build from #1772 is the live attested boot: an older vault refuses the field and the canary slot cannot be retried.

Every GTM report now also returns `passed_host_fill` and `total_microusd_per_passed_host_fill` per model: the same verified answers regraded after the host writes the task's known `target_crm_column` into `missing_or_target_field` on signal tasks (`task_type` or `task_subtype` `signal_schema`). The frozen request, settlement and stored grade are unchanged.

```sh
python -m scripts.prepare_collection_experiment gtm-workflows plan --mini-luna --canary --receipt "$PRIVATE/gtm-mini-luna-canary.json"
python -m scripts.prepare_collection_experiment gtm-workflows plan --mini-luna --receipt "$PRIVATE/gtm-mini-luna-remainder.json"
python -m scripts.prepare_collection_experiment gtm-workflows stage --mini-luna --batch pool-4c21987dc38a55826ff28a80b4f1ab50bf26a5c2d1afba64d6de61c3fba4a640 --directory "$OFFERS"
python -m scripts.queue_priority --receipt "$PRIVATE/gtm-mini-luna-canary.json" --local-port "$PORT" --ca-file "$CA" --apply
python -m scripts.prepare_collection_experiment gtm-workflows report --mini-luna
```

For the reasoning-off roster, use `--mini-off-luna`, the `gtm-mini-off-luna-*` receipt names and batch `pool-d4c341533a85e6ead5bcf9f49288e5183638bdf363f1fd3d1f4043c0557371fb`.
