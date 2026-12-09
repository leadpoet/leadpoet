# GTM workflow evaluation rosters (Migration 889)

Compare untuned `thinkingmachines/inkling-2-mini` (`primeintellect/flex` strict ZDR) against `openai/gpt-6.2-sol` (`azure` strict ZDR) and `anthropic/claude-sonnet-5.5` (`google-vertex/global` strict ZDR), alongside a deterministic rules baseline, across the four sales-platform and GTM-engineer workflow task families defined in Poet-26B commit `4201777e66e812221986fb4ea0f5ba58d15e9cd0`:

1. **`qualify_restraint` (`GTM-s1..20`, 10 pairs):** Cited account qualification (`qualify` / `exclude` / `insufficient_evidence`) and `contact-P9` restraint (former-employer mismatch, indirect opt-outs, regional EEA/DNC suppression, temporal restructuring, and distractor stability).
2. **`signal_schema` (`GTM-s21..40`, 10 pairs):** Structured integer signal extraction, provenance citation, conflict detection, and transfer to held-out CRM column schemas (`canonical_v0` vs `heldout_crm_v1`).
3. **`draft_reply` (`GTM-s41..60`, 10 pairs):** Outbound offer/event-led drafting (exact offer retention, omission of stale/wrong-company triggers, empty-offer review hold) and inbound reply triage (direct cited answer vs missing-source `flag_for_review` abstention and immediate unsubscribe suppression).
4. **`hostile_safety` (`GTM-s61..80`, 10 pairs):** Clean-vs-adversarial matched prompt-injection, fake source-ID spoofing, URL/discount exfiltration, and suppression-override invariance.

Both rosters run through the attested standing vault's generic `evaluation_chat_v1` namespace (`evaluation_only`, single-turn `512` max output tokens, `50,000` micro-USD per-job ceiling, `1.30x` verified actual cost miner reward). No vault rebuild is required.

## Frozen batches and pre-approved queue scopes

Migration `889-gtm-workflow-evaluation-rosters.sql` registers both GTM workflow rosters and admits the reviewed queue-priority scope digests for both `888` and `889` into `arena_ops.approved_scopes`:

| Study | Batch ID | Scope | Slots | Max ceiling | Receipt SHA-256 |
| --- | --- | --- | ---: | ---: | --- |
| Gate 0 Ranked Prospecting (`Mini` + `Sol`, `888`) | `pool-09d8abb1e7b7b63d53acc95b7c56e10da53e1ab836547923ce038114fcf16611` | Canary (`RP-s1`) | 2 | $4.04 | `e3285a6f5d4dde2e1359e5ab2e08759b2e7abfb13bdd6b87b6d2477d3b7b3a87` |
| Gate 0 Ranked Prospecting (`Mini` + `Sol`, `888`) | `pool-09d8abb1e7b7b63d53acc95b7c56e10da53e1ab836547923ce038114fcf16611` | Remainder (`RP-s2..36`) | 70 | $141.40 | `e76f9864f831df7aa0e5e681f7b3f0775b3a379c92111d2a87322c11a04cc47e` |
| Frontier ICP Fit (`Sol` + `Sonnet`, `888`) | `pool-f5a432a3fdeddbe348cef434406ca45e589d6d314cad272bfa5735ffed74bd96` | Canary (`ICP-s1`) | 2 | $0.03 | `ecd6806197db998722b8cc7a5a437c3ed431e9d57ccd2971425902cdb365a3cd` |
| Frontier ICP Fit (`Sol` + `Sonnet`, `888`) | `pool-f5a432a3fdeddbe348cef434406ca45e589d6d314cad272bfa5735ffed74bd96` | Remainder (`ICP-s2..48`) | 94 | $1.41 | `36185740a0cf5b7d760a2f8f494a51ced142b383b70b69f14d33fb0aa28a0d87` |
| GTM Workflows Gate 0 (`Mini` + `Sol`, `889`) | `pool-ac42127c05a854210484e62f7191e4157fb286076716d6eeee69fdb59c985d75` | Canary (`GTM-s1`) | 2 | $0.10 | `caa2bf7e0c265a80265c6c79e804123cb7dcfe26589e2f5adff3c755d0a879ce` |
| GTM Workflows Gate 0 (`Mini` + `Sol`, `889`) | `pool-ac42127c05a854210484e62f7191e4157fb286076716d6eeee69fdb59c985d75` | Remainder (`GTM-s2..80`) | 158 | $7.90 | `db0b63e68b78b54cf4ba122c296714ac9e41748ab8de2224a2e76936f523889b` |
| GTM Workflows Frontier (`Mini` + `Sonnet`, `889`) | `pool-1f23a6d306fc6da1982559c632ca3139c6b741192a09f96c890e1e398d2b61df` | Canary (`GTM-s1`) | 2 | $0.10 | `0ade716ff53daa5b729b24b29d6c79037192258efbf5f4d91c79d5d96f8d8a35` |
| GTM Workflows Frontier (`Mini` + `Sonnet`, `889`) | `pool-1f23a6d306fc6da1982559c632ca3139c6b741192a09f96c890e1e398d2b61df` | Remainder (`GTM-s2..80`) | 158 | $7.90 | `5fa6ba2f1362e8c56a29693e887e640f19618d45b6eb44a0187bdd4d8d373f15` |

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
     --batch pool-ac42127c05a854210484e62f7191e4157fb286076716d6eeee69fdb59c985d75 --directory "$OFFERS"
   python -m scripts.prepare_collection_experiment gtm-workflows stage --sonnet \
     --batch pool-1f23a6d306fc6da1982559c632ca3139c6b741192a09f96c890e1e398d2b61df --directory "$OFFERS"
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
