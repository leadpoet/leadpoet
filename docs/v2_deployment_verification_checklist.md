# Arena reward and weight verification

Use this gate for changes to scoring, accepted reward state, weight construction,
local-wallet signing, retries, restart recovery, or chain readback. The Arena flow
has one normal validator implementation. Retired primary/audit validator and
Research Lab allocation rehearsals are not release requirements.

## Before push

The blocking local gate has a 120-second budget. It must execute the relevant
checks successfully; a timeout or an all-skipped run is not a pass. Keep local
provider and chain boundaries controlled. Do not wait through real epochs or
broadcast manual weights as a local release test.

```bash
python3.11 -m pytest -q \
  tests/test_arena_weights.py \
  tests/test_arena_validator.py \
  tests/test_local_weight_signer.py \
  tests/test_arena_validator_local_runtime.py \
  tests/test_arena_scoring_readiness.py \
  tests/test_arena_validator_launcher.py \
  tests/test_arena_validator_restart.py \
  tests/test_arena_reveal_chain_source.py \
  tests/test_arena_weight_access_routes.py \
  tests/test_registry_roles.py \
  tests/test_validate_miner_testnet.py \
  tests/lab_arena/test_lab_arena_chain.py \
  tests/lab_arena/test_validator_eligibility.py \
  tests/lab_arena/test_validator_stake_flow.py \
  tests/lab_arena/test_validator_participation.py \
  tests/lab_arena/test_validator_participation_postgres.py \
  tests/lab_arena/participation_original_judgments_postgres_test.py \
  tests/lab_arena/judgment_cache_postgres_test.py \
  tests/lab_arena/test_lab_arena_store.py \
  tests/lab_arena/test_scorer_image_access.py \
  tests/lab_arena/test_leased_images.py \
  tests/lab_arena/test_scorer_delivery_roundtrip.py \
  tests/lab_arena/test_lab_arena_service_rules.py \
  tests/lab_arena/test_arena_weight_state.py \
  tests/lab_arena/test_lab_arena_api.py \
  tests/lab_arena/test_lab_arena_normal_weight_flow.py
```

The properties this gate must prove are owned by the listed tests.

For database changes, apply the exact migration to disposable PostgreSQL.
Exercise upgrades with representative old objects and dependency constraints,
repeat the migration, and verify that Arena and generic qualification data
survive. Do not apply production SQL during the local gate.

Keep the protected workflow manifest reproducible from the committed
source. A manifest generated from an uncommitted working tree is not sufficient.

## Deployment evidence

Code push and deployment are separate actions. Follow the authorized deployment
scope. Before replacing a working process, run the normal validator's
`--check-only` command and preserve its state directory.
For a scoring-runtime repair, also run `--check-scoring-only` and the real
installed-runtime probe described in `docs/arena_normal_validator_weights.md`.
Keep scoring checks separate from the mandatory service startup check: a
scoring failure must not stop weights. A successful host check or probe does
not prove that a real Arena completion was accepted.

The normal validator requires no enclave image or KMS recipient policy. Keep the
existing hotkey identity and state directory; do not export enclave key material.
After an authorized deployment, record actual finalized chain readback for each configured normal validator. Report local
tests, provisioning, and live chain results separately. Never claim live weight
submission from readiness or an HTTP acknowledgement alone.
