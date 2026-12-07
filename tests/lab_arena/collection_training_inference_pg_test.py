"""Run the real allocator, consent, lease, reservation and anti-replay chain."""

from uuid import uuid4

import pytest
from psycopg2.extras import Json

from lab_arena.collection_intake import STANDING_ROUTES
from lab_arena.collection_pool import POOL_TERMS_HASH
from lab_arena.collection_programs import SMALL_C4_PAIR
from lead_order_vault.provider_inference import TRAINING_CHAT
from tests.lab_arena.collection_ordered_fallback_pg_test import install, select
from tests.lab_arena.provider_inference_authority_postgres_test import _claim, _enroll, SEALED
from tests.lab_arena.ranked_evaluation_vault_postgres_test import (
    current, db, digest, pool, ranked_pool,  # noqa: F401
)


@pytest.mark.parametrize("slot", [0, 1])
def test_selected_training_enforces_consent_registration_and_single_use(ranked_pool, slot):
    p = ranked_pool
    for migration in (865, 868, 870, 871, 872, 872):
        install(p, migration)
    teacher, control = SMALL_C4_PAIR
    models = list(SMALL_C4_PAIR) * 2
    routes = {m: STANDING_ROUTES[m].tag for m in models}
    name = "opted-in-corrections"
    batch = "pool-" + digest(name)
    token = "sha256:" + digest("training-lease")
    p.sql("DELETE FROM public.collection_selected_slots", owner=True)
    select(p, name, slot, 0, 25000)
    model = models[slot]

    def draw(expected=None, pins=routes, roster=models):
        return p.rpc(
            "governed_claim", str(uuid4()), token, batch, "live", p.harness,
            Json(["P8-s10000017"] * len(roster)), Json(roster), Json(dict.fromkeys(roster, 0)),
            Json(dict.fromkeys(roster, 25000)), POOL_TERMS_HASH, expected, 205, Json(pins),
        )

    assert not p.sql("SELECT has_table_privilege('lab_arena_service', "
                     "'public.collection_correction_pairs','INSERT')", owner=True)
    def park_control(parked):
        p.sql("UPDATE public.collection_worker_limit SET park_flash_flex=%s WHERE singleton",
              (parked,), owner=True)

    park_control(False)
    assert draw() is None  # ordinary grants are still funded, but not eligible
    assert draw(pins={**routes, teacher: "other/fp4"}) == {"error": "invalid_pool_experiment"}
    assert draw(roster=[control, teacher] * 2) == {"error": "invalid_pool_experiment"}
    _enroll(p, 7, model=models[1 - slot])
    assert draw() is None
    registration, consent, consent_hash = _enroll(p, 8, model=model if slot else "*")
    # Migration 810 parks Flash by default. Even the teacher must wait.
    park_control(True)
    assert draw() is None
    park_control(False)
    assert draw() == {"model": model}
    job = draw(model)
    assert job["registration_id"] == registration[0]
    assert p.rpc("working_credential", job["job_id"], "wrong", "training") is None
    credential = p.rpc("working_credential", job["job_id"], token, "training")
    assert credential["inference_registration"]["body"]["provider_inference_consent"] == consent
    assert "inference_registration" not in p.rpc("working_credential", job["job_id"], token, "openrouter")

    training = {"schema": TRAINING_CHAT, "catalog": model == control, "effort": "low"}
    claim = _claim(job, token, consent, consent_hash, "generate-1", training=training,
                   liability={"max_charge_microusd": 80, "provider_route": routes[model]})
    assert p.reserve(job, token, "generate-1", 80) == "reserved"
    assert p.rpc("consume_vault_call", job["job_id"], token, "generate-1", digest("generate-1"),
                 digest(SEALED), job["miner_hotkey"], model, routes[model], 80, claim["boot"]) is None
    def enable(flag):
        p.sql("UPDATE public.collection_correction_pairs SET enabled=%s WHERE teacher=%s",
              (flag, teacher), owner=True)

    enable(False)
    assert p.rpc("working_credential", job["job_id"], token, "training") is None
    assert p.rpc("consume_provider_inference", Json(claim)) is None
    enable(True)
    for bad in [None, {**training, "catalog": model != control}, {**training, "effort": "high"}]:
        assert p.rpc("consume_provider_inference", Json({**claim, "training": bad})) is None
    auth = p.rpc("consume_provider_inference", Json(claim))
    assert auth["authorized"] and type(auth["observe_credit"]) is bool
    assert p.rpc("consume_provider_inference", Json(claim)) is None
    other = _claim(job, token, consent, consent_hash, "inference-bypass",
                   liability={"max_charge_microusd": 80, "provider_route": routes[model]})
    assert p.reserve(job, token, "inference-bypass", 80) == "reserved"
    assert p.rpc("consume_provider_inference", Json(other)) is None
