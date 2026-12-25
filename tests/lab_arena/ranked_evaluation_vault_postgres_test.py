"""Native SQL gates for the generic, data-only ranked evaluation roster."""

from contextlib import closing
from pathlib import Path
from uuid import uuid4

from psycopg2.extras import Json
import pytest

from lab_arena.collection_pool import POOL_TERMS_BY_RATE
from tests.lab_arena.collection_bounded_invoice_reads_pg_test import install_index
from tests.lab_arena.collection_costly_outcome_admission_pg_test import setup_grant
from tests.lab_arena.collection_provider_credit_pg_test import proof
from tests.lab_arena.collection_logging_forfeit817_postgres_test import _sign as publish_epoch
from tests.lab_arena.collection_ordered_fallback_pg_test import install, select
from tests.lab_arena.collection_single_cap_claim_pg_test import current, db, pool  # noqa: F401 (pytest fixtures)
from tests.lab_arena.collection_standing_pool_pg_test import Pool, digest
from tests.lab_arena.collection_v3_governor_pg_test import A, capacity, claim as draw


BATCH = "pool-cdee88411edaf34cfb9253409c5296d564935aeaf0d4bd493682514521a6c8aa"
SOURCE = "eb6e0f79399c87782ad12f0c1749a2e66efb9736"
SONNET = "anthropic/claude-sonnet-5.5"
OPUS = "anthropic/claude-opus-5.5"
ROUTES = {SONNET: "google-vertex/global", OPUS: "google-vertex/global"}
MODELS = [model for _ in range(36) for model in (SONNET, OPUS)]
CASES = [f"RP-s{index}" for index in range(1, 37) for _ in (SONNET, OPUS)]
BUDGETS = {SONNET: 3_890_000, OPUS: 7_770_000}


def _install(pool):
    # Reuse the real 860--862 cutover path: three closed funded epochs, signed
    # quotes, an explicit selected draw, then the 1.30x grant and exhaustion
    # guards. This is the same native preflight used by the ICP comparison.
    install(pool, 775)
    setup_grant(pool)
    install(pool, 824)
    install_index(pool)
    for version in (829, 831, 834, 835, 836, 837, 839, 842, 845, 853):
        install(pool, version)
    with closing(pool.driver.connect(**pool.dsn)) as conn, conn.cursor() as cur:
        conn.autocommit = True
        cur.execute("SET ROLE rate_test_migrator")
        cur.execute(
            next((Path(__file__).parents[2] / "scripts").glob("843-*.sql"))
            .read_text()
        )
    for version in (854, 855, 856, 857, 859):
        install(pool, version)
    install(pool, 861)
    grant = list(pool.enrollment(
        2, 1, 20_000_000,
        alter={"terms_sha256": POOL_TERMS_BY_RATE[13000][1]},
    ))
    grant[6] = Json(dict(
        grant[6].adapted,
        ciphertext_b64="lov1.ranked-evaluation-fixture",
        provider_credit=proof("ranked-original", 20_000_000),
    ))
    result = pool.rpc("register", *grant)
    assert result.get("status") == "enrolled", result
    token = "sha256:" + digest("ranked-cutover")
    for epoch in (201, 202, 203):
        assert capacity(pool, epoch=epoch)
        old_job = draw(pool, "ranked-cutover-" + str(epoch), cost=200,
                       models=(A, A), token=token, epoch=epoch)
        assert old_job
        assert pool.reserve(old_job, token, "generator", 80) == "reserved"
        pool.record(old_job, token, "generator", 30, "gen-" + old_job["job_id"])
        assert pool.finish(old_job, token, passed=False, epoch=epoch)["status"] == "accepted"
        publish_epoch((pool.driver, pool.dsn), epoch + 1, (epoch + 1) * 360)
    assert capacity(pool, epoch=205)
    select(pool, "ranked-cutover-203", 1, 0, 200)
    install(pool, 860)
    pool.sql("DELETE FROM collection_selected_slots WHERE batch_id=%s",
             (old_job["batch_id"],), owner=True)
    install(pool, 862)
    with pool.driver.connect(**pool.dsn) as conn, conn.cursor() as cur:
        cur.execute("SET ROLE rate_test_migrator")
        root = Path(__file__).parents[2] / "scripts"
        cur.execute((root / "863-ranked-evaluation-vault.sql").read_text())
    assert pool.sql("select count(*) from collection_selected_slots where batch_id=%s",
                    (BATCH,), owner=True) == 0
    for slot in range(72):
        p = 3_890_000 if slot % 2 == 0 else 7_770_000
        pool.sql(
            "insert into collection_selected_slots(batch_id,slot,work_rank,draw_cap) values(%s,%s,0,%s)",
            (BATCH, slot, p), owner=True,
        )
    assert capacity(pool, epoch=205, amount=1_000_000_000)


def _claim(pool, token, expected, *, batch=BATCH):
    return pool.rpc(
        "governed_claim",
        str(uuid4()), token, batch, "live", SOURCE,
        Json(CASES), Json(MODELS), Json({SONNET: 0, OPUS: 0}), Json(BUDGETS),
        POOL_TERMS_BY_RATE[12500][1], expected, 205, Json(ROUTES),
    )


def _settle_original(pool, job, token, label, *, continuation=False, by_job=False, expected_batch=BATCH,
                     interrupted=False):
    def paid_turn(turn, previous_prefix=None, previous_assistant=None):
        request = "eval-" + str(turn)
        request_hash = digest("request-" + label + "-" + str(turn))
        sealed = "lov1.ranked-evaluation-fixture"
        envelope_hash = digest(sealed)
        boot = str(uuid4())
        assert pool.rpc(
            "reserve_call", job["job_id"], token, request, "openrouter", request_hash, 80
        )["status"] == "reserved"
        core = (job["job_id"], token, request, request_hash, envelope_hash,
                job["miner_hotkey"], job["model"], ROUTES[job["model"]], 50, boot)
        assert pool.rpc("consume_vault_call", *core) is None
        def take(previous_reply):
            if by_job:
                sql = "select public.collection_consume_evaluation_request_v2(" + ",".join(["%s"] * 13) + ")"
                assert pool.sql(sql, (*core, "RP-s36", previous_prefix, previous_reply)) is None
                return pool.sql(sql, (*core, job["scenario_id"], previous_prefix, previous_reply))
            return pool.rpc("consume_evaluation_request", *core, expected_batch, job["scenario_id"],
                            previous_prefix, previous_reply)
        if turn:
            assert take("sha256:" + "0" * 64) is None
        receipt = take(previous_assistant)
        assert receipt and receipt.get("authorized")
        assert take(previous_assistant) is None
        generation = "generation-" + label + "-" + str(turn)
        response_hash = digest("response-" + label + "-" + str(turn))
        proof_document = {
            "boot_id": boot, "standing_job": job["job_id"],
            "standing_request": request, "provider": "openrouter",
            "outcome": "response", "request_sha256": request_hash,
            "response_sha256": response_hash, "response_status": 200,
            "generation_id": generation,
        }
        if turn == 0:
            proof_document.update(
                transcript_prefix_sha256="sha256:" + digest("prefix-" + label),
                assistant_content_sha256="sha256:" + digest("assistant-" + label),
            )
        pool.rpc(
            "record_vault_call", job["job_id"], token, request, response_hash,
            generation, 9, 200,
            Json({"signature": "12" * 64, "public_key": "02" + "4" * 64,
                  "document": proof_document}),
        )

    paid_turn(0)
    if continuation:
        paid_turn(1, "sha256:" + digest("prefix-" + label),
                  "sha256:" + digest("assistant-" + label))
    if interrupted:
        assert pool.rpc("finish", job["job_id"], token, "failed", Json({}), None, 205)["status"] == "failed"
        return
    assert pool.rpc(
        "finish", job["job_id"], token, "accepted",
        Json({"training_status": "evaluation_only", "payment_rule": "verified_actual_cost_v1"}),
        "sha256:" + digest("artifact-" + label), 205,
    )["status"] == "accepted"


@pytest.fixture
def ranked_pool(current):
    p = current
    _install(p)
    return p


def test_capacity_target_counts_failed_usage_once(ranked_pool):
    p = ranked_pool
    for version in (865, 866, 907, 980):
        install(p, version)
    token = "sha256:" + digest("capacity-credit")
    job = _claim(p, token, SONNET)
    _settle_original(p, job, token, "interrupted", continuation=True, interrupted=True)
    _settle_original(p, _claim(p, token, OPUS), token, "complete")
    quote = p.rpc("reward_quotes", 206)
    assert sum(quote["quotes_microusd"].values()) == 36

    def observed():
        return [r for r in p.sql("SELECT public.collection_capacity_v1()")["hour"] if r["batch_id"] == BATCH]

    before = observed()
    assert sum(r["billed_microusd"] for r in before) == 27
    assert sum(r["rewarded_microusd"] for r in before) == 12  # 980 missed the two paid calls.
    install(p, 1134)
    install(p, 1134)
    after = observed()
    assert sum(r["rewarded_microusd"] for r in after) == 36
    assert sum(r["rewarded_microusd"] for r in after if r["failed"]) == 24
    assert [{k: v for k, v in r.items() if k != "rewarded_microusd"} for r in before] == [
        {k: v for k, v in r.items() if k != "rewarded_microusd"} for r in after]
    assert p.rpc("reward_quotes", 206) == quote


def test_ranked_claim_waits_for_both_paid_canaries_and_then_opens_remainder(ranked_pool):
    token = "sha256:" + digest("ranked-evaluation")
    assert ranked_pool.sql(
        "select count(*) from collection_selected_slots where batch_id=%s", (BATCH,), owner=True
    ) == 72
    assert ranked_pool.sql(
        "select count(*) from collection_registrations where consent#>>'{body,terms_sha256}'=%s",
        (POOL_TERMS_BY_RATE[13000][1],), owner=True,
    ) == 1
    canaries = [_claim(ranked_pool, token, SONNET), _claim(ranked_pool, token, OPUS)]
    assert all(isinstance(job, dict) and "slot" in job for job in canaries), canaries
    assert [job["slot"] for job in canaries] == [0, 1]
    assert _claim(ranked_pool, token, SONNET) is None
    _settle_original(ranked_pool, canaries[0], token, "original-0", continuation=True)
    _settle_original(ranked_pool, canaries[1], token, "original-1")
    remainder = _claim(ranked_pool, token, SONNET)
    assert remainder["slot"] == 2


def test_ranked_route_and_slot_cap_are_frozen_in_governed_job(ranked_pool):
    token = "sha256:" + digest("ranked-route")
    assert ranked_pool.rpc(
        "governed_claim", str(uuid4()), token, BATCH, "live", SOURCE,
        Json(CASES), Json(MODELS), Json({SONNET: 0, OPUS: 0}), Json({SONNET: 3_890_000, OPUS: 7_770_000}),
        POOL_TERMS_BY_RATE[12500][1], SONNET, 205,
        Json({SONNET: "wrong/route", OPUS: ROUTES[OPUS]}),
    ) == {"error": "invalid_ranked_measurement"}
    assert ranked_pool.rpc(
        "governed_claim", str(uuid4()), token, BATCH, "live", SOURCE,
        Json(CASES), Json(MODELS), Json({SONNET: 0, OPUS: 0}), Json({**BUDGETS, SONNET: BUDGETS[SONNET] + 1}),
        POOL_TERMS_BY_RATE[12500][1], SONNET, 205, Json(ROUTES),
    ) == {"error": "batch_changed"}
