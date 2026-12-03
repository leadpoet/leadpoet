"""Keep native credit on incomplete work while admitting only possible future rewards."""

from contextlib import closing

from psycopg2.extras import Json
from scripts.reconcile_incomplete_collection import record_evidence

from tests.lab_arena.collection_nonpayable_emission_room_pg_test import publish
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_v3_governor_pg_test import (
    capacity,
    claim,
    db,
    digest,
    gov,
    pool,
)

PROOF = "sha256:" + digest("original-interruption")


def test_verified_unfinished_keeps_every_wallet_debit_and_previous_epoch(gov):
    p = gov
    install(p, 785)
    capacity(p)
    key = "sha256:" + digest("lease")
    j = claim(p, "multi-turn-interrupted", token=key)
    other = claim(p, "detached-output-possible", token=key)
    for job in (j, other):
        assert p.reserve(job, key, "generate-1", 10) == "reserved"
        p.record(job, key, "generate-1", 5, "gen-first-" + job["job_id"], status=200)
        assert p.reserve(job, key, "generate-2", 40) == "reserved"
        p.record(job, key, "generate-2", None, "gen-" + job["job_id"], status=502)
        p.rpc("finish", job["job_id"], key, "failed", Json({}), None, 201)
    capacity(p, 202)
    signed = publish(p, 202)
    install(p, 825)
    before = p.sql(
        "select collection_pool_available_v1(%s,null)",
        (j["openrouter_key_id"],),
        owner=True,
    )
    assert p.rpc("epoch_liability", 202) == 120
    capacity(p, 203)
    install(p, 851)
    # Backfill follows immutable S3 verification and only supplements the governed job.
    with closing(p.driver.connect(**p.dsn)) as connection:
        evidence = [{"job": j["job_id"], "batch": j["batch_id"], "proof": PROOF}]
        assert record_evidence(connection, evidence) == 1
        assert record_evidence(connection, evidence) == 0
    assert p.rpc("epoch_liability", 202) == 120
    assert p.rpc("epoch_liability", 203) == 60
    assert (
        p.sql(
            "select collection_pool_available_v1(%s,null)",
            (j["openrouter_key_id"],),
            owner=True,
        )
        == before
    )
    assert (
        p.sql(
            "select state_doc from lab_arena_accepted_weight_states where epoch=202",
            owner=True,
        )
        == signed
    )
    p.rpc(
        "settle_generation",
        j["job_id"],
        "generate-2",
        "gen-" + j["job_id"],
        digest("generate-2response"),
        digest("billing-read"),
        17,
    )
    assert p.rpc("epoch_liability", 203) == 60
    assert (
        p.sql(
            "select collection_pool_available_v1(%s,null)",
            (j["openrouter_key_id"],),
            owner=True,
        )
        == before + 23
    )
    assert p.rpc("reward_quotes", 204)["job_count"] == 0
    install(p, 851)
    assert (
        p.rpc("epoch_liability", 202) == 60
    )  # original late settlement resolved one hold


def test_new_worker_records_only_a_failed_original_lease_and_preserves_refusal(gov):
    p = gov
    install(p, 785)
    capacity(p)
    install(p, 825)
    install(p, 851)
    token = "sha256:" + digest("native-worker")
    job = claim(p, "verified-partial", token=token)
    assert p.reserve(job, token, "generate-1", 40) == "reserved"
    p.record(job, token, "generate-1", None, "gen-original", status=200)

    def finish(status, meta, artifact=None, lease=token):
        return p.rpc("finish", job["job_id"], lease, status, Json(meta), artifact, 201)

    marker = {"incomplete_generator_sha256": PROOF}
    for status, meta, artifact in (
        ("accepted", marker, PROOF),
        ("rejected", marker, PROOF),
        ("failed", marker, PROOF),
        ("failed", {"incomplete_generator_sha256": None}, None),
        ("failed", {"incomplete_generator_sha256": "invalid"}, None),
    ):
        assert finish(status, meta, artifact)["error"] == "invalid_outcome"
    assert (
        finish("failed", marker, lease="sha256:" + digest("other"))["error"]
        == "lease_invalid"
    )
    refusal = {
        "request_id": "generate-1",
        "response_hash": digest("original"),
        "limit_source": "key",
    }
    quality = {**marker, "funding_refusal": refusal}
    outcome = finish("failed", quality)
    assert (
        outcome == {"status": "failed", "job_id": job["job_id"]}
        and finish("failed", quality) == outcome
    )
    assert (
        finish(
            "failed",
            {**quality, "incomplete_generator_sha256": "sha256:" + digest("changed")},
        )["error"]
        == "outcome_conflict"
    )
    assert p.sql(
        "select quality from collection_jobs where job_id=%s",
        (job["job_id"],),
        owner=True,
    ) == {"funding_refusal": refusal}
    assert (
        p.sql(
            "select incomplete_generator_sha256 from collection_governed_jobs where job_id=%s",
            (job["job_id"],),
            owner=True,
        )
        == PROOF
    )
    assert p.rpc("epoch_liability", 201) == 60 and p.rpc("epoch_liability", 202) == 60
    capacity(p, 202)
    publish(p, 202)
    assert p.rpc("epoch_liability", 202) == 0
