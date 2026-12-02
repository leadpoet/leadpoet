"""Differential tests for the numeric reservation term of the native signed-room proof."""

from uuid import uuid4

import pytest
from psycopg2.extras import Json

from tests.lab_arena.collection_reservation_room_pg_test import funded_job, measured

from tests.lab_arena.collection_clipped_payer_pg_test import history
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_pool_reward_rate_pg_test import NEW_TERMS
from tests.lab_arena.collection_provider_credit_pg_test import proof
from tests.lab_arena.collection_single_cap_claim_pg_test import (
    acquire,
    current,
    db,
    first_paid,
    pool,
)
from tests.lab_arena.collection_standing_pool_pg_test import digest


def register_key(p, index, fingerprint, room):
    grant = list(
        p.enrollment(
            index, 1, room, fingerprint=fingerprint, alter={"terms_sha256": NEW_TERMS}
        )
    )
    grant[6] = Json(dict(grant[6].adapted, provider_credit=proof(str(index), room)))
    assert p.rpc("register", *grant)["status"] == "enrolled"
    job = first_paid(p, "priced-" + str(index))
    assert job["registration_id"] == grant[0]
    return grant, job


def archived_reservations(p, job, amounts):
    """Original imported calls can hold more than a later settled zero charge."""
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("set local role lab_arena_owner")
        for n, amount in enumerate(amounts):
            rid = f"historical-{n}"
            c.execute(
                """insert into collection_calls
                       (job_id,request_id,provider,key_id,request_hash,reserved_microusd)
                       values(%s,%s,'openrouter',%s,%s,%s)""",
                (job["job_id"], rid, job["openrouter_key_id"], digest(rid), amount),
            )
            c.execute(
                """insert into collection_call_receipts
                       (job_id,request_id,response_hash,provider_id,cost_microusd,http_status)
                       values(%s,%s,%s,%s,0,200)""",
                (job["job_id"], rid, digest(rid), str(uuid4())),
            )


def reservation_term(p):
    # Extract the installed middle addend. This checks its numeric value even
    # when a huge bound makes both versions call the fallback and return the same room.
    body = p.sql(
        """select prosrc from pg_proc where oid=
                  'public.collection_clipped_signed_room_v1(uuid,bigint,uuid)'::regprocedure""",
        owner=True,
    )
    _, reservation, running_caps = body.split("\n       + ")
    assert "j.status='running'" in running_caps
    return "select " + reservation.replace("p_key", "%(key)s::uuid")


def original_amount(p, key):
    return p.sql(reservation_term(p), {"key": key}, owner=True)


def aggregates_originals_by_key(p, key):
    plan = p.sql(
        "explain (verbose, costs off, format json) " + reservation_term(p),
        {"key": key},
        owner=True,
    )[0]["Plan"]
    nodes = [plan]
    while nodes:
        node = nodes.pop()
        if node["Node Type"] == "Aggregate" and any(
            field.lower().startswith("sum(greatest(c.reserved_microusd,")
            for field in node["Output"]
        ):
            return True
        nodes.extend(node.get("Plans", []))
    return False


def test_numeric_key_subtotals_match_original_with_multiple_aliases_and_overflow(
    current,
):
    p = current
    install(p, 799)
    fingerprint = "sha256:" + digest("same-provider-key")
    unused = p.register(
        0, 1, 4_000_000, fingerprint=fingerprint, alter={"terms_sha256": NEW_TERMS}
    )
    assert p.rpc("revoke", unused[0], unused[1], "live")["status"] == "revoked"
    jobs = []
    for n in (1, 2, 3):
        grant, job = register_key(p, n, fingerprint, 4_000_000)
        jobs.append(job)
        if n != 3:
            assert p.rpc("revoke", grant[0], grant[1], "live")["status"] == "revoked"
    current_job = jobs[-1]
    history(p, current_job, 1023)
    token = "sha256:" + digest("own-live-lease")
    running = acquire(p, "current-signed-draw", cost=200, token=token)
    assert running["openrouter_key_id"] == current_job["openrouter_key_id"]
    _, unrelated = register_key(p, 4, "sha256:" + digest("other-wallet"), 8_000_000)
    install(p, 811)
    install(p, 812)
    install(p, 813)

    maximum = 2**63 - 1
    amounts = [(maximum, maximum), (maximum, 13), (maximum - 9, 1)]
    for job, per_key in zip(jobs, amounts):
        archived_reservations(p, job, per_key)
    archived_reservations(p, unrelated, [maximum])
    keys = [j["openrouter_key_id"] for j in jobs]
    # first_paid made one original 40-microUSD reservation for each key.
    subtotals = [40 + sum(values) for values in amounts]
    expected = [2 * sum(subtotals) - value for value in subtotals]
    other = unrelated["openrouter_key_id"]
    absent = str(uuid4())

    def snapshot():
        assert [original_amount(p, key) for key in keys] == expected
        assert original_amount(p, unused[6].adapted["key_id"]) == 2 * sum(subtotals)
        assert original_amount(p, other) == maximum + 40
        assert original_amount(p, absent) == 0
        return [
            p.sql(
                """select public.collection_clipped_signed_room_v1(%s,%s,%s)
                                =least(public.collection_pool_available_v1(%s,%s),%s::bigint)""",
                (keys[-1], room, own, keys[-1], own, room),
                owner=True,
            )
            for room in [None, -1, 4000001, 10000]
            for own in [None, running["job_id"]]
        ]

    assert snapshot() == [True] * 8
    assert not aggregates_originals_by_key(p, keys[-1])
    install(p, 824)
    install(p, 824)
    assert snapshot() == [True] * 8
    assert aggregates_originals_by_key(p, keys[-1])


@pytest.mark.parametrize(("signed_cap", "fallback_reads"), [(4_000_000, 0), (120, 1)])
def test_installed_sum_preserves_dense_admission_own_escrow_and_idempotence(
    current, signed_cap, fallback_reads
):
    p = current
    job, token = funded_job(p, signed_cap)
    install(p, 813)
    assert measured(p, job, token, "prior", 30) == ("reserved", fallback_reads)
    install(p, 824)
    assert measured(p, job, token, "next", 30) == ("reserved", fallback_reads)
    assert measured(p, job, token, "next", 30) == ("already_reserved", 0)
    assert measured(p, job, token, "over-draw", 41)[0] == "budget_exhausted"
