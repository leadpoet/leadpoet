"""Production grant selection stays fail-closed when a higher-ranked pack has no confirmed cap."""

from psycopg2.extras import Json

from tests.lab_arena.collection_ordered_fallback_pg_test import (
    A, claim, db, digest, funded, gov, install, ordered, pool, proof, register, select,
)


def test_unregistered_higher_pack_needs_no_wallet_evaluation(ordered):
    p = ordered
    install(p, 803)
    select(p, "unregistered", 0, 0, 15000)
    select(p, "new", 0, 1, 25000)
    # A planner regression that evaluates the expensive wallet query at a floor
    # of one is observable regardless of how fast the disposable server is.
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("""CREATE OR REPLACE FUNCTION public.collection_spare_grants_v1(protect bigint)
            RETURNS jsonb LANGUAGE plpgsql STABLE STRICT SECURITY DEFINER SET search_path=pg_catalog AS $$
            BEGIN RAISE EXCEPTION 'unnecessary wallet evaluation for a closed rank'; END $$""")
    assert p.sql("select public.collection_phase_grant_map_v1(NULL)", owner=True) == {
        "1": {"maximum": 0, "normal": 0, "keys": {}}
    }


def test_live_phase_boundaries_match_the_original_query(funded):
    p = funded
    for version in (777, 778, 783, 786, 788, 789):
        install(p, version)
    original = p.sql(
        "select prosrc from pg_proc where oid='public.collection_phase_grant_map_v1(text)'::regprocedure",
        owner=True,
    ).replace("p_batch", "%(batch)s::text")
    install(p, 803)
    install(p, 803)

    def compare():
        for batch in (None, "pool-" + digest("high"), "pool-" + digest("low"), "pool-" + digest("unrelated")):
            old = p.sql(original, {"batch": batch}, owner=True)
            new = p.sql("select public.collection_phase_grant_map_v1(%s)", (batch,), owner=True)
            assert new == old

    compare()
    register(p, 1, 1, 40, proof("bounded", 40))
    register(p, 2, 0, 300, proof("spare", 300))
    select(p, "low", 0, 1, 20)
    compare()
    select(p, "high", 0, 0, 100)
    select(p, "lowest", 0, 2, 10)
    compare()  # Unregistered higher pack protects all funds.
    assert claim(p, "high", cost=100, expected=None) == {"model": A}
    compare()  # A registered unfinished top draw releases only smaller spare grants.
    token = "sha256:" + digest("issued")
    job = claim(p, "high", cost=100, token=token)
    compare()  # A running draw still holds its ceiling and its funding.
    p.rpc("finish", job["job_id"], token, "failed", Json({}), None, 201)
    compare()  # A finished top draw cannot keep lower ranks closed.
