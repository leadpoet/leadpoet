"""Miner read models show 907 settled-usage credits exactly as the signed quote pays them."""

from psycopg2.extras import Json

from tests.lab_arena.collection_costly_outcome_admission_pg_test import draw
from tests.lab_arena.collection_nonpayable_emission_room_pg_test import publish
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_settled_usage_credit_pg_test import credits, settled  # noqa: F401
from tests.lab_arena.collection_single_cap_claim_pg_test import current, db, pool  # noqa: F401
from tests.lab_arena.collection_v3_governor_pg_test import capacity, digest


def statement(p, hotkey):
    return {row["epoch"]: row for row in p.sql("select public.collection_reward_statement_v1(%s)", (hotkey,), owner=True)}


def public_epochs(p, hotkey):
    [row] = [row for row in p.sql("select public.collection_public_miners_v1(null)", owner=True) if row["hotkey"] == hotkey]
    return row["epochs"]


def test_read_models_follow_signed_settled_usage_quotes(settled):
    p, _ = settled
    install(p, 867)
    job, token = draw(p, "credited-read-model")
    hotkey = job["miner_hotkey"]
    assert p.reserve(job, token, "generate-1", 40) == "reserved"
    assert p.reserve(job, token, "generate-2", 40) == "reserved"
    p.record(job, token, "generate-1", 4, "gen-read-model", status=200)
    p.record(job, token, "generate-2", None, "gen-read-late", status=200)
    p.rpc("finish", job["job_id"], token, "failed", Json({}), None, 201)
    assert credits(p, job) == [["generate-1", 201, 4, 6]]
    assert p.rpc("reward_quotes", 202)["quotes_microusd"] == {hotkey: 6}
    # Before 914 the read models omit the credit the signed quote pays.
    assert 202 not in statement(p, hotkey) and "202" not in public_epochs(p, hotkey)

    install(p, 914)
    install(p, 914)  # A second apply is a no-op.
    assert capacity(p, 202)
    signed = publish(p, 202)
    assert signed["reward_basis"]["quotes_microusd"] == {hotkey: 6}
    row = statement(p, hotkey)[202]
    assert row["quote_microusd"] == 6 and row["state_hash"] == signed["state_hash"]
    assert (row["settled_usage_cost_microusd"], row["settled_usage_target_microusd"]) == (4, 6)
    assert "reimbursement_cost_microusd" not in row
    assert public_epochs(p, hotkey) == {"202": 6}

    # A receipt that settles after signing enters the next open epoch; the signed one is unchanged.
    p.rpc("settle_generation", job["job_id"], "generate-2", "gen-read-late",
          digest("generate-2response"), digest("billing-read"), 5)
    assert credits(p, job) == [["generate-1", 201, 4, 6], ["generate-2", 202, 5, 8]]
    assert p.rpc("reward_quotes", 203)["quotes_microusd"] == {hotkey: 8}
    rows = statement(p, hotkey)
    assert (rows[202]["quote_microusd"], rows[203]["quote_microusd"]) == (6, 8)
    assert rows[203]["settled_usage_cost_microusd"] == 5 and rows[203]["state_hash"] is None
    assert public_epochs(p, hotkey) == {"202": 6, "203": 8}

    # Existing permissions are unchanged.
    for fn in ("collection_reward_statement_v1(text)", "collection_public_miners_v1(text)"):
        assert p.sql("select has_function_privilege('lab_arena_service',%s,'execute')", ("public." + fn,))
        assert not p.sql("select has_function_privilege('anon',%s,'execute')", ("public." + fn,))
