"""A refused OpenRouter key gets one recheck a week; its next refusal stops it (904)."""

from tests.lab_arena.collection_dead_credential_pg_test import answer, draw, room
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_rate_migration_pg_test import enroll, read, stack
from tests.lab_arena.ranked_evaluation_vault_postgres_test import (  # noqa: F401 (pytest fixtures)
    current, db, pool, ranked_pool,
)


def test_one_refused_recheck_stops_a_dead_key_again(ranked_pool):
    p = ranked_pool
    stack(p, 880)
    job = draw(p, "refused-recheck", 0)["job_id"]
    install(p, 901)
    # OpenRouter served another key throughout every history below.
    up = enroll(p, 9, 5_000_000, "account-up")[6].adapted["key_id"]
    for turn, hours_ago in enumerate((205, 180, 100, 25, 10, 0.5)):
        answer(p, job, up, f"up-{turn}", hours_ago, 200)
    cases = {
        # Refused a week ago and given no work since: due for its weekly recheck.
        "silent": [(200, 401), (190, 401), (170, 401)],
        # The recheck was refused: 901 needed two more refusals; 904 stops it now.
        "rechecked": [(200, 401), (190, 401), (170, 401), (1, 401)],
        # A recheck that OpenRouter accepted restores the key; a later refusal starts over.
        "restored": [(200, 401), (190, 401), (170, 401), (2, 200), (1, 401)],
        "dead": [(30, 401), (20, 401), (2, 401)],
        "two_refusals": [(30, 401), (2, 401)],
        "same_day": [(20, 401), (10, 401), (2, 401)],
        "recovered": [(30, 401), (20, 401), (10, 200), (2, 401)],
        # A verified reading after the latest refusal still restores a key at once.
        "fresh_reading": [(200, 401), (190, 401), (1, 401)],
    }
    keys = {}
    for index, (name, history) in enumerate(cases.items(), start=10):
        keys[name] = enroll(p, index, 5_000_000, "account-" + name)[6].adapted["key_id"]
        read(p, keys[name], 5_000_000, minutes_ago=0 if name == "fresh_reading" else 60 * 220)
        for turn, (hours_ago, status) in enumerate(history):
            answer(p, job, keys[name], f"{name}-{turn}", hours_ago, status)
    before = {name: room(p, key) for name, key in keys.items()}
    assert before["rechecked"] == [] and before["dead"] == [0]

    install(p, 904)
    assert {name: room(p, key) for name, key in keys.items()} == {
        "silent": [], "rechecked": [0], "restored": [], "dead": [0], "two_refusals": [],
        "same_day": [], "recovered": [], "fresh_reading": [5_000_000],
    }

    # The guarded replacement is idempotent.
    body = "select md5(prosrc) from pg_proc where oid='collection_provider_rooms_v1()'::regprocedure"
    applied = p.sql(body, owner=True)
    install(p, 904)
    assert p.sql(body, owner=True) == applied
