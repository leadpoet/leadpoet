"""Read-models expose verified interrupted usage once, at the job's signed rate."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import pytest
from psycopg2.extras import Json

from tests.lab_arena.lab_arena_pg_harness import DEFAULT_MIGRATIONS, database_with_lab_arena_migration


_ROOT = Path(__file__).resolve().parents[2]
_TAIL_NUMBERS = (
    *range(720, 730),
    732, 733, 738,
    *range(740, 759),
    772, 773, 774, 775, 776, 777, 778, 779, 780,
    782, 783, 785, 786, 787, 788, 789, 790, 791, 792, 793, 794, 795,
    797, 798, 803, 804, 805, 806, 807, 808, 809, 810,
    *range(811, 823),
)
_TAIL = tuple(
    next(_ROOT.joinpath("scripts").glob(f"{number}-*.sql")).name
    for number in _TAIL_NUMBERS
)
MIGRATIONS = (
    *DEFAULT_MIGRATIONS,
    *_TAIL,
    "824-group-original-reservations-by-key.sql",
    "825-stop-carrying-final-nonpayable-emissions.sql",
    "851-attest-incomplete-standing-generator.sql",
    "866-verified-interrupted-cost-reimbursement.sql",
    "867-reward-read-models.sql",
)
HOTKEY = "5" + "r" * 47
LEASE = "sha256:" + "1" * 64


@pytest.fixture(scope="module")
def database():
    yield from database_with_lab_arena_migration(MIGRATIONS)


def _read(database, sql, params=()):
    psycopg2, dsn = database
    with psycopg2.connect(**dsn) as connection, connection.cursor() as cursor:
        cursor.execute("SET ROLE lab_arena_service")
        cursor.execute(sql, params)
        return cursor.fetchone()[0]


def _seed(database):
    psycopg2, dsn = database
    registration, openrouter, deepline = (str(uuid4()) for _ in range(3))
    today = datetime.now(timezone.utc).date()
    with psycopg2.connect(**dsn) as connection, connection.cursor() as cursor:
        cursor.execute("SET session_replication_role=replica")
        cursor.execute(
            "INSERT INTO public.collection_registrations"
            " (registration_id,miner_hotkey,owner_coldkey,mode,consent)"
            " VALUES (%s,%s,%s,'live','{}'::jsonb)",
            (registration, HOTKEY, "5" + "C" * 47),
        )
        for key, provider, fingerprint in (
            (openrouter, "openrouter", "sha256:" + "c" * 64),
            (deepline, "deepline", "sha256:" + "d" * 64),
        ):
            cursor.execute(
                "INSERT INTO public.collection_keys"
                " (key_id,registration_id,provider,miner_hotkey,submission_id,daily_cap_microusd,"
                " fingerprint,ciphertext_b64) VALUES (%s,%s,%s,%s,%s,100000,%s,'sealed')",
                (key, registration, provider, HOTKEY, "test-" + key, fingerprint),
            )

        def job(day, status, slot):
            job_id = str(uuid4())
            cursor.execute(
                "INSERT INTO public.collection_jobs"
                " (job_id,batch_id,mode,registration_id,miner_hotkey,openrouter_key_id,deepline_key_id,"
                " slot,collection_day,scenario_id,model,harness_commit,budget_microusd,price_microusd,"
                " status,lease_token_hash,created_at,lease_expires_at,finished_at,quality,accepted_epoch,artifact_sha256)"
                " VALUES (%s,'pool-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa','live',%s,%s,%s,%s,%s,%s,'P7-s1','m/one',%s,100000,%s,%s,%s,"
                " now(),now()+interval '1 hour',now(),CASE WHEN %s='failed' THEN '{}'::jsonb END,"
                " CASE WHEN %s='accepted' THEN 40 END,CASE WHEN %s='accepted' THEN %s END)",
                (
                    job_id,
                    registration,
                    HOTKEY,
                    openrouter,
                    deepline,
                    slot,
                    day,
                    "1" * 40,
                    1000 if status == "accepted" else 0,
                    status,
                    LEASE,
                    status,
                    status,
                    status,
                    "sha256:" + "a" * 64,
                ),
            )
            for request, provider, key in (
                ("generate-1", "openrouter", openrouter),
                ("tool-1", "deepline", deepline),
            ):
                cursor.execute(
                    "INSERT INTO public.collection_calls"
                    " (job_id,request_id,provider,key_id,request_hash,reserved_microusd)"
                    " VALUES (%s,%s,%s,%s,%s,20000)",
                    (job_id, request, provider, key, "a" * 64),
                )
                cursor.execute(
                    "INSERT INTO public.collection_call_receipts"
                    " (job_id,request_id,response_hash,cost_microusd,http_status,provider_id)"
                    " VALUES (%s,%s,%s,5000,200,%s)",
                    (job_id, request, "b" * 64, "provider-" + job_id + request),
                )
            return job_id

        accepted = job(today - timedelta(days=2), "accepted", 1)
        cursor.execute(
            "UPDATE public.collection_jobs SET artifact_sha256=%s WHERE job_id=%s",
            ("sha256:" + "a" * 64, accepted),
        )
        interrupted = job(today - timedelta(days=1), "failed", 2)
        cursor.execute(
            "INSERT INTO public.collection_interrupted_reimbursements"
            " (job_id,request_id,source_epoch,miner_hotkey,interruption_sha256,cause,"
            " cost_microusd,reward_microusd,reward_rate_bps)"
            " VALUES (%s,'generate-1',40,%s,%s,'CollectionRouteBackoff',10000,13000,13000),"
            "       (%s,'tool-1',40,%s,%s,'CollectionCallError',5000,6500,13000)",
            (
                interrupted,
                HOTKEY,
                "sha256:" + "b" * 64,
                interrupted,
                HOTKEY,
                "sha256:" + "b" * 64,
            ),
        )
        cursor.execute("SET session_replication_role=origin")
    return registration, accepted, interrupted


def test_private_and_public_read_models_use_the_130_rate_and_do_not_duplicate(database):
    _, _, interrupted = _seed(database)

    statement = _read(database, "SELECT public.collection_reward_statement_v1(%s)", (HOTKEY,))
    by_epoch = {row["epoch"]: row for row in statement}
    assert by_epoch[41]["quote_microusd"] == 20500
    assert by_epoch[41]["reimbursement_cost_microusd"] == 15000
    assert by_epoch[41]["reimbursement_target_microusd"] == 19500
    assert len([row for row in statement if row["epoch"] == 41]) == 1

    page = _read(database, "SELECT public.collection_public_miners_v1(NULL)")
    [public] = [row for row in page if row["hotkey"] == HOTKEY]
    assert public["epochs"] == {"41": 20500}
    assert public["funded_runs"] == 2

    # Once the adjustment is in a signed state, a later primary-key forfeit
    # must not erase that historical credit from either read model.
    psycopg2, dsn = database
    with psycopg2.connect(**dsn) as connection, connection.cursor() as cursor:
        state_hash = "sha256:" + "c" * 64
        state = {
            "schema_version": "leadpoet.arena.accepted_weight_state.v1",
            "network": "finney",
            "genesis_hash": "sha256:" + "d" * 64,
            "netuid": 71,
            "epoch": 41,
            "valid_from_block": 1,
            "valid_until_block": 360,
            "reward_basis": {
                "quotes_microusd": {HOTKEY: 20500},
                "valuation": {"emission_microusd": 100000},
            },
            "burn_hotkey": "5" + "B" * 47,
            "issued_at": "2026-12-04T00:00:00Z",
            "state_hash": state_hash,
            "signature": "test",
        }
        cursor.execute("SET session_replication_role=replica")
        cursor.execute(
            "INSERT INTO public.lab_arena_accepted_weight_states"
            " (network,netuid,epoch,state_hash,state_doc) VALUES ('finney',71,41,%s,%s)",
            (state_hash, Json(state)),
        )
        cursor.execute("SET session_replication_role=origin")
        cursor.execute(
            "INSERT INTO public.collection_forfeited_jobs(job_id,miner_hotkey,epoch,price_microusd)"
            " VALUES (%s,%s,41,19500)",
            (interrupted, HOTKEY),
        )

    statement_after = _read(database, "SELECT public.collection_reward_statement_v1(%s)", (HOTKEY,))
    assert statement_after[0]["quote_microusd"] == 20500
    assert statement_after[0]["reimbursement_cost_microusd"] == 15000
    assert statement_after[0]["state_hash"] == state_hash
    page_after = _read(database, "SELECT public.collection_public_miners_v1(NULL)")
    [public_after] = [row for row in page_after if row["hotkey"] == HOTKEY]
    assert public_after["epochs"] == {"41": 20500}
    quote_after = _read(database, "SELECT public.collection_reward_quotes_v1(%s)", (41,))
    assert quote_after["quotes_microusd"] == {HOTKEY: 20500}
