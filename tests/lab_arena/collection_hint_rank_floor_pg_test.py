"""Prove the advisory's fast zero bound, and preserve original fallback for ambiguous funding."""
from contextlib import closing
from psycopg2.extras import Json
import pytest
from tests.lab_arena.collection_bounded_invoice_reads_pg_test import install_index
from tests.lab_arena.collection_costly_outcome_admission_pg_test import setup_grant
from tests.lab_arena.collection_ordered_fallback_pg_test import install, select
from tests.lab_arena.collection_provider_credit_pg_test import proof, register
from tests.lab_arena.collection_single_cap_claim_pg_test import current, db, first_paid, pool
from tests.lab_arena.collection_standing_pool_pg_test import digest


@pytest.fixture
def choice(current):
    p=current
    install(p,775)
    p.original_grant=setup_grant(p)
    install(p,824)
    install_index(p)
    for version in (829,831,834,835,836,837,839,853):
        install(p,version)
    install(p,856)
    install(p,857)
    install(p,857)
    return p


def read(p):
    return p.sql("select collection_hint_lower_ranks_closed_v1()",owner=True)


def hint_reads(p):
    with closing(p.driver.connect(**p.dsn)) as conn, conn, conn.cursor() as c:
        c.execute("set local track_functions='all'")
        c.execute("set local role lab_arena_service")
        c.execute("select public.collection_selected_packs_v1()")
        result = c.fetchone()[0]
        c.execute("select coalesce(pg_stat_get_xact_function_calls('public.collection_phase_grant_map_v1(text)'::regprocedure),0)")
        return result, c.fetchone()[0]


def enter_study(p):
    first_paid(p)
    select(p,'student',1,0,100)
    select(p,'second',0,1,10)


def test_closed_proof_and_small_normal_grant_fallback(choice):
    p=choice
    enter_study(p)
    assert read(p) is True
    assert p.sql('select collection_phase_grant_map_v1(null)',owner=True)['1']['maximum']==0
    assert hint_reads(p)==(['pool-'+digest('student')], 0)
    reg=register(p,2,1,50,proof('other-wallet',50))
    assert read(p) is False
    assert hint_reads(p)[1] == 1
    assert p.sql('select collection_phase_grant_map_v1(null)',owner=True)['1']['maximum']==50
    assert 'pool-'+digest('second') in p.rpc('routable_packs',Json({}))
    p.sql("update collection_registrations set revoked_at=clock_timestamp() where registration_id=%s",(reg[0],),owner=True)
    assert read(p) is True
    assert p.sql('select collection_phase_grant_map_v1(null)',owner=True)['1']['maximum']==0


def test_unseen_front_and_stale_provider_read_use_established_funding_map(choice):
    p=choice
    select(p,'new-pack',0,0,100)
    select(p,'second',0,1,10)
    assert read(p) is False
    assert p.sql('select collection_phase_grant_map_v1(null)',owner=True)['1']['maximum']==0
    first_paid(p,'new-pack')
    select(p,'new-pack',1,0,100)
    assert read(p) is True
    p.sql("update collection_provider_credit set observed_at=now()-interval '16 minutes'",owner=True)
    assert read(p) is False
    assert p.sql('select collection_phase_grant_map_v1(null)',owner=True)['1']['maximum']==0


def test_future_spare_policy_falls_back_without_changing_native_rules(choice):
    p=choice
    enter_study(p)
    assert read(p) is True
    with closing(p.driver.connect(**p.dsn))as conn,conn,conn.cursor()as c:
        c.execute("select pg_get_functiondef('collection_spare_grants_v1(bigint)'::regprocedure)")
        definition=c.fetchone()[0]
        c.execute(definition.replace("WITH fresh_rooms","/* revised contract */ WITH fresh_rooms",1))
    assert read(p) is False
    assert p.rpc('selected_packs')==['pool-'+digest('student')]
