"""150% restoration changes future assignments, never recorded jobs or weights."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import pytest
from psycopg2.extras import Json

from lab_arena.collection_intake import terms, POOL_SCOPE
from lab_arena.collection_pool import POOL_TERMS_BY_RATE, POOL_TERMS_PUBLISHED_RATE_HASH, pool_target_microusd
from tests.lab_arena.collection_pool_reward_rate_pg_test import migrate, NEW_TERMS
from tests.lab_arena.collection_standing_pool_pg_test import db, pool, digest
from tests.lab_arena.collection_v3_governor_pg_test import A, capacity, claim, install_governor

ROOT = Path(__file__).resolve().parents[2] / 'scripts'
RESTORE = ROOT / '795-restore-standing-reward-rate.sql'
LOW_TERMS = POOL_TERMS_BY_RATE[13000][1]


def apply(p, file):
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
        cur.execute('SET ROLE rate_test_migrator')
        cur.execute(file.read_text())


@pytest.fixture
def lowered(pool):
    p = pool
    p.activate()
    original = p.register(1, 1, 1000)
    migrate(p)
    install_governor(p)
    signed150 = p.register(2, 1, 1000, alter={'terms_sha256': NEW_TERMS})
    apply(p, ROOT / '779-standing-signed-reward-rate.sql')
    signed130 = p.register(3, 1, 1000, alter={'terms_sha256': LOW_TERMS})
    assert capacity(p)
    return p, (original, signed150, signed130)


def rows(p, table):
    return p.sql('select coalesce(jsonb_agg(to_jsonb(r)),\'[]\'::jsonb) from public.' + table + ' r', owner=True)


def bill(p, job, token, *, epoch=201):
    assert p.reserve(job, token, 'gen', 200) == 'reserved'
    p.record(job, token, 'gen', 101, 'gen-' + job['job_id'])
    assert p.finish(job, token, passed=False, epoch=epoch)['status'] == 'accepted'


def test_restore_changes_only_new_assignments_and_current_terms(lowered):
    p, grants = lowered
    token = 'sha256:' + digest('restore-150')
    assigned = [claim(p, 'before-' + str(i), cost=1000, models=(A,), token=token) for i in range(3)]
    assert [j['registration_id'] for j in assigned] == [r[0] for r in grants]
    assert [j['reward_rate_bps'] for j in assigned] == [13000, 15000, 13000]
    bill(p, assigned[0], token)
    pending_quotes = p.rpc('reward_quotes', 202)
    historic_quotes = p.rpc('reward_quotes', 101)
    originals = {name: rows(p, name) for name in (
        'collection_jobs', 'collection_registrations', 'collection_calls', 'collection_call_receipts', 'lab_arena_accepted_weight_states')}
    apply(p, RESTORE)
    assert p.rpc('pool_reward_rate_bps') == 15000
    # The gateway now publishes one rate-independent agreement with the multiplier beside it.
    published = terms('live', POOL_SCOPE, reward_rate_bps=p.rpc('pool_reward_rate_bps'))
    assert (published['terms_sha256'], published['reward_multiplier']) == (POOL_TERMS_PUBLISHED_RATE_HASH, '1.50')
    for name, before in originals.items():
        assert rows(p, name) == before
    assert p.rpc('reward_quotes', 202) == pending_quotes
    assert p.rpc('reward_quotes', 101) == historic_quotes
    # Delayed finishes use the assignment's frozen rate, not the new default.
    for i, job in enumerate(assigned[1:], 1):
        assert claim(p, 'before-' + str(i), cost=1000, models=(A,), job=job['job_id'], token=token) == job
        bill(p, job, token)
    for job in assigned:
        stored = p.rpc('batch_jobs', job['batch_id'])[0]
        assert stored['price_microusd'] == pool_target_microusd(job, 101)
    # All three consent generations receive 150% on new work.
    future = [claim(p, 'after-' + str(i), cost=800, models=(A,), token=token) for i in range(3)]
    assert {j['registration_id'] for j in future} == {r[0] for r in grants}
    assert all(j['reward_rate_bps'] == 15000 for j in future)
    for job in future:
        bill(p, job, token)
        assert p.rpc('batch_jobs', job['batch_id'])[0]['price_microusd'] == 152
    assert p.rpc('register', *grants[2])['status'] == 'enrolled'  # old response replay
    new_low = p.enrollment(4, 1, 1000, alter={'terms_sha256': LOW_TERMS})
    assert p.rpc('register', *new_low)['error'] == 'collection_consent_invalid'
    p.register(5, 1, 1000, alter={'terms_sha256': NEW_TERMS})


def test_restore_is_idempotent_and_keeps_all_function_authority(lowered):
    p, _ = lowered
    signatures = ('public.collection_register_v1(uuid,text,text,text,jsonb,bigint,jsonb,jsonb)', 'public.collection_pool_reward_rate_bps_v1()')
    before = {s: p.sql("select to_jsonb(p)-'prosrc' from pg_proc p where oid=%s::regprocedure", (s,)) for s in signatures}
    apply(p, RESTORE)
    definitions = {s: p.sql('select pg_get_functiondef(%s::regprocedure)', (s,)) for s in signatures}
    apply(p, RESTORE)
    for s in signatures:
        assert p.sql("select to_jsonb(p)-'prosrc' from pg_proc p where oid=%s::regprocedure", (s,)) == before[s]
        assert p.sql('select pg_get_functiondef(%s::regprocedure)', (s,)) == definitions[s]
    for role in ('anon', 'authenticated', 'service_role'):
        assert not p.sql("select has_function_privilege(%s,'public.collection_pool_reward_rate_bps_v1()','EXECUTE')", (role,))


def test_new_governor_reserves_full_150_percent_without_exceeding_epoch(lowered):
    p, grants = lowered
    for r in grants[:2]:
        p.rpc('revoke', r[0], r[1], 'live')
    apply(p, RESTORE)
    assert capacity(p, epoch=202, amount=1500)
    # The existing governor admits only 90% of emission (1350 / 1.5 = 900).
    assert claim(p, 'too-large', epoch=202, cost=1000, models=(A,)) is None
    j = claim(p, 'fits', epoch=202, cost=900, models=(A,))
    assert j['reward_rate_bps'] == 15000 and j['registration_id'] == grants[2][0]
    assert p.rpc('epoch_liability', 202) == 1350


def test_restore_waits_for_claim_transaction_before_changing_default(lowered):
    p, _ = lowered
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as cur:
        cur.execute("select pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0))")
        with ThreadPoolExecutor(1) as workers:
            pending = workers.submit(apply, p, RESTORE)
            time.sleep(.1)
            assert not pending.done()
            assert p.rpc('pool_reward_rate_bps') == 13000
            conn.commit()
            pending.result(timeout=10)
    assert p.rpc('pool_reward_rate_bps') == 15000
