"""Compare observed alternate-route hints with original native model-only claims."""
from psycopg2.extras import Json
from tests.lab_arena.collection_ordered_fallback_pg_test import install, ordered, select
from tests.lab_arena.collection_parked_flash_pg_test import prepare
from tests.lab_arena.collection_provider_credit_pg_test import funded, proof, register
from tests.lab_arena.collection_v3_governor_pg_test import A, B, ROUTES, claim, db, digest, gov, pool

ALTERNATE = 'other/fp8'


def test_ambiguous_reference_waits_for_its_own_route_and_keeps_new_packs(ordered):
    p = ordered
    prepare(p)
    for n in (792, 810, 856, 856):
        install(p, n)
    assert p.rpc('routable_packs', Json({})) is None
    assert not p.sql("select has_function_privilege('lab_arena_service','public.collection_hint_slots_v1()','EXECUTE')", owner=True)
    for b in ('held', 'healthy', 'new'):
        for i in (0, 1):
            select(p, b, i, 0, 100)
    # The governance history learns the route from a real original claim.
    t1 = 'sha256:' + digest('primary-lease')
    t2 = 'sha256:' + digest('other-lease')
    first = claim(p, 'held', models=(A, A), routes={A: ROUTES[A]}, expected=A, token=t1)
    other = claim(p, 'healthy', models=(A, A), routes={A: ALTERNATE}, expected=A, token=t2)
    assert first['job_id'] != other['job_id']
    assert p.rpc('finish', other['job_id'], t2, 'failed', Json({}), None, 201)
    p.rpc('route_backoff', A, ROUTES[A], 60)
    expected = {'pool-' + digest('healthy'), 'pool-' + digest('new')}
    selected = p.rpc('selected_packs')
    assert set(p.rpc('routable_packs', Json({}))) == expected
    assert set(p.rpc('routable_packs', Json({A:ROUTES[A]}))) == expected
    assert claim(p,'held',models=(A,A),routes={A:ROUTES[A]},expected=None) is None
    assert claim(p,'healthy',models=(A,A),routes={A:ALTERNATE},expected=None)=={'model':A}
    p.sql("update collection_route_backoff set unavailable_until=now()-interval '1 second' where model=%s",(A,),owner=True)
    assert set(p.rpc('routable_packs',Json({}))) == expected  # existing running job, no post-hold success
    assert claim(p,'held',models=(A,A),routes={A:ROUTES[A]},expected=None) is None
    p.rpc('finish',first['job_id'],t1,'failed',Json({}),None,201)
    assert p.rpc('routable_packs',Json({})) == selected
    assert claim(p,'held',models=(A,A),routes={A:ROUTES[A]},expected=None)=={'model':A}


def test_healthy_lower_rank_does_not_rescue_unfundable_pack(ordered):
    p = ordered
    prepare(p)
    for n in (792, 810, 856):
        install(p,n)
    for i,rank in enumerate((0,0,1)):
        select(p,'mixed',i,rank,100)
    token='sha256:'+digest('paid')
    job=claim(p,'mixed',models=(A,A,B),expected=A,token=token)
    p.rpc('finish',job['job_id'],token,'failed',Json({}),None,201)
    p.rpc('route_backoff',A,ROUTES[A],60)
    assert p.rpc('routable_packs',Json({B:ROUTES[B]}))==[]
    p.sql("update collection_selected_slots set work_rank=0 where slot=2",owner=True)
    assert p.rpc('routable_packs',Json({B:ROUTES[B]}))==['pool-'+digest('mixed')]
    assert claim(p,'mixed',models=(A,A,B),expected=None)=={'model':B}


def test_ordinary_route_reopens_at_success_parity_and_on_window_expiry(ordered):
    p = ordered
    prepare(p)
    for n in (792, 810, 856):
        install(p, n)
    routes = {B:ROUTES[B]}
    batch = 'recovery-parity'
    for i in range(5):
        select(p,batch,i,0,100)
    boxes = (B,)*5
    token='sha256:'+digest('canary')
    assert claim(p,batch,models=boxes,expected=None)=={'model':B}
    p.rpc('route_backoff',B,ROUTES[B],60)
    p.sql("update collection_route_backoff set unavailable_until=now()-interval '1 second'",owner=True)
    # No caller remains active. Both the hint and native claim admit the first original.
    assert p.rpc('routable_packs',Json(routes))==['pool-'+digest(batch)]
    job=claim(p,batch,models=boxes,expected=B,token=token)
    assert p.rpc('routable_packs',Json(routes))==[]
    assert claim(p,batch,models=boxes,expected=None) is None
    assert p.reserve(job,token,'paid-canary',10)=='reserved'
    p.record(job,token,'paid-canary',3,'gen-paid-canary',status=200)
    p.finish(job,token,passed=False)
    second=claim(p,batch,models=boxes,expected=B,token=token)
    assert second['job_id']!=job['job_id']
    # A verified, payable task failure counts as a healthy provider outcome.
    assert p.rpc('routable_packs',Json(routes))==['pool-'+digest(batch)]
    assert claim(p,batch,models=boxes,expected=None)=={'model':B}
    third=claim(p,batch,models=boxes,expected=B,token=token)
    assert third['job_id']!=second['job_id'] and p.rpc('routable_packs',Json(routes))==[]
    p.sql("update collection_route_backoff set unavailable_until=now()-interval '16 minutes'",owner=True)
    assert p.rpc('routable_packs',Json(routes))==['pool-'+digest(batch)]
    assert claim(p,batch,models=boxes,expected=None)=={'model':B}


def test_advisory_cannot_hide_a_pack_with_conflicting_original_routes(ordered):
    p = ordered
    prepare(p)
    for n in (792, 810, 856):
        install(p,n)
    for i in range(3):
        select(p,'mixed-history',i,0,100)
    token='sha256:'+digest('barrier')
    for _ in range(2):
        j=claim(p,'mixed-history',models=(A,)*3,expected=A,token=token)
        p.rpc('finish',j['job_id'],token,'failed',Json({}),None,201)
    # An operator import or damaged historical record must only make the hint conservative.
    p.sql("update collection_governed_jobs set route=%s where job_id=%s",(ALTERNATE,j['job_id']),owner=True)
    p.rpc('route_backoff',A,ROUTES[A],60)
    assert p.rpc('routable_packs',Json({}))==['pool-'+digest('mixed-history')]
