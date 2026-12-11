"""Finalized capacity hints are advisory. Updating or spending capacity still serializes."""
from pathlib import Path
import time

import pytest
from psycopg2.extras import Json

from tests.lab_arena.collection_v3_governor_pg_test import capacity, claim, db, digest, gov, pool


MIGRATION = Path(__file__).resolve().parents[2] / "scripts/806-read-standing-epoch-capacity-without-claim-lock.sql"
FUNCTION = "public.collection_epoch_capacity_v1(bigint,bigint,text,jsonb)"
READ = "SELECT public.collection_epoch_capacity_v1(%s,%s,%s,%s)"
CLAIM_LOCK = "SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0))"


def args(epoch, *, value=False):
    block = epoch * 360
    block_hash = "0x" + digest(str(block))
    valuation = None
    if value:
        now = int(time.time())
        valuation = Json(dict(block=block, block_hash=block_hash, miner_alpha_rao=10**9,
                              tao_rao_per_alpha=10**9, tao_price_microusd=1000000,
                              emission_microusd=1000000, observed_at=now, price_updated_at=now))
    return epoch, block, block_hash, valuation


def migrate(p):
    with p.driver.connect(**p.dsn) as conn, conn.cursor() as c:
        c.execute("set role rate_test_migrator")
        attrs = "select to_jsonb(p)-'prosrc' from pg_proc p where oid=%s::regprocedure"
        c.execute(attrs, (FUNCTION,))
        before = c.fetchone()[0]
        for _ in range(2):
            c.execute(MIGRATION.read_text())
            c.execute(attrs, (FUNCTION,))
            assert c.fetchone()[0] == before
        c.execute("""select has_function_privilege('lab_arena_service',%s,'EXECUTE'),
                     has_function_privilege('anon',%s,'EXECUTE'),
                     has_function_privilege('authenticated',%s,'EXECUTE')""", (FUNCTION,) * 3)
        assert c.fetchone() == (True, False, False)


def test_only_cached_epoch_probe_can_pass_an_occupied_claim_lock(gov):
    p = gov
    migrate(p)
    assert capacity(p)
    original = p.sql("select to_jsonb(c) from public.collection_epoch_capacity c where epoch=201", owner=True)
    with p.driver.connect(**p.dsn) as holder, holder.cursor() as h, p.driver.connect(**p.dsn) as other:
        h.execute(CLAIM_LOCK)
        with other.cursor() as c:
            c.execute("set local role lab_arena_service")
            c.execute("set local lock_timeout='200ms'")
            c.execute(READ, args(201))
            assert c.fetchone() == (True,)
            c.execute(READ, args(202))
            assert c.fetchone() == (False,)
            with pytest.raises(p.driver.errors.LockNotAvailable):
                c.execute(READ, args(202, value=True))
    assert p.sql("select to_jsonb(c) from public.collection_epoch_capacity c where epoch=201", owner=True) == original
    p.sql("update public.collection_epoch_capacity set validated_at=now()-interval '6 minutes'", owner=True)
    assert not capacity(p, read=True)
    with pytest.raises(p.driver.Error, match="anchor mismatch"):
        p.rpc("epoch_capacity", 201, 201 * 360, "0x" + "a" * 64, None)


def test_reader_sees_committed_epoch_and_stale_hint_cannot_pay(gov):
    p = gov
    migrate(p)
    assert capacity(p)
    with p.driver.connect(**p.dsn) as writer, writer.cursor() as w, p.driver.connect(**p.dsn) as reader, reader.cursor() as r:
        w.execute("set local role lab_arena_service")
        w.execute(READ, args(202, value=True))
        assert w.fetchone() == (True,)
        r.execute("set local role lab_arena_service")
        r.execute("set local lock_timeout='200ms'")
        r.execute(READ, args(201))
        assert r.fetchone() == (True,)
        r.execute(READ, args(202))
        assert r.fetchone() == (False,)
        writer.commit()
        r.execute(READ, args(202))
        assert r.fetchone() == (True,)
        with pytest.raises(p.driver.Error, match="anchor mismatch"):
            r.execute(READ, args(201))
    assert claim(p, "old-read-before-promotion", epoch=201) is None
    assert claim(p, "new-authorized-epoch", epoch=202) is not None


def test_repricing_reads_only_original_chain_values_for_the_exact_finalized_anchor(gov):
    p = gov
    migrate(p)
    sql = (MIGRATION.parent / "930-read-finalized-funding-boundary-values.sql").read_text()
    name = "public.collection_epoch_chain_values_v1(bigint,bigint,text)"
    with p.driver.connect(**p.dsn) as con, con.cursor() as c:
        c.execute("set role rate_test_migrator")
        c.execute(sql)
        c.execute(sql)
        c.execute("""select has_function_privilege('lab_arena_service',%s,'EXECUTE'),
                         has_function_privilege('anon',%s,'EXECUTE'),
                         has_function_privilege('authenticated',%s,'EXECUTE'),
                         has_function_privilege('service_role',%s,'EXECUTE')""", (name,) * 4)
        assert c.fetchone() == (True, False, False, False)
    epoch, block, anchor, _ = args(201)
    assert p.rpc("epoch_chain_values", epoch, block, anchor) is None
    assert capacity(p, epoch=epoch)
    original = p.sql("select to_jsonb(c) from public.collection_epoch_capacity c where epoch=201", owner=True)
    assert p.rpc("epoch_chain_values", epoch, block, anchor) == {
        "miner_alpha_rao": 10**9, "tao_rao_per_alpha": 10**9}
    for stale in ((epoch+1, block, anchor), (epoch, block+1, anchor), (epoch, block, '0x'+'0'*64)):
        assert p.rpc("epoch_chain_values", *stale) is None
    assert p.sql("select to_jsonb(c) from public.collection_epoch_capacity c where epoch=201", owner=True) == original
    # Repricing does not raise the standing limit. A lower fresh price still lowers it.
    assert capacity(p, epoch=epoch, amount=200_000_000)
    assert p.sql("select target_limit_microusd from public.collection_epoch_capacity where epoch=201", owner=True) == 90_000_000
    assert capacity(p, epoch=epoch, amount=50_000_000)
    assert p.sql("select target_limit_microusd from public.collection_epoch_capacity where epoch=201", owner=True) == 45_000_000
