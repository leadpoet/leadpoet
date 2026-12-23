"""INC-1358: the public miners roster counts accepted jobs without reading each one's calls."""

from contextlib import closing

import psycopg2
from psycopg2.extras import Json
import pytest

from tests.lab_arena.collection_costly_outcome_admission_pg_test import draw
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_public_miners_newest_funded934_pg_test import SCRIPTS, body_of, pages, receipt_probes
from tests.lab_arena.collection_settled_usage_credit_pg_test import settled  # noqa: F401
from tests.lab_arena.collection_single_cap_claim_pg_test import current, db, pool  # noqa: F401
from tests.lab_arena.collection_v3_governor_pg_test import digest

LIVE, REF = "collection_public_miners_v1", "collection_public_miners_934_ref"
MIGRATION = next(SCRIPTS.glob("1030-*.sql"))


def reference_934(p):
    """Install the 934 reader under another name so both bodies read the same rows."""
    text = next(SCRIPTS.glob("934-*.sql")).read_text()
    create = text[text.index("CREATE OR REPLACE FUNCTION"):text.index("$public934$;") + len("$public934$;")]
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as c:
        conn.autocommit = True
        # Fixture superuser: only the reference copy is created outside a migration.
        c.execute(create.replace(f"public.{LIVE}(", f"public.{REF}("))
        c.execute(f"alter function public.{REF}(text) owner to lab_arena_owner")


def add_calls(p, job, label, count, *, cost=1, offset="0"):
    """Add settled calls on the job's own model key, starting at now() plus the offset."""
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as c:
        c.execute("set role lab_arena_owner")
        c.execute("""insert into collection_calls(job_id,request_id,provider,key_id,request_hash,reserved_microusd,created_at)
                     select %s,%s||i,'openrouter',%s,%s,1,now()+%s::interval+i*interval '1 ms'
                     from generate_series(1,%s)i""",
                  (job["job_id"], label, job["openrouter_key_id"], digest(label + "request"), offset, count))
        c.execute("""insert into collection_call_receipts(job_id,request_id,response_hash,http_status,cost_microusd)
                     select %s,%s||i,%s,200,%s from generate_series(1,%s)i""",
                  (job["job_id"], label, digest(label + "response"), cost, count))
        conn.commit()


def accept(p, job, token):
    p.finish(job, token, passed=False)
    assert p.sql("select status='accepted' and price_microusd>0 from collection_jobs where job_id=%s",
                 (job["job_id"],), owner=True)


def newest(p, job):
    return p.sql("""select to_jsonb(max(c.created_at)) from collection_calls c
                    join collection_call_receipts r using(job_id,request_id)
                    where c.job_id=%s and r.cost_microusd>0""", (job["job_id"],), owner=True)


def shown(p, job):
    return next(row for row in p.sql(f"select public.{LIVE}(null)", owner=True)
                if row["hotkey"] == job["miner_hotkey"])


def same(p):
    """The live reader and 934 agree on every page."""
    result = pages(p, LIVE)
    assert result == pages(p, REF)
    return result


def test_accepted_jobs_are_counted_directly_with_the_934_output(settled):
    p, _ = settled
    for n in (867, 914, 918):
        install(p, n)
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as c:
        conn.autocommit = True  # 933 builds its index concurrently.
        c.execute("set role rate_test_migrator")
        c.execute(next(SCRIPTS.glob("933-*.sql")).read_text())
    with pytest.raises(psycopg2.errors.RaiseException, match="verified 934 public miners reader"):
        install(p, 1030)  # 918 is still live.
    install(p, 934)
    reference_934(p)

    # A long accepted job whose newest call cost nothing.
    paid, token = draw(p, "accepted-long")
    assert p.reserve(paid, token, "generate-1", 10) == "reserved"
    p.record(paid, token, "generate-1", 4, "gen-paid", status=200)
    accept(p, paid, token)
    # Bulk rows go in after acceptance, which checks every receipt's provider proof.
    add_calls(p, paid, "history-", 300, offset="-1 hour")
    add_calls(p, paid, "free-", 1, cost=0, offset="1 minute")
    # A failed job with funded calls, a job that never settled, and a running funded job.
    job, token = draw(p, "failed-funded")
    for request in ("generate-1", "generate-2"):
        assert p.reserve(job, token, request, 10) == "reserved"
    p.record(job, token, "generate-1", 3, "gen-failed", status=200)
    p.record(job, token, "generate-2", None, "gen-failed-late", status=200)
    p.rpc("finish", job["job_id"], token, "failed", Json({}), None, 201)
    job, token = draw(p, "never-funded")
    assert p.reserve(job, token, "generate-1", 10) == "reserved"
    p.record(job, token, "generate-1", None, "gen-never", status=200)
    running, token = draw(p, "running-funded")
    assert p.reserve(running, token, "generate-1", 10) == "reserved"
    p.record(running, token, "generate-1", 2, "gen-running", status=200)
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as c:
        conn.autocommit = True
        c.execute("analyze collection_calls")
        c.execute("analyze collection_call_receipts")

    before = pages(p, LIVE)
    assert shown(p, paid)["funded_runs"]
    # Either index missing: refuse, and leave 934 in place.
    for index in ("collection_calls_job_time", "collection_calls_key_time"):
        with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as c:
            c.execute(f"drop index public.{index}")
            with pytest.raises(psycopg2.errors.RaiseException, match="722 and 933 calls indexes"):
                c.execute(MIGRATION.read_text())
            conn.rollback()
    assert body_of(p, LIVE) == body_of(p, REF)

    install(p, 1030)
    body = body_of(p, LIVE)
    install(p, 1030)  # A second apply is a no-op.
    assert body_of(p, LIVE) == body != body_of(p, REF)
    assert same(p) == before

    # The newest funded call belongs to an accepted job, then to an unfinished one on the same key.
    last, token = draw(p, "accepted-last")
    assert p.reserve(last, token, "generate-1", 10) == "reserved"
    p.record(last, token, "generate-1", 5, "gen-last", status=200)
    accept(p, last, token)
    add_calls(p, last, "late-", 1, offset="2 minutes")
    same(p)
    assert shown(p, last)["last_funded_at"] == newest(p, last)
    for n in range(8):
        other, token = draw(p, f"same-key-{n}")
        if other and other["openrouter_key_id"] == last["openrouter_key_id"]:
            break
    else:
        pytest.fail("no second job on the same key")
    add_calls(p, other, "later-", 1, offset="3 minutes")
    same(p)
    assert shown(p, last)["last_funded_at"] == newest(p, other) != newest(p, last)

    # Existing permissions are unchanged.
    assert p.sql(f"select has_function_privilege('lab_arena_service','public.{LIVE}(text)','execute')", owner=True)
    assert not p.sql(f"select has_function_privilege('anon','public.{LIVE}(text)','execute')", owner=True)
    assert p.sql(f"select pg_get_userbyid(proowner) from pg_proc where oid='public.{LIVE}(text)'::regprocedure",
                 owner=True) == "lab_arena_owner"


def test_accepted_jobs_do_not_cost_one_lookup_each(settled):
    p, _ = settled
    for n in (867, 914, 918):
        install(p, n)
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as c:
        conn.autocommit = True
        c.execute("set role rate_test_migrator")
        c.execute(next(SCRIPTS.glob("933-*.sql")).read_text())
    install(p, 934)
    reference_934(p)
    keys = set()
    for n in range(6):
        job, token = draw(p, f"accepted-{n}")
        assert p.reserve(job, token, "generate-1", 10) == "reserved"
        p.record(job, token, "generate-1", 2, f"gen-{n}", status=200)
        accept(p, job, token)
        # 934 reads past each job's free calls; the new walk starts at its key's newest funded call.
        add_calls(p, job, "free-", 500, cost=0, offset=f"{n + 1} minutes")
        if job["openrouter_key_id"] not in keys:
            keys.add(job["openrouter_key_id"])
            add_calls(p, job, "paid-", 1, offset="1 hour")
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as c:
        conn.autocommit = True
        c.execute("analyze collection_calls")
        c.execute("analyze collection_call_receipts")
    install(p, 1030)
    same(p)
    old, _ = receipt_probes(p, body_of(p, REF))
    new, _ = receipt_probes(p, body_of(p, LIVE))
    assert old > 500 * (6 - len(keys)) and new < 100, (old, new, len(keys))
