"""INC-1307: the public miners roster reads each job's newest funded call, not every call."""

from contextlib import closing
from pathlib import Path

import psycopg2
import pytest

from tests.lab_arena.collection_costly_outcome_admission_pg_test import draw
from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.collection_settled_usage_credit_pg_test import settled  # noqa: F401
from tests.lab_arena.collection_single_cap_claim_pg_test import current, db, pool  # noqa: F401
from tests.lab_arena.collection_v3_governor_pg_test import digest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
INDEX_DEF = "CREATE INDEX collection_calls_job_time ON public.collection_calls USING btree (job_id, created_at DESC)"


def reference_918(p):
    """Install the 918 reader under another name so both bodies read the same rows."""
    text = (SCRIPTS / "918-public-provider-funding-payees.sql").read_text()
    create = text[text.index("CREATE OR REPLACE FUNCTION"):text.index("$public918$;") + len("$public918$;")]
    ref = "public.collection_public_miners_918_ref("
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as c:
        conn.autocommit = True
        # Fixture superuser: only the reference copy is created outside a migration.
        c.execute(create.replace("public.collection_public_miners_v1(", ref))
        c.execute("alter function " + ref + "text) owner to lab_arena_owner")


def pages(p, fn):
    first = p.sql(f"select public.{fn}(null)", owner=True)
    return [first] + [p.sql(f"select public.{fn}(%s)", (row["hotkey"],), owner=True) for row in first]


def receipt_probes(p, body):
    """Explain a reader body and return (receipt rows read, calls index names) of its funded subquery."""
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as c:
        c.execute("set role lab_arena_owner")
        c.execute("set search_path=pg_catalog")
        c.execute("explain (analyze, format json, timing off) " + body.replace("p_after", "null::text"))
        plan = c.fetchone()[0][0]["Plan"]
        conn.rollback()

    def nodes(node):
        yield node
        for child in node.get("Plans", []):
            yield from nodes(child)

    # Receipt rows read, whichever join the planner picks on this small fixture.
    probes = sum(n["Actual Rows"] * n["Actual Loops"] + n.get("Rows Removed by Filter", 0)
                 for n in nodes(plan) if n.get("Relation Name") == "collection_call_receipts")
    calls = {(n["Node Type"], n.get("Relation Name"), n.get("Index Name")) for n in nodes(plan)
             if "collection_calls" in (n.get("Relation Name"), str(n.get("Index Name"))[:16])}
    return probes, calls


def body_of(p, fn):
    return p.sql("select prosrc from pg_proc where oid=%s::regprocedure", (f"public.{fn}(text)",), owner=True)


def test_newest_funded_call_keeps_the_918_roster_and_stops_probing_every_call(settled):
    p, _ = settled
    for n in (867, 914, 918):
        install(p, n)
    reference_918(p)

    # Newest call unfunded (cost 0): funded_at is the newer of the two funded calls.
    job, token = draw(p, "newest-unfunded")
    for request in ("generate-1", "generate-2", "generate-3"):
        assert p.reserve(job, token, request, 10) == "reserved"
    p.record(job, token, "generate-1", 4, "gen-one", status=200)
    p.record(job, token, "generate-2", 3, "gen-two", status=200)
    p.record(job, token, "generate-3", 0, "gen-zero", status=200)
    # Newest call has no receipt yet; an unsettled (null cost) receipt is not funded.
    job, token = draw(p, "newest-open")
    for request in ("generate-1", "generate-2", "generate-3"):
        assert p.reserve(job, token, request, 10) == "reserved"
    p.record(job, token, "generate-1", 2, "gen-open-one", status=200)
    p.record(job, token, "generate-2", None, "gen-open-late", status=200)
    # Only unfunded calls: the job is listed but not counted as funded.
    job, token = draw(p, "never-funded")
    assert p.reserve(job, token, "generate-1", 10) == "reserved"
    p.record(job, token, "generate-1", None, "gen-never", status=200)
    # A long job: many older funded calls under a newer unfunded one.
    bulk, token = draw(p, "long-history")
    assert p.reserve(bulk, token, "generate-late", 10) == "reserved"
    p.record(bulk, token, "generate-late", 0, "gen-late-zero", status=200)
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as c:
        conn.autocommit = True
        c.execute("set role lab_arena_owner")
        c.execute("""insert into collection_calls(job_id,request_id,provider,key_id,request_hash,reserved_microusd,created_at)
                     select %s,'history-'||i,'openrouter',%s,%s,1,now()-interval '1 hour'+i*interval '1 ms'
                     from generate_series(1,12000)i""",
                  (bulk["job_id"], bulk["openrouter_key_id"], digest("history-request")))
        c.execute("""insert into collection_call_receipts(job_id,request_id,response_hash,http_status,cost_microusd)
                     select %s,'history-'||i,%s,200,1 from generate_series(1,12000)i""",
                  (bulk["job_id"], digest("history-response")))
        # Newest of all: a funded call under another key does not fund this job.
        c.execute("select key_id from collection_keys where key_id<>%s limit 1", (bulk["openrouter_key_id"],))
        (other,) = c.fetchone()
        c.execute("""insert into collection_calls(job_id,request_id,provider,key_id,request_hash,reserved_microusd,created_at)
                     values(%s,'other-key','openrouter',%s,%s,1,now()+interval '1 minute')""",
                  (bulk["job_id"], other, digest("other-key-request")))
        c.execute("""insert into collection_call_receipts(job_id,request_id,response_hash,http_status,cost_microusd)
                     values(%s,'other-key',%s,200,5)""", (bulk["job_id"], digest("other-key-response")))
        c.execute("analyze collection_calls")
        c.execute("analyze collection_call_receipts")

    before = pages(p, "collection_public_miners_v1")
    assert before == pages(p, "collection_public_miners_918_ref")
    listed = [row for row in before[0] if row["funded_runs"]]
    assert listed and all(row["last_funded_at"] for row in listed)
    old_probes, _ = receipt_probes(p, body_of(p, "collection_public_miners_918_ref"))
    # 934 refuses to replace the reader before 933's index exists.
    with pytest.raises(psycopg2.errors.RaiseException, match="933 calls index"):
        install(p, 934)

    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as c:
        conn.autocommit = True  # The helper sends 933 as one autocommit statement.
        c.execute("set role rate_test_migrator")
        for _ in range(2):  # A second apply is a no-op.
            c.execute((SCRIPTS / "933-index-collection-calls-job-time.sql").read_text())
    install(p, 934)
    install(p, 934)  # A second apply is a no-op.
    assert p.sql("select pg_get_indexdef('public.collection_calls_job_time'::regclass)", owner=True) == INDEX_DEF
    assert p.sql("select indisvalid from pg_index where indexrelid='public.collection_calls_job_time'::regclass",
                 owner=True)

    # Identical output on every page, against the 918 body reading the same rows.
    assert pages(p, "collection_public_miners_v1") == before == pages(p, "collection_public_miners_918_ref")
    # 918 read a receipt for every qualifying call; 934 stops at each job's newest funded call.
    new_probes, calls = receipt_probes(p, body_of(p, "collection_public_miners_v1"))
    assert old_probes > 12000 and new_probes < old_probes / 100, (old_probes, new_probes)
    # The funded subquery walks 933's index; the separate tool-payer read is unchanged.
    assert ("Index Scan", "collection_calls", "collection_calls_job_time") in calls, calls

    # Existing permissions are unchanged.
    assert p.sql("select has_function_privilege('lab_arena_service','public.collection_public_miners_v1(text)','execute')",
                 owner=True)
    assert p.sql("select pg_get_userbyid(proowner) from pg_proc where oid='public.collection_public_miners_v1(text)'::regprocedure",
                 owner=True) == "lab_arena_owner"
