"""Disabled-only native registration for the held 32-slot Sales recovery."""

from contextlib import closing
from hashlib import sha256
import re
from pathlib import Path
from uuid import uuid4

import pytest
from psycopg2.extras import Json

from tests.lab_arena.collection_ordered_fallback_pg_test import install
from tests.lab_arena.ranked_evaluation_vault_postgres_test import current, db, pool, ranked_pool  # noqa: F401


SQL = Path(__file__).resolve().parents[2] / "scripts/1105-sales-1000-recovery32-disabled-registration.sql"


def _plan_rows(sql):
    body = sql.split("INSERT INTO pg_temp.sales_recovery32_expected VALUES\n", 1)[1].split(";", 1)[0]
    pattern = re.compile(
        r"^  \('([^']*)', (\d+), '([^']*)', '([^']*)', '([^']*)', (true|false), "
        r"'([^']*)', (\d+), '([^']*)', '([^']*)', '([^']*)', '([^']*)', '([^']*)', "
        r"(\d+), (\d+), ARRAY\[([0-9,]+)\]::bigint\[\]\),?$"
    )
    rows = []
    for line in body.splitlines():
        match = pattern.fullmatch(line)
        assert match, "recovery registration row shape differs"
        v = match.groups()
        rows.append({
            "batch": v[0], "slot": int(v[1]), "scenario": v[2], "model": v[3], "route": v[4],
            "opening": v[5] == "true", "parent_batch": v[6], "parent_slot": int(v[7]),
            "recovery_assignment": v[8], "parent_assignment": v[9], "source_digest": v[10],
            "job_commit": v[11], "request_commit": v[12], "first_turn": int(v[13]),
            "depth": int(v[14]), "caps": [int(x) for x in v[15].split(",")],
        })
    assert len(rows) == 32
    return rows


def _test_row_commit(rows):
    lines = []
    for r in sorted(rows, key=lambda x: (x["batch"], x["slot"])):
        lines.append("|".join([
            r["batch"], str(r["slot"]), r["recovery_assignment"], r["parent_batch"],
            str(r["parent_slot"]), r["parent_assignment"], r["source_digest"], r["job_commit"],
            r["request_commit"], str(r["first_turn"]), str(r["depth"]),
            ",".join(map(str, r["caps"])), r["model"], r["route"], r["scenario"],
            "1" if r["opening"] else "0",
        ]))
    return sha256("\n".join(lines).encode()).hexdigest()


def _seed_synthetic_failed_parents(p, rows):
    template = p.sql("SELECT to_jsonb(j) FROM public.collection_jobs j LIMIT 1", owner=True)
    assert template
    grouped = {}
    for row in rows:
        grouped.setdefault(row["parent_batch"], []).append(row)
    parents = []
    for batch, members in grouped.items():
        routes = {r["model"]: r["route"] for r in members}
        count = max(r["parent_slot"] for r in members) + 1
        by_slot = {r["parent_slot"]: r for r in members}
        fallback_model = members[0]["model"]
        model_slots = [by_slot[i]["model"] if i in by_slot else fallback_model for i in range(count)]
        # The production synthetic-scope CHECK permits P1-sN scenario names.
        # Keep parent fixture jobs within that real constraint instead of
        # weakening the table for test seeding.
        scenario_slots = [f"P1-s{i + 1}" for i in range(count)]
        p.sql(
            """INSERT INTO public.collection_evaluation_rosters
                 (batch_id,namespace,purpose,route_map,slot_caps,canary_slots,max_unique_requests)
               VALUES (%s,'evaluation','evaluation_chat_v1',%s,%s,ARRAY[0,1],64)""",
            (batch, Json(routes), Json({model: 100000 for model in routes})), owner=True,
        )
        p.sql(
            """INSERT INTO public.collection_batches
                 (batch_id,mode,harness_commit,scenario_ids,models,prices,budgets,experiment_terms_hash)
               VALUES (%s,'live',%s,%s,%s,%s,%s,%s)""",
            (batch, "710f23f26484a49f71d22547100812c91faeea7a", Json(scenario_slots),
             Json(model_slots), Json({model: 0 for model in routes}),
             Json({model: 100000 for model in routes}),
             "sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1"),
            owner=True,
        )
        for r in members:
            p.sql(
                "INSERT INTO public.collection_selected_slots(batch_id,slot,work_rank,draw_cap) VALUES(%s,%s,0,100000)",
                (batch, r["parent_slot"]), owner=True,
            )

    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
        cur.execute("SET LOCAL ROLE lab_arena_owner")
        cur.execute("ALTER TABLE public.collection_jobs DISABLE TRIGGER collection_approved_job_price")
        cur.execute("ALTER TABLE public.collection_jobs DISABLE TRIGGER collection_evaluation_job_guard")
        for r in rows:
            job_id = str(uuid4())
            parent = dict(
                r,
                job_id=job_id,
                openrouter_key_id=template["openrouter_key_id"],
                request_hash=sha256((job_id + ":request").encode()).hexdigest(),
            )
            parents.append(parent)
            scenario = f"P1-s{r['parent_slot'] + 1}"
            cur.execute(
                """INSERT INTO public.collection_jobs
                     (job_id,batch_id,mode,network,netuid,miner_hotkey,registration_id,
                      openrouter_key_id,deepline_key_id,slot,attempt,collection_day,scenario_id,
                      model,harness_commit,budget_microusd,price_microusd,lease_token_hash,
                      lease_expires_at,status,finished_at,accepted_epoch,artifact_sha256,quality,reward_rate_bps)
                   VALUES (%s,%s,'live','finney',71,%s,%s,%s,%s,%s,1,'2000-01-01',%s,
                           %s,'710f23f26484a49f71d22547100812c91faeea7a',100000,100000,%s,
                           clock_timestamp(),'failed',clock_timestamp(),NULL,NULL,'{}',13000)""",
                (job_id, r["parent_batch"], template["miner_hotkey"], template["registration_id"],
                 template["openrouter_key_id"], template["deepline_key_id"], r["parent_slot"], scenario,
                 r["model"], "sha256:" + "d" * 64),
            )
        cur.execute("ALTER TABLE public.collection_jobs ENABLE TRIGGER collection_approved_job_price")
        cur.execute("ALTER TABLE public.collection_jobs ENABLE TRIGGER collection_evaluation_job_guard")
        conn.commit()

    for parent in parents:
        r = parent
        route = r["route"]
        p.sql(
            """INSERT INTO public.collection_governed_jobs
                 (job_id,budget_epoch,model,route,route_map_sha256,tier,concurrent_claims)
               VALUES (%s,205,%s,%s,%s,4,1)""",
            (r["job_id"], r["model"], route, b"\x00" * 32), owner=True,
        )
        for turn in range(r["first_turn"] + 1):
            request_id = f"eval-{turn}"
            request_hash = sha256(f"synthetic-request-{r['job_id']}-{turn}".encode()).hexdigest()
            response_hash = sha256(f"synthetic-response-{r['job_id']}-{turn}".encode()).hexdigest()
            status = (429 if r["model"] in ("thinkingmachines/inkling-2-mini", "anthropic/claude-haiku-5.5")
                      else 404) if turn == r["first_turn"] else 200
            provider_id = f"synthetic-generation-{r['job_id']}-{turn}"
            boot = str(uuid4())
            p.sql(
                """INSERT INTO public.collection_calls
                     (job_id,request_id,provider,key_id,request_hash,reserved_microusd)
                   VALUES (%s,%s,'openrouter',%s,%s,1000)""",
                (r["job_id"], request_id, r["openrouter_key_id"], request_hash), owner=True,
            )
            p.sql(
                """INSERT INTO public.collection_call_receipts
                     (job_id,request_id,response_hash,provider_id,cost_microusd,http_status)
                   VALUES (%s,%s,%s,%s,%s,%s)""",
                (r["job_id"], request_id, response_hash, provider_id, 1 if status == 200 else None, status),
                owner=True,
            )
            receipt = {
                "public_key": "02" + "1" * 64,
                "signature": "ab" * 70,
                "document": {
                    "boot_id": boot, "standing_job": r["job_id"], "standing_request": request_id,
                    "provider": "openrouter", "outcome": "response", "response_status": status,
                    "request_sha256": request_hash, "response_sha256": response_hash,
                    "generation_id": provider_id,
                },
            }
            p.sql(
                "INSERT INTO public.collection_vault_dispatches(job_id,request_id,boot,receipt) VALUES(%s,%s,%s,%s)",
                (r["job_id"], request_id, boot, Json(receipt)), owner=True,
            )
            if turn == r["first_turn"]:
                r["request_hash"] = request_hash
    return parents


def test_registration_fails_closed_without_the_bound_parent_receipts(ranked_pool):
    p = ranked_pool
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
        cur.execute("CREATE SCHEMA IF NOT EXISTS arena_ops AUTHORIZATION lab_arena_owner")
        cur.execute(
            "CREATE TABLE arena_ops.approved_scopes ("
            "scope_sha256 text PRIMARY KEY, purpose text NOT NULL, slot_count integer NOT NULL, "
            "max_spend_microusd bigint NOT NULL, enabled boolean NOT NULL DEFAULT true, "
            "created_at timestamptz NOT NULL DEFAULT clock_timestamp())"
        )
        cur.execute(
            "CREATE TABLE arena_ops.priority_audit (scope_sha256 text NOT NULL)"
        )
        cur.execute("ALTER TABLE arena_ops.approved_scopes OWNER TO lab_arena_owner")
        cur.execute("ALTER TABLE arena_ops.priority_audit OWNER TO lab_arena_owner")
        conn.commit()
    install(p, 1104)
    tables = (
        "public.collection_evaluation_rosters",
        "public.collection_batches",
        "public.collection_selected_slots",
        "public.collection_jobs",
        "public.collection_evaluation_recovery_links",
        "arena_ops.approved_scopes",
    )

    def inventory():
        return [p.sql(f"SELECT count(*) FROM {table}", owner=True) for table in tables]

    before = inventory()
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
        cur.execute("SET ROLE rate_test_migrator")
        with pytest.raises(p.driver.errors.RaiseException, match="original signed receipt inventory differs"):
            cur.execute(SQL.read_text())
    assert inventory() == before


def test_registration_contains_only_disabled_scope_and_link_inserts():
    sql = SQL.read_text()
    assert list(SQL.parent.glob("1105-*.sql")) == [SQL]
    assert "INSERT INTO arena_ops.approved_scopes" in sql
    assert "max_spend_microusd,enabled)" in sql
    assert "max_spend_microusd,false" in sql
    assert "INSERT INTO public.collection_evaluation_recovery_links" in sql
    assert "INSERT INTO public.collection_selected_slots" not in sql
    assert "INSERT INTO public.collection_jobs" not in sql
    assert "INSERT INTO public.collection_calls" not in sql
    assert "INSERT INTO public.collection_vault_dispatches" not in sql
    assert "UPDATE arena_ops.approved_scopes" not in sql
    assert "enabled=true" not in sql
    assert "GRANT " not in sql


def test_registration_creates_only_exact_unselected_links_and_disabled_scopes(ranked_pool):
    p = ranked_pool
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
        cur.execute("CREATE SCHEMA IF NOT EXISTS arena_ops AUTHORIZATION lab_arena_owner")
        cur.execute(
            "CREATE TABLE arena_ops.approved_scopes ("
            "scope_sha256 text PRIMARY KEY, purpose text NOT NULL, slot_count integer NOT NULL, "
            "max_spend_microusd bigint NOT NULL, enabled boolean NOT NULL DEFAULT true, "
            "created_at timestamptz NOT NULL DEFAULT clock_timestamp())"
        )
        cur.execute("CREATE TABLE arena_ops.priority_audit (scope_sha256 text NOT NULL)")
        cur.execute("ALTER TABLE arena_ops.approved_scopes OWNER TO lab_arena_owner")
        cur.execute("ALTER TABLE arena_ops.priority_audit OWNER TO lab_arena_owner")
        conn.commit()
    install(p, 1104)
    sql = SQL.read_text()
    rows = _plan_rows(sql)
    parents = _seed_synthetic_failed_parents(p, rows)
    parent_by_slot = {(r["parent_batch"], r["parent_slot"]): r for r in parents}
    for row in rows:
        parent = parent_by_slot[(row["parent_batch"], row["parent_slot"])]
        sql = sql.replace(row["job_commit"], sha256(parent["job_id"].encode()).hexdigest())
        sql = sql.replace(row["request_commit"], sha256(parent["request_hash"].encode()).hexdigest())
        row["job_commit"] = sha256(parent["job_id"].encode()).hexdigest()
        row["request_commit"] = sha256(parent["request_hash"].encode()).hexdigest()

    old_plan_commit = re.search(r"plan_commit IS DISTINCT FROM '([0-9a-f]{64})'", sql).group(1)
    sql = sql.replace(old_plan_commit, _test_row_commit(rows))
    parent_ids = [r["job_id"] for r in parents]
    receipt_commit = p.sql(
        """SELECT encode(sha256(convert_to(string_agg(pin,'' ORDER BY pin COLLATE "C"),'UTF8')),'hex')
             FROM (SELECT encode(sha256(convert_to(d.receipt::text,'UTF8')),'hex') AS pin
                     FROM public.collection_jobs j
                     JOIN public.collection_vault_dispatches d USING (job_id)
                    WHERE j.job_id::text=ANY(%s) AND j.status='failed') frozen""",
        (parent_ids,),
        owner=True,
    )
    old_receipt_commit = re.search(r"receipt_commit IS DISTINCT FROM '([0-9a-f]{64})'", sql).group(1)
    sql = sql.replace(old_receipt_commit, receipt_commit)
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
        cur.execute("SET ROLE rate_test_migrator")
        cur.execute(sql)

    child_batches = sorted({r["batch"] for r in rows})
    assert p.sql("SELECT count(*) FROM public.collection_evaluation_rosters WHERE batch_id=ANY(%s)",
                 (child_batches,), owner=True) == 9
    assert p.sql("SELECT count(*) FROM public.collection_batches WHERE batch_id=ANY(%s)",
                 (child_batches,), owner=True) == 9
    assert p.sql("SELECT count(*) FROM public.collection_evaluation_recovery_links WHERE batch_id=ANY(%s)",
                 (child_batches,), owner=True) == 32
    assert p.sql("SELECT count(*) FROM public.collection_selected_slots WHERE batch_id=ANY(%s)",
                 (child_batches,), owner=True) == 0
    assert p.sql("SELECT count(*) FROM public.collection_jobs WHERE batch_id=ANY(%s)",
                 (child_batches,), owner=True) == 0
    assert p.sql("SELECT jsonb_build_array(count(*),sum(slot_count),sum(max_spend_microusd),bool_and(NOT enabled)) "
                 "FROM arena_ops.approved_scopes", owner=True) == [11, 32, 736228, True]
    assert p.sql("SELECT count(*) FROM arena_ops.priority_audit", owner=True) == 0
