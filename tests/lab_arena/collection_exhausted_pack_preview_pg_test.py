"""An established model-only preview can prove the selected pack has no unissued slot."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
import time

import pytest
from psycopg2.extras import Json

from tests.lab_arena.collection_bounded_invoice_reads_pg_test import install_index
from tests.lab_arena.collection_costly_outcome_admission_pg_test import setup_grant
from tests.lab_arena.collection_ordered_fallback_pg_test import install, select
from tests.lab_arena.collection_single_cap_claim_pg_test import current, db, pool
from tests.lab_arena.collection_standing_pool_pg_test import digest
from tests.lab_arena.collection_v3_governor_pg_test import A, B, ROUTES, claim

FN = "public.collection_unpriced_route_funds_v1(jsonb,bigint)"
CLAIM = "public.collection_governed_claim_v1(uuid,text,text,text,text,jsonb,jsonb,jsonb,jsonb,text,text,bigint,jsonb)"


@pytest.fixture(params=[False, True], ids=["before-861", "after-861"])
def admitted(current, request):
    p = current
    install(p, 775)
    setup_grant(p)
    install(p, 824)
    install_index(p)
    for version in (829, 831, 834, 835, 836, 837, 839, 842, 845, 853):
        install(p, version)
    with closing(p.driver.connect(**p.dsn)) as conn, conn.cursor() as cur:
        conn.autocommit = True
        cur.execute("SET ROLE rate_test_migrator")
        cur.execute(
            next(
                (Path(__file__).resolve().parents[2] / "scripts").glob("843-*.sql")
            ).read_text()
        )
    for version in (854, 855, 856, 857, 859):
        install(p, version)
    if request.param:
        install(p, 861)
    return p


def measured(
    p, batch, *, expected=None, models=(A, B) * 12, job=None, token=None, **kw
):
    with closing(p.driver.connect(**p.dsn)) as db, db.cursor() as c:
        c.execute("SET LOCAL track_functions='all'")
        c.execute("SET LOCAL ROLE lab_arena_service")

        def rpc(name, *args):
            assert name == "governed_claim"
            c.execute(
                "SELECT public.collection_governed_claim_v1("
                + ",".join(["%s"] * len(args))
                + ")",
                args,
            )
            return c.fetchone()[0]

        outcome = claim(
            SimpleNamespace(rpc=rpc, harness=p.harness),
            batch,
            models=models,
            expected=expected,
            job=job,
            token=token,
            **kw
        )
        c.execute(
            "SELECT coalesce(pg_stat_get_xact_function_calls(%s::regprocedure),0)",
            (FN,),
        )
        return outcome, c.fetchone()[0]


def test_selected_exhaustion_stops_only_priced_previews(admitted):
    p = admitted
    select(p, "subset", 0, 0, 100)
    original = claim(
        p, "subset", models=(A, B) * 12, token="sha256:" + digest("original-lease")
    )
    assert original["slot"] == 0
    assert p.rpc("pool_pack_state", original["batch_id"], 24) == "open"
    assert measured(p, "subset") == (None, 1)
    install(p, 862)
    install(p, 861)  # The separately approved finite roster can arrive in either order.
    install(p, 862)
    assert measured(p, "subset") == (None, 0)
    # A native writer and an existing lease must retain their original behavior.
    assert measured(p, "subset", expected="*") == (None, 1)
    assert measured(
        p, "subset", job=original["job_id"], token="sha256:" + digest("original-lease")
    ) == ({"model": A}, 0)
    assert measured(
        p, "subset", job=original["job_id"], token="sha256:" + digest("wrong")
    ) == ({"error": "claim_conflict"}, 0)
    assert measured(p, "subset", routes={A: "invalid*route", B: ROUTES[B]})[0] == {
        "error": "invalid_frozen_routes"
    }
    assert measured(p, "subset", routes={A: "other/valid", B: ROUTES[B]})[0] == {
        "error": "batch_routes_changed"
    }
    assert measured(p, "subset", models=(B, A) * 12)[0] == {"error": "batch_changed"}
    # If a lower rank is still selected, retain its complete affordability/route checks.
    select(p, "subset", 1, 1, 100)
    assert measured(p, "subset") == (None, 1)
    # The running higher-rank job still protects its grant. Once it ends, the lower rank can use it.
    assert (
        p.rpc(
            "finish",
            original["job_id"],
            "sha256:" + digest("original-lease"),
            "failed",
            Json({}),
            None,
            201,
        )["status"]
        == "failed"
    )
    assert measured(p, "subset") == ({"model": B}, 1)

    # Concurrent new callers cannot obtain two jobs for this newly eligible slot.
    def writer(idx):
        return claim(
            p,
            "subset",
            models=(A, B) * 12,
            expected=B,
            token="sha256:" + digest("writer-" + str(idx)),
        )

    with ThreadPoolExecutor(2) as workers:
        winners = [j for j in workers.map(writer, range(2)) if j]
    assert len(winners) == 1 and winners[0]["slot"] == 1
    assert measured(p, "subset") == (None, 0)
    # The unselected fallback, and an unknown established-state decision, still use normal selection.
    p.sql("DELETE FROM public.collection_selected_slots", owner=True)
    assert measured(p, "subset")[0] == {"model": A}
    assert measured(p, "new-pack")[0] == {"model": A}


def test_new_selection_committed_while_model_preview_waits_is_visible(admitted):
    p = admitted
    select(p, "changing", 0, 0, 100)
    original = claim(p, "changing", models=(A, B) * 12)
    install(p, 862)
    assert measured(p, "changing") == (None, 0)
    with ThreadPoolExecutor(1) as workers, closing(
        p.driver.connect(**p.dsn)
    ) as update, update.cursor() as c:
        c.execute(
            "SELECT pg_backend_pid(),pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0))"
        )
        blocker = c.fetchone()[0]
        pending = workers.submit(measured, p, "changing")
        with closing(p.driver.connect(**p.dsn)) as observer, observer.cursor() as q:
            observer.autocommit = True
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                q.execute(
                    "SELECT EXISTS(SELECT FROM pg_stat_activity WHERE %s=ANY(pg_blocking_pids(pid)))",
                    (blocker,),
                )
                if q.fetchone()[0]:
                    break
                time.sleep(0.02)
            else:
                pytest.fail("preview did not wait for the scheduled selection")
        c.execute(
            "INSERT INTO collection_selected_slots(batch_id,slot,work_rank,draw_cap) VALUES(%s,1,0,100)",
            (original["batch_id"],),
        )
        update.commit()
        assert pending.result(timeout=6) == ({"model": B}, 1)
