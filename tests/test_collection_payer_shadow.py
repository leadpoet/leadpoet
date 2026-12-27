import pytest

from scripts.collection_payer_shadow import peak_reserved, replay, report

USD = 1_000_000
STARTS = [(t * 1000, t * 1000 + 5000, 22_500, 2_000) for t in range(1000)]


def test_live_order_gives_a_smaller_account_nothing():
    got = replay(STARTS, [200 * USD, 100 * USD], "room")
    assert got["starts"] == [1000, 0] and got["unserved"] == got["failed"] == 0


@pytest.mark.parametrize("rule,second", [("turns", 500), (0.6, 400), (0.8, 200)])
def test_other_orders_share_until_the_second_account_runs_out(rule, second):
    got = replay(STARTS, [200 * USD, 100 * USD], rule)
    assert abs(got["starts"][1] - second) <= 2 and got["unserved"] == 0
    # Ten cents pays for about 40 starts at $0.002 with $0.0225 held. The rest still runs.
    small = replay(STARTS, [200 * USD, USD // 10], rule)
    assert 0 < small["starts"][1] <= 50 and small["unserved"] == 0
    assert small["billed_microusd"][1] <= USD // 10


def test_drain_stays_with_one_account_until_it_cannot_pay():
    starts = [(t * 1000, t * 1000 + 500, USD, USD) for t in range(100)]
    assert replay(starts, [60 * USD, 50 * USD], "drain")["starts"] == [60, 40]
    assert replay(starts, [60 * USD, 50 * USD], "room")["starts"] == [55, 45]
    # The first payer is the one with the most money, not the one listed first.
    assert replay(starts, [50 * USD, 60 * USD], "drain")["starts"] == [40, 60]


@pytest.mark.parametrize("rule", ["drain", "room", "turns", 0.6, 0.8])
def test_every_rule_still_runs_all_work_with_one_account(rule):
    got = replay(STARTS, [200 * USD], rule)
    assert got["starts"] == [1000] and got["unserved"] == 0


def test_outage_failures_depend_on_notice_time_and_share():
    failed = {rule: replay(STARTS, [200 * USD, 100 * USD], rule, stop=500_000, notice_ms=60_000)["failed"]
              for rule in ("room", "turns")}
    assert failed == {"room": 60, "turns": 30}
    assert replay(STARTS, [200 * USD, 100 * USD], "room", stop=500_000)["failed"] == 0
    # No second account means the work waits. It does not fail.
    alone = replay(STARTS, [200 * USD], "room", stop=500_000)
    assert alone["unserved"] == 500 and alone["failed"] == 0


def test_money_is_never_spent_twice():
    # Two starts overlap. The account can cover one reservation at a time.
    starts = [(0, 5000, 100, 40), (1, 5000, 100, 40), (6000, 7000, 100, 40)]
    got = replay(starts, [120], "room")
    assert got["starts"] == [1] and got["unserved"] == 2  # 120 - 40 leaves 80, below the next reservation.
    assert peak_reserved(starts) == 200


def test_report_counts_accounts_and_ignores_unknown_ones():
    rows = [(*s, 1, True, 0) for s in STARTS[:900]] + [(*s, 2, True, 0) for s in STARTS[900:950]] + [
        (*s, 3, False, 0) for s in STARTS[950:]]
    got = report(rows, [1])
    assert got["accounts"] == 2 and got["top_account_share"] == round(900 / 950, 4) and got["starts"] == 1000
    assert got["second_account"]["1"]["room"] == {"share": 0.0, "unserved": 0}
    assert report([], [1]) == {"starts": 0}


def test_read_uses_openrouter_receipts_and_keeps_unpriced_calls_reserved():
    from contextlib import closing

    from scripts.collection_payer_shadow import READ
    from tests.lab_arena.lab_arena_pg_harness import database_with_lab_arena_migration

    with closing(database_with_lab_arena_migration(())) as fixture:
        pg, dsn = next(fixture)
        with closing(pg.connect(**dsn)) as conn, conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE collection_jobs AS
                SELECT 1 job_id, now() - interval '1 minute' created_at, now() finished_at,
                       now() lease_expires_at, 100000 budget_microusd, 78000 price_microusd,
                       1 openrouter_key_id, 'live'::text mode, 'finney'::text network, 71 netuid;
                INSERT INTO collection_jobs SELECT 2, now(), now(), now(), 100000, 0, 1, 'live', 'finney', 71;
                CREATE TABLE collection_provider_credit AS SELECT 1 key_id, 'a'::text account;
                CREATE TABLE collection_calls(job_id int, request_id int, key_id int, provider text,
                                              reserved_microusd bigint);
                INSERT INTO collection_calls VALUES (1,1,1,'openrouter',30000), (1,2,1,'openrouter',30000),
                    (1,3,2,'deepline',40000), (2,1,1,'openrouter',40000), (2,2,1,'openrouter',30000),
                    (2,3,1,'openrouter',10000), (2,4,1,'openrouter',20000);
                CREATE TABLE collection_call_receipts(job_id int, request_id int, cost_microusd bigint);
                INSERT INTO collection_call_receipts VALUES (1,1,10000), (1,2,20000), (1,3,30000),
                    (2,1,20000), (2,2,NULL), (2,4,0);
            """)
            cur.execute(READ, (1,))
            rows = cur.fetchall()
    assert [r[3] for r in rows] == [30000, 20000]
    got = report(rows, [0.1])
    assert got["billed_usd"] == 0.05
    assert got["unpriced_reserved_usd"] == 0.04

    # One more start would fit if we incorrectly refunded the unresolved 40,000.
    after = rows[-1][1] + 1
    nxt = (after, after + 1, 100000, 0, 1, True, 0)
    assert report([*rows, nxt], [0], main_usd=0.16)["second_account"]["0"]["room"]["unserved"] == 1
