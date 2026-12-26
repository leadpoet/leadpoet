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


@pytest.mark.parametrize("rule", ["room", "turns", 0.6, 0.8])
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
    rows = [(*s, 1, True) for s in STARTS[:900]] + [(*s, 2, True) for s in STARTS[900:950]] + [
        (*s, 3, False) for s in STARTS[950:]]
    got = report(rows, [1])
    assert got["accounts"] == 2 and got["top_account_share"] == round(900 / 950, 4) and got["starts"] == 1000
    assert got["second_account"]["1"]["room"] == {"share": 0.0, "unserved": 0}
    assert report([], [1]) == {"starts": 0}
