"""Replay recent paid starts under other payer orders. Nothing live changes.

    python -m scripts.collection_payer_shadow --days 7 --local-port 25575 --ca-file CA

It reads start time, finish time, reservation and bill for each real start. It then asks who would
have paid under the live order and under each alternative, if a second billing account had held a
given amount. It also counts the starts that fail when the main account stops, before anyone notices.
Only priced OpenRouter calls count as bills. Unpriced calls keep their reserved amounts in the replay.
A payer here is a billing account. More keys on one account add no money and no turns.
"""
import argparse
from contextlib import closing
import heapq
import json

READ = """
SELECT (extract(epoch FROM j.created_at)*1000)::bigint,
       (extract(epoch FROM coalesce(j.finished_at,j.lease_expires_at,j.created_at))*1000)::bigint,
       j.budget_microusd::bigint, usage.billed,
       dense_rank() OVER (ORDER BY c.account)::integer, c.account IS NOT NULL, usage.held
FROM public.collection_jobs j LEFT JOIN public.collection_provider_credit c ON c.key_id=j.openrouter_key_id
-- Job price is a reward target. One start can include several calls, an interruption or a second payer.
CROSS JOIN LATERAL (
    SELECT coalesce(sum(r.cost_microusd), 0)::bigint AS billed,
           coalesce(sum(a.reserved_microusd) FILTER (WHERE r.cost_microusd IS NULL), 0)::bigint AS held
    FROM public.collection_calls a
    LEFT JOIN public.collection_call_receipts r USING (job_id, request_id)
    WHERE a.job_id=j.job_id AND a.key_id=j.openrouter_key_id AND a.provider='openrouter'
) usage
WHERE j.mode='live' AND j.network='finney' AND j.netuid=71 AND j.openrouter_key_id IS NOT NULL
  AND j.created_at>=statement_timestamp()-make_interval(days=>%s)
ORDER BY j.created_at,j.job_id
"""


def replay(starts, rooms, rule, *, stop=None, notice_ms=0):
    """Assign each start to one account. `rooms` lists verified micro-USD, main account first.

    rule "drain": one account pays until it cannot. Then the one with the most free money starts. This is
    the live order since migration 1265.
    rule "room": the account with the most free money pays every start. This was the order before 1265.
    rule "turns": the account with the fewest starts pays.
    rule 0.6: the richest account pays until it holds 60% of reservations. The limit is soft.
    `stop` is when account 0 stops paying. Its starts fail until `notice_ms` later.
    """
    room, count, paying = list(rooms), [0] * len(rooms), None
    held, reserved, paid, failed, unserved = [], [0] * len(rooms), [0] * len(rooms), 0, 0
    for n, (start, finish, cap, bill) in enumerate(starts):
        while held and held[0][0] <= start:
            _, _, i, back = heapq.heappop(held)
            room[i] += back
        noticed = stop is not None and start >= stop + notice_ms
        able = [i for i, free in enumerate(room) if free >= cap and not (i == 0 and noticed)]
        if not able:
            unserved += 1
            continue
        if rule == "drain" and paying in able:
            i = paying
        elif rule == "turns":
            i = min(able, key=lambda i: (count[i], -room[i], i))
        else:
            if rule not in ("room", "drain"):
                total = sum(reserved)
                able = [i for i in able if reserved[i] <= rule * total] or able
            i = min(able, key=lambda i: (-room[i], i))
        paying = i
        count[i] += 1
        reserved[i] += cap
        if i == 0 and stop is not None and start >= stop:
            failed += 1
            continue
        paid[i] += bill
        room[i] -= cap
        heapq.heappush(held, (max(finish, start + 1), n, i, cap - min(bill, cap)))
    return {"starts": count, "billed_microusd": paid, "failed": failed, "unserved": unserved}


def peak_reserved(starts):
    """The most money held at once. A sole surviving account needs at least this much free."""
    now = top = 0
    for _, change in sorted([(s, c) for s, _, c, _ in starts] + [(max(f, s + 1), -c) for s, f, c, _ in starts]):
        now += change
        top = max(top, now)
    return top


def report(rows, second_usd, main_usd=1000):
    starts = [(r[0], r[1], r[2], r[3] + r[6]) for r in rows]
    if not starts:
        return {"starts": 0}
    accounts = {}
    for r in rows:
        if r[5]:
            accounts[r[4]] = accounts.get(r[4], 0) + 1
    middle = starts[len(starts) // 2][0]
    out = {"starts": len(starts), "accounts": len(accounts),
           "top_account_share": round(max(accounts.values()) / sum(accounts.values()), 4) if accounts else None,
           "billed_usd": round(sum(r[3] for r in rows) / 1e6, 6),
           "unpriced_reserved_usd": round(sum(r[6] for r in rows) / 1e6, 6),
           "peak_reserved_usd": round(peak_reserved(starts) / 1e6, 2), "second_account": {}, "outage": {}}
    rules = ("drain", "room", "turns", 0.6, 0.8)
    for usd in second_usd:
        rooms = [main_usd * 1_000_000, int(usd * 1_000_000)]
        out["second_account"][f"{usd:g}"] = {
            str(rule): dict(share=round(r["starts"][1] / max(1, sum(r["starts"])), 4), unserved=r["unserved"])
            for rule in rules for r in [replay(starts, rooms, rule)]}
    # The reserve is half the size of the main account. Equal accounts would share under every rule.
    rooms = [main_usd * 1_000_000, main_usd * 500_000]
    for minutes in (1, 5, 15):
        out["outage"][str(minutes)] = {
            str(rule): dict(failed=r["failed"], unserved=r["unserved"]) for rule in rules
            for r in [replay(starts, rooms, rule, stop=middle, notice_ms=minutes * 60_000)]}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--days", type=int, choices=range(1, 15), default=7)
    parser.add_argument("--second-usd", type=float, nargs="+", default=[5, 25, 100, 500])
    parser.add_argument("--local-port", type=int, required=True)
    parser.add_argument("--ca-file", required=True)
    args = parser.parse_args(argv)
    from scripts.arena_rds_migration import connect

    with closing(connect(args.local_port, args.ca_file)) as conn:
        conn.set_session(readonly=True, autocommit=False)
        with conn, conn.cursor() as cur:
            cur.execute("SET LOCAL statement_timeout='30s'")
            cur.execute(READ, (args.days,))
            rows = cur.fetchall()
    print(json.dumps(report(rows, args.second_usd), indent=1))


if __name__ == "__main__":
    main()
