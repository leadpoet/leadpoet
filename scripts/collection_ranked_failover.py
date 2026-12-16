"""Resume only the five throttled ranked Kimi draws. Each provider has a frozen roster."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import time

from lab_arena.collection_ranked_spec import plan
from scripts.collection_queue_receipts import prepare

TARGETS = (34, 36, 66, 68, 70)
ROUTES = (3, 4)


def roster(version):
    return plan(sonnet_kimi_recovery=True, cohort=f"ranked_sonnet_kimi_recovery_v{version}")


def receipt(version, slot):
    if version not in ROUTES or slot not in (0, *TARGETS):
        raise ValueError("not an approved failover draw")
    _, _, slots = roster(version)
    return prepare(f"ranked-kimi-failover-v{version}-{slot}", slots[:2] if slot == 0 else [slots[slot]])


def next_draw(rows):
    """Advance at most one scope. A provider's first Kimi 429 retires that route."""
    if any(rows.get((2, slot)) != "throttled" for slot in TARGETS):
        raise ValueError("original refusals not verified")
    for (version, slot), state in rows.items():
        if state not in ("accepted", "waiting", "throttled") or (slot == 1 and state == "throttled"):
            raise ValueError("unexpected failure or incomplete billing evidence")
    if "waiting" in rows.values():
        return "waiting"
    missing = [s for s in TARGETS if not any(rows.get((v, s)) == "accepted" for v in ROUTES)]
    if not missing:
        return "complete"
    for v in ROUTES:
        if any(rows.get((v, s)) == "throttled" for s in (0, *TARGETS)):
            continue
        if (v, 0) not in rows and (v, 1) not in rows:
            return v, 0
        if any(rows.get((v, s)) != "accepted" for s in (0, 1)):
            raise ValueError("incomplete opening pair")
        return v, missing[0]
    return "exhausted"


def snapshot(conn):
    batches = {roster(v)[1]: v for v in (2, *ROUTES)}
    with conn.cursor() as cur:
        cur.execute("""
            SELECT s.batch_id, s.slot,
              CASE WHEN j.job_id IS NULL OR j.finished_at IS NULL OR j.status='ready' THEN 'waiting'
                   WHEN j.status='accepted' AND j.artifact_sha256 IS NOT NULL
                    AND public.collection_verified_generator_bill_v1(j.job_id) IS NOT NULL
                     THEN 'accepted'
                   WHEN j.status='failed' AND j.model='moonshotai/kimi-k3.1-pro'
                    AND (SELECT count(*) FILTER (WHERE c.provider='openrouter' AND r.http_status=429 AND r.provider_id IS NOT NULL AND coalesce(r.cost_microusd,0)=0)=1
                            AND count(*) FILTER (WHERE r.http_status=200 AND r.cost_microusd IS NOT NULL)=count(*)-1
                            AND (array_agg(r.http_status ORDER BY c.created_at DESC))[1]=429
                         FROM public.collection_calls c LEFT JOIN public.collection_call_receipts r
                           USING(job_id,request_id) WHERE c.job_id=j.job_id)
                     THEN 'throttled'
                   ELSE 'unknown' END
            FROM public.collection_selected_slots s
            LEFT JOIN public.collection_jobs j USING(batch_id,slot)
            WHERE s.batch_id=ANY(%s) AND (s.slot=ANY(%s) OR (s.batch_id<>%s AND s.slot IN (0,1)))
        """, (list(batches), list(TARGETS), roster(2)[1]))
        return {(batches[b], slot): result for b, slot, result in cur.fetchall()}


def main():
    from scripts.arena_rds_migration import connect
    from scripts.queue_priority import change_priority

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-port", type=int, required=True)
    parser.add_argument("--ca-file", type=Path, required=True)
    parser.add_argument("--apply", action="store_true", help="advance only registered scopes until done or blocked")
    args = parser.parse_args()
    deadline = time.monotonic() + 6 * 3600
    previous = None
    with closing(connect(args.local_port, args.ca_file)) as conn:
        conn.set_session(readonly=True, autocommit=True)
        while time.monotonic() < deadline:
            rows = snapshot(conn)
            decision = next_draw(rows)
            if rows != previous:
                print(sorted(rows.items()), "next", decision, flush=True)
                previous = rows
            if decision == "complete":
                return 0
            if decision == "exhausted":
                return 2
            if decision != "waiting":
                doc, meta = receipt(*decision)
                raw = json.dumps(doc, sort_keys=True, indent=2) + "\n"
                n = meta["slot_count"]
                result = change_priority(raw, args.local_port, args.ca_file, args.apply,
                                         expected_additions=n if args.apply else None)
                print(meta["scope_sha256"], result["action_counts"], flush=True)
            if not args.apply:
                return 0
            time.sleep(30)
    raise TimeoutError("ranked recovery still pending")


if __name__ == "__main__":
    raise SystemExit(main())
