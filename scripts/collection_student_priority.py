"""Give already-selected, frozen Inkling training draws access to the existing paid worker."""

import argparse
from collections import Counter, defaultdict, deque
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

from psycopg2 import Error as DatabaseError
from psycopg2.extras import Json

from lab_arena.collection_programs import (
    INKLING_STUDENT,
    identity,
    is_eligible_training_ordinal,
)
from lab_arena.collection_intake import STANDING_ROUTES
from lab_arena.collection_pool import FIXED_POOL_RATE_BY_TERMS, pool_grant_rate, require_reward_rate
from scripts.collection_program_schedule import RECOMMENDED_CAPS_MICROUSD

MODEL = INKLING_STUDENT
ROUTE = STANDING_ROUTES[MODEL].tag
CAP = RECOMMENDED_CAPS_MICROUSD[MODEL]
# Complete eight-draw groups, then move to a different original case. Bias both variants equally.
FAMILIES = ("P10", "P9", "P10", "P8", "P9", "P10")
CELLS = [(f, v) for f in FAMILIES for v in ("brief", "review")]


def read_portfolio(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("original approved portfolio changed")
    return json.loads(raw)


def scope(path, digest, *, include_base=False):
    return _scope(read_portfolio(path, digest), include_base=include_base)


def _scope(src, *, include_base):
    comparisons = src.get("comparisons", {})
    batches = {}
    witnesses = {}
    for batch, (kind, family, variant, arms, ordinals) in src["packs"].items():
        matched_p7 = family == "P7" and batch in comparisons and variant in ("base", "brief", "review")
        if kind != "C3" or (family not in FAMILIES and not matched_p7):
            continue
        if not matched_p7 and (family, variant) not in CELLS and not (include_base and variant == "base"):
            continue
        if arms != [[MODEL, ROUTE, CAP]]:
            raise ValueError("unexpected funded C3 arm")
        gate = "|".join([kind, family, variant, MODEL, ROUTE])
        if variant == "base" and gate not in src["gates"]:
            continue
        witness = src["gates"][gate]
        witnesses[family, variant] = witness
        if len(ordinals) != len(set(ordinals)) or not all(
            is_eligible_training_ordinal(n) for n in ordinals
        ):
            raise ValueError("expected distinct training ordinals")
        batches[batch] = (family, variant, ordinals)
    return batches, witnesses


def make_groups(rows, batches):
    groups = defaultdict(list)
    outstanding = Counter()
    for batch, slot, rank, draw_cap, model, scenario, issued, successor in rows:
        family, variant, ordinals = batches[batch]
        if not 0 <= slot < len(ordinals) * 8 or draw_cap != CAP:
            raise ValueError("changed selected cap or slot")
        ordinal = ordinals[slot // 8]
        if model is None:
            continue
        if model != MODEL or identity(scenario) != (family, variant, ordinal):
            raise ValueError("changed frozen draw")
        if issued or successor:
            continue
        if rank == 0:
            outstanding[family, variant] += 1
        elif rank in (1, 2):
            groups[family, variant, batch, ordinal].append(
                dict(b=batch, i=slot, cap=CAP, prior=rank)
            )
    return groups, outstanding


def matched_base_groups(groups, batches, verified, *, mixed_controls=()):
    """Finish three-wording panels first, then compare intact groups with a verified mixed control."""
    counterparts = defaultdict(set)
    mixed_cases = set()
    for batch, scenario, first, last in verified:
        family, variant, ordinals = batches[batch]
        index, repeat = divmod(first, 8)
        if (repeat != 0 or last != first + 7 or not 0 <= index < len(ordinals)
                or variant not in ("brief", "review")
                or identity(scenario) != (family, variant, ordinals[index])):
            raise ValueError("verified control differs from the approved student case")
        case = family, ordinals[index]
        counterparts[case].add(variant)
        if (batch, scenario) in mixed_controls:
            mixed_cases.add(case)
    complete = {key: ops for key, ops in groups.items()
                if key[1] == "base" and counterparts[key[0], key[3]] == {"brief", "review"}}
    if complete:
        return complete
    # An untouched eight-repeat base group can also produce a same-case comparison
    # when one alternate wording has eight paid grades and both outcomes.
    return {key: ops for key, ops in groups.items()
            if key[1] == "base" and len(ops) == 8 and (key[0], key[3]) in mixed_cases}


def comparison_student_groups(groups, batches, comparisons):
    """Keep only exact original slots whose opposite-model controls were verified."""
    eligible = {}
    for batch, cases in comparisons.items():
        if batch not in batches:
            continue
        family, variant, ordinals = batches[batch]
        for scenario, models in cases.items():
            f, v, n = identity(scenario)
            if (f, v) != (family, variant) or n not in ordinals:
                raise ValueError("comparison differs from frozen student case")
            key = family, variant, batch, n
            rows = groups.get(key)
            if rows and {r["i"] for r in rows}.issubset(models.get(MODEL, ())):
                eligible[key] = rows
    return eligible


def choose(groups, limit, cycle=0, outstanding=None, *, order=CELLS):
    by_cell = defaultdict(list)
    for (family, variant, batch, ordinal), ops in groups.items():
        # A stable permutation gives coverage across packs and case patterns.
        key = sha256(f"{family}/{variant}/{ordinal}".encode()).digest()
        by_cell[family, variant].append((key, batch, sorted(ops, key=lambda r: r["i"])))
    cells = {k: deque(x[2] for x in sorted(v)) for k, v in by_cell.items()}
    picks = []
    offset = cycle % len(order)
    order = order[offset:] + order[:offset]
    counts = Counter(outstanding or {})
    weights = Counter(order)
    while len(picks) < limit:
        available = [
            cell
            for cell in weights
            if cells.get(cell) and len(cells[cell][0]) <= limit - len(picks)
        ]
        if not available:
            break
        cell = min(available, key=lambda k: (counts[k] + len(cells[k][0])) / weights[k])
        group = cells[cell].popleft()
        picks.extend(group)
        counts[cell] += len(group)
    return picks


def promote_original_slots(c, ops):
    """Under the native claim lock, advance only the exact original, still-unissued draws."""
    c.execute(
        """with x as(select * from jsonb_to_recordset(%s::jsonb) as t(b text,i int,prior int,cap bigint))
        update collection_selected_slots s set work_rank=0 from x
        where (s.batch_id,s.slot,s.work_rank,s.draw_cap)=(x.b,x.i,x.prior,x.cap)
        and not exists(select from collection_jobs j where(j.batch_id,j.slot)=(x.b,x.i))
        and not exists(select from collection_standing_route_slots t where(t.source_batch,t.slot)=(x.b,x.i)
            or(t.successor_batch,t.slot)=(x.b,x.i))
        returning s.batch_id,s.slot""",
        (Json(ops),),
    )
    if set(c.fetchall()) != {(x["b"], x["i"]) for x in ops}:
        raise ValueError("selected slot changed during promotion")


def queue_reservation_rate(cursor, offered_rate):
    """Budget the queue for the highest rate the current allocator can assign."""
    require_reward_rate(offered_rate)
    if offered_rate >= max(FIXED_POOL_RATE_BY_TERMS.values()):
        return offered_rate  # no fixed-rate grant can earn more
    cursor.execute(
        """select distinct r.consent#>>'{body,terms_sha256}'
             from public.collection_funding_candidates_v1(NULL) f
             join public.collection_keys k using(key_id)
             join public.collection_registrations r using(registration_id)"""
    )
    rates = [pool_grant_rate(terms, offered_rate) for (terms,) in cursor.fetchall()]
    return max([offered_rate, *(rate for rate in rates if rate is not None)])


def refill_room(lanes, room, rate, pending):
    target_per_draw = (CAP * rate + 9999) // 10000
    # At the measured peak a five-minute operator visit consumes three draws per lane.
    return max(0, min(lanes * 6, room // target_per_draw) - pending)


def visit(connection, path, digest, *, apply=False, refresh_epoch=None, frontier_catalogue=None, frontier_digest=None):
    if (frontier_catalogue is None) != (frontier_digest is None):
        raise ValueError("frontier catalogue and digest must be supplied together")
    result = _visit(connection, path, digest, apply=apply)
    if apply and result.get("needs_epoch_refresh") and refresh_epoch is not None:
        # prepare_epoch acquires the same native claim lock. Finish the prior
        # transaction first; check all funding and source evidence again afterward.
        refresh_epoch()
        result = _visit(connection, path, digest, apply=True)
        result["epoch_refresh_attempted"] = True
    if frontier_catalogue is not None:
        from scripts.collection_frontier_priority import visit as refill_frontier

        try:
            result["frontier"] = refill_frontier(connection, frontier_catalogue, frontier_digest, apply=apply)
        except (OSError, ValueError, DatabaseError) as exc:
            # Student ranks have committed. Return their exact rows so the correction
            # selector still sees each source. No frontier transaction is retried here.
            result["frontier"] = {"status": "refused", "error": type(exc).__name__}
            if isinstance(exc, DatabaseError) and exc.pgcode:
                result["frontier"]["sqlstate"] = exc.pgcode
    return result


def _visit(connection, path, digest, *, apply):
    portfolio = read_portfolio(path, digest)
    batches, witness = _scope(portfolio, include_base=True)
    comparisons = portfolio.get("comparisons", {})
    with connection, connection.cursor() as c:
        if not apply:
            c.execute("set transaction read only")
        c.execute("set local role lab_arena_owner")
        c.execute("set local statement_timeout='20s'")
        if apply:
            # A disconnected catalogue reader can otherwise keep every native claim waiting.
            c.execute("set local idle_in_transaction_session_timeout='8s'")
            # Keep our place behind active leases. Missing one refill leaves
            # eligible student work waiting for the next five-minute visit.
            c.execute("set local lock_timeout='10s'")
            c.execute(
                "select pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0))"
            )
        c.execute("set local lock_timeout='4s'")
        c.execute(
            """select epoch,target_limit_microusd-collection_epoch_liability_v1(epoch),validated_at>now()-interval '5 minutes',
            collection_pool_fundable_v1(),collection_worker_lanes_v1(),collection_pool_reward_rate_bps_v1(),
            exists(select from collection_route_backoff where model=%s and route=%s and unavailable_until>now())
            from collection_epoch_capacity order by epoch desc limit 1""",
            (MODEL, ROUTE),
        )
        epoch, room, fresh, signed, lanes, rate, hold = c.fetchone()
        rate = queue_reservation_rate(c, rate)
        out = dict(
            at=datetime.now(timezone.utc).isoformat(),
            epoch=epoch,
            room=room,
            lanes=lanes,
            reservation_rate_bps=rate,
            apply=apply,
            promoted=0,
        )
        if comparisons:
            c.execute("""select exists(select from lab_arena_restart_claim_control where singleton
                         and not operator_paused and guard_commitment='')""")
            if not c.fetchone()[0]:
                return out | dict(gate="native claim drain")
        if signed < CAP or hold or (fresh and not comparisons and room < (CAP * rate + 9999) // 10000):
            return out | dict(
                gate="epoch funding or original Inkling route unavailable"
            )
        c.execute(
            """select j.job_id::text,j.scenario_id from collection_jobs j join collection_governed_jobs g using(job_id)
            join collection_calls k on k.job_id=j.job_id and k.key_id=j.openrouter_key_id left join collection_call_receipts r on (r.job_id,r.request_id)=(k.job_id,k.request_id)
            where j.job_id=any(%s::uuid[]) and j.status='accepted' and j.artifact_sha256 is not null and j.model=%s and g.route=%s
            group by j.job_id having count(k.request_id)=count(r.cost_microusd) and (sum(r.cost_microusd)::bigint*j.reward_rate_bps+9999)/10000=j.price_microusd""",
            (list(witness.values()), MODEL, ROUTE),
        )
        if {identity(sid)[:2]: run for run, sid in c} != witness:
            raise ValueError("original funded canary differs")
        c.execute(
            """select s.batch_id,s.slot,s.work_rank,s.draw_cap,b.models->>s.slot,b.scenario_ids->>s.slot,
          exists(select from collection_jobs j where(j.batch_id,j.slot)=(s.batch_id,s.slot)),
          exists(select from collection_standing_route_slots t where(t.source_batch,t.slot)=(s.batch_id,s.slot) or(t.successor_batch,t.slot)=(s.batch_id,s.slot))
          from collection_selected_slots s left join collection_batches b using(batch_id) where s.batch_id=any(%s)""",
            (list(batches),),
        )
        groups, outstanding = make_groups(c, batches)
        comparable = comparison_student_groups(groups, batches, comparisons)
        # Uncompared P7 work is outside the previously approved P8-P10 priority.
        groups = {key: rows for key, rows in groups.items() if key[0] in FAMILIES}
        if not fresh:
            # An empty finite selection returns before workers can refresh their
            # valuation. Request recovery only for verified, still-unissued work.
            c.execute(
                """select collection_pool_active_v1() is true
                     and collection_selected_packs_v1()='[]'::jsonb
                     and exists(select from lab_arena_restart_claim_control
                                where singleton and not operator_paused and guard_commitment='')"""
            )
            return out | dict(
                gate="epoch valuation expired",
                needs_epoch_refresh=bool(groups or comparable) and bool(c.fetchone()[0]),
            )
        # Reordering an existing draw does not create a lease. The actual claim checks the original
        # key and 90% epoch limit again. Leave room for C4 in the rolling, highest-priority mix.
        limit = refill_room(lanes, room, rate, sum(outstanding.values()))
        order = CELLS
        preferred = {key: rows for key, rows in groups.items() if key[1] != "base"}
        if preferred:
            groups = preferred
        elif limit and groups:
            # Brief and review retain priority. For the third wording, use only
            # original slots with comparable native paid grades on the same model and route.
            controls = [b for b, (_, variant, _) in batches.items() if variant in ("brief", "review")]
            c.execute(
                """select j.batch_id,j.scenario_id,min(j.slot),max(j.slot),
                          count(distinct (j.quality->>'training_status'))=2
                   from collection_jobs j join collection_governed_jobs g using(job_id)
                   where j.batch_id=any(%s) and j.mode='live' and j.status='accepted'
                     and j.price_microusd>0 and j.artifact_sha256 is not null
                     and j.quality->>'training_status' in ('accepted','code_rejected')
                     and j.model=%s and g.route=%s
                   group by j.batch_id,j.scenario_id having count(distinct j.slot)=8""",
                (controls, MODEL, ROUTE),
            )
            verified = c.fetchall()
            mixed = {(batch, scenario) for batch, scenario, _, _, both_outcomes in verified if both_outcomes}
            groups = matched_base_groups(groups, batches, (row[:4] for row in verified), mixed_controls=mixed)
            order = [(family, "base") for family in FAMILIES]
        ops = choose(groups, limit, epoch, outstanding, order=order)
        if not ops and comparable:
            # Prioritizing an unissued signed slot creates no lease and reserves no money.
            # Keep one wave ready across epoch boundaries. Every paid claim still checks
            # its current valuation, key, route, spending limit and epoch governor.
            groups = comparable
            limit = max(limit, lanes - sum(outstanding.values()))
            order = [(family, variant) for family in (*FAMILIES, "P7")
                     for variant in ("base", "brief", "review")]
            ops = choose(groups, limit, epoch, outstanding, order=order)
        if apply and ops:
            promote_original_slots(c, ops)
        by = Counter((batches[x["b"]][0] + "/" + batches[x["b"]][1]) for x in ops)
        return out | dict(
            pending_before=sum(outstanding.values()),
            eligible_groups=len(groups),
            promoted=len(ops) if apply else 0,
            proposed=len(ops),
            by_cell=by,
            max_provider_cost=len(ops) * CAP,
            rows=ops,
        )


def main():
    from scripts.arena_rds_migration import connect

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--portfolio", required=True, type=Path)
    parser.add_argument("--portfolio-sha256", required=True)
    parser.add_argument("--frontier-catalogue", type=Path)
    parser.add_argument("--frontier-sha256")
    parser.add_argument("--local-port", required=True, type=int)
    parser.add_argument("--ca-file", required=True, type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    with closing(connect(args.local_port, args.ca_file)) as db:
        db.autocommit = False
        print(
            json.dumps(
                visit(db, args.portfolio, args.portfolio_sha256, apply=args.apply,
                      frontier_catalogue=args.frontier_catalogue, frontier_digest=args.frontier_sha256),
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
