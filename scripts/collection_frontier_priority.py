"""Refill the standing queue from pinned, already-selected demonstrations and corrections."""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from psycopg2.extras import Json

from scripts.collection_export_index import read_index_bytes
from scripts.collection_review import read_file

from lab_arena.collection_broker import REFERENCE_MODEL, REFERENCE_ROUTE
from lab_arena.collection_intake import standing_tag_approved
from lab_arena import collection_programs as programs
from lab_arena.collection_programs import identity, is_eligible_training_ordinal
from scripts.collection_program_schedule import RECOMMENDED_CAPS_MICROUSD
from scripts.collection_student_priority import promote_original_slots

TEACHERS = {
    "deepseek/deepseek-v4-pro-0813", "qwen/qwen3.8-27b",
    "mistralai/mistral-large-4-0", "moonshotai/kimi-k3.1-pro",
}


def choose(packs, rows, holds, limit, *, comparisons=None, funded_starts=None, attempted=()):
    """Finish existing case/model repeat groups and balance pending draws across research cells."""
    groups = defaultdict(lambda: defaultdict(list))
    pending = Counter()
    comparisons = comparisons or {}
    seen_mistakes = set(attempted)
    rescues = defaultdict(list)
    for batch, slot, rank, cap in rows:
        doc = packs[batch]
        pattern = doc["pattern"]
        if not 0 <= slot < len(pattern) * len(doc["cases"]):
            raise ValueError("slot outside frozen cases")
        scenario = doc["cases"][slot // len(pattern)]
        model, budget, route, _ = pattern[slot % len(pattern)]
        if model not in TEACHERS or (model, route) in holds:
            continue
        family, variant, ordinal = identity(scenario)
        collection = doc["collection"]
        if ((family, variant) != (doc["family"], doc["variant"])
                or family not in {"P7", "P8", "P9", "P10"}
                or (collection != "C4" and (collection, variant) not in {("C1", "base"), ("C2", "brief"), ("C2", "review")})
                or not is_eligible_training_ordinal(ordinal)):
            raise ValueError("changed frozen training case")
        if cap != budget or not 0 < budget <= RECOMMENDED_CAPS_MICROUSD[model]:
            continue
        if collection != "C4" and cap != RECOMMENDED_CAPS_MICROUSD[model]:
            continue
        scoped_reference = doc.get("comparison_slots_only") and (model, route) == (REFERENCE_MODEL, REFERENCE_ROUTE)
        if not standing_tag_approved(model, route) and not scoped_reference:
            continue
        cell = (collection, family, variant, model)
        if collection == "C4":
            mistake = doc["mistakes"].get(scenario)
            if not mistake:
                continue
            if rank == 0:
                seen_mistakes.add(mistake)
                pending[cell] += 1
            elif rank in (1, 2):
                rescues[mistake].append(dict(b=batch, i=slot, prior=rank, cap=cap,
                                             model=model, scenario=scenario, route=route))
            continue
        if rank == 0:
            pending[cell] += 1
        elif rank in (1, 2):
            if doc.get("comparison_slots_only") and slot not in comparisons.get(batch, {}).get(scenario, {}).get(model, ()):
                continue
            groups[cell][batch, scenario].append(
                dict(b=batch, i=slot, prior=rank, cap=cap, model=model, scenario=scenario, route=route)
            )
    before = sum(pending.values())
    remaining = limit - before

    def rank(group):
        first = group[0]
        slots = comparisons.get(first["b"], {}).get(first["scenario"], {}).get(first["model"], ())
        matched = bool(slots) and all(r["i"] in slots for r in group)
        return (not matched, len(group), sha256((first["scenario"] + first["b"]).encode()).digest())

    def ranked_queue(cases):
        # Only the comparison flag matters across cells. Drop the sort
        # digests after ordering this cell and keep ties stable.
        ranked = [(rank(group), group) for group in cases.values()]
        ranked.sort(key=lambda item: item[0], reverse=True)
        return [(unmatched, group) for (unmatched, _, _), group in ranked]

    queues = {cell: ranked_queue(cases) for cell, cases in groups.items()}
    # Fast routes can run out while slow routes still occupy the aggregate queue.
    # Keep enough original draws per model for the observed writer backup interval.
    model_ready = Counter()
    for cell, count in pending.items():
        model_ready[cell[-1]] += count
    funded_starts = funded_starts or {}
    # An empty route queue also suppresses its recent starts. Reserve its share
    # of the normal queue once it has demonstrated paid demand.
    available = {cell[-1] for cell in pending.keys() | groups.keys()}
    share = limit // max(len(available), 1)
    targets = {model: max(count, share) for model, count in funded_starts.items() if count > 0}
    picks = []
    for mistake in sorted(rescues.keys() - seen_mistakes):
        if remaining <= 0:
            break
        item = min(rescues[mistake], key=lambda r: (model_ready[r["model"]], r["i"], r["b"]))
        picks.append(item)
        model_ready[item["model"]] += 1
        remaining -= 1
    while True:
        eligible = [cell for cell, queue in queues.items() if queue and len(queue[-1][1]) <= remaining]
        if not eligible:
            eligible = [
                cell for cell, queue in queues.items()
                if queue and len(queue[-1][1]) <= targets.get(cell[-1], 0) - model_ready[cell[-1]]
            ]
        if not eligible:
            break
        cell = min(eligible, key=lambda key: (queues[key][-1][0], pending[key], key))
        _, group = queues[cell].pop()
        picks.extend(group)
        pending[cell] += len(group)
        model_ready[cell[-1]] += len(group)
        remaining -= len(group)
    return picks, before


def visit(connection, catalogue: Path, digest: str, *, apply=False):
    """Admission and pricing remain with the normal worker. Only reorder matching original slots."""
    raw = catalogue.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("approved frontier catalogue changed")
    catalog = json.loads(raw)
    packs = catalog["packs"]
    comparisons = catalog.get("comparisons", {})
    with connection, connection.cursor() as cursor:
        cursor.execute("set transaction isolation level repeatable read read only")
        cursor.execute("set local role lab_arena_owner")
        cursor.execute("set local statement_timeout='20s'")
        cursor.execute("select lanes from collection_worker_limit")
        lanes = cursor.fetchone()[0]
        cursor.execute("select model,route from collection_route_backoff where unavailable_until>now()")
        holds = set(cursor.fetchall())
        # Count a job once even if it made several calls. Reservations, free
        # calls and operator-funded judging do not establish miner-funded demand.
        cursor.execute("""
            select j.model,count(*) from collection_jobs j
            where j.batch_id=any(%s) and j.mode='live' and j.network='finney' and j.netuid=71
              and j.created_at>=statement_timestamp()-interval '30 minutes'
              and exists(select from collection_calls a join collection_call_receipts r using(job_id,request_id)
                         where a.job_id=j.job_id and a.provider='openrouter'
                           and a.key_id=j.openrouter_key_id and r.cost_microusd>0)
            group by j.model
            """, (list(packs),))
        funded_starts = dict(cursor.fetchall())
        rescue_batches = [b for b, doc in packs.items() if doc["collection"] == "C4"]
        attempted = set()
        if rescue_batches:
            cursor.execute("select distinct batch_id,scenario_id from collection_jobs where batch_id=any(%s)",
                           (rescue_batches,))
            attempted = {packs[b]["mistakes"].get(sid) for b, sid in cursor}
        cursor.execute("""
            select s.batch_id,s.slot,s.work_rank,s.draw_cap from collection_selected_slots s
            where s.batch_id=any(%s) and s.work_rank in (0,1,2)
              and not exists(select from collection_jobs j where (j.batch_id,j.slot)=(s.batch_id,s.slot))
              and not exists(select from collection_standing_route_slots t where (t.source_batch,t.slot)=(s.batch_id,s.slot))
              and not exists(select from collection_standing_route_slots t where (t.successor_batch,t.slot)=(s.batch_id,s.slot))
            """, (list(packs),))
        chosen, before = choose(
            packs, cursor, holds, lanes * 4, comparisons=comparisons, funded_starts=funded_starts, attempted=attempted
        )
    result = dict(lanes=lanes, previous_ready=before, proposed=len(chosen), promoted=0, funded_starts_30m=funded_starts)
    if not apply or not chosen:
        return result
    with connection, connection.cursor() as cursor:
        cursor.execute("set local role lab_arena_owner")
        cursor.execute("set local statement_timeout='15s'")
        cursor.execute("set local lock_timeout='8s'")
        cursor.execute("select pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0))")
        if comparisons:
            cursor.execute("""select exists(select from lab_arena_restart_claim_control where singleton
                              and not operator_paused and guard_commitment='')""")
            if not cursor.fetchone()[0]:
                return result | dict(gate="native claim drain")
        # Work can be claimed during the read-only scan. Recheck model, original cap, case,
        # rank, transfers and current provider holds before changing any selected slot.
        cursor.execute("""
            with x as (select * from jsonb_to_recordset(%s::jsonb)
                as t(b text,i int,prior int,cap bigint,model text,scenario text,route text))
            select x.b,x.i from x join collection_selected_slots s
              on (s.batch_id,s.slot,s.work_rank,s.draw_cap)=(x.b,x.i,x.prior,x.cap)
            join collection_batches f on f.batch_id=x.b and f.models->>x.i=x.model
              and f.scenario_ids->>x.i=x.scenario and (f.budgets->>x.model)::bigint=x.cap
            where not exists(select from collection_jobs j where (j.batch_id,j.slot)=(x.b,x.i))
              and not exists(select from collection_route_backoff h where (h.model,h.route)=(x.model,x.route)
                             and h.unavailable_until>statement_timestamp())
              and not exists(select from collection_standing_route_slots t where (t.source_batch,t.slot)=(x.b,x.i)
                             or (t.successor_batch,t.slot)=(x.b,x.i))
            """, (Json(chosen),))
        matches = set(cursor.fetchall())
        selected = [r for r in chosen if (r["b"], r["i"]) in matches]
        if rescue_batches and any(r["b"] in rescue_batches for r in selected):
            cursor.execute("""
                select b.batch_id,b.scenario_ids->>s.slot from collection_selected_slots s
                join collection_batches b using(batch_id)
                where b.batch_id=any(%s) and s.work_rank=0
                union select j.batch_id,j.scenario_id from collection_jobs j where j.batch_id=any(%s)
                """, (rescue_batches, rescue_batches))
            busy = {packs[b]["mistakes"].get(sid) for b, sid in cursor}
            selected = [r for r in selected if r["b"] not in rescue_batches
                        or packs[r["b"]]["mistakes"][r["scenario"]] not in busy]
        if selected:
            promote_original_slots(cursor, selected)
        return result | dict(promoted=len(selected), rows=selected)


def _released_mistakes(packs, export_root):
    if export_root is None:
        return set()
    pointer = json.loads(read_file(export_root / "current.json"))["snapshot"]
    if not programs.SHA.fullmatch("sha256:" + pointer):
        raise ValueError("invalid export pointer")
    raw = read_index_bytes(export_root / "snapshots" / (pointer + ".json"))
    if sha256(raw).hexdigest() != pointer:
        raise ValueError("correction export index changed")
    offers = json.loads(raw)["offers"]
    return {decision for batch, doc in packs.items() for sid, decision in doc.get("mistakes", {}).items()
            if (group := offers.get(batch, {}).get(sid, {})).get("file")
            and not group.get("training_exclusion") and group.get("inkling_decision_sha256") == decision
            and (set(group.get("inkling_pair_runs", ())) & (set(group.get("released", ()))
                    - set(group.get("diagnostic_runs", {}))))}


def catalogue(directory, prompt, batch_ids, *, correction_inputs=None, correction_exports=None):
    """Compile the operator's selected batch IDs with the same manifest validator as the worker."""
    from lab_arena.collection_experiment import load_experiment
    from lab_arena.collection_programs import program as current_program

    packs = {}
    for batch in sorted(set(batch_ids)):
        if len(batch) != 69 or not batch.startswith("pool-") or any(
            ch not in "0123456789abcdef" for ch in batch[5:]
        ):
            raise ValueError("invalid standing batch identifier")
        path = directory / (batch + ".json")
        if not path.exists():
            continue
        raw = json.loads(read_file(path))
        doc = raw.get("program") or {}
        kind, family, variant = (doc.get(key) for key in ("collection", "sandbox", "variant"))
        if family not in {"P7", "P8", "P9", "P10"}:
            continue
        if kind != "C4" and (kind, variant) not in {
            ("C1", "base"), ("C2", "brief"), ("C2", "review")
        }:
            continue
        if not any(a["model"] in TEACHERS for a in raw["arms"]):
            continue
        mistakes = {}
        if kind == "C4":
            if correction_inputs is None or doc.get("source_kind") not in {"funded_failure", "node_student"}:
                continue
            if doc != current_program(kind, family, variant, source_kind=doc["source_kind"]):
                continue
            for case in raw["cases"]:
                ref = case["source_sha256"]
                if not programs.SHA.fullmatch(ref):
                    raise ValueError("invalid private correction source")
                source = json.loads(read_file(correction_inputs / (ref[7:] + ".json")))
                if programs.source_case(source) != case:
                    raise ValueError("correction source differs from the signed case")
                if source["student_model"].lower() == programs.INKLING_STUDENT:
                    mistakes[case["scenario_id"]] = case["decision_sha256"]
            if not mistakes:
                continue
        elif doc != current_program(kind, family, variant):
            continue
        spec = load_experiment(raw, prompt)
        if spec.batch_id != batch:
            raise ValueError("frozen identity changed")
        cases = [case["scenario_id"] for case in raw["cases"]]
        width = len(spec.slots) // len(cases)
        pattern = [(arm["model"], arm["budget_microusd"], spec.routes[arm["model"]], rep)
                   for _, arm, rep in spec.slots[:width]]
        if any(
            (case["scenario_id"], arm["model"], arm["budget_microusd"], spec.routes[arm["model"]], rep)
            != (cases[i // width], *pattern[i % width])
            for i, (case, arm, rep) in enumerate(spec.slots)
        ):
            raise ValueError("unsupported case/model repeat order")
        packs[batch] = dict(collection=kind, family=family, variant=variant, cases=cases, pattern=pattern)
        if kind == "C4":
            packs[batch]["mistakes"] = mistakes
    # Bootstrap with a single original decision. Expand only from an indexed
    # usable pair in the currently published export of the pinned catalogue.
    decisions = {d for doc in packs.values() for d in doc.get("mistakes", {}).values()}
    released = _released_mistakes(packs, correction_exports) if decisions else set()
    allowed = decisions - released if released else set(sorted(decisions)[:1])
    for batch in list(packs):
        doc = packs[batch]
        if doc["collection"] == "C4":
            doc["mistakes"] = {sid: d for sid, d in doc["mistakes"].items() if d in allowed}
            if not doc["mistakes"]:
                del packs[batch]
    return {"packs": packs}
