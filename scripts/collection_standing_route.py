"""Stage an equivalent C1 route and authorize only explicitly selected, untouched draws."""

import argparse
import json
from contextlib import closing
from pathlib import Path

from lab_arena.collection_broker import REFERENCE_MODEL, REFERENCE_ROUTE
from lab_arena.collection_experiment import load_experiment
from lab_arena.collection_intake import GENERATOR_ROUTES
from lab_arena.collection_prices import CatalogError, endpoint_prices
from lab_arena.collection_programs import is_retired_program
from scripts.collection_program_schedule import publish
from scripts.collection_review import read_file


def prepare(original, prompt, source_id, slots):
    source = load_experiment(original, prompt)
    doc = original.get("program", {})
    if (
        source.batch_id != source_id
        or "route_parent" in original
        or doc.get("collection") != "C1"
        or is_retired_program(doc)
    ):
        raise ValueError("requires a current, original standing C1 pack")
    allowed = {REFERENCE_ROUTE, GENERATOR_ROUTES[REFERENCE_MODEL].tag}
    old_route = source.raw["routes"].get(REFERENCE_MODEL)
    if old_route not in allowed:
        raise ValueError("unknown reference model route")
    (new_route,) = allowed - {old_route}
    successor = load_experiment(
        {
            **original,
            "route_parent": source_id,
            "routes": {**original["routes"], REFERENCE_MODEL: new_route},
        },
        prompt,
    )
    if not slots or len(set(slots)) != len(slots):
        raise ValueError("provide unique existing draw slots")
    for slot in slots:
        if (
            type(slot) is not int
            or not 0 <= slot < len(source.slots)
            or source.slots[slot][1]["model"] != REFERENCE_MODEL
        ):
            raise ValueError("requested slot is outside the affected reference route")
    return source, successor


def require_current_outage(source, successor, prices=endpoint_prices):
    try:
        prices(source.routes, models=[REFERENCE_MODEL])
    except CatalogError as exc:
        if exc.code not in ("configured_endpoint_unavailable", "strict_retention_unavailable"):
            raise
    else:
        raise ValueError("original route is available; use the original draws")
    prices(successor.routes, models=[REFERENCE_MODEL])


def authorize(connection, source, successor, slots):
    """Serialize with the allocator. Leave started, terminal and uncertain originals intact."""
    moved, issued = [], []
    connection.autocommit = False
    with connection, connection.cursor() as cur:
        cur.execute("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
        cur.execute("SET LOCAL ROLE lab_arena_owner")
        cur.execute("SET LOCAL lock_timeout = '5s'")
        cur.execute(
            "SELECT pg_advisory_xact_lock(hashtextextended('collection_claim:finney:71',0))"
        )
        cur.execute("SELECT EXISTS (SELECT FROM public.collection_selected_slots)")
        (restricted,) = cur.fetchone()
        for slot in slots:
            ids = (source.batch_id, successor.batch_id, slot)
            cur.execute(
                "SELECT successor_batch FROM public.collection_standing_route_slots WHERE source_batch=%s AND slot=%s",
                (source.batch_id, slot),
            )
            previous = cur.fetchone()
            if previous:
                if previous != (successor.batch_id,):
                    raise ValueError("draw already belongs to a different successor")
                continue
            cur.execute(
                "SELECT EXISTS (SELECT FROM public.collection_jobs WHERE batch_id IN (%s,%s) AND slot=%s)",
                ids,
            )
            if cur.fetchone()[0]:
                issued.append(slot)
                continue
            if restricted:
                cur.execute(
                    "DELETE FROM public.collection_selected_slots WHERE batch_id=%s AND slot=%s RETURNING slot",
                    (source.batch_id, slot),
                )
                if not cur.fetchone():
                    raise ValueError("draw is outside the current operator selection")
                cur.execute(
                    "INSERT INTO public.collection_selected_slots VALUES (%s,%s)",
                    (successor.batch_id, slot),
                )
            case, arm, _ = source.slots[slot]
            cur.execute(
                """INSERT INTO public.collection_standing_route_slots
                (source_batch,successor_batch,slot,scenario,model,source_route,successor_route,budget_microusd)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s)""",
                (
                    *ids,
                    case["scenario_id"],
                    arm["model"],
                    source.routes[REFERENCE_MODEL],
                    successor.routes[REFERENCE_MODEL],
                    arm["budget_microusd"],
                ),
            )
            moved.append(slot)
    return {
        "moved": moved,
        "already_issued": issued,
        "source_batch": source.batch_id,
        "successor_batch": successor.batch_id,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("stage", "authorize"))
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--prompt", type=Path, required=True)
    p.add_argument("--slot", type=int, action="append", required=True)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--local-port", type=int)
    p.add_argument("--ca-file", type=Path)
    a = p.parse_args()
    prompt = json.loads(read_file(a.prompt))
    source, successor = prepare(
        json.loads(read_file(a.source)), prompt, a.source.stem, a.slot
    )
    if a.operation == "stage":
        if not a.inputs:
            p.error("stage requires the existing experiment inputs directory")
        # A staged successor cannot perform a paid call without its matching database registration.
        print(
            json.dumps(
                publish([successor.raw], prompt, a.source.parent, (a.inputs, {}))
            )
        )
    else:
        if not a.local_port or not a.ca_file:
            p.error("authorize requires the normal operator database tunnel and TLS CA")
        from scripts.arena_rds_migration import connect

        require_current_outage(source, successor)
        with closing(connect(a.local_port, a.ca_file)) as conn:
            print(json.dumps(authorize(conn, source, successor, a.slot)))


if __name__ == "__main__":
    main()
