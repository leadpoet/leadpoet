"""Pin one matched private study and write its applicable migrations. It registers and selects nothing itself.

    python -m scripts.prepare_sales_study <private folder> --name fresh-code-832 --card <Poet card> --source <Poet commit>
                                          --number 1188

The folder holds templates.json (private) and design.json (public) from Poet's node/sales_fresh_collect.py
or node/opus_original_run.py. This adds the study to lab_arena/collection_sales_studies.py without
authorizing any new retention exception. With --register-disabled it writes only the registration,
with all scopes disabled for separate release review. Otherwise it writes these migrations for nonempty phases.

    <number>    registers every batch and opens the first two slots of each first-wave batch
    <number+1>  opens the rest of the first wave, once every opening pair is accepted and billed
    <number+2>  opens the second wave, once the first is finished and billed with at most two workflows lost or cut

The SQL is that of 1182, 1183 and 1184, the last arm registered. Only the lines named here differ, and each must occur as
often as stated, so a changed original stops this script. The folder's copy on the workers and the gateway is
<experiment inputs>/<name>/, mode 0700, files 0600. Neither file may be edited afterwards.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import pprint
import re

from lab_arena import collection_sales_studies as studies, collection_sales_workflows as sales, ranked_campaign as ranked
from scripts.collection_review import read_file

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "lab_arena/collection_sales_studies.py"
MAY_FAIL = 2


def pin(name, source, templates, design):
    """The study's public entry, checked by the loader that the workers and the gateway use."""
    sales._require(re.fullmatch(r"[a-z][a-z0-9-]{3,40}", name) and re.fullmatch(r"[0-9a-f]{40}", source),
                   "invalid study name or source")
    plan = json.loads(design)
    models = [arm["model"] for arm in plan["arms"]]
    entry = dict(prefix=plan["prefix"], source=source, templates=sha256(templates).hexdigest(),
                 design=sha256(design).hexdigest(), models=models, batches={"unread": plan["assignments"]})
    sales._require(name not in studies.STUDIES, "this study is already registered")
    studies.STUDIES[name] = entry
    try:
        study = sales.SalesWorkflows(templates, design)
        entry["batches"] = {"pool-" + ranked.digest(m): len(m["cases"]) for m in study.manifests()}
        rows, scopes = {}, []
        for wave, depth, doc, summary in study.plan():
            bid, start, _, model, _, cap = doc["slots"][0]
            row = rows.setdefault(bid, dict(bid=bid, cap=cap, depth=depth, model=model, scopes=[], slots=0, wave=wave,
                                            route=study._arms[model]["policy"]["only"][0]))
            row["scopes"].append(summary["scope_sha256"])
            row["slots"] += summary["slot_count"]
            scopes.append(dict(summary, wave=wave, opening=wave == 1 and start == 0))
    finally:
        del studies.STUDIES[name]
    routes = ranked.SCORECARD_ROUTES
    if name in studies.OPUS_COMPARISONS:
        # Offline preparation only. Do not add to the runtime retention allowlist.
        routes = {ranked.OPUS_56: "google-vertex/global"}
        count = studies.OPUS_COMPARISONS[name][2]
        caps = studies.opus_caps(name)
        total = sum(caps)
        sales._require(len(rows) == 1 and 2 <= count <= 4096 and plan["wave_limits"] == [
            dict(wave=1, assignments=count, requests=len(caps) * count, provider_microusd=total * count,
                 emissions_microusd=((13 * total + 9) // 10) * count)], "Opus comparison scope differs")
        for key, slot in study._slots.items():
            study.next_body(key, wave=1, job=dict(slot, reward_rate_bps=13000), exchanges=[], identity=None)
    sales._require({r["bid"]: r["slots"] for r in rows.values()} == entry["batches"]
                   and set(routes.items()) >= {(r["model"], r["route"]) for r in rows.values()},
                   "the study's queue receipts or routes differ")
    for limit in plan["wave_limits"]:
        mine = [r for r in rows.values() if r["wave"] == limit["wave"]]
        sales._require((sum(r["slots"] for r in mine), sum(r["slots"] * r["depth"] for r in mine),
                        sum(r["slots"] * r["cap"] for r in mine))
                       == (limit["assignments"], limit["requests"], limit["provider_microusd"]), "the study's size differs")
    return entry, sorted(rows.values(), key=lambda r: (r["wave"], r["depth"], r["model"])), scopes


def swap(text, *changes):
    for old, new, times in changes:
        sales._require(text.count(old) == times, f"the reviewed migration changed at {old[:60]!r}")
        text = text.replace(old, new)
    return text


def digest_of(scopes):
    lines = sorted(f"{s['scope_sha256']}:{s['slot_count']}:{s['max_spend_microusd']};" for s in scopes)
    return sha256("".join(lines).encode()).hexdigest()


def workflow_opening_guard(entry, register):
    """The two overflow batches cannot open before all four original pairs settle.

    The release owner independently checks their signed audit and the original
    card. This database guard adds a live prerequisite to the opening transaction.
    """
    overflow = {studies.OPUS_COMPARISONS[n][1] for n, (_, part, _) in studies.OPUS_ROUTING.items() if part == 2}
    if entry["prefix"] not in overflow:
        return register
    first = []
    for name, (_, part, count) in studies.OPUS_ROUTING.items():
        if part != 1:
            continue
        pins = studies.STUDIES.get(name)
        sales._require(pins and pins["prefix"] == studies.OPUS_COMPARISONS[name][1]
                       and pins["models"] == [ranked.OPUS_56] and len(pins["batches"]) == 1,
                       "register all original Opus opening pairs first")
        bid, = pins["batches"]
        sales._require(re.fullmatch(r"pool-[0-9a-f]{64}", bid) and pins["batches"][bid] == count,
                       "invalid original Opus batch")
        first.append(bid)
    sales._require(len(set(first)) == len(first) == 4 and not set(first).intersection(entry["batches"]),
                   "Opus original opening batches differ")
    anchor = "DO $open$\nBEGIN\n"
    names = ",".join(f"'{bid}'" for bid in sorted(first))
    gate = (f"  IF EXISTS (SELECT FROM unnest(ARRAY[{names}]) AS t(bid)\n"
            "             WHERE public.collection_evaluation_canary_complete_v1(bid) IS NOT TRUE)\n"
            "  THEN RAISE EXCEPTION 'Opus overflow requires all four settled opening pairs'; END IF;\n")
    return swap(register, (anchor, anchor + gate, 1))


def migrations(card, label, entry, rows, scopes, number, *, register_disabled=False):
    """{file name: SQL}"""
    sales._require(all(re.fullmatch(r"[A-Za-z0-9 .-]{3,60}", v) for v in (card, label)), "invalid card or label")
    first = [r for r in rows if r["wave"] == 1]
    groups = dict(opening=[s for s in scopes if s["opening"]],
                  rest=[s for s in scopes if s["wave"] == 1 and not s["opening"]],
                  later=[s for s in scopes if s["wave"] > 1])
    slots, budget = sum(r["slots"] for r in rows), sum(r["slots"] * r["cap"] for r in rows)
    inventory = "\n".join(json.dumps(r, sort_keys=True, separators=(",", ":")) for r in rows)
    routes = json.dumps({r["model"]: r["route"] for r in rows}, sort_keys=True)
    arm = f"{label} ({card}) wave "
    old, was = "Sales Qwen4", "Sales 1000 Qwen4 (sales-1000-qwen4-2026-12-25) wave "
    source = {n: next((ROOT / "scripts").glob(f"{n}-*.sql")).read_text() for n in (1182, 1183, 1184)}
    opening = source[1182]
    pins = opening.split("$pins$")[1]
    opening = "BEGIN;\n" + opening.split("BEGIN;\n", 1)[1]
    register = swap(
        opening.replace(pins, inventory),
        ("  model_id constant text := 'qwen/qwen4-35b-a3b';\n  route_id constant text := 'coreweave/bf16';\n",
         f"  pairs constant jsonb := '{routes}'::jsonb;\n", 1),
        (sales.CORRECTION_SOURCE, entry["source"], 1),
        ("  routes constant jsonb := jsonb_build_object(model_id,route_id);\n"
         "  zero_prices constant jsonb := jsonb_build_object(model_id,0);\n", "  routes jsonb; zero_prices jsonb;\n", 1),
        (sha256(pins.encode()).hexdigest(), sha256(inventory.encode()).hexdigest(), 1),
        ("(r.model,r.route) IS DISTINCT FROM (model_id,route_id)",
         "r.model IS NULL OR r.route IS NULL OR pairs->>r.model IS DISTINCT FROM r.route", 1),
        ("format('Sales1000w%sd%s-s',", f"format('{entry['prefix']}w%sd%s-s',", 1),
        ("    caps:=jsonb_build_object(model_id,r.cap);\n",
         "    caps:=jsonb_build_object(r.model,r.cap); routes:=jsonb_build_object(r.model,r.route);\n"
         "    zero_prices:=jsonb_build_object(r.model,0);\n", 1),
        ("jsonb_agg(model_id ORDER BY i)", "jsonb_agg(r.model ORDER BY i)", 1),
        # Both models have the same waves and lengths, so each window also names its model.
        (f"format('{was}%s depth %s part %s',r.wave,r.depth,i)",
         f"format('{arm}%s depth %s %s part %s',r.wave,r.depth,split_part(r.model,'/',2),i)", 1),
        ("r.bid,r.slots-1,model_id,prefix,r.cap)", "r.bid,r.slots-1,r.model,prefix,r.cap)", 1),
        ("unnest(names) v)<>15 OR slots_total<>1000\n", f"unnest(names) v)<>{len(rows)} OR slots_total<>{slots}\n", 1),
        ("calls_total<>1846 OR budget<>6853026", f"calls_total<>{sum(r['slots'] * r['depth'] for r in rows)} "
         f"OR budget<>{budget}", 1),
        ("(71::bigint,1000::bigint,6853026::numeric)", f"({len(scopes)}::bigint,{slots}::bigint,{budget}::numeric)", 1),
        ("(5::bigint,10::bigint)", f"({len(first)}::bigint,{2 * len(first)}::bigint)", 1),
        ("WHERE a.enabled AND w.opening)<>5", f"WHERE a.enabled AND w.opening)<>{len(first)}", 1),
        ("must open exactly five pairs", f"must open exactly {len(first)} pairs", 1),
        ("eval_1182", f"eval_{number}", opening.count("eval_1182")))
    register = workflow_opening_guard(entry, register.replace(old, label))
    slug = re.sub(r"[^a-z0-9]+", "-", label.lower())
    if register_disabled:
        # Keep the same roster, locks and validation. Recheck every disabled grant
        # after validation releases the table lock. Reject an already open pilot.
        temp = f"pg_temp.eval_{number}_windows"
        start = "  UPDATE arena_ops.approved_scopes a SET enabled=true"
        end = "END $open$;"
        sales._require(register.count(start) == register.count(end) == 1, "registration template changed")
        previous = register[register.index(start):register.index(end)]
        verify = f"""  PERFORM 1 FROM arena_ops.approved_scopes a JOIN {temp} w USING(scope_sha256)
    ORDER BY a.scope_sha256 FOR UPDATE OF a;
  IF EXISTS (SELECT FROM {temp} w LEFT JOIN arena_ops.approved_scopes a USING(scope_sha256)
              WHERE (a.purpose,a.slot_count,a.max_spend_microusd)
                    IS DISTINCT FROM (w.purpose,w.slot_count,w.max_spend_microusd)
                 OR a.enabled IS DISTINCT FROM false)
     OR EXISTS (SELECT FROM public.collection_standing_route_slots
                 WHERE source_batch IN (SELECT batch_id FROM {temp})
                    OR successor_batch IN (SELECT batch_id FROM {temp}))
  THEN RAISE EXCEPTION '{label} requires unchanged disabled scopes'; END IF;
"""
        disabled = swap(register, ("(a.enabled AND NOT w.opening)", "a.enabled IS DISTINCT FROM false", 1),
                        (previous, verify, 1), ("$open$", "$disabled$", 2))
        sales._require("UPDATE arena_ops.approved_scopes" not in disabled, "unexpected scope update")
        head = (f"-- Poet {card}. Register {slots} slots in {len(scopes)} disabled windows. No selection or opening.\n"
                f"-- templates {entry['templates']}\n-- design    {entry['design']}\n"
                "-- Generated by scripts/prepare_sales_study.py --register-disabled.\n")
        return {f"{number}-{slug}-register-disabled.sql": head + disabled}
    wave_one = "ARRAY[\n" + ",\n".join(f"    '{r['bid']}'" for r in sorted(first, key=lambda r: r["bid"])) + "]"

    def release(n, targets, *changes):
        text = "BEGIN;\n" + source[n].split("BEGIN;\n", 1)[1]
        text = re.sub(r"ARRAY\[\n[^\]]*\]", lambda _: wave_one, text, count=1)
        text = re.sub(r"pinned IS DISTINCT FROM '[0-9a-f]{64}'",
                      f"pinned IS DISTINCT FROM '{digest_of(targets)}'", text, count=1)
        return swap(text, (was, arm, 1), *changes).replace(old, label)

    count = sum(r["slots"] for r in first)
    files = {
        "register": (register, f"Register {slots} slots in {len(rows)} batches and {len(scopes)} exact windows. Open only "
                     f"the {len(first)} first-wave pairs.", groups["opening"]),
        "rest": (release(1183, groups["rest"], ("ANY(targets))<>5\n", f"ANY(targets))<>{len(first)}\n", 1),
                         ("changed<>7 ", f"changed<>{len(groups['rest'])} ", 1)),
                 "Open the rest of wave 1 after both replies of every opening pair are accepted and billed.",
                 groups["rest"]),
        "wave-2": (release(1184, groups["later"], ("waves 2 and 3", "wave 2", source[1184].split("BEGIN;\n", 1)[1].count(
            "waves 2 and 3")), ("ANY(targets))<>12\n", f"ANY(targets))<>{len(first) + len(groups['rest'])}\n", 1),
            ("Fewer than 5 of 100 may fail.", f"At most {MAY_FAIL} of {count} may fail.", 1),
            (")>95)", f")>={count - MAY_FAIL})", 1),
            ("(100::bigint,100::bigint,", f"({count}::bigint,{count}::bigint,", 1),
            ("changed<>59 ", f"changed<>{len(groups['later'])} ", 1)),
            f"Open wave 2 after wave 1 is finished and billed with at most {MAY_FAIL} of {count} workflows lost or cut.",
            groups["later"]),
    }
    out = {}
    for step, (name, (text, says, opened)) in enumerate(files.items()):
        if not opened:  # a small pilot has one wave, or nothing after its opening pairs
            continue
        spend = sum(s["max_spend_microusd"] for s in opened) / 1e6
        head = (f"-- Poet {card}. {says}\n-- templates {entry['templates']}\n-- design    {entry['design']}\n"
                f"-- Opens {len(opened)} windows, {sum(s['slot_count'] for s in opened)} slots, at most ${spend:.6f} of SN71 "
                "provider charges.\n-- Written by scripts/prepare_sales_study.py from 1182 to 1184. "
                "It selects, claims and dispatches nothing.\n")
        out[f"{number + step}-{'open-' if step else ''}{slug}-{name}.sql"] = head + text
    return out


def module(entries):
    text = MODULE.read_text()
    head, _ = text.split("\nSTUDIES = ", 1)
    return head + "\nSTUDIES = " + pprint.pformat(entries, width=116, sort_dicts=False) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("folder", type=Path)
    for name in ("name", "card", "source"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--label", help="how windows and errors name the study")
    parser.add_argument("--number", type=int, required=True)
    parser.add_argument("--register-disabled", action="store_true", help="Register only. Keep every scope disabled.")
    a = parser.parse_args(argv)
    templates = read_file(a.folder / "templates.json", maximum=32 << 20)
    design = read_file(a.folder / "design.json", maximum=64 << 10)
    entry, rows, scopes = pin(a.name, a.source, templates, design)
    if a.name in studies.OPUS_COMPARISONS:
        sales._require(a.card == studies.OPUS_COMPARISONS[a.name][0], "wrong Opus comparison card")
    files = migrations(a.card, a.label or a.name.replace("-", " ").capitalize(), entry, rows, scopes, a.number,
                       register_disabled=a.register_disabled)
    for name in files:
        sales._require(not list((ROOT / "scripts").glob(name.split("-")[0] + "-*.sql")), f"migration {name} exists")
    for name, text in files.items():
        (ROOT / "scripts" / name).write_text(text)
    MODULE.write_text(module(studies.STUDIES | {a.name: entry}))
    print(json.dumps(dict(templates=entry["templates"], design=entry["design"], batches=len(rows), windows=len(scopes),
                          slots=sum(r["slots"] for r in rows), files=sorted(files))))


if __name__ == "__main__":
    main()
