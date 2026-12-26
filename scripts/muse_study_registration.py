"""Plan disabled Muse scopes offline from a single Poet request-only pack.

python -m scripts.muse_study_registration PACK --card CARD --stem WF --source POET_COMMIT \
    --pin ROSTERS_SHA256 --count REQUESTS --out NEW_PRIVATE_DIRECTORY

After independent review, repeat with the same output and --expected-review SHA256.
This verifies the saved receipts and writes a disabled SQL candidate there. A reviewed
numbered migration, native pin installation and separate opening approval still follow.
No database, network, roster activation, queue selection or model call here.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from lab_arena import collection_base_skills as skills, ranked_campaign as ranked
from scripts import collection_queue_receipts as receipts
from scripts.collection_review import read_file
from scripts.collection_scorecard import windows

TEMPLATE = Path(__file__).with_name("1137-register-audience-scope-opening.sql")
TEMPLATE_SHA256 = "5370bc87ae3ff81c92ba0fef0fd5a957c1b0d4125356f2591c615aee068b6d2f"
TERMS = "sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1"
MODEL, ROUTE = "meta/muse-glimmer-1.5", "deepinfra/fp4"
CAP, TARGET = 22_500, 29_250
STUDIES = {
    "WF": "glimmer-world-fidelity-2026-12-26",
    "EO": "glimmer-evidence-origins-2026-12-26",
    "IS": "glimmer-investigation-value-2026-12-26",
    "IV": "glimmer-intervention-value-2026-12-26",
    "SP": "glimmer-stakeholder-positioning-2026-12-26",
    "TC": "glimmer-counteroffer-2026-12-26",
    "PC": "glimmer-priority-carry-2026-12-26",
    "CL": "glimmer-contract-read-2026-12-26",
    "EC": "glimmer-economic-complexity-2026-12-26",
    "QS": "glimmer-source-qualification-2026-12-26",
    "RG": "glimmer-commitment-rights-2026-12-26",
    "BN": "glimmer-missing-terms-2026-12-26",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _check_block(pack, roster, draws):
    raw = read_file(pack / "blocks" / roster.BLOCK_SHA / "requests.jsonl", maximum=256 << 10)
    require(sha256(raw).hexdigest() == roster.BLOCK_SHA, "request block digest differs")
    rows = [json.loads(line, object_pairs_hook=skills._unique) for line in raw.splitlines()]
    require(len(rows) == roster.COUNT and tuple(roster.freeze(rows)) == roster.hashes,
            "request block order differs")
    for slot, row in enumerate(rows):
        require(set(row) == {"id", "request"} and row["id"] == f"{roster.prefix}-s{slot:02d}",
                "unexpected block row")
        body = roster.request_for(row)
        # The native validator includes the vault and broker reservation limits.
        roster.validate_muse_request(body, slot)
        unseeded = dict(body)
        seed = unseeded.pop("seed")
        key = ranked.digest(unseeded)
        draws[key] += 1
        require(seed == int(ranked.digest([roster.prefix[:2], key, draws[key]])[:7], 16),
                "unordered or unregistered draw")


def plan(pack, *, card, stem, source, pin, count):
    """Match the runtime loader and native scorecard receipt spelling before publication."""
    require(stem in STUDIES and STUDIES[stem] == card and re.fullmatch("[0-9a-f]{40}", source)
            and re.fullmatch("[0-9a-f]{64}", pin) and type(count) is int and 2 <= count <= 20_000,
            "invalid study, source or request limits")
    rosters = skills.muse_study_rosters(pack / "rosters.json", skills.ROSTERS, stem=stem,
                                       source=source, pin=pin, count=count)
    require(rosters and sum(r.COUNT for r in rosters) == count, "missing or conflicting private roster")
    if stem == "QS":
        require([r.COUNT for r in rosters] == [2, 18], "QS requires two excluded and eighteen main requests")
    manifest = json.loads(read_file(pack / "manifest.json"), object_pairs_hook=skills._unique)
    slots = manifest["slots"]
    require(set(manifest) == {"card", "blocks", "slots"} and manifest["card"] == card
            and manifest["blocks"] == [r.BLOCK_SHA for r in rosters]
            and all(set(s) == {"case_id", "slot", "request_sha256"} and type(s["slot"]) is int
                    and isinstance(s["case_id"], str) and s["case_id"] for s in slots)
            and len(slots) == len(set(s["case_id"] for s in slots)) == count
            and [s["slot"] for s in slots] == list(range(count))
            and [s["request_sha256"] for s in slots] == [h for r in rosters for h in r.hashes],
            "manifest differs from approved roster order")
    require(len({h for r in rosters for h in r.RESPONSE_SCHEMA_HASHES}) == 1, "expected one response contract")
    batches, files, draws = [], {}, Counter()
    for i, r in enumerate(rosters):
        offer = r.manifest()
        spec = r.load(offer)
        require(2 <= r.COUNT <= 20 and r.prefix == f"{stem}{i:03d}" and r.SOURCE == source
                and r.MODEL == MODEL and r.ROUTES == {MODEL: ROUTE} and r.MAX_TOKENS == 16384
                and r.CAP_MICROUSD == CAP and offer["terms_sha256"] == TERMS
                and offer["revisions"] == {MODEL: MODEL + "-20261218"},
                "unapproved Muse binding")
        _check_block(pack, r, draws)
        row = dict(batch=spec.batch_id, prefix=r.prefix, model=MODEL, route=ROUTE, repeat=1, slots=r.COUNT)
        for start, stop in windows(r.COUNT):
            requests = [[spec.batch_id, j, case["scenario_id"], arm["model"], repeat, CAP]
                        for j, (case, arm, repeat) in enumerate(spec.slots[start:stop], start)]
            require(requests == [[spec.batch_id, j, f"{r.prefix}-s{j+1}", MODEL, 1, CAP]
                                 for j in range(start, stop)], "assignment drift")
            doc, summary = receipts.prepare(f"{r.ID}-{start}-{stop}", requests)
            files[f"{r.prefix}-{start}-{stop}.json"] = (json.dumps(doc, indent=2, sort_keys=True) + "\n").encode()
            row["canary" if start == 0 else "held"] = dict(summary, start=start, stop=stop)
        batches.append(row)
    review = ranked.wire_bytes(dict(card=card, source=source, stem=stem, roster=pin, status="review_only",
                                    manifest=ranked.digest(manifest), batches=batches))
    return review, files, _disabled_sql(review, card, stem, source, count, len(batches), len(files))


def _disabled_sql(review, card, stem, source, count, blocks, scopes):
    """Use the pinned 756/757 guards with 832-style sanitized inventory, one turn and no opening."""
    raw = TEMPLATE.read_bytes()
    require(sha256(raw).hexdigest() == TEMPLATE_SHA256, "reviewed registration template changed")
    template = raw.decode()
    # Use complete reviewed sections. Do not inherit the other provider's vault exception
    # or any enable command. Two equal-size scopes in a four-slot batch must remain distinct.
    def section(start, end):
        return template[template.index(start):template.index(end, template.index(start))]

    header = section("BEGIN;\n", "  mini constant text")
    header = header.replace("2656fc9e458790ebd1b20d0c38585326c1fa2cb2", source)
    header = header.replace("UNIQUE(batch_id,slot_count)", "UNIQUE(batch_id,purpose)")
    body = section("  -- Insert before", "  mini_gate") + section("  raw bytea;", "  SELECT decode(wire_hex")
    inventory = section("  IF NOT EXISTS (SELECT FROM public.collection_selected_slots)", "    model_id := CASE")
    inventory = inventory.replace("repeat integer,canary", "repeat integer,slots integer,canary")
    roster = section("    caps :=", "           (CASE WHEN r.i")
    roster += f"           '{stem}'||lpad((r.i-1)::text,3,'0'),model_id,route_id,1)\n"
    roster += "       OR r.slots IS NULL OR r.slots NOT BETWEEN 2 AND 20\n"
    roster += section("    THEN RAISE EXCEPTION 'audience scope invalid block", "  -- Mini's general route")
    roster = roster.replace("r.i<=2 AND w.first_slot=0", "false").replace("2,18))", "2,r.slots-2))")
    roster = roster.replace("WHERE w.x @>", "WHERE w.n>0 AND w.x @>")
    roster = roster.replace("generate_series(1,20)", "generate_series(1,r.slots)")
    roster = roster.replace("THEN total<>20',r.batch", "THEN total<>%s',r.batch,r.slots")
    roster = roster.replace("BETWEEN 0 AND 19", "BETWEEN 0 AND %s").replace(
        "r.batch,model_id,r.prefix", "r.batch,r.slots-1,model_id,r.prefix")
    # Replace whole numeric literals in one pass. A scope count of 48 and a slot
    # count of 480 are distinct, including when a new count matches an old one.
    totals = {"24": blocks, "48": scopes, "480": count, "1464000": count * CAP, "1903200": count * TARGET}
    roster = re.sub(r"<>([0-9]+)\b", lambda m: f"<>{totals[m[1]]}", roster)
    roster = roster.replace("~ '^AS[MN](0[0-9]|1[01])-s1$'", f"=ANY(ARRAY(SELECT '{stem}'||lpad(n::text,3,'0')"
                            f"||'-s1' FROM generate_series(0,{blocks - 1}) n))")
    guards = section("  FOR fn,expected", ",\n    ('public.collection_dispatch_vault_reservation_v1")
    guards += section("\n  ) AS target(target_fn,n)", "      IF fn='public.collection_dispatch_vault_reservation_v1")
    guards += "      anchor := last_pin; revised := suffix||','||last_pin;\n"
    guards += section("      IF cardinality(string_to_array(body,anchor))", "1+CASE")
    guards += "1+expected\n"
    guards += section("          OR (patched<>body", "  UPDATE arena_ops.approved_scopes")
    guards = guards.replace("WHERE batch_id=ANY(batches))<>24", f"WHERE batch_id=ANY(batches))<>{blocks}")
    guards = guards.replace(" %')<>48", f" %')<>{scopes}")
    title = f"Muse {stem} ({card})"
    # Card and stem are allowlisted before interpolation. The inventory consists only of
    # batch and receipt commitments plus the count, route, source and scope boundaries.
    require(b"$" not in review, "unexpected review data")
    sql = f"""-- {title}. Register {count} slots, {scopes} disabled scopes. No selection or opening.
{header}  model_id constant text := '{MODEL}';
  route_id constant text := '{ROUTE}';
  slot_cap constant bigint := {CAP};
  caps jsonb; routes jsonb; zero_prices jsonb;
{body}  raw := convert_to($pins${review.decode()}$pins$,'UTF8');
  IF encode(sha256(raw),'hex') IS DISTINCT FROM '{sha256(review).hexdigest()}'
  THEN RAISE EXCEPTION 'Muse registration digest mismatch'; END IF;
  doc := convert_from(raw,'UTF8')::jsonb;
  IF doc->>'card' IS DISTINCT FROM '{card}' OR doc->>'status' IS DISTINCT FROM 'review_only'
     OR doc->>'source' IS DISTINCT FROM source_commit OR doc->>'stem' IS DISTINCT FROM '{stem}'
     OR jsonb_array_length(doc->'batches') IS DISTINCT FROM {blocks}
  THEN RAISE EXCEPTION 'Muse registration differs'; END IF;
{inventory}{roster}{guards}END $release$;
DROP TABLE pg_temp.eval_1137_windows;
COMMIT;
"""
    return (sql.replace("eval_1137_", "eval_muse_").replace("Audience scope (audience-scope-2026-12-25)", title)
            .replace("audience scope", f"Muse {stem}").replace("a.enabled AND NOT w.opening", "a.enabled")
            .replace("WHERE a.enabled) NOT IN (0,2)", "WHERE a.enabled)<>0"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    for field in ("card", "source", "stem", "pin"):
        parser.add_argument("--" + field, required=True)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--expected-review")
    args = parser.parse_args(argv)
    try:
        out = args.out.resolve()
        require(not args.out.is_symlink() and not any((p / ".git").exists() for p in (out, *out.parents)),
                "output must stay private")
        review, files, sql = plan(args.pack, card=args.card, stem=args.stem, source=args.source,
                                  pin=args.pin, count=args.count)
        digest = sha256(review).hexdigest()
        if args.expected_review is None:
            out.mkdir(mode=0o700)
            for name, data in files.items():
                receipts._publish(out / name, data)
            receipts._publish(out / "review.json", review)
        else:
            require(not out.stat().st_mode & 0o077 and args.expected_review == digest
                    and read_file(out / "review.json") == review,
                    "changed review")
            require({p.name for p in out.iterdir()} == set(files) | {"review.json"}
                    and receipts.review([out / f for f in files])["slot_count"] == args.count
                    and all(read_file(out / f) == data for f, data in files.items()), "changed receipts")
            receipts._publish(out / "registration.sql", sql.encode())
    except (ValueError, OSError, KeyError, TypeError, RecursionError):
        parser.error("Private pack, native roster, output or reviewed receipts failed verification.")
    print(json.dumps(dict(review_sha256=digest, scopes=len(files), slots=args.count,
                          max_spend_microusd=args.count * CAP, max_target_microusd=args.count * TARGET,
                          enabled=0, sql_sha256=sha256(sql.encode()).hexdigest())))


if __name__ == "__main__":
    main()
