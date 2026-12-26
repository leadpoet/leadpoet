"""Rebuild every EC window from the immutable disabled inventory. No private material."""
from hashlib import sha256
import json
from pathlib import Path
import re

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def check_step(number, previous, pending, count, additions, cost, target, signed, proof):
    registration, = SCRIPTS.glob("1240-*.sql")
    raw = registration.read_bytes().split(b"$pins$")[1]
    plan = json.loads(raw)
    source, = SCRIPTS.glob(f"{number}-*.sql")
    script = source.read_text()
    assert f"-- Signed native export {proof}\n" in script
    assert sha256(raw).hexdigest() in script and plan["source"] in script
    rows = plan["batches"]
    assert len(rows) == 130
    for label, positions, n in (("prior", previous, count), ("next", pending, additions)):
        segment = script.split(f"{label}_scopes constant text[] := ARRAY[", 1)[1].split("];", 1)[0]
        expected = [rows[i][k] for i,k in positions]
        assert re.findall(r"'([a-f0-9]{64})'", segment) == [s["scope_sha256"] for s in expected]
        assert sum(s["slot_count"] for s in expected) == n
    assert not set(previous).intersection(pending)
    material = [f'{b["prefix"]}:{k}:{b[k]["scope_sha256"]}:{b[k]["slot_count"]}:{b[k]["max_spend_microusd"]}'
                for b in rows for k in ("canary", "held")]
    batches = [b["prefix"] + ":" + b["batch"] for b in rows]
    for strings in (material,batches):
        assert sha256("|".join(strings).encode()).hexdigest() in script
    assert f"verified_receipts constant text := '{signed}'" in script
    assert f"verified_provider constant bigint := {cost};" in script
    assert f"verified_target constant bigint := {target};" in script
    assert f"signed_jobs<>{count} OR signed_slots<>{count} OR generations<>{count}" in script
    assert f"WHERE scope_sha256=ANY(next_scopes))<>{additions}" in script
    reads, write = script.split("UPDATE arena_ops.approved_scopes")
    assert "SET enabled=true WHERE scope_sha256=ANY(next_scopes) AND NOT enabled;" in write
    for check in ("collection_evaluation_canary_complete_v1", "collection_verified_generator_bill_v1",
                  "collection_standing_route_slots", "collection_selected_slots", "priority_audit",
                  "collection_pool_target_v1", "signed_digest IS DISTINCT FROM verified_receipts",
                  "provider_sum IS DISTINCT FROM verified_provider", "target_sum IS DISTINCT FROM verified_target"):
        assert check in reads


def test_second_window():
    check_step(1246, [(0, "canary")], [(0, "held")] + [(n, "canary") for n in range(1,10)],
               2, 36, 6435, 8367,
               "d60d5534ee3d7197b163cc6f761d2b875f59bd2da0197ab21abceee49e2c023f",
               "0f40d767077b23e051ee52db1d99b40b19529f72bccd12d550bca55b92cbb464")


def test_excluded_remainders():
    checks = [(0, "canary"), (0, "held")] + [(i, "canary") for i in range(1, 10)]
    check_step(1247, checks, [(n, "held") for n in range(1, 10)], 38, 162, 120891, 157176,
               "373feb30d27fb3ca9d831240e1d70a8bc00d913dbd069a3747fbf18d2712af87",
               "7afb8cf26394e156e7b47caca5ec67164cfc2a6fd46305bfb3de6a8c15d808f6")
    sql, = SCRIPTS.glob("1247-*.sql")
    text = sql.read_text()
    assert text.count("j.slot BETWEEN 0 AND CASE WHEN b.scenario_ids->>0='EC000-s1' THEN 19 ELSE 1 END") == 2
    assert "cardinality(observed)<>10" in text


def test_original_main_pairs_only():
    pilot = [(0,"canary"),(0,"held")] + [(i,"canary") for i in range(1,10)] + [(i,"held") for i in range(1,10)]
    check_step(1254, pilot, [(n,"canary") for n in range(10,130)], 200, 240, 622097, 808821,
               "d6e3358d44b4f620cc6fc6373c0b3a7fbfead91c15de4665d417d5ce4b05f4a1",
               "0f0676c930c72da19f6f54036c9195d9d715219c616b9652f3aafe7f70d46a59")
    sql, = SCRIPTS.glob("1254-*.sql")
    text = sql.read_text()
    assert text.count("j.slot BETWEEN 0 AND 19")==2
    assert "cardinality(observed)<>10" in text


def test_only_after_full_pilot_and_every_original_pair():
    pilot = [(0,"canary"),(0,"held")] + [(i,"canary") for i in range(1,10)] + [(i,"held") for i in range(1,10)]
    previous = pilot + [(i,"canary") for i in range(10,130)]
    check_step(1255, previous, [(n,"held") for n in range(10,130)], 440, 2160, 1362096, 1770924,
               "0bbcc6ebf5f8ea01056e14ce1aa2d29a318c63a349206852c0dcc20408e95197",
               "a6e458fbcd8b993d448e819a974028593a185eb5f8056c2bda6a057e513c6252")
    sql, = SCRIPTS.glob("1255-*.sql")
    text = sql.read_text()
    pilot_names=",".join(f"'EC{i:03d}'" for i in range(10))
    assert text.count(f"j.slot BETWEEN 0 AND CASE WHEN left(b.scenario_ids->>0,5) IN ({pilot_names}) THEN 19 ELSE 1 END")==2
    assert "cardinality(observed)<>130" in text
    assert "scope_sha256=ANY(next_scopes))<>2160" in text
