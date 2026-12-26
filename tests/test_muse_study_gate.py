"""Two generated release gates per Muse study. Synthetic requests and a disposable ledger only."""
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import pytest

from lab_arena import collection_base_skills as skills
from scripts import muse_study_gate as gate, muse_study_registration as registration
from scripts.collection_queue_receipts import prepare
from tests.test_muse_study_registration import synthetic

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
PROOF = dict(export="a" * 64, receipts="b" * 64, provider=640, target=832)


@pytest.fixture(scope="module")
def merged():
    path, = SCRIPTS.glob("1236-*.sql")
    return path.read_text()


def test_pins_match_a_reviewed_handwritten_gate(merged):
    """909 was opened by hand. The generator has to find the same scopes, batches and source."""
    hand = (SCRIPTS / "1237-open-tc000-counteroffer.sql").read_text()
    sql = gate.render(merged, pilot_blocks=6, stage="pilot")
    pins = set(re.findall("'([0-9a-f]{40}|[0-9a-f]{64})'", hand))
    opening = json.loads(merged.split("$pins$")[1])["batches"][0]["canary"]["scope_sha256"]
    assert opening in pins and pins - {opening} <= set(re.findall("'([0-9a-f]{40}|[0-9a-f]{64})'", sql))
    for guard in re.findall(r"\('(public\.\S+)'::regprocedure,\d\)", hand):
        assert guard in sql
    assert "@" not in sql and re.findall(r"UPDATE (\S+)", sql) == ["arena_ops.approved_scopes"]


def test_stages_split_every_window_once(merged):
    plan, _, _ = gate.load(merged)
    first = gate.render(merged, pilot_blocks=6, stage="pilot")
    main = gate.render(merged, pilot_blocks=6, stage="main", evidence=PROOF)
    assert "chosen := scopes[1:12];" in first and "chosen := scopes[13:];" in main
    assert "IS DISTINCT FROM 120\n" in first and "IS DISTINCT FROM 1200\n" in main
    assert "already has activity" in first and "already has activity" not in main
    for check in ("signed_jobs<>120 OR signed_slots<>120 OR generations<>120", "a.changed_count=s.slot_count",
                  "collection_evaluation_canary_complete_v1", "collection_verified_generator_bill_v1(j.job_id)",
                  "collection_pool_target_v1", "signed_digest IS DISTINCT FROM verified_receipts",
                  "verified_provider constant bigint := 640;", "verified_target constant bigint := 832;",
                  "j.network='finney' AND j.netuid=71"):
        assert check in main and check not in first
    assert plan["source"] in first and plan["source"] in main


def test_main_keeps_every_evidence_condition_of_the_latest_handwritten_gate(merged):
    hand = (SCRIPTS / "1255-ec-main-after-pairs.sql").read_text()
    query = hand.split("AND j.attempt=1", 1)[1].split("IF signed_jobs", 1)[0]
    flat = " ".join(gate.render(merged, pilot_blocks=6, stage="main", evidence=PROOF).split())
    conditions = [" ".join(c.split()) for c in re.split(r"\s+AND\s+", query) if c.strip()]
    assert len(conditions) == 33
    for condition in conditions:
        assert condition.rstrip(";") in flat, condition


@pytest.mark.parametrize("change", [
    dict(pilot_blocks=0), dict(pilot_blocks=66), dict(pilot_blocks=True), dict(stage="both"),
    dict(evidence=PROOF), dict(stage="main"), dict(stage="main", evidence=dict(PROOF, receipts="x")),
    dict(stage="main", evidence=dict(PROOF, target=640)), dict(stage="main", evidence=dict(PROOF, provider=0)),
    dict(stage="main", evidence=dict(PROOF, target=10**9))])
def test_missing_or_implausible_input_is_refused(merged, change):
    with pytest.raises(ValueError):
        gate.render(merged, **(dict(pilot_blocks=6, stage="pilot") | change))


def test_changed_inventory_is_refused(merged):
    for old, new in (('"stem":"TC"', '"stem":"EC"'), ('"stem":"TC"', '"stem":"ZZ"'), ('"repeat":1', '"repeat":2'),
                     ('"slots":20', '"slots":19')):
        assert old in merged
        with pytest.raises(ValueError):
            gate.render(merged.replace(old, new, 1), pilot_blocks=6, stage="pilot")


@pytest.mark.parametrize("stem, registered, opened, blocks, pilot", [
    ("RG", "1258-register-muse-commitment-rights-disabled.sql", "1259-open-commitment-rights-pilot.sql", 144, 16),
    ("BN", "1261-register-muse-missing-terms-disabled.sql", "1262-open-missing-terms-pilot.sql", 57, 9)])
def test_merged_pilot_is_the_generated_gate(stem, registered, opened, blocks, pilot):
    """1003 and 1008. The merged file has to be exactly what the generator prints from the merged registration."""
    registered = (SCRIPTS / registered).read_text()
    plan, _, _ = gate.load(registered)
    assert plan["stem"] == stem and plan["source"] == getattr(skills, f"MUSE_{stem}_SOURCE")
    assert plan["roster"] == getattr(skills, f"MUSE_{stem}_PIN") and len(plan["batches"]) == blocks
    for i, row in enumerate(plan["batches"]):
        for part, start, stop in (("canary", 0, 2), ("held", 2, 20)):
            _, summary = prepare(f"base-skills-muse-{stem.lower()}{i:03d}-{start}-{stop}", [
                [row["batch"], slot, f"{stem}{i:03d}-s{slot+1}", registration.MODEL, 1, registration.CAP]
                for slot in range(start, stop)])
            assert row[part] == dict(summary, start=start, stop=stop)
    opening = (SCRIPTS / opened).read_text()
    assert opening == gate.render(registered, pilot_blocks=pilot, stage="pilot")
    assert f"IS DISTINCT FROM {20 * pilot}\n" in opening and f"chosen := scopes[1:{2 * pilot}];" in opening


def test_missing_terms_main_pins_the_verified_pilot():
    """1008. The export, receipts and bills of its 180 pilot calls, verified away from the ledger."""
    registered = (SCRIPTS / "1261-register-muse-missing-terms-disabled.sql").read_text()
    main = (SCRIPTS / "1263-open-missing-terms-main.sql").read_text()
    assert main == gate.render(registered, pilot_blocks=9, stage="main", evidence=dict(
        export="7e00f030c4abe151f86ca2ffff754d74b26981794cd80057a3090c89697ecc6e",
        receipts="0bac3fbbcacdaa80193cb5497b28b121899bebcc1ba49fa512566ba940531791", provider=427024, target=555216))
    assert "IS DISTINCT FROM 960\n" in main and "chosen := scopes[19:];" in main


def check_two_gates(p, claim, settle, ledger_fingerprints):
    """Pilot, evidence, then main, on the migrated disposable ledger."""
    with TemporaryDirectory() as tmp:
        options = synthetic(Path(tmp), sizes=(20, 20, 20), stem="RG")
        _, _, disabled = registration.plan(Path(tmp), **options)
    plan, _, _ = gate.load(disabled)
    rows, model = plan["batches"], registration.MODEL

    def migrate(sql):
        with closing(p.driver.connect(**p.dsn)) as db, db.cursor() as cur:
            db.autocommit = True
            cur.execute("SET ROLE rate_test_migrator")
            cur.execute(sql)

    def window(i, part, apply=False):
        b, w = rows[i], rows[i][part]
        doc, summary = prepare(f"base-skills-muse-{b['prefix'].lower()}-{w['start']}-{w['stop']}", [
            [b["batch"], s, f"{b['prefix']}-s{s+1}", model, 1, registration.CAP] for s in range(w["start"], w["stop"])])
        assert summary["scope_sha256"] == w["scope_sha256"]
        with closing(p.driver.connect(**p.dsn)) as db, db, db.cursor() as cur:
            cur.execute("SET LOCAL ROLE arena_queue_priority")
            cur.execute("SELECT arena_ops.prioritize_registered_draws(%s,%s)",
                        (json.dumps(doc, indent=2, sort_keys=True) + "\n", apply))
            return cur.fetchone()[0]

    def take(i):
        b = rows[i]
        return claim(b["batch"], plan["source"], [f"{b['prefix']}-s{j+1}" for j in range(20)], [model] * 20,
                     {model: registration.CAP}, {model: b["route"]}, model)

    enabled = "SELECT count(*) FROM arena_ops.approved_scopes WHERE purpose LIKE 'Muse RG %%' AND enabled"
    first = gate.render(disabled, pilot_blocks=1, stage="pilot")
    with pytest.raises(p.driver.Error, match="RG original scopes"):
        migrate(first)
    migrate(disabled)
    with pytest.raises(p.driver.Error, match="RG stage differs"):
        migrate(gate.render(disabled, pilot_blocks=1, stage="main", evidence=PROOF))
    for _ in range(2):
        migrate(first)
        assert p.sql(enabled, (), owner=True) == 2
    with pytest.raises(p.driver.Error, match="receipt is not approved"):
        window(1, "canary")
    # Both windows of the block are selected together. The claim path still holds slots 2 to 19.
    assert window(0, "canary", True)["changed_count"] == 2 and window(0, "held", True)["changed_count"] == 18
    with pytest.raises(p.driver.Error, match="already has activity"):
        migrate(first)
    # With all 20 slots selected, each layer still holds slots 2 to 19 until both opening bills settle.
    # Earlier checks leave three of this ledger's four lanes busy, so one call runs at a time here.
    def open_slots():
        return p.sql("SELECT jsonb_agg(jsonb_build_array(reason,eligible_slots)) FROM "
                     "public.collection_evaluation_release_v1(%s)", (rows[0]["batch"],), owner=True)

    assert open_slots() == [["wave_open", [0, 1]]]
    for n in range(2):
        job = take(0)
        assert job["slot"] == n and job["attempt"] == 1 and take(0) is None
        assert open_slots() == [["wave_open", [1]] if n == 0 else ["required_canary", []]]
        with pytest.raises(p.driver.Error, match="canary bills are incomplete"):
            p.sql("INSERT INTO public.collection_jobs SELECT (jsonb_populate_record(j,jsonb_build_object("
                  "'job_id',gen_random_uuid(),'slot',2,'scenario_id',%s,'lease_token_hash',%s))).* "
                  "FROM public.collection_jobs j WHERE job_id=%s",
                  (f"{rows[0]['prefix']}-s3", "sha256:" + "7" * 64, job["job_id"]), owner=True)
        settle(job, rows[0]["route"], f"rg-pilot-{n}", roster=rows[0]["batch"], other_roster=rows[1]["batch"],
               plain_refused=True)
    assert open_slots() == [["wave_open", list(range(2, 20))]]
    main = gate.render(disabled, pilot_blocks=1, stage="main", evidence=PROOF)
    with pytest.raises(p.driver.Error, match="approved original activity"):
        migrate(main)
    for slot in range(2, 20):
        job = take(0)
        assert job["slot"] == slot and job["attempt"] == 1
        settle(job, rows[0]["route"], f"rg-pilot-{slot}", roster=rows[0]["batch"], other_roster=rows[1]["batch"],
               plain_refused=True)
    values = p.sql("SELECT jsonb_agg(d.receipt::text ORDER BY j.slot) FROM public.collection_jobs j "
                   "JOIN public.collection_vault_dispatches d USING(job_id) WHERE j.batch_id=%s",
                   (rows[0]["batch"],), owner=True)
    signed = sha256(",".join(sha256(v.encode()).hexdigest() for v in values).encode()).hexdigest()
    good = dict(PROOF, receipts=signed, provider=800, target=1040)
    for wrong in (PROOF, dict(good, provider=801), dict(good, target=1041), dict(good, receipts="c" * 64)):
        with pytest.raises(p.driver.Error, match="RG signed evidence"):
            migrate(gate.render(disabled, pilot_blocks=1, stage="main", evidence=wrong))
    ledger = ledger_fingerprints(p)
    for _ in range(2):
        migrate(gate.render(disabled, pilot_blocks=1, stage="main", evidence=good))
        assert p.sql(enabled, (), owner=True) == 6
    assert ledger_fingerprints(p) == ledger
    assert window(2, "canary")["action_counts"] == {"add": 2}
