"""Migration 1049 pins both signed pairs before opening two specific tails."""
from pathlib import Path
import re

from lab_arena import collection_base_skills as skills
from lab_arena.collection_experiment import load_experiment
from scripts import collection_scorecard as planner


ROOT = Path(__file__).resolve().parents[2]
MIGRATION = ROOT / "scripts" / "1049-approve-intellect-remainders.sql"
RECEIPT_DIGEST = "88c47c8f29f7a67619dc9659e20ce1dc15e7aa0b9dd4bd273deb18ad7dfe5cf4"


def test_1049_opens_only_reviewed_remainders_after_exact_signed_canaries():
    sql = MIGRATION.read_text()
    for roster,digest in (
        (skills.INTELLECT_I15_ROSTERS[0], RECEIPT_DIGEST),
        (skills.INTELLECT_ROSTERS[4], "ae042de43739dbe9f03cd0231c5baff8496741e2c33ba2edf44e0666cd45938e"),
    ):
        spec = load_experiment(roster.manifest(), "")
        pins = [roster.batch_id(), planner.plan(spec, 0)["scope_sha256"],
                planner.plan(spec, 2)["scope_sha256"], digest]
        assert sql.count(digest) == 1
        row = f"('{roster.prefix}',{roster.COUNT}," + ",".join(repr(p) for p in pins) + ")"
        assert row in "".join(sql.split())
    assert sql.count("'pool-") == 2
    assert "(v_count-2)*20000" in sql
    assert "'primeintellect/mxfp8'" in sql and "'23a0d71f0c4a70909e9f1096a3dff54cbb32eeb9'" in sql
    assert sql.count("UPDATE arena_ops.approved_scopes a SET enabled=true") == 1
    for unrelated_prefix in ("I00326", "I03326", "I06326"):
        assert unrelated_prefix not in sql

    # The opening requires the exact only-two state, two selected slots, a full
    # settled canary check, signed response binding and the pinned ordered digest.
    for required in (
        "WHERE purpose LIKE registered)<>2",
        "WHERE batch_id=v_batch)<>2",
        "slot NOT IN (0,1) OR work_rank<>0 OR draw_cap<>20000",
        "collection_evaluation_canary_complete_v1(v_batch)",
        "public.collection_verified_generator_bill_v1(j.job_id) IS NULL",
        "d.receipt#>>'{document,request_sha256}'=c.request_hash",
        "d.receipt#>>'{document,response_sha256}'=r.response_hash",
        "signed_jobs<>2 OR signed_digest IS DISTINCT FROM v_receipt_digest",
        "UPDATE arena_ops.approved_scopes a SET enabled=true",
        "changed<>1",
        "WHERE purpose LIKE registered AND enabled)<>2",
    ):
        assert required in sql

    assert re.search(r"SET enabled=true\s+WHERE NOT a\.enabled AND a\.scope_sha256=v_remainder_scope", sql)
    for forbidden in (
        "INSERT INTO public.collection_selected_slots",
        "INSERT INTO public.collection_jobs",
        "INSERT INTO public.collection_batches",
        "INSERT INTO public.collection_evaluation_rosters",
        "CREATE OR REPLACE FUNCTION public.collection_evaluation_canary_complete_v1",
        "prioritize_registered_draws(",
    ):
        assert forbidden not in sql
