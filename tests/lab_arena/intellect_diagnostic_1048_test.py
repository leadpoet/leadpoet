"""Migration 1048's scope and signed-predecessor pins use public hashes only."""
from pathlib import Path
import re

from lab_arena import collection_base_skills as skills
from lab_arena.collection_experiment import load_experiment
from scripts import collection_scorecard as planner


ROOT = Path(__file__).resolve().parents[2]
MIGRATION = ROOT / "scripts" / "1048-approve-intellect-quote-diagnostic.sql"


def _array_block(sql, name):
    match = re.search(rf"{name} constant text\[\]\[\] := ARRAY\[(.*?)\n  \];", sql, re.S)
    assert match, f"missing {name} constants"
    return match.group(1)


def test_1048_enables_only_fresh_i03_i04_scopes_and_pins_predecessors():
    sql = MIGRATION.read_text()
    targets = _array_block(sql, "target_rows")
    listed_targets = re.findall(
        r"\['(I\d{5})','(pool-[0-9a-f]{64})',\s*'([0-9a-f]{64})',\s*'([0-9a-f]{64})'\]",
        targets,
    )
    rosters = {roster.prefix: roster for roster in skills.INTELLECT_ROSTERS}
    expected_targets = {}
    for prefix in ("I03326", "I04326"):
        roster = rosters[prefix]
        spec = load_experiment(roster.manifest(), "")
        expected_targets[prefix] = (
            roster.batch_id(),
            planner.plan(spec, 0)["scope_sha256"],
            planner.plan(spec, 2)["scope_sha256"],
        )
    assert {prefix: (batch, canary, remainder)
            for prefix, batch, canary, remainder in listed_targets} == expected_targets
    assert len(listed_targets) == 2
    assert sum(2 * rosters[prefix].CAP_MICROUSD for prefix in expected_targets) == 80_000
    assert "-- Enable only the two canary receipts; the two 8-slot tails stay disabled." in sql
    assert "changed<>2" in sql

    predecessors = _array_block(sql, "predecessor_rows")
    listed_predecessors = {
        prefix: (batch, digest)
        for prefix, batch, digest in re.findall(
            r"\['(I\d{5})','(pool-[0-9a-f]{64})',\s*'([0-9a-f]{64})'\]", predecessors
        )
    }
    roster_batches = {roster.prefix: roster.batch_id() for roster in skills.INTELLECT_ROSTERS}
    assert listed_predecessors == {
        "I00326": (roster_batches["I00326"], "411c10789b5f096dcb82482b12b7766de1d6d1ef8dee3abc7e62a8c14556f275"),
        "I05326": (roster_batches["I05326"], "7bc794663fd9f1da64b2e0aef3f0d7303e4d275e11665909c8070d1fc8c561ff"),
        "I06326": (roster_batches["I06326"], "203e46d6bd4432b47bc94164fed124f1cc2131497c913ac03890398d3484e6ec"),
    }
    assert len(listed_predecessors) == 3
    assert "collection_evaluation_canary_complete_v1(predecessor_rows[1][2])" in sql
    assert "collection_evaluation_canary_complete_v1(predecessor_rows[2][2])" in sql
    assert "collection_evaluation_canary_complete_v1(predecessor_rows[3][2])" in sql
    assert "->>'cost_microusd'='13424'" in sql
    assert "target_rows[s.n][1],substr(target_rows[s.n][2],6,8)),2,40000,false)" in sql
    assert "j.finished_at IS NOT NULL AND j.artifact_sha256 IS NOT NULL" in sql


def test_1048_requires_unused_targets_and_only_updates_approved_scope_bits():
    sql = MIGRATION.read_text()
    assert "WHERE batch_id=ANY(target_batches)" in sql
    assert "FROM public.collection_selected_slots" in sql
    assert "FROM public.collection_jobs WHERE batch_id=ANY(target_batches)" in sql
    assert "FROM arena_ops.priority_audit" in sql and "WHERE applied" in sql
    assert "UPDATE arena_ops.approved_scopes a SET enabled=true" in sql
    assert "changed<>2" in sql and "<>28" in sql
    for forbidden in (
        "INSERT INTO public.collection_selected_slots",
        "INSERT INTO public.collection_jobs",
        "INSERT INTO public.collection_batches",
        "INSERT INTO public.collection_evaluation_rosters",
        "CREATE OR REPLACE FUNCTION public.collection_evaluation_canary_complete_v1",
        "CREATE FUNCTION public.collection_evaluation_canary_complete_v1",
        "prioritize_registered_draws(",
    ):
        assert forbidden not in sql
