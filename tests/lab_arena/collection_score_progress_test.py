import pytest

from scripts.collection_score_progress import progress

PLAN = dict(models=["slow", "fast"], families={"contact": ["x", "y"]}, started_at="2026-12-15T00:00:00Z")
END = "2026-12-15T02:00:00Z"


def grade(model, family, variant, status="pass", time="01:30"):
    return dict(model=model, family=family, variant=variant, status=status, subskill="contact",
                request_id=model + family + variant, finished_at=f"2026-12-15T{time}:00Z")


def test_no_fast_model_can_hide_a_missing_family_or_inflate_completions():
    rows = [grade("fast", "x", "a", time="00:12"), grade("fast", "x", "b", "proof"),
            grade("slow", "y", "b", "pending"), grade("slow", "y", "a"),
            grade("slow", "x", "a", "transport_failure")]
    result = progress(PLAN, [*rows, rows[0]], as_of=END)
    assert result["hours_left"] is None and result["cells_without_rate"] == [["slow", "contact"]]
    assert result["scored_per_hour"] == 1
    fast, slow = result["cells"]
    assert fast["planned"] == 2 and fast["scored"] == 1 and fast["passed"] == 0
    assert slow["planned"] == slow["unresolved"] == 2 and slow["scored"] == 0
    assert slow["pending"] == slow["transport_failure"] == slow["missing_variants"] == 1


def test_last_variant_sets_pair_time_and_slowest_cell_sets_eta():
    rows = [grade(m, "x", v) for m in PLAN["models"] for v in "ab"]
    rows += [grade("fast", "y", v, time="00:40") for v in "ab"]
    result = progress(PLAN, rows, as_of=END)
    assert result["scored_per_hour"] == 2 and result["hours_left"] == 1
    assert [x["passed"] for x in result["cells"]] == [2, 1]


@pytest.mark.parametrize("change", [dict(status="wrong"), dict(variant="b"), dict(request_id="retry"),
                                    dict(family="new"), dict(status="unknown"), dict(finished_at="2026-12-16T00:00:00Z")])
def test_no_retry_identity_collision_or_foreign_grades(change):
    row = grade("fast", "x", "a")
    with pytest.raises(ValueError):
        progress(PLAN, [row, {**row, **change}], as_of=END)
