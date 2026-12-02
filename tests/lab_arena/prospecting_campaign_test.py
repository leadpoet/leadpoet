from __future__ import annotations

import json

import pytest

from lab_arena import collection_programs as programs
from lab_arena.collection_pool import POOL_TERMS_BY_RATE, pool_target_microusd
from scripts.collection_program_schedule import RECOMMENDED_CAPS_MICROUSD
from scripts.prepare_prospecting_campaign import KIMI, CampaignError, _native_argv, plan_campaign


FAMILIES = ("P7", "P8", "P9", "P10")
PRIVATE_PATHS = [
    "--prompt", "/private/prompt.json",
    "--directory", "/private/pool",
    "--inputs", "/private/inputs",
    "--champion-repo", "/private/champion",
    "--poet-repo", "/private/poet",
]


def test_plan_is_deterministic_and_covers_registered_workflows():
    first = plan_campaign(
        families=FAMILIES,
        ordinal_start=400,
        ordinal_count=200,
        shard_index=0,
        shard_count=4,
    )
    second = plan_campaign(
        families=FAMILIES,
        ordinal_start=400,
        ordinal_count=200,
        shard_index=0,
        shard_count=4,
    )
    assert first == second
    assert first["ordinal_range"]["materialized_start"] == 400
    assert first["ordinal_range"]["materialized_count"] == 50
    assert first["totals"]["families"] == 4
    assert first["totals"]["slots"] > 0
    assert {row["family"] for row in first["matrix"]} == set(FAMILIES)
    assert all("conditional C4" in row["followup_policy"] for row in first["matrix"])
    assert "source/live" not in json.dumps(first).lower()


def test_shards_are_disjoint_and_cover_the_requested_new_range():
    plans = [
        plan_campaign(
            families=("P8",),
            ordinal_start=400,
            ordinal_count=200,
            shard_index=index,
            shard_count=4,
        )
        for index in range(4)
    ]
    ranges = [
        range(p["ordinal_range"]["materialized_start"], p["ordinal_range"]["materialized_start"] + p["ordinal_range"]["materialized_count"])
        for p in plans
    ]
    assert set().union(*map(set, ranges)) == set(range(400, 600))
    for left in range(len(ranges)):
        for right in range(left + 1, len(ranges)):
            assert set(ranges[left]).isdisjoint(ranges[right])


def test_reserved_development_ordinals_are_refused():
    with pytest.raises(CampaignError, match="reserved development"):
        plan_campaign(families=("P8",), ordinal_start=200, ordinal_count=200)


def test_shard_count_cannot_hide_empty_work():
    for shard_index in range(3):
        with pytest.raises(CampaignError, match="exceed the ordinal count"):
            plan_campaign(
                families=("P8",),
                ordinal_start=400,
                ordinal_count=2,
                shard_index=shard_index,
                shard_count=3,
            )


def test_model_and_followup_dimensions_are_explicit():
    plan = plan_campaign(families=("P9",), ordinal_start=400, ordinal_count=1)
    row = plan["matrix"][0]
    assert row["student"]["model"] == "thinkingmachines/inkling-2-mini"
    assert len(row["teachers"]["models"]) == 6
    assert row["student"]["slots"] == 16
    assert row["teachers"]["slots"] == 96


def test_only_native_supported_families_and_dimensions_are_allowed():
    with pytest.raises(CampaignError, match="one of P7"):
        plan_campaign(families=("P6",), ordinal_start=400, ordinal_count=1)
    with pytest.raises(SystemExit):
        _native_argv(
            [
                "--family",
                "P8",
                "--ordinal-start",
                "400",
                "--ordinal-count",
                "1",
                "--kimi",
                "include",
                *PRIVATE_PATHS,
                "--repea=4",
            ]
        )


def test_native_argv_is_a_disjoint_shard_and_pins_pilot_wedge():
    native = _native_argv(
        [
            "--family",
            "P8",
            "--ordinal-start",
            "400",
            "--ordinal-count",
            "200",
            "--shard-index",
            "1",
            "--shard-count",
            "4",
            "--recommended-caps",
            "--kimi",
            "include",
            *PRIVATE_PATHS,
        ]
    )
    assert native[-6:] == [
        "--ordinal-start",
        "450",
        "--ordinal-count",
        "50",
        "--family",
        "P8",
    ]
    assert "pilot-wedge" in native
    assert "--recommended-caps" in native
    assert "--kimi" not in native


def test_materialize_requires_an_explicit_kimi_decision():
    with pytest.raises(SystemExit):
        _native_argv(["--family", "P8", *PRIVATE_PATHS])
    with pytest.raises(CampaignError, match="cannot drop Kimi"):
        _native_argv(["--family", "P8", "--kimi", "exclude", *PRIVATE_PATHS])
    assert KIMI in programs.TEACHERS


def test_ordinals_reuse_the_registered_patterns():
    plan = plan_campaign(families=FAMILIES, ordinal_start=400, ordinal_count=200)
    assert "adds no new patterns" in plan["ordinal_range"]["pattern_note"]
    for row in plan["matrix"]:
        registered = programs.sandbox(row["family"])["patterns"]
        assert row["case_patterns"] == {"registered": registered, "covered": registered, "new": 0}


def test_plan_reports_spend_ceilings_from_native_caps():
    plan = plan_campaign(families=("P9",), ordinal_start=400, ordinal_count=1)
    ceiling = plan["spend_ceiling"]
    draws = 1 * 2 * 8  # one ordinal, brief/review, eight repeats per model
    expected = draws * RECOMMENDED_CAPS_MICROUSD[programs.INKLING_STUDENT] + draws * sum(
        RECOMMENDED_CAPS_MICROUSD[model] for model in programs.TEACHERS
    )
    assert ceiling["miner_spend_ceiling_microusd"] == expected
    assert ceiling["kimi"]["draws"] == draws
    assert ceiling["kimi"]["ceiling_microusd"] == draws * RECOMMENDED_CAPS_MICROUSD[KIMI]
    assert set(ceiling["by_model"]) == {programs.INKLING_STUDENT, *programs.TEACHERS}
    assert ceiling["reward_target_ceiling_microusd_by_rate_bps"] == {
        str(rate): pool_target_microusd({"reward_rate_bps": rate}, expected)
        for rate in POOL_TERMS_BY_RATE
    }
    assert "C4" in ceiling["excludes"]
