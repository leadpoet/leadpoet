from __future__ import annotations

import json

import pytest

from scripts.prepare_prospecting_campaign import CampaignError, _native_argv, plan_campaign


FAMILIES = ("P7", "P8", "P9", "P10")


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
            "--prompt",
            "/private/prompt.json",
            "--directory",
            "/private/pool",
            "--inputs",
            "/private/inputs",
            "--champion-repo",
            "/private/champion",
            "--poet-repo",
            "/private/poet",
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
