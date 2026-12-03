from __future__ import annotations

import json

import pytest

from lab_arena import collection_programs as programs
from lab_arena.collection_pool import POOL_TERMS_BY_RATE, pool_target_microusd
from scripts.collection_program_schedule import RECOMMENDED_CAPS_MICROUSD
from scripts.prepare_prospecting_campaign import KIMI, CampaignError, main, plan_campaign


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


def test_only_native_supported_families_are_allowed():
    with pytest.raises(CampaignError, match="one of P7"):
        plan_campaign(families=("P6",), ordinal_count=1)


def test_plan_requires_explicit_size(tmp_path):
    path = tmp_path / "plan.json"
    with pytest.raises(SystemExit):
        main(["plan", "--family", "P8", "--output", str(path)])
    assert not path.exists()


@pytest.fixture
def preview(tmp_path, capsys):
    path = tmp_path / "plan.json"
    assert main(["plan", "--family", "P8", "--family", "P10", "--ordinal-count", "9",
                 "--shard-index", "1", "--shard-count", "2", "--output", str(path)]) == 0
    receipt = json.loads(capsys.readouterr().out)
    return path, receipt["plan_sha256"]


@pytest.mark.parametrize("command", ["publish", "materialize"])
def test_publish_uses_only_the_reviewed_shard(preview, monkeypatch, command):
    path, digest = preview
    calls = []
    def native(argv):
        calls.append(argv)
        return 0
    monkeypatch.setattr("scripts.collection_program_schedule.cli", native)
    assert main([command, "--plan", str(path), "--plan-sha256", digest,
                 "--kimi", "include", *PRIVATE_PATHS]) == 0
    assert calls == [[*PRIVATE_PATHS, "--recommended-caps", "pilot-wedge",
                      "--ordinal-start", "404", "--ordinal-count", "5",
                      "--family", "P8", "--family", "P10"]]


def test_publish_refuses_changed_inputs_before_calling_native(preview, monkeypatch):
    path, digest = preview
    monkeypatch.setattr("scripts.collection_program_schedule.cli", lambda _: pytest.fail("published"))
    argv = ["publish", "--plan", str(path), "--plan-sha256", digest, "--kimi", "include", *PRIVATE_PATHS]
    for override in (["--ordinal-count", "200"], ["--family", "P9"], ["--repea=4"]):
        with pytest.raises(SystemExit):
            main(argv + override)
    with pytest.raises(SystemExit):
        main(["materialize", "--family", "P8", "--kimi", "include", *PRIVATE_PATHS])
    with pytest.raises(SystemExit):
        main(["publish", "--plan", str(path), "--kimi", "include", *PRIVATE_PATHS])
    with pytest.raises(SystemExit):
        main(["publish", "--plan", str(path), "--plan-sha256", digest, *PRIVATE_PATHS])
    assert main(["publish", "--plan", str(path), "--plan-sha256", digest,
                 "--kimi", "exclude", *PRIVATE_PATHS]) == 2
    assert KIMI in programs.TEACHERS
    saved = json.loads(path.read_text())
    saved["ordinal_range"]["materialized_count"] = 200
    path.write_text(json.dumps(saved))
    assert main(argv) == 2
    path.write_text(json.dumps(plan_campaign(families=("P9",), ordinal_count=200)))
    assert main(argv) == 2


def test_publish_rejects_drifted_caps_and_unreadable_plans(preview, monkeypatch):
    path, digest = preview
    monkeypatch.setattr("scripts.collection_program_schedule.cli", lambda _: pytest.fail("published"))
    argv = ["publish", "--plan", str(path), "--plan-sha256", digest, "--kimi", "include", *PRIVATE_PATHS]
    monkeypatch.setitem(RECOMMENDED_CAPS_MICROUSD, KIMI, RECOMMENDED_CAPS_MICROUSD[KIMI] + 1)
    assert main(argv) == 2
    for invalid in ("{", "null", "{}", "[]"):
        path.write_text(invalid)
        assert main(argv) == 2
    path.unlink()
    assert main(argv) == 2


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
