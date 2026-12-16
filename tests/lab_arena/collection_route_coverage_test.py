"""Coverage inventory stays bound to the frozen P-panel registry."""

import pytest

from lab_arena import collection_p_panel_spec as p_spec
from lab_arena import p_panel_campaign as campaign
from lab_arena import ranked_campaign as ranked
from lab_arena.collection_route_coverage import route_coverage


def test_none_keeps_worker_selection_unknown_and_reports_known_candidates():
    report = route_coverage()

    assert report["worker_selected_batch_count"] is None
    assert report["selected_panel_registry_count"] is None
    assert report["selected_outside_panel_registry_count"] is None
    assert report["requested_model_gap_count"] == 4
    flash = report["models"][ranked.DEEPSEEK_V41_FLASH_1214]
    assert flash["worker_selected_batch_count"] is None
    assert flash["gap_batch_count"] is None
    assert set(flash["candidate_routes"]) == set(campaign.live_routes(ranked.DEEPSEEK_V41_FLASH_1214))
    assert flash["known_route_alternatives"] == flash["candidate_routes"]


def test_selected_flash_batch_exposes_only_unselected_frozen_route_inventory():
    stage = p_spec.PICK_STAGES["pareto"][0]
    batch = p_spec.batch_id(stage)
    model = ranked.DEEPSEEK_V41_FLASH_1214
    report = route_coverage({batch})
    flash = report["models"][model]

    assert flash["worker_selected_batch_count"] == 1
    assert flash["worker_selected_routes"] == [p_spec.stage_routes(stage)[model]]
    assert flash["gap_batch_count"] == flash["candidate_batch_count"] - 1
    assert flash["worker_selected_routes"][0] not in flash["known_route_alternatives"]
    assert set(flash["candidate_routes"]) == set(campaign.live_routes(model))


def test_empty_selection_reports_all_candidates_as_uncovered():
    report = route_coverage(set())

    assert report["worker_selected_batch_count"] == 0
    assert report["selected_panel_registry_count"] == 0
    for model in report["models"].values():
        assert model["worker_selected_batch_count"] == 0
        assert model["gap_batch_count"] == model["candidate_batch_count"]
        assert model["worker_selected_routes"] == []
        assert model["known_route_alternatives"] == model["candidate_routes"]


def test_non_panel_selection_is_counted_without_calling_it_unsupported():
    retired = p_spec.batch_id(p_spec.RETIRED_STAGES[0])
    ordinary = "pool-" + "0" * 64
    report = route_coverage({retired, ordinary})

    assert report["worker_selected_batch_count"] == 0
    assert report["selected_panel_registry_count"] == 1
    assert report["selected_outside_panel_registry_count"] == 1


def test_four_requested_model_gaps_are_explicit_and_do_not_guess_ids():
    report = route_coverage(set())
    gaps = report["requested_model_gaps"]

    assert [gap["label"] for gap in gaps] == [
        "Inkling Small", "Anthropic Haiku", "OpenAI Terra", "OpenAI Luna",
    ]
    assert gaps[0]["model"] == ranked.INKLING_SMALL
    assert "model" not in gaps[1]
    assert "model" not in gaps[2]
    assert gaps[3]["model"] == ranked.LUNA
    assert report["models"][ranked.INKLING_SMALL]["candidate_batch_count"] == 0
    assert report["models"][ranked.LUNA]["candidate_batch_count"] == 0


@pytest.mark.parametrize("selected", ["not-a-set", ["valid", 1]])
def test_selection_input_cannot_smuggle_non_batch_values(selected):
    with pytest.raises(TypeError):
        route_coverage(selected)
