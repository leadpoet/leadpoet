"""The launch roster and hosting terms are identical for both collection arms."""

import pytest

from lab_arena.collection_intake import MODELS
from scripts.run_locked_collection import load_batch
from tests.lab_arena.collection_judge_test import PROMPT


EXPECTED = {
    "moonshotai/kimi-k3.1-pro": "deepinfra/bf16",
    "deepseek/deepseek-v4-pro-0813": "deepinfra/fp8",
    "mistralai/mistral-large-4-0": "mistral/zdr",
    "qwen/qwen3.8-27b": "deepinfra/fp8",
    "nvidia/nemotron-3.5-super-vl": "deepinfra/fp4",
    "deepseek/deepseek-v4.1-flash-1017": "particle-ai/us/flex",
}


def test_collection_assigns_verified_models_in_order():
    assert MODELS == tuple(EXPECTED)


def test_batch_rejects_unverified_host_before_leasing_a_miner_key():
    routes = {
        **EXPECTED,
        "anthropic/claude-fable-5.2": "test",
        "openai/gpt-6.2-astra": "test",
    }
    batch = dict(
        mode="pilot",
        name="test",
        seed="seed",
        routes=routes,
        scenario_ids=["B1-s2027"],
        budgets_microusd=dict.fromkeys(EXPECTED, 10000),
        control_slots={},
        drift_slots={},
    )
    load_batch(batch, PROMPT)
    routes["deepseek/deepseek-v4-pro-0813"] = "together"
    with pytest.raises(ValueError, match="verified generator route"):
        load_batch(batch, PROMPT)


def test_capture_profile_does_not_reinterpret_historical_manifest_sources():
    from lab_arena.collection_workflow import (
        comparison_revisions,
        CHAMPION_REV,
        POET_REV,
        CORRECTION_CHAMPION_REV,
        TRAIN_ONLY_POET_REV,
        COMPARISON_CAPTURE,
    )

    assert comparison_revisions({}) == (CHAMPION_REV, POET_REV)
    assert comparison_revisions({"capture_version": COMPARISON_CAPTURE}) == (
        CORRECTION_CHAMPION_REV,
        TRAIN_ONLY_POET_REV,
    )
    for unrecognized in ("newest", None):
        with pytest.raises(ValueError, match="unknown comparison"):
            comparison_revisions({"capture_version": unrecognized})


SUCCESSORS = {
    "moonshotai/kimi-k3.1-pro": "baseten/fp8",
    "deepseek/deepseek-v4.1-flash-1017": "cohere/fp8",
}
FUNDED = {"scenario_id": "P10-s30000000", "source_sha256": "sha256:" + "a" * 64, "decision_sha256": "sha256:" + "b" * 64}


def test_new_standing_packs_pin_the_successor_and_registered_packs_keep_their_batch():
    from copy import deepcopy

    from lab_arena import collection_experiment as xp
    from lab_arena import collection_programs as v3
    from lab_arena.collection_intake import STANDING_SUCCESSOR_TAGS, standing_tag, standing_tag_approved
    from scripts.collection_program_schedule import _pack

    assert STANDING_SUCCESSOR_TAGS == SUCCESSORS
    doc = v3.program("C4", "P10", "review", source_kind="funded_failure")
    models = list(SUCCESSORS)
    new = _pack(doc, [FUNDED], models, dict.fromkeys(models, 180_000))
    assert new["routes"] == SUCCESSORS
    loaded = xp.load_experiment(new, PROMPT)
    # A pack signed before the reroute still loads, under the batch ID it was registered with.
    registered = deepcopy(new)
    registered["routes"] = {m: EXPECTED[m] for m in models}
    assert xp.load_experiment(registered, PROMPT).batch_id != loaded.batch_id
    for model in models:
        assert standing_tag(model) == SUCCESSORS[model]
        assert standing_tag_approved(model, EXPECTED[model])
        assert standing_tag_approved(model, SUCCESSORS[model])
        assert not standing_tag_approved(model, "together")
    stray = deepcopy(new)
    stray["routes"]["deepseek/deepseek-v4.1-flash-1017"] = "particle-ai/us"
    with pytest.raises(ValueError, match="approved pinned endpoints"):
        xp.load_experiment(stray, PROMPT)


def test_correction_pair_packs_keep_the_pair_route_registered_by_migration_872():
    from lab_arena.collection_intake import CORRECTION_PAIRS, standing_tag

    (pair,) = CORRECTION_PAIRS
    flash = "deepseek/deepseek-v4.1-flash-1017"
    assert flash in pair
    assert standing_tag(flash, pair) == EXPECTED[flash]
    assert standing_tag(flash) == SUCCESSORS[flash]
