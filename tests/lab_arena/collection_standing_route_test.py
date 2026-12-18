import copy
from pathlib import Path
import pytest
from lab_arena import collection_programs as programs
from lab_arena.collection_experiment import load_experiment
from lab_arena.collection_prices import CatalogError
from scripts.collection_program_schedule import _pack, publish
from scripts.collection_standing_route import prepare, require_current_outage
from tests.lab_arena.collection_judge_test import PROMPT


def test_successor_binds_exact_draws_route_and_archived_lineage(tmp_path):
    doc = programs.program("C1", "P7", "base")
    raw = _pack(
        doc,
        [{"scenario_id": "P7-s10000000"}],
        programs.TEACHERS,
        dict.fromkeys(programs.TEACHERS, 100000),
    )
    original = load_experiment(raw, PROMPT)
    source, other = prepare(raw, PROMPT, original.batch_id, [1])
    assert source.slots == other.slots and source.batch_id != other.batch_id
    assert other.raw["routes"][programs.FAR] == "deepinfra/fp8"
    assert (
        programs.run_metadata(other.raw, "P7-s10000000")["route_parent"]
        == source.batch_id
    )
    assert "route_parent" not in programs.run_metadata(raw, "P7-s10000000")
    for field in ("budget_microusd", "max_slots"):
        altered = copy.deepcopy(other.raw)
        altered[field] += 10
        with pytest.raises(ValueError):
            load_experiment(altered, PROMPT)
    altered = copy.deepcopy(other.raw)
    altered["cases"][0]["scenario_id"] = "P7-s10000001"
    with pytest.raises(ValueError, match="differs from its original"):
        load_experiment(altered, PROMPT)
    with pytest.raises(ValueError):
        prepare(other.raw, PROMPT, other.batch_id, [1])
    for slots in ([0], [1, 1], [-1], []):
        with pytest.raises(ValueError):
            prepare(raw, PROMPT, source.batch_id, slots)
    offers = tmp_path / "offers"
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    # The committed split is checked independently by the existing publisher.
    from scripts.prepare_collection_experiment import store_private_json
    from lab_arena.collection_workflow import workflow_sources
    import os

    agent = os.getenv("COLLECTION_TEST_AGENT_REPO")
    poet = os.getenv("COLLECTION_TEST_POET_REPO")
    if not agent or not poet:
        pytest.skip("pinned source checkout unavailable")
    with workflow_sources(
        Path(agent),
        Path(poet),
        corrections=True,
        builder_revision=programs.sandbox("P7")["builder"],
    ) as (_, builder):
        split = programs.producer_partition(builder, "P7", programs.BAND)
    store_private_json(inputs / (raw["split_sha256"][7:] + ".json"), split)
    with pytest.raises(ValueError, match="requires the original"):
        publish([other.raw], PROMPT, offers, (inputs, {}))
    publish([source.raw], PROMPT, offers, (inputs, {}))
    duplicate = copy.deepcopy(source.raw)
    duplicate["routes"][programs.FAR] = other.raw["routes"][programs.FAR]
    with pytest.raises(ValueError, match="equivalent funded slot"):
        publish([duplicate], PROMPT, offers, (inputs, {}))
    assert (
        publish([other.raw], PROMPT, offers, (inputs, {}))[0]["batch"] == other.batch_id
    )
    assert (
        publish([source.raw, other.raw], PROMPT, offers, (inputs, {}))[0]["batch"]
        == source.batch_id
    )
    seen = []

    def reachable(routes, *, models):
        seen.append(routes[models[0]])

    with pytest.raises(ValueError, match="original route is available"):
        require_current_outage(source, other, reachable)

    def outage(routes, *, models):
        seen.append(routes[models[0]])
        if routes[models[0]] == source.routes[models[0]]:
            raise CatalogError("configured_endpoint_unavailable", "route unavailable")

    require_current_outage(source, other, outage)
    assert seen == ["coreweave/fp8", "coreweave/fp8", "deepinfra/fp8"]


@pytest.mark.parametrize("alternate_strict", [True, False])
def test_strict_privacy_failure_refuses_the_source_and_requires_safe_alternate(
    alternate_strict,
):
    from types import SimpleNamespace

    source = SimpleNamespace(routes={programs.FAR: "coreweave/fp8"})
    alternate = SimpleNamespace(routes={programs.FAR: "deepinfra/fp8"})
    checked = []

    def prices(routes, *, models):
        assert models == [programs.FAR]
        checked.append(routes[programs.FAR])
        if routes is source.routes or not alternate_strict:
            raise CatalogError("strict_retention_unavailable", "not a strict endpoint")

    if alternate_strict:
        require_current_outage(source, alternate, prices)
    else:
        with pytest.raises(CatalogError) as failure:
            require_current_outage(source, alternate, prices)
        assert failure.value.code == "strict_retention_unavailable"
    assert checked == ["coreweave/fp8", "deepinfra/fp8"]


def test_a_supplied_prompt_digest_keeps_identity_and_the_parent_check():
    from lab_arena import collection_judge as judge

    doc = programs.program("C1", "P7", "base")
    raw = _pack(doc, [{"scenario_id": "P7-s10000000"}], programs.TEACHERS,
                dict.fromkeys(programs.TEACHERS, 100000))
    original = load_experiment(raw, PROMPT)
    _, successor = prepare(raw, PROMPT, original.batch_id, [1])
    digest = judge.digest(PROMPT)
    for manifest in (raw, successor.raw):
        plain = load_experiment(manifest, PROMPT)
        supplied = load_experiment(manifest, PROMPT, prompt_digest=digest)
        assert (supplied.batch_id, supplied.slots, supplied.policy) == (plain.batch_id, plain.slots, plain.policy)
    # The prompt digest is part of the identity, and the successor's parent check uses it too.
    other = judge.digest({**PROMPT, "changed": True})
    assert load_experiment(raw, PROMPT, prompt_digest=other).batch_id != original.batch_id
    with pytest.raises(ValueError, match="differs from its original"):
        load_experiment(successor.raw, PROMPT, prompt_digest=other)
