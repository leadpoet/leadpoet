"""Opt-in Small correction packs keep the ordinary training and funding gates."""

import io
import json

import pytest

from lab_arena import collection_broker, collection_governor, collection_prices, collection_programs as programs
from lab_arena import collection_vault
from lab_arena.collection_experiment import load_experiment
from lab_arena.collection_intake import (
    DIRECT_LICENSE_HOSTED_STUDENTS, GENERATOR_ROUTES, INKLING_SMALL as SMALL, STANDING_SUCCESSOR_TAGS, standing_tag,
    INKLING_SMALL_ROUTE as PIN, MODELS,
)
from scripts import collection_program_schedule as schedule
from scripts.prepare_collection_experiment import main
from tests.lab_arena.collection_judge_test import PROMPT

PAIR = programs.SMALL_C4_PAIR


def pack(family="P8", models=PAIR, source_kind="funded_failure"):
    case = dict(scenario_id=family + "-s10000017", source_sha256="sha256:" + "1"*64,
                decision_sha256="sha256:" + "2"*64)
    return schedule._pack(programs.program("C4", family, "base", source_kind=source_kind),
                          [case], models, dict.fromkeys(models, 25000))


def catalog(*, listed=True, slug=PIN.revision, publisher="thinkingmachines/Inkling-2-Small", **changes):
    row = dict(model_id=SMALL, name="DeepInfra | " + PIN.revision, tag=PIN.tag, status=0,
               safety_retention=False, quantization="fp4", provider_name="DeepInfra",
               supported_parameters=["reasoning", "tools"],
               pricing={"prompt": "0.000000285", "completion": "0.00000095"})
    row.update(changes)
    data = {
        "/endpoints/zdr": [row],
        "/models/" + SMALL + "/endpoints": {"id": SMALL, "endpoints": [row]},
        "/models": [{"id": SMALL, "canonical_slug": slug, "hugging_face_id": publisher}] if listed else [],
        "/models?distillable=true": [],
    }

    def read(req, timeout):
        assert req.get_method() == "GET" and not req.has_header("Authorization")
        return io.BytesIO(json.dumps({"data": data[req.full_url.removeprefix("https://openrouter.ai/api/v1")]}).encode())

    return read


def test_small_is_optional_and_preserves_frozen_base():
    assert len(MODELS) == len(programs.TEACHERS) == 6
    assert SMALL not in GENERATOR_ROUTES and SMALL not in DIRECT_LICENSE_HOSTED_STUDENTS
    for pool in (None, "fast", "frontier"):
        assert SMALL not in schedule._normalize_c4_teachers(pool)
    raw = schedule._pack(programs.program("C1", "P8", "base"), [{"scenario_id": "P8-s10000000"}],
                         programs.TEACHERS, schedule.RECOMMENDED_CAPS_MICROUSD)
    # New packs pin the successor routes; the pack registered on the original routes keeps its ID.
    for model in STANDING_SUCCESSOR_TAGS:
        assert raw["routes"][model] == standing_tag(model) == STANDING_SUCCESSOR_TAGS[model]
        raw["routes"][model] = GENERATOR_ROUTES[model].tag
    assert load_experiment(raw, PROMPT).batch_id == "pool-476bf145eed1045f7682a249849af255571d1ccf2457196adc02ad207075079a"
    spec = load_experiment(pack(), PROMPT)
    assert [arm["model"] for _, arm, _ in spec.slots] == list(PAIR) * 2
    assert collection_broker.batch_versions(spec.routes)[SMALL] == PIN.revision
    with pytest.raises(ValueError, match="teacher route"):
        collection_broker.batch_versions({**spec.routes, SMALL: "other/fp4"})
    for raw in (pack("P9"), pack(models=(SMALL, programs.FAR)), pack(source_kind="node_student"),
                pack(models=PAIR[::-1])):
        with pytest.raises(ValueError, match="Correction teacher"):
            load_experiment(raw, PROMPT)
    bad = pack()
    bad["routes"][SMALL] = "other/fp4"
    with pytest.raises(ValueError, match="pinned endpoints"):
        load_experiment(bad, PROMPT)


@pytest.mark.parametrize("drift", [
    {"listed": False}, {"slug": "other"}, {"safety_retention": True}, {"publisher": "other"},
    {"provider_name": "other"}, {"quantization": "bf16"}, {"supported_parameters": ["tools"]},
    {"status": 1}, {"name": "PrimeIntellect | " + PIN.revision}, {"tag": "primeintellect/fp4"},
])
def test_small_preflight_and_live_price_both_fail_closed(drift):
    routes = load_experiment(pack(), PROMPT).routes
    with pytest.raises(collection_prices.CatalogError):
        collection_prices.check_teacher_catalog(SMALL, PIN.tag, PIN.revision, open_url=catalog(**drift))
    with pytest.raises(collection_prices.CatalogError):
        collection_prices.endpoint_prices(routes, models=[SMALL], open_url=catalog(**drift))


def test_permission_blocks_before_reconciliation_and_before_either_lease(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(collection_prices.broker, "_DIRECT_URLOPEN", catalog(listed=False))
    assert main(["check-teacher-screen", "--model", SMALL]) == 1
    assert json.loads(capsys.readouterr().out) == dict(
        model=SMALL, route=PIN.tag, revision=PIN.revision,
        catalog="configured_endpoint_unavailable", funding_approved=False,
    )
    args = dict(directory=tmp_path, inputs=tmp_path, exports=tmp_path, prompt=PROMPT,
                database=None, objects=None, families=["P8"], collections="C3",
                c4_teachers=PAIR, c4_teacher_cap_microusd=25000)
    for change in ({"families": None}, {"collections": "C1,C3"}, {"c4_teacher_cap_microusd": None},
                   {"frontier_families": ["P8"]}):
        with pytest.raises(ValueError, match="Correction teacher requires"):
            schedule.stage_followups(**{**args, **change})
    with pytest.raises(collection_prices.CatalogError):
        schedule.stage_followups(**args)
    assert not list(tmp_path.iterdir())
    intake = collection_governor.GovernedIntake(None, None, 1, load_experiment(pack(), PROMPT).routes, lambda: 1)
    holds = []
    monkeypatch.setattr(intake, "_rpc", lambda op, **kwargs: holds.append((op, kwargs["model"])))
    for model in PAIR:
        previews = []
        def claim(*, expected_model):
            previews.append(expected_model)
            return {"model": model}
        with pytest.raises(collection_governor.HeldRoute) as error:
            collection_prices.claim_at_current_price(claim, intake.prices)
        assert previews == [None] and error.value.model == SMALL
    assert holds == [("route_backoff", SMALL)] * 2


def test_only_reviewed_small_chat_can_omit_optional_catalog_filter(monkeypatch, capsys):
    monkeypatch.setattr(collection_prices.broker, "_DIRECT_URLOPEN", catalog())
    assert main(["check-teacher-screen", "--model", SMALL]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["funding_approved"] is False and result["training_basis"] == "owner_reviewed_apache_2_0"
    spec = load_experiment(pack(), PROMPT)
    pricing = collection_prices.endpoint_prices(spec.routes, models=[SMALL])
    assert collection_vault.route_prices(SMALL, PIN.tag, 1) == pricing["models"][SMALL]
    monkeypatch.setattr(collection_prices.broker, "_DIRECT_URLOPEN", catalog(listed=False))
    with pytest.raises(collection_prices.CatalogError, match="identity"):
        collection_vault.route_prices(SMALL, PIN.tag, 2)
    collection_vault.route_prices.cache_clear()
    job = {"batch_id": spec.batch_id, "mode": "live", "model": SMALL}
    adapter = collection_broker.CollectionBroker(None, None, None, job, pricing, objects=None, routes=spec.routes)
    seen = []
    def capture(request_id, provider, url, content, reserve, **kwargs):
        seen.append(json.loads(content)["provider"])
        return {"choices": [{"message": {"content": "ok"}}]}
    adapter._call = capture
    request = {"model": SMALL, "messages": [{"role": "user", "content": "test"}], "tools": [], "max_tokens": 64}
    adapter.model_call("req-small", request)
    policy, = seen
    assert policy["only"] == ["deepinfra/fp4"] and "enforce_distillable_text" not in policy
    assert policy["zdr"] is True and policy["allow_fallbacks"] is False and policy["data_collection"] == "deny"
    with pytest.raises(collection_broker.CollectionCallError, match="chat completions"):
        adapter.model_call("req-wrong", request, api="responses")
