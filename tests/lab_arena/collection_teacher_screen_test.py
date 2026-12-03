import io
import json
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from lab_arena.collection_intake import STANDING_ROUTES
from lab_arena.collection_prices import CatalogError, check_teacher_catalog
from scripts.collection_teacher_screen import MODEL, REVISION, ROUTE, select_cases


@pytest.mark.parametrize(("listed", "revision", "retains", "tools", "error"), [
    (True, REVISION, False, True, None),
    (False, REVISION, False, True, "training_permission_unavailable"),
    (True, "other-revision", False, True, "training_permission_unavailable"),
    (True, REVISION, True, True, "strict_retention_unavailable"),
    (True, REVISION, False, False, "configured_endpoint_unavailable"),
])
def test_candidate_catalog_never_grants_funding(listed, revision, retains, tools, error):
    row = {"model_id": MODEL, "name": "Amazon Bedrock | " + REVISION, "tag": ROUTE,
           "status": 0, "safety_retention": retains,
           "supported_parameters": ["reasoning", "tools"] if tools else ["reasoning"]}
    responses = {
        "/endpoints/zdr": [row],
        "/models/" + MODEL + "/endpoints": {"id": MODEL, "endpoints": [row]},
        "/models?distillable=true": [{"id": MODEL, "canonical_slug": revision}] if listed else [],
    }

    def catalog(request, timeout):
        assert request.get_method() == "GET" and not request.has_header("Authorization")
        data = responses[request.full_url.removeprefix("https://openrouter.ai/api/v1")]
        return io.BytesIO(json.dumps({"data": data}).encode())

    if error:
        with pytest.raises(CatalogError) as exc:
            check_teacher_catalog(MODEL, ROUTE, REVISION, open_url=catalog)
        assert exc.value.code == error
    else:
        check_teacher_catalog(MODEL, ROUTE, REVISION, open_url=catalog)
    assert MODEL not in STANDING_ROUTES


def test_screen_caps_patterns_and_is_independent_of_input_order():
    rows = [{"pattern": i % 61, "source_sha256": f"sha256:{i:064x}", "batch_id": "example"}
            for i in range(122)]
    selected = select_cases(rows)
    assert selected == select_cases(reversed(rows)) == rows[:50]
    assert select_cases([rows[0], rows[61]]) == rows[:1]
    with pytest.raises(ValueError, match="no verified"):
        select_cases([])


def test_freeze_uses_verified_base_mini_errors_and_never_emits_after_failed_replay(monkeypatch):
    from lab_arena import collection_experiment, collection_workflow
    from scripts import collection_teacher_screen as screen

    programs = screen.programs
    program = programs.program("C4", "P8", "base", source_kind="node_student")
    cases, inputs = [], {}
    for i in range(4):
        sid = f"P8-s{programs.BAND + i}"
        ref = f"sha256:{i:064x}"
        cases.append({"scenario_id": sid, "decision_sha256": ref, "source_sha256": ref})
        source = {"student_model": programs.INKLING_STUDENT, "student_model_revision": programs.INKLING_STUDENT_REVISION,
                  "checkpoint_sha256": ref, "rejected_fatal": True}
        inputs[ref] = (source, None)
    inputs[cases[1]["source_sha256"]][0]["student_model"] = programs.QWEN_STUDENT
    inputs[cases[2]["source_sha256"]][0]["student_model_revision"] = "tuned"
    inputs[cases[3]["source_sha256"]][0]["rejected_fatal"] = False
    spec = SimpleNamespace(batch_id="pool-example", raw={"program": program, "cases": cases})
    args = SimpleNamespace(prompt="prompt", batch=["pack"], inputs="inputs", champion_repo="agent",
                           poet_repo="poet", output="output")
    writes = []
    monkeypatch.setattr(screen, "read_file", lambda path: b"{}")
    monkeypatch.setattr(screen, "write_new", lambda path, value: writes.append(value))
    monkeypatch.setattr(collection_experiment, "load_experiment", lambda raw, prompt: spec)
    monkeypatch.setattr(collection_experiment, "source_revisions", lambda raw: ("agent", "builder"))
    monkeypatch.setattr(collection_workflow, "workflow_sources", lambda *a, **k: nullcontext(("agent", "builder")))
    monkeypatch.setattr(collection_experiment, "read_inputs", lambda *a, **k: (inputs, {}, None))
    assert screen.freeze(args) == 1
    assert writes[0]["cases"][0]["source_sha256"] == cases[0]["source_sha256"]
    assert writes[0]["source_batches"] == [spec.batch_id]
    assert writes[0]["arms"] == list(screen.ARMS)

    def failed_replay(*args, **kwargs):
        raise ValueError("source digest changed")

    monkeypatch.setattr(collection_experiment, "read_inputs", failed_replay)
    with pytest.raises(ValueError, match="source digest changed"):
        screen.freeze(args)
    assert len(writes) == 1
