"""Only hashes and made-up data. No private prompts, answer keys or provider requests."""
import dataclasses
from hashlib import sha256
import json

import pytest

from lab_arena import collection_base_skills as skills, collection_scorecard as cards
from lab_arena.collection_experiment import load_experiment
from lab_arena.ranked_campaign import MINI, digest, wire_bytes
from scripts import collection_scorecard as planner
from scripts.collection_queue_receipts import review


def test_disjoint_mini_wave_receipts(tmp_path):
    receipts, digests = [], set()
    for r in skills.ROSTERS:
        spec = load_experiment(json.loads(json.dumps(r.manifest())), "")
        assert spec.batch_id == r.batch_id() and cards.roster_for(spec.batch_id) is r
        assert spec.routes == {MINI: "primeintellect/flex"}
        assert len(spec.slots) == len(r.slot_hashes()) == len(r.request_index()) == 10
        assert len(digests.intersection(r.slot_hashes())) == 0
        digests.update(r.slot_hashes())
        for start, count in ((0, 2), (2, 8)):
            path = tmp_path / f"{r.prefix}-{start}.json"
            result = planner.plan(spec, start, path)
            assert result["selected_slots"] == count
            assert result["selected_cap_microusd"] == count * 5000
            receipts.append(path)
        for slot, (case, arm, repeat) in enumerate(spec.slots):
            job = dict(batch_id=spec.batch_id, mode="live", slot=slot, harness_commit=r.SOURCE,
                       scenario_id=case["scenario_id"], model=arm["model"], budget_microusd=arm["budget_microusd"])
            assert repeat == 1 and arm["model"] == MINI and "reasoning_effort" not in arm
            assert r.request_index()[MINI, r.slot_hashes()[slot]] == (case["scenario_id"], r.schema_hash)
            cards.assigned(spec, job)
            for patch in (dict(slot=True), dict(slot=(slot+1) % 10), dict(model=cards.MODEL),
                          dict(harness_commit="0"*40), dict(budget_microusd=cards.CAP_MICROUSD)):
                with pytest.raises(ValueError):
                    cards.assigned(spec, dict(job, **patch))
        bad = r.manifest()
        bad["arms"][0]["reasoning_effort"] = "low"
        with pytest.raises(ValueError):
            load_experiment(bad, "")
    assert len(digests) == 20
    assert review(receipts)["max_spend_microusd"] == 100000
    with pytest.raises(ValueError):
        review(receipts * 2)


def test_install_and_validate_before_claim(tmp_path):
    source = tmp_path / "input"
    source.mkdir()
    inputs = tmp_path / "installed"
    rows = [dict(id=f"{n:02d}", request={"fixture": n}) for n in range(10)]
    raw = b"".join(wire_bytes(row) + b"\n" for row in rows)
    (source / "requests.jsonl").write_bytes(raw)
    r = dataclasses.replace(skills.QUALIFICATION, BLOCK_SHA=sha256(raw).hexdigest(),
                            hashes=tuple(digest(row["request"]) for row in rows))
    planner.install(source, inputs, r)
    assert r.installed(inputs) == rows
    (r.inputs_directory(inputs) / "requests.jsonl").write_bytes(raw + b" ")
    with pytest.raises(ValueError):
        r.installed(inputs)
    for current in skills.ROSTERS:
        with pytest.raises(ValueError):
            planner.install(source, inputs, current)


def test_decision_shape_only():
    def response(content, stop="stop"):
        return {"choices": [dict(message=dict(role="assistant", content=content), finish_reason=stop)]}

    good = '{"W6b":"B","W6a":"D"}'
    assert skills.WORKFLOW.parse(response(good)) == json.loads(good)
    for body in [response(good, "length"), response(good.replace('"D"', '"A","W6a":"D"')),
                 response('{"W6a":"A"}'), response(good.replace('"B"', '"AB"'))]:
        with pytest.raises(ValueError):
            skills.WORKFLOW.parse(body)
    with pytest.raises(ValueError):
        skills.QUALIFICATION.parse(response(good))
