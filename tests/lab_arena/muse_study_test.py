"""Synthetic Muse study fixtures. No live pins, prompts, keys, claims or provider calls."""
from dataclasses import replace
from hashlib import sha256
import json

import pytest

from lab_arena import collection_base_skills as skills, collection_scorecard as cards
from lab_arena import ranked_campaign as ranked
from lab_arena.evaluation_request_options import with_options
from scripts import collection_scorecard as planner
from scripts.collection_evaluation_readiness import _check_reservations
from scripts.collection_queue_receipts import review
from tests.lab_arena.collection_scorecard_wiring_test import _authorize


def body(stem, draw, fields=None):
    fields = fields or {"document": {"type": "string"}}
    schema = dict(type="object", properties=fields, required=list(fields), additionalProperties=False)
    model = ranked.MUSE_GLIMMER
    request = dict(model=model, messages=[dict(role="system", content="Test."),
                                         dict(role="user", content="Synthetic only.")],
                   provider=ranked.provider_policy(model), usage={"include": True}, max_tokens=16384,
                   response_format=dict(type="json_schema",
                                        json_schema=dict(name="test", strict=True, schema=schema)))
    seed = int(ranked.digest([stem, ranked.digest(request), draw])[:7], 16)
    return with_options(request, {"seed": seed})


def block(tmp_path, prefix, requests):
    raw = b"".join(ranked.wire_bytes(dict(id=f"{prefix}-s{i:02d}", request=request)) + b"\n"
                   for i, request in enumerate(requests))
    block_hash = sha256(raw).hexdigest()
    source = tmp_path / block_hash
    source.mkdir(exist_ok=True)
    (source / "requests.jsonl").write_bytes(raw)
    return dict(ID="base-skills-muse-" + prefix.lower(), prefix=prefix, block=block_hash,
                hashes=[ranked.digest(req) for req in requests],
                schemas=[ranked.digest(req["response_format"]) for req in requests],
                model=ranked.MUSE_GLIMMER, tokens=16384, cap=22500, lane="muse_study", arm="ED")


def load(tmp_path, pins, *, stem="WF", existing=(), **kwargs):
    private = tmp_path / "pins.json"
    raw = ranked.wire_bytes(pins)
    private.write_bytes(raw)
    private.chmod(0o600)
    settings = dict(stem=stem, pin=sha256(raw).hexdigest(), source="e" * 40,
                    count=sum(len(p["hashes"]) for p in pins))
    settings.update(kwargs)
    return skills.muse_study_rosters(private, existing, **settings)


def reply(content):
    return {"choices": [dict(finish_reason="stop", message=dict(role="assistant", content=content))]}


def test_native_separate_draws_and_signed_scope(tmp_path, monkeypatch):
    requests = [body("WF", i + 1) for i in range(24)]
    assert len({ranked.digest(r["messages"]) for r in requests}) == 1
    assert len({ranked.digest(r) for r in requests}) == 24
    pins = [block(tmp_path, "WF000", requests[:20]), block(tmp_path, "WF001", requests[20:])]
    rosters = load(tmp_path, pins, existing=skills.ROSTERS)
    assert [r.COUNT for r in rosters] == [20, 4]
    monkeypatch.setattr(skills, "ROSTERS", skills.ROSTERS + rosters)
    paths, calls = [], []
    for roster in rosters:
        planner.install(tmp_path / roster.BLOCK_SHA, tmp_path, roster)
        rows = roster.installed(tmp_path)
        _check_reservations(roster, rows)
        spec = cards.load(roster.manifest())
        assert cards.roster_for(spec.batch_id) is roster
        assert roster.manifest()["arms"][0]["reasoning"] == "default"
        for i, row in enumerate(rows):
            with monkeypatch.context() as patch:
                _authorize(patch, row["request"], {}, calls)
            assert calls[-1] == ("collection_consume_evaluation_request_v1", roster.batch_id(),
                                  roster.scenario_for(i), "deepinfra/fp4")
        for start, stop in planner.windows(roster.COUNT):
            path = tmp_path / f"{roster.ID}-{start}.json"
            paths.append(path)
            assert planner.plan(spec, start, path)["selected_slots"] == stop - start
    assert len(set(calls)) == 24
    receipts = review(paths)
    assert receipts["slot_count"] == 24 and receipts["max_spend_microusd"] == 540000
    assert not load(tmp_path, pins, existing=rosters)
    assert not load(tmp_path, pins, existing=[replace(rosters[0], prefix="other", ID="unused",
                                                       BLOCK_SHA="d" * 64)])
    assert not load(tmp_path, pins, pin="0" * 64)
    assert not load(tmp_path, pins, count=23)
    assert not load(tmp_path, pins, stem="XX")
    for changed in [dict(cap=22501), dict(model=ranked.MINI), dict(arm="EQ"), dict(tokens=8192),
                    dict(lane="precedence_pair"), dict(prefix="EO001"), dict(ID="unregistered"),
                    dict(schemas=[]), dict(block=pins[0]["block"]), dict(hashes=pins[0]["hashes"][:4])]:
        assert not load(tmp_path, [pins[0], dict(pins[1], **changed)])
    assert not load(tmp_path, [block(tmp_path, "WF000", requests[:1] * 2)])


def test_assignment_and_private_document_parser(tmp_path):
    r, s = body("WF", 1), body("WF", 2)
    roster, = load(tmp_path, [block(tmp_path, "WF000", [r, s])])
    good = reply('{"document":"Simulated note."}')
    assert roster.parse_muse(good, r, 0) == {"document": "Simulated note."}
    with pytest.raises(ValueError, match="assigned"):
        roster.parse(good)
    for altered in [dict(finish_reason="length"), dict(native_finish_reason="content_filter"),
                    dict(message=dict(good["choices"][0]["message"], tool_calls=["forbidden"]))]:
        with pytest.raises(ValueError):
            roster.parse_muse({"choices": [dict(good["choices"][0], **altered)]}, r, 0)
    for bad in ('{"document":"a","document":"b"}', '{"document":""}', '{"document":" "}',
                '{"document":false}', '{"document":"a","extra":1}', '{}'):
        with pytest.raises(ValueError):
            roster.parse_muse(reply(bad), r, 0)
    for index in [1, 2, -1, False]:
        with pytest.raises(ValueError):
            roster.parse_muse(good, r, index)
    for changed in [dict(seed=-1), dict(temperature=0), dict(usage={"include": False}),
                    dict(reasoning={"enabled": False}), dict(tools=[]),
                    dict(provider=dict(r["provider"], zdr=False)), dict(max_tokens=16383)]:
        # Even an internally consistent set of replacement hashes cannot weaken this route.
        changed_body = dict(r, **changed)
        changed_roster, = load(tmp_path, [block(tmp_path, "WF000", [changed_body, s])])
        with pytest.raises(ValueError):
            changed_roster.validate_muse_request(changed_body, 0)


def test_full_wire_ceiling_and_schema_guards(tmp_path):
    r, s = body("WF", 1), body("WF", 2)
    message = r["messages"][1]
    message["content"] += "é" + "x" * (9446 - len(ranked.wire_bytes(r)))
    assert len(ranked.wire_bytes(r)) == 9448
    roster, = load(tmp_path, [block(tmp_path, "WF000", [r, s])])
    roster.validate_muse_request(r, 0)
    message["content"] += "x"
    over, = load(tmp_path, [block(tmp_path, "WF000", [r, s])])
    with pytest.raises(ValueError, match="reservation"):
        over.validate_muse_request(r, 0)
    for changed in [dict(required=[]), dict(additionalProperties=True), dict(required=["document"] * 2),
                    dict(properties={"document": {"type": "integer"}}), dict(description="extra")]:
        bad = body("WF", 1)
        bad["response_format"]["json_schema"]["schema"].update(changed)
        invalid, = load(tmp_path, [block(tmp_path, "WF000", [bad, s])])
        with pytest.raises(ValueError, match="contract"):
            invalid.validate_muse_request(bad, 0)


@pytest.mark.parametrize("stem", ["EO", "IS", "IV", "SP", "TC", "PC", "CL", "EC", "RG", "BN"])
def test_individual_contracts(tmp_path, stem):
    props = dict(ok={"type": "boolean"}, count={"type": "integer"},
                 sources={"type": "array", "items": {"type": "string", "enum": ["A", "B"]}},
                 votes={"type": "array", "items": {"type": "integer"}})
    r, s = body(stem, 1, props), body(stem, 2)
    roster, = load(tmp_path, [block(tmp_path, stem + "000", [r, s])], stem=stem)
    data = dict(ok=True, count=3, sources=["B"], votes=[2])
    assert roster.parse_muse(reply(json.dumps(data)), r, 0) == data
    for changes in [dict(count=True), dict(votes=[False]), dict(sources=["C"]), dict(extra=None), dict(ok=1)]:
        with pytest.raises(ValueError):
            roster.parse_muse(reply(json.dumps(dict(data, **changes))), r, 0)
    with pytest.raises(ValueError):
        roster.parse_muse(reply(json.dumps(data)), s, 1)


def test_qs_restricts_updates_to_one_document_and_separate_scope(tmp_path):
    requests = [body("QS", draw) for draw in (1, 2)]
    pins = [block(tmp_path, "QS000", requests)]
    assert not load(tmp_path, pins, stem="WF")
    roster, = load(tmp_path, pins, stem="QS")
    roster.validate_muse_request(requests[0], 0)
    assert roster.parse_muse(reply('{"document":"An invented note."}'),requests[0],0) == {
        "document": "An invented note."}
    invalid = body("QS", 1, {"decision":{"type":"boolean"}})
    other, = load(tmp_path, [block(tmp_path, "QS000", [invalid,requests[1]])], stem="QS")
    with pytest.raises(ValueError, match="contract"):
        other.validate_muse_request(invalid, 0)
