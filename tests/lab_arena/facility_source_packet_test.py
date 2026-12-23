"""Synthetic-only coverage for frozen facility source packet parsing."""
from copy import deepcopy
from hashlib import sha256
import json

import pytest

from lab_arena.collection_base_skills import Roster
from lab_arena.facility_source_packet import SOURCE_SCHEMA, SOURCE_SCHEMA_NAME
from lab_arena import ranked_campaign as ranked


def brief():
    return {
        "evidence_family": "relative_dates",
        "window": {"inclusive_cutoff": "2024-06-01", "as_of": "2024-08-01"},
        "source_packet_requirements": "Use one direct fictional operating record.",
        "style": "dated operations bulletin",
        "neutral_distractor": "a routine maintenance notice",
        "evidence_position": "place the direct record last",
        "variation_code": "012345abcdef",
        "source_count": 4,
    }


def packet(source_count=4):
    window = brief()["window"]
    return {
        "scope": {
            "target_entity": "Example Works LLC",
            "aliases": ["Example Mill"],
            "facility": "North Test Yard",
            "cutoff_date": window["inclusive_cutoff"],
            "as_of_date": window["as_of"],
        },
        "sources": [
            {
                "source_ref": f"fictional-note-{index}",
                "source_role": "operator bulletin",
                "published_at": f"2024-06-0{index + 1}T08:30:00-04:00",
                "reposted_at": "2024-07-01" if index else None,
                "excerpt": f"Invented operations update number {index}.",
            }
            for index in range(source_count)
        ],
    }


def body(**overrides):
    response_format = {
        "type": "json_schema",
        "json_schema": {"name": SOURCE_SCHEMA_NAME, "strict": True, "schema": SOURCE_SCHEMA},
    }
    value = {
        "model": ranked.MINI,
        "provider": ranked.provider_policy(ranked.MINI),
        "reasoning": {"enabled": False},
        "max_tokens": 4096,
        "usage": {"include": True},
        "messages": [
            {"role": "system", "content": "Write an original fictional source packet."},
            {"role": "user", "content": ranked.wire_bytes(brief()).decode("utf-8")},
        ],
        "response_format": response_format,
    }
    value.update(overrides)
    return value


def roster_for(request):
    return Roster(
        "facility-source-test", "FST", "0" * 64,
        ranked.digest(request["response_format"]), (ranked.digest(request),),
        MODEL=ranked.MINI, MAX_TOKENS=4096, CAP_MICROUSD=1000,
        arm="A135", lane="facility_source_packet", COUNT=1,
    )


def installed(request, root):
    row = {"id": "00", "request": request}
    raw = ranked.wire_bytes(row) + b"\n"
    roster = Roster(
        "facility-source-test", "FST", sha256(raw).hexdigest(),
        ranked.digest(request["response_format"]), (ranked.digest(request),),
        MODEL=ranked.MINI, MAX_TOKENS=4096, CAP_MICROUSD=1000,
        arm="A135", lane="facility_source_packet", COUNT=1,
    )
    folder = roster.inputs_directory(root)
    folder.mkdir(parents=True)
    (folder / "requests.jsonl").write_bytes(raw)
    return roster


def reply(content):
    return {"choices": [{
        "finish_reason": "stop",
        "message": {"role": "assistant", "content": content},
    }]}


def test_packet_round_trips_against_bound_brief():
    request = body()
    expected = packet()
    assert roster_for(request).parse_packet(reply(json.dumps(expected)), request, 0) == expected


@pytest.mark.parametrize("edit", [
    lambda p: p.update(answer="NO"),
    lambda p: p["scope"].update(extra="field"),
    lambda p: p["scope"].update(cutoff_date="2024-06-02"),
    lambda p: p["scope"].update(as_of_date="2030-01-01"),
    lambda p: p["scope"].update(aliases=[]),
    lambda p: p["scope"].update(aliases=["Example Mill", " example  mill "]),
    lambda p: p["sources"].pop(),
    lambda p: p["sources"][0].update(label="unexpected"),
    lambda p: p["sources"][0].update(source_ref="fictional-note-1"),
    lambda p: p["sources"][0].update(excerpt="  Invented operations update number 1. "),
    lambda p: p["sources"][0].update(published_at="2024-02-30"),
    lambda p: p["sources"][0].update(reposted_at="2024-07-01T24:15:00"),
    lambda p: p["sources"][0].update(source_role="<|invalid"),
])
def test_invalid_nested_packet_fails_closed(edit):
    request = body()
    value = packet()
    edit(value)
    with pytest.raises(ValueError):
        roster_for(request).parse_packet(reply(json.dumps(value)), request, 0)


def test_duplicate_json_keys_and_non_json_constants_are_rejected():
    request = body()
    content = json.dumps(packet())[:-1] + ',"scope":{}}'
    non_json = json.dumps(packet()).replace('"scope": {', '"scope": NaN, "unused": {')
    for raw in (content, non_json):
        with pytest.raises(ValueError):
            roster_for(request).parse_packet(reply(raw), request, 0)


def test_request_hash_slot_schema_and_exact_reasoning_are_bound():
    request = body()
    roster = roster_for(request)
    changed = deepcopy(request)
    changed["messages"][1]["content"] = ranked.wire_bytes({**brief(), "source_count": 5}).decode()
    with pytest.raises(ValueError, match="not assigned"):
        roster.parse_packet(reply(json.dumps(packet())), changed, 0)
    with pytest.raises(ValueError, match="not assigned"):
        roster.parse_packet(reply(json.dumps(packet())), request, 1)

    for invalid in (
        {"enabled": False, "exclude": False}, {"enabled": 0}, {"enabled": True},
    ):
        request_with_reasoning = body(reasoning=invalid)
        with pytest.raises(ValueError, match="differs from its roster"):
            roster_for(request_with_reasoning).parse_packet(
                reply(json.dumps(packet())), request_with_reasoning, 0)

    wrong_schema = body()
    wrong_schema["response_format"]["json_schema"]["strict"] = False
    with pytest.raises(ValueError, match="strict schema"):
        roster_for(wrong_schema).parse_packet(reply(json.dumps(packet())), wrong_schema, 0)


def test_installed_rejects_invalid_schema_and_brief_before_claim(tmp_path):
    valid = body()
    assert installed(valid, tmp_path / "valid").installed(tmp_path / "valid")

    invalid_schema = body()
    invalid_schema["response_format"]["json_schema"]["strict"] = False
    with pytest.raises(ValueError, match="strict schema"):
        installed(invalid_schema, tmp_path / "schema").installed(tmp_path / "schema")

    invalid_brief = body()
    invalid_brief["messages"][1]["content"] = ranked.wire_bytes(
        {**brief(), "window": {"inclusive_cutoff": "2024-06-01", "as_of": "2024-05-01"}}
    ).decode("utf-8")
    with pytest.raises(ValueError, match="inverted"):
        installed(invalid_brief, tmp_path / "brief").installed(tmp_path / "brief")


@pytest.mark.parametrize("response", [
    {"choices": []},
    {"choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": "{}"}}]},
    {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "{}", "tool_calls": []}}]},
    {"error": {"message": "failed"}, "choices": []},
])
def test_incomplete_or_ambiguous_response_envelopes_are_rejected(response):
    request = body()
    with pytest.raises(ValueError):
        roster_for(request).parse_packet(response, request, 0)
