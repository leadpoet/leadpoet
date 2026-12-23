"""Strict parsing for the registered fictional facility source packet lane."""
from datetime import date, datetime
import json


SOURCE_SCHEMA_NAME = "facility_source_packet"
SOURCE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["scope", "sources"],
    "properties": {
        "scope": {
            "type": "object",
            "additionalProperties": False,
            "required": ["target_entity", "aliases", "facility", "cutoff_date", "as_of_date"],
            "properties": {
                "target_entity": {"type": "string"},
                "aliases": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "facility": {"type": "string"},
                "cutoff_date": {"type": "string"},
                "as_of_date": {"type": "string"},
            },
        },
        "sources": {
            "type": "array",
            "minItems": 4,
            "maxItems": 7,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["source_ref", "source_role", "published_at", "reposted_at", "excerpt"],
                "properties": {
                    "source_ref": {"type": "string"},
                    "source_role": {"type": "string"},
                    "published_at": {"type": "string"},
                    "reposted_at": {"type": ["string", "null"]},
                    "excerpt": {"type": "string"},
                },
            },
        },
    },
}

_DIFFICULTIES = frozenset((
    "relative_dates", "conflicting_reports", "recycled_coverage",
    "similar_company_names", "plans_vs_operation",
))
_BRIEF_FIELDS = frozenset((
    "evidence_family", "window", "source_packet_requirements", "style",
    "neutral_distractor", "evidence_position", "variation_code", "source_count",
))


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result


def _invalid_constant(_value):
    raise ValueError("invalid JSON number")


def _object(value, fields, label):
    if type(value) is not dict or set(value) != set(fields):
        raise ValueError(f"invalid {label} fields")


def _text(value, label):
    if type(value) is not str or not value.strip() or value != value.strip() or "<|" in value:
        raise ValueError(f"invalid {label}")
    return " ".join(value.casefold().split())


def _date(value):
    _text(value, "source date")
    try:
        day = date.fromisoformat(value[:10])
        if day.isoformat() != value[:10]:
            raise ValueError
        if len(value) > 10:
            if value[10] not in ("T", " "):
                raise ValueError
            datetime.fromisoformat(value)
        return day
    except ValueError:
        raise ValueError("invalid source date") from None


def _brief(body):
    if type(body) is not dict:
        raise ValueError("invalid facility packet request")
    messages = body.get("messages")
    if (type(messages) is not list or len(messages) != 2
            or any(type(message) is not dict for message in messages)
            or messages[0].get("role") != "system" or messages[1].get("role") != "user"
            or type(messages[0].get("content")) is not str
            or type(messages[1].get("content")) is not str):
        raise ValueError("invalid facility packet request messages")
    try:
        brief = json.loads(messages[1]["content"], object_pairs_hook=_unique_pairs,
                           parse_constant=_invalid_constant)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("invalid facility packet brief") from exc
    _object(brief, _BRIEF_FIELDS, "facility packet brief")
    if brief["evidence_family"] not in _DIFFICULTIES:
        raise ValueError("unknown facility packet evidence family")
    window = brief["window"]
    _object(window, ("inclusive_cutoff", "as_of"), "facility packet window")
    for field in ("inclusive_cutoff", "as_of"):
        value = window[field]
        if type(value) is not str:
            raise ValueError("invalid facility packet window")
        try:
            day = date.fromisoformat(value)
        except ValueError:
            raise ValueError("invalid facility packet window") from None
        if day.isoformat() != value:
            raise ValueError("invalid facility packet window")
    if date.fromisoformat(window["inclusive_cutoff"]) > date.fromisoformat(window["as_of"]):
        raise ValueError("inverted facility packet window")
    for field in ("source_packet_requirements", "style", "neutral_distractor", "evidence_position", "variation_code"):
        _text(brief[field], "facility packet brief field")
    if (type(brief["source_count"]) is not int or not 4 <= brief["source_count"] <= 7
            or len(brief["variation_code"]) != 12
            or any(ch not in "0123456789abcdef" for ch in brief["variation_code"])):
        raise ValueError("invalid facility packet brief count or variation")
    return brief


def _packet(raw, brief):
    try:
        packet = json.loads(raw, object_pairs_hook=_unique_pairs, parse_constant=_invalid_constant)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("invalid facility source packet JSON") from exc
    _object(packet, SOURCE_SCHEMA["required"], "facility source packet")
    scope, sources = packet["scope"], packet["sources"]
    _object(scope, SOURCE_SCHEMA["properties"]["scope"]["required"], "facility source scope")
    for field in ("target_entity", "facility"):
        _text(scope[field], "facility source scope text")
    aliases = scope["aliases"]
    if type(aliases) is not list or not aliases:
        raise ValueError("missing facility source aliases")
    normalized_aliases = [_text(value, "facility source alias") for value in aliases]
    if len(set(normalized_aliases)) != len(normalized_aliases):
        raise ValueError("repeated facility source alias")
    window = brief["window"]
    if (scope["cutoff_date"] != window["inclusive_cutoff"]
            or scope["as_of_date"] != window["as_of"]):
        raise ValueError("facility source packet changed its assigned window")
    if (type(sources) is not list or len(sources) != brief["source_count"]
            or not 4 <= len(sources) <= 7):
        raise ValueError("facility source packet excerpt count differs from its brief")

    refs, excerpts = set(), set()
    source_fields = SOURCE_SCHEMA["properties"]["sources"]["items"]["required"]
    for source in sources:
        _object(source, source_fields, "facility source excerpt")
        ref = _text(source["source_ref"], "facility source reference")
        _text(source["source_role"], "facility source role")
        excerpt = _text(source["excerpt"], "facility source excerpt text")
        if ref in refs or excerpt in excerpts:
            raise ValueError("repeated facility source reference or excerpt")
        refs.add(ref)
        excerpts.add(excerpt)
        _date(source["published_at"])
        if source["reposted_at"] is not None:
            _date(source["reposted_at"])
    return packet


def request_brief(body):
    """Validate the strict public request schema and return its bound brief."""
    if type(body) is not dict:
        raise ValueError("invalid facility packet request")
    response_format = body.get("response_format")
    if (type(response_format) is not dict or set(response_format) != {"type", "json_schema"}
            or response_format.get("type") != "json_schema"):
        raise ValueError("invalid facility packet response format")
    json_schema = response_format["json_schema"]
    if (type(json_schema) is not dict or set(json_schema) != {"name", "strict", "schema"}
            or json_schema.get("name") != SOURCE_SCHEMA_NAME or json_schema.get("strict") is not True
            or json_schema.get("schema") != SOURCE_SCHEMA):
        raise ValueError("facility packet request schema is not the frozen strict schema")
    return _brief(body)


def parse_reply(reply, body):
    """Return a strictly-shaped packet whose scope is tied to the request brief."""
    if type(reply) is not dict or reply.get("error"):
        raise ValueError("invalid facility packet response")
    choices = reply.get("choices")
    if type(choices) is not list or len(choices) != 1 or type(choices[0]) is not dict:
        raise ValueError("invalid facility packet response choices")
    choice = choices[0]
    if (choice.get("finish_reason") != "stop"
            or choice.get("native_finish_reason") in ("length", "max_tokens", "content_filter")
            or choice.get("error")):
        raise ValueError("incomplete facility packet response")
    message = choice.get("message")
    if (type(message) is not dict or message.get("role") != "assistant"
            or type(message.get("content")) is not str
            or any(message.get(key) for key in ("refusal", "tool_calls", "function_call"))):
        raise ValueError("invalid facility packet response message")
    return _packet(message["content"], request_brief(body))
