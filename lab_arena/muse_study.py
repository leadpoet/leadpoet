"""Strict single-turn Muse envelopes for private, evaluation-only commercial studies."""
import re

from lab_arena import broker, collection_prices, ranked_campaign as ranked
from lab_arena.evaluation_request_options import with_options

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_-]{0,63}")
_TYPES = {"string": str, "integer": int, "boolean": bool}


def _valid_field(field):
    if not isinstance(field, dict):
        return False
    if field.get("type") == "array":
        if set(field) != {"type", "items"} or not isinstance(field["items"], dict):
            return False
        field = field["items"]
    kind = field.get("type")
    if not isinstance(kind, str) or kind not in _TYPES or set(field) - {"type", "enum"}:
        return False
    if "enum" not in field:
        return True
    values = field["enum"]
    return (isinstance(values, list) and bool(values)
            and all(type(v) is _TYPES[kind] for v in values) and len(set(values)) == len(values))


def request_fields(roster, body):
    """Reject unsupported contracts, tools, hidden reasoning controls and oversize requests."""
    seed = body.get("seed")
    if (type(seed) is not int or not 0 <= seed < 2**28 or roster.MODEL != ranked.MUSE_GLIMMER
            or roster.MAX_TOKENS != 16384 or roster.CAP_MICROUSD != 22500):
        raise ValueError("unapproved Muse settings")
    expected = with_options(dict(model=roster.MODEL, messages=body.get("messages"),
                                 provider=ranked.provider_policy(roster.MODEL), usage={"include": True},
                                 response_format=body.get("response_format"), max_tokens=roster.MAX_TOKENS),
                            {"seed": seed})
    if (ranked.wire_bytes(body) != ranked.wire_bytes(expected) or len(body["messages"]) != 2
            or not all(m["content"].strip() for m in body["messages"])):
        raise ValueError("unexpected Muse wire")
    rates = dict.fromkeys(broker.PRICED_COMPONENTS, "0")
    rates.update(collection_prices.ranked_reservation_rates(roster.MODEL, roster.ROUTES[roster.MODEL]))
    cost = broker.max_openrouter_cost_microusd({"models": {roster.MODEL: rates}}, roster.MODEL,
                                              body, max_output_tokens=roster.MAX_TOKENS)
    if cost > roster.CAP_MICROUSD:
        raise ValueError("Muse reservation exceeds the frozen cap")
    contract = body["response_format"]["json_schema"]
    schema = contract["schema"]
    fields = schema.get("properties")
    required = schema.get("required")
    if (not _NAME.fullmatch(contract["name"]) or set(schema) != {
            "type", "properties", "required", "additionalProperties"}
            or schema["type"] != "object" or schema["additionalProperties"] is not False
            or not isinstance(fields, dict) or not fields or not isinstance(required, list)
            or len(required) != len(fields) or not all(isinstance(k, str) for k in required)
            or set(required) != fields.keys()
            or not all(_NAME.fullmatch(k) and _valid_field(v) for k, v in fields.items())
            or (roster.prefix.startswith(("WF", "QS")) and fields != {"document": {"type": "string"}})):
        raise ValueError("unsupported Muse response contract")
    return fields


def check_answer(fields, answer):
    if not isinstance(answer, dict) or answer.keys() != fields.keys():
        raise ValueError("wrong Muse response fields")
    for name, field in fields.items():
        values = [answer[name]]
        if field["type"] == "array":
            if not isinstance(answer[name], list):
                raise ValueError("wrong Muse response list")
            values = answer[name]
            field = field["items"]
        if any(type(v) is not _TYPES[field["type"]] or ("enum" in field and v not in field["enum"])
               for v in values):
            raise ValueError("wrong Muse response value")
    if fields == {"document": {"type": "string"}} and not answer["document"].strip():
        raise ValueError("empty Muse document")
