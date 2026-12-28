"""Lossless conversion between ungraded validator exchanges and final archive rows."""

import json
import re

from . import draw, funding
from .intake import _json
from .screen import canonical, fields, require

LINE_LIMIT = 16 * 1024 * 1024


def _encode(value):
    return json.dumps(value, allow_nan=False, separators=(",", ":"))


def _line(row):
    data = (_encode(row) + "\n").encode()
    require(len(data) <= LINE_LIMIT, "oversized exchange")
    return data


def original(raw):
    """Index one already archived exchange without rewriting its original JSON text."""
    require(type(raw) is str, "expected original JSON text")
    exchange = _json(raw)
    fields(exchange, "request response trace")
    case = canonical(draw.workflow_case(exchange["request"]))
    trace = exchange["trace"]
    require(type(trace) is dict and "overhead_micros" not in trace and "result" not in trace,
            "expected ungraded trace")
    meter = trace.get("meter")
    fields(meter, "arm model attempt input_tokens tokens wall_ms")
    return _line(dict(case=case, raw=raw, **meter))


def _attach(raw, overhead):
    """Insert one field. Do not normalize whitespace, escapes or recorded numbers."""
    # The complete top-level object and nonempty trace have already been checked.
    decoder = json.JSONDecoder()
    start = raw.index("{") + 1
    while True:
        key, end = decoder.raw_decode(raw, raw.index('"', start))
        start = re.compile(r"\s*:\s*").match(raw, end).end()
        if key == "trace":
            return raw[:start + 1] + f'"overhead_micros":{overhead},' + raw[start + 1:]
        _, start = decoder.raw_decode(raw, start)


def finish(line, result, overhead_micros):
    """Create a distinct unsigned line. Only the result and common overhead are added."""
    item = _json(line)
    require(original(item["raw"]) == line, "changed ungraded line")
    require(result in ("pass", "miss", "unsafe"), "missing final result")
    raw = _attach(item["raw"], funding.amount(overhead_micros))
    return _line(dict(item, raw=raw, result=result))
