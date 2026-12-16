"""Frozen public-filing qualification scorecards for Poet sec-opus-2026-12-15."""
from functools import lru_cache
import json
from pathlib import Path

from lab_arena import collection_scorecard as cards
from lab_arena import ranked_campaign as ranked

SOURCE = "c775747ac19ba06cecff81cc573805fb6bde8f52"
BLOCK_SHA = "c3a3d666548df4f90056fc96f35815c296e5d93c322331080e5e2fb17ae071c4"
ID = "sec-qualification-v1"
SCHEMA = cards.SCHEMA
MODEL, ROUTES = cards.MODEL, cards.ROUTES
MAX_TOKENS, CAP_MICROUSD = cards.MAX_TOKENS, cards.CAP_MICROUSD
COUNT = 800
ARTIFACT_KIND = "sec-qualification"
PINS = Path(__file__).with_name("qualification_requests.json")


def response_format():
    strings = {"type": "array", "items": {"type": "string"}}
    # Only constrain the fields in the original instructions. No item IDs,
    # private labels, grading rules or computed fit values enter the schema.
    fields = {"decision": {"type": "string", "enum": ["qualify", "exclude", "insufficient_evidence"]},
              "missing_criteria": strings, "cited_sources": strings, "fit_score": {"type": ["integer", "null"]}}
    return {"type": "json_schema", "json_schema": dict(name="qualification", strict=True,
                                                        schema=cards._object(fields))}


RESPONSE_SCHEMA_HASHES = frozenset({ranked.digest(response_format())})


def request_for(row):
    return cards.request_body(row, response_format())


def read_block(directory):
    return cards.checked_rows(directory, BLOCK_SHA, COUNT)


def freeze(rows):
    return [ranked.digest(request_for(r)) for r in rows]


@lru_cache(maxsize=1)
def pins():
    rows = tuple(json.loads(PINS.read_bytes()))
    if len(rows) != COUNT or len(set(rows)) != COUNT:
        raise ValueError("missing or duplicate qualification wires")
    if any(len(h) != 64 or bytes.fromhex(h).hex() != h for h in rows):
        raise ValueError("invalid qualification wire digest")
    return rows


slot_hashes = pins


def scenario_for(slot):
    if type(slot) is not int or not 0 <= slot < COUNT:
        raise ValueError("unassigned qualification slot")
    return f"SEC-s{slot + 1}"


@lru_cache(maxsize=1)
def request_index():
    schema = ranked.digest(response_format())
    return {(MODEL, h): (scenario_for(slot), schema) for slot, h in enumerate(pins())}


def manifest():
    return cards.frozen_manifest(ID, BLOCK_SHA, SOURCE, COUNT, scenario_for, pins())


@lru_cache(maxsize=1)
def batch_id():
    return "pool-" + ranked.digest(manifest())


def load(raw):
    return cards.load_for(raw, manifest(), batch_id())


def inputs_directory(inputs):
    return Path(inputs) / "scorecard" / BLOCK_SHA


@lru_cache(maxsize=1)
def installed(inputs):
    rows = read_block(inputs_directory(inputs))
    if tuple(freeze(rows)) != pins():
        raise ValueError("qualification wires changed")
    return rows


def parse(reply):
    pick, = reply["choices"]
    if pick["finish_reason"] != "stop":
        raise ValueError("incomplete qualification")
    ans = json.loads(pick["message"]["content"])
    if not isinstance(ans, dict) or set(ans) != set(response_format()["json_schema"]["schema"]["properties"]):
        raise ValueError("invalid qualification fields")
    return ans


def attempts(jobs, objects, inputs):
    return cards.export_attempts(jobs, objects, inputs, cards.roster_for(batch_id()))
