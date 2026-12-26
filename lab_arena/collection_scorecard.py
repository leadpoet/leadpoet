"""Frozen, single-turn sales-call evaluation for Poet scorecard-opus-full-2026-12-15.

The worker reads only the original synthetic prompts. Keys and grading stay with Poet.
A wire digest and the visible item count identify each slot without exporting the prompt.
"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

from lab_arena import ranked_campaign as ranked
from lab_arena.collection_pool import POOL_PAYMENT_RULE, POOL_TERMS_HASH
from lab_arena.evaluation_request_options import with_options

SCHEMA = "collection.scorecard-eval.v1"
ID = "sales-call-scorecard-v1"
SOURCE = "7dcfda27f1431c311430390c48f394d829bbd95c"
BLOCK_SHA = "811561e461a824acdc3d5c9467e37368e5ae49946c175fc0811a9d3a8b25bfd1"
MODEL = ranked.OPUS
ROUTES = {MODEL: ranked.ALL_ROUTES[MODEL]}
MAX_TOKENS = 4096
CAP_MICROUSD = 150_000
COUNT = 1240
ARTIFACT_KIND = "call-scorecard"
PINS = Path(__file__).with_name("scorecard_requests.json")


def _object(fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


def response_format(n):
    if n not in (3, 4):
        raise ValueError("unknown scorecard length")
    item = _object({"met": {"type": "boolean"}, "turns": {"type": "array", "items": {"type": "string"}}})
    items = _object({f"Q{i+1}": item for i in range(n)})
    return {"type": "json_schema", "json_schema": dict(name="scorecard", strict=True, schema=_object({"items": items}))}


RESPONSE_SCHEMA_HASHES = frozenset(ranked.digest(response_format(n)) for n in (3, 4))


def request_for(row):
    rules = row["input"]["scorecard"]["rules"]
    if not all(rule.startswith(f"Q{i+1}. ") for i, rule in enumerate(rules)):
        raise ValueError("unexpected scorecard items")
    return request_body(row, response_format(len(rules)))


def request_body(row, schema):
    # Same two strings as Poet block_run.messages_for. Only the JSON shape is constrained.
    return with_options({
        "model": MODEL, "max_tokens": MAX_TOKENS, "usage": {"include": True},
        "messages": [{"role": "system", "content": row["instruction"]},
                     {"role": "user", "content": json.dumps(row["input"], sort_keys=True, ensure_ascii=False)}],
        "response_format": schema, "provider": ranked.provider_policy(MODEL),
    }, {"reasoning": {"effort": "low"}})


def read_block(directory):
    return checked_rows(directory, BLOCK_SHA, COUNT)


def checked_rows(directory, block_sha, count):
    raw = (Path(directory) / "requests.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != block_sha:
        raise ValueError("scorecard block digest mismatch")
    rows = sorted(map(json.loads, raw.splitlines()), key=lambda row: row["id"])
    if len(rows) != count or len({row["id"] for row in rows}) != count:
        raise ValueError("incomplete scorecard block")
    return rows


def freeze(rows):
    return [[len(r["input"]["scorecard"]["rules"]), ranked.digest(request_for(r))] for r in rows]


@lru_cache(maxsize=1)
def pins():
    rows = tuple(tuple(row) for row in json.loads(PINS.read_bytes()))
    if len(rows) != COUNT or len({h for _, h in rows}) != COUNT:
        raise ValueError("missing or duplicate scorecard pins")
    for n, h in rows:
        if n not in (3, 4) or len(h) != 64 or bytes.fromhex(h).hex() != h:
            raise ValueError("bad scorecard pin")
    return rows


def scenario_for(slot):
    if type(slot) is not int or not 0 <= slot < COUNT:
        raise ValueError("unassigned scorecard slot")
    return f"SC-s{slot + 1}"


@lru_cache(maxsize=1)
def slot_hashes():
    return tuple(h for _, h in pins())


@lru_cache(maxsize=1)
def request_index():
    schemas = {n: ranked.digest(response_format(n)) for n in (3, 4)}
    return {(MODEL, h): (scenario_for(slot), schemas[n]) for slot, (n, h) in enumerate(pins())}


def manifest():
    return frozen_manifest(ID, BLOCK_SHA, SOURCE, COUNT, scenario_for, pins())


def frozen_manifest(name, block_sha, source, count, scenario, hashes):
    return {
        "schema": SCHEMA, "id": name, "mode": "live",
        "block_requests_sha256": block_sha, "source": source,
        "cases": [{"scenario_id": scenario(i)} for i in range(count)],
        "arms": [{"id": MODEL.split("/")[1], "model": MODEL, "role": "evaluation", "repeats": 1,
                  "reasoning_effort": "low", "max_tokens": MAX_TOKENS, "budget_microusd": CAP_MICROUSD}],
        "revisions": {MODEL: ranked.REVISIONS[MODEL]}, "routes": dict(ROUTES),
        "protocol_sha256": ranked.digest(hashes), "payment_rule": POOL_PAYMENT_RULE, "terms_sha256": POOL_TERMS_HASH,
    }


@lru_cache(maxsize=1)
def batch_id():
    return "pool-" + ranked.digest(manifest())


def roster_for(batch):
    from lab_arena import collection_qualification, collection_scorecard
    if batch == batch_id():
        return collection_scorecard
    if batch == collection_qualification.batch_id():
        return collection_qualification
    from lab_arena.collection_base_skills import ROSTERS
    for roster in ROSTERS:
        if batch == roster.batch_id():
            return roster
    raise ValueError("unknown scorecard batch")


def load(raw):
    from lab_arena import collection_qualification
    if raw.get("id") == collection_qualification.ID:
        return collection_qualification.load(raw)
    from lab_arena.collection_base_skills import ROSTERS
    for roster in ROSTERS:
        if raw.get("id") == roster.ID:
            return roster.load(raw)
    return load_for(raw, manifest(), batch_id())


def load_for(raw, frozen, bid):
    from lab_arena.collection_experiment import Experiment
    from lab_arena.collection_judge import BatchPolicy

    if raw != frozen or ranked.digest(raw) != bid[5:]:
        raise ValueError("scorecard offer differs from its frozen roster")
    slots = tuple((case, raw["arms"][0], 1) for case in raw["cases"])
    policy = BatchPolicy(bid, bid[5:], raw["protocol_sha256"])
    return Experiment(raw, "sha256:" + bid[5:], bid, dict(frozen["routes"]), slots, policy)


def assigned(spec, job):
    roster = roster_for(spec.batch_id)
    identity = (job["batch_id"], job["mode"], job["harness_commit"], job["scenario_id"], job["model"],
                job["budget_microusd"])
    expected = (spec.batch_id, "live", roster.SOURCE, roster.scenario_for(job["slot"]),
                roster.MODEL, roster.CAP_MICROUSD)
    if identity != expected:
        raise ValueError("scorecard lease differs from its frozen slot")


def inputs_directory(inputs):
    return Path(inputs) / "scorecard" / BLOCK_SHA


@lru_cache(maxsize=1)
def installed(inputs):
    rows = read_block(inputs_directory(inputs))
    if freeze(rows) != [list(p) for p in pins()]:
        raise ValueError("scorecard wires changed")
    return rows


def parse(reply):
    pick, = reply["choices"]
    if pick["finish_reason"] != "stop":
        raise ValueError("incomplete scorecard")
    answer = json.loads(pick["message"]["content"])
    if not isinstance(answer, dict) or set(answer) != {"items"} or not isinstance(answer["items"], dict):
        raise ValueError("invalid scorecard")
    items = answer["items"]
    if len(items) not in (3, 4) or set(items) != {f"Q{i+1}" for i in range(len(items))}:
        raise ValueError("invalid item IDs")
    for item in items.values():
        if (not isinstance(item, dict) or set(item) != {"met", "turns"} or type(item["met"]) is not bool
                or not isinstance(item["turns"], list) or not all(isinstance(t, str) for t in item["turns"])):
            raise ValueError("invalid item fields")
    return answer


def run(spec, inputs, intake, database, objects, transport, pricing, owner_lookup, epoch,
        before_claim=None, on_settled=None):
    from lab_arena.collection_private_evaluation import run_private_evaluation

    # Verify the full private input before any claim or reservation.
    if inputs is None:
        raise ValueError("scorecard inputs required")
    roster = roster_for(spec.batch_id)
    rows = roster.installed(inputs)
    from lab_arena.collection_base_skills import ASTRA_ROSTERS
    if callable(pricing) and roster in ASTRA_ROSTERS:
        from functools import partial
        pricing = partial(pricing, roster=roster.ID)

    def prepare(job):
        slot = job["slot"]
        row = rows[slot]
        return roster.request_for(row), roster.slot_hashes()[slot], dict(request_id=row["id"], model=roster.MODEL)

    return run_private_evaluation(
        spec, intake, database, objects, transport, pricing, owner_lookup, epoch, before_claim, on_settled,
        source=roster.SOURCE, assigned=assigned, prepare=prepare, send=lambda adapter, body: adapter.scorecard_decision(body),
        parse=roster.parse, artifact_kind=roster.ARTIFACT_KIND, answer_field="answer",
        parse_assigned=(roster.parse_packet if getattr(roster, "lane", "") == "facility_source_packet" else
                        roster.parse_email if getattr(roster, "lane", "") == "email_revision" else
                        roster.parse_partner if getattr(roster, "lane", "") == "partner_binding" else
                        roster.parse_precedence if getattr(roster, "lane", "") == "precedence_pair" else
                        roster.parse_muse if getattr(roster, "lane", "") == "muse_study" else
                        roster.parse_audience if getattr(roster, "lane", "") == "audience_scope" else
                        roster.parse_state if getattr(roster, "lane", "") == "state_repair" else None),
    )


def attempts(jobs, objects, inputs):
    return export_attempts(jobs, objects, inputs, roster_for(batch_id()))


def export_attempts(jobs, objects, inputs, roster):
    """Export every attempt, including unsettled jobs, before offline scoring."""
    from lab_arena.collection_journal import WorkflowJournal
    from lab_arena.collection_workflow import read_artifact

    spec = roster.load(roster.manifest())
    rows = roster.installed(inputs)
    for job in sorted(jobs, key=lambda j: (j["slot"], j.get("attempt", 1), j["job_id"])):
        assigned(spec, job)
        slot = job["slot"]
        rid = rows[slot]["id"]
        row = dict(request_id=rid, batch_id=spec.batch_id, collection_job_id=job["job_id"], slot=slot,
                   collection_scenario_id=roster.scenario_for(slot), status=job["status"], model=roster.MODEL,
                   model_revision=ranked.REVISIONS[roster.MODEL], training_ok=False, request_sha256=roster.slot_hashes()[slot],
                   artifact_sha256=job.get("artifact_sha256"), billing_complete=False,
                   attempt=job.get("attempt", 1))
        if row["artifact_sha256"]:
            artifact = read_artifact(objects, spec.batch_id, job["job_id"], roster.ARTIFACT_KIND,
                                     {"sha256": row["artifact_sha256"]}, 2_000_000)
            if (artifact["job_id"] != job["job_id"] or any(artifact[k] != row[k] for k in
                    ("batch_id", "slot", "model", "request_id", "request_sha256"))):
                raise ValueError("scorecard artifact differs from job")
            if "response" in artifact:
                if hashlib.sha256(artifact["response"].encode()).hexdigest() != artifact["response_sha256"]:
                    raise ValueError("corrupt scorecard response")
                row.update(response=artifact["response"], response_sha256=artifact["response_sha256"],
                           generation_id=artifact["generation_id"], elapsed_ms=artifact["elapsed_ms"])
                if getattr(roster, "lane", "") in ("facility_source_packet", "email_revision", "partner_binding",
                                                     "precedence_pair", "audience_scope", "muse_study"):
                    # Private attempts only. The recipient verifies the original signature.
                    exchange = WorkflowJournal(objects, spec.batch_id, job["job_id"]).read_decision_exchange(
                        "eval-0", row["request_sha256"])
                    if (not exchange.get("vault_receipt") or not job.get("miner_hotkey")
                            or any(exchange[k] != artifact[k] for k in
                                   ("response", "response_sha256", "generation_id", "cost_microusd"))):
                        label = {"facility_source_packet": "facility packet", "email_revision": "email",
                                 "partner_binding": "partner", "precedence_pair": "precedence",
                                 "audience_scope": "audience", "muse_study": "muse"}[roster.lane]
                        raise ValueError(f"missing or inconsistent {label} evidence")
                    row.update(vault_receipt=exchange["vault_receipt"], miner_hotkey=job["miner_hotkey"])
            row.update(error=artifact["error"])
            if job["status"] == "accepted":
                if "response" not in row or artifact["error"] is not None or "usage" in artifact:
                    raise ValueError("accepted scorecard has no settled reply")
                row.update(microusd=artifact["cost_microusd"], billing_complete=True)
            if "usage" in artifact:
                row["usage"] = artifact["usage"]
        if job["status"] in ("failed", "rejected") and job.get("unresolved") == 0:
            row.update(microusd=job["miner_cost_microusd"], billing_complete=True)
            if (spec.batch_id == batch_id() and slot in (6, 21) and row["attempt"] == 1 and job["status"] == "failed"
                    and row["microusd"] == 0 and "response" not in row):
                evidence = WorkflowJournal(objects, batch_id(), job["job_id"]).read_interrupted_call(
                    "eval-0", row["request_sha256"])
                row["not_forwarded"] = (evidence["outcome"] == "not_forwarded"
                                        and evidence["observed_status"] is None
                                        and evidence["provider_generation_id"] is None
                                        and not evidence.get("vault_receipt"))
        yield row
