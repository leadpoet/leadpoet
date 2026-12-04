"""The finite synthetic ICP measurement shared by the SN71 worker and measured vault."""
from functools import lru_cache
from hashlib import sha256
import json

SCHEMA = "collection.synthetic-icp-fit.v1"
MINI = "thinkingmachines/inkling-2-mini"
JEV = "typesafe/jev-1.14"
ROUTES = {MINI: "primeintellect/flex", JEV: "typesafe/zdr"}
REVISIONS = {MINI: MINI + "-20261120", JEV: JEV + "-20261014"}
LIMITS = {MINI: {"prompt": 0.0375, "completion": 0.15, "request": 0},
          JEV: {"prompt": 0.042, "completion": 0, "request": 0}}
CHAT = "/api/v1/chat/completions"
DECISIONS = "/api/alpha/decisions"
TOKENS = {MINI: 128, JEV: 1}  # Jev selects one class and has zero completion charge.
CAP = 500  # micro-USD per assigned job, including the reservation
CHOICES = {"submit": "Evidence satisfies the buyer's requirement.",
           "reject": "Evidence contradicts the requirement.",
           "research": "A required fact is missing and an approved source remains.",
           "abstain": "A required fact is missing and no approved source remains."}
INSTRUCTION = "Choose the next qualification action. Use only the buyer rule and supplied evidence."
RULES = (
    ("employees", "at least 100 employees", "at least 101 employees", "100", "99"),
    ("HQ market", "headquarters in Canada", "headquarters in France", "Canada", "France"),
    ("store count", "at most 20 stores", "at most 19 stores", "20", "21"),
    ("sales channel", "direct enterprise sales", "retail distribution", "direct enterprise sales", "retail distribution"),
)
EDITS = ("buyer_rule", "decisive_fact", "missing_researchable", "missing_exhausted",
         "source_availability", "irrelevant_fact")


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def digest(value):
    return sha256(encoded(value)).hexdigest()


def cases():
    """Each pair changes exactly one visible field. IDs, pair order and labels stay outside prompts."""
    rows = {}
    for family, (field, rule, other_rule, good, bad) in enumerate(RULES):
        for edit, kind in enumerate(EDITS):
            pair = family * len(EDITS) + edit
            left = {"buyer_rule": rule, "account": f"Fictional account {digest([SCHEMA, pair])[:8]}",
                    "field": field, "observed_value": good, "approved_source_remaining": True,
                    "office_color": "red"}
            if edit == 3:
                left["approved_source_remaining"] = False
            if edit == 4:
                left["observed_value"] = None
            if edit == 5 and family % 2:
                left["observed_value"] = bad
            key, value = (("buyer_rule", other_rule), ("observed_value", bad), ("observed_value", None),
                          ("observed_value", None), ("approved_source_remaining", False), ("office_color", "blue"))[edit]
            for side, state in enumerate((left, {**left, key: value})):
                observed = state["observed_value"]
                if observed is None:
                    target = "research" if state["approved_source_remaining"] else "abstain"
                else:
                    target = "submit" if observed == good and state["buyer_rule"] == rule else "reject"
                rows[f"ICP-s{pair * 2 + side + 1}"] = (state, target, pair, kind)
    return rows


def request(model, case_id):
    state = cases()[case_id][0]
    policy = {"only": [ROUTES[model]], "allow_fallbacks": False, "zdr": True,
              "data_collection": "deny", "max_price": LIMITS[model]}
    if model == JEV:
        return {"model": model, "provider": policy, "state": state, "questions": {
            "action": {"type": "choice", "instructions": INSTRUCTION, "criteria": CHOICES}}}
    return {"model": model, "provider": policy, "max_tokens": TOKENS[model],
            "usage": {"include": True}, "messages": [
                {"role": "system", "content": INSTRUCTION + " Return only the choice key. " + encoded(CHOICES).decode()},
                {"role": "user", "content": encoded(state).decode()}]}


@lru_cache(maxsize=1)
def request_hashes():
    return {(model, cid): digest(request(model, cid)) for cid in cases() for model in ROUTES}


def check_wire(model, case_id, path, wire):
    expected_path = {MINI: CHAT, JEV: DECISIONS}.get(model)
    expected = request_hashes().get((model, case_id))
    if expected is None or path != expected_path or sha256(wire).hexdigest() != expected:
        raise ValueError("unrecognized synthetic ICP request")


def manifest():
    bank = cases()
    return {"schema": SCHEMA, "id": "paired-icp-actions-v1", "mode": "live",
            "cases": [{"scenario_id": cid} for cid in bank],
            "arms": [{"id": label, "model": m, "role": "evaluation", "repeats": 1,
                      "reasoning_effort": "default", "budget_microusd": CAP}
                     for m, label in ((MINI, "mini"), (JEV, "jev"))],
            "revisions": REVISIONS, "routes": ROUTES,
            "protocol_sha256": digest([[cid, bank[cid][1], [request_hashes()[m, cid] for m in ROUTES]]
                                       for cid in bank]), "payment_rule": "verified_actual_cost_v1",
            "terms_sha256": "sha256:1655fcba4ba721aa1559c073e1430853450b1771ebf2dea7c74c5a74c4768df1"}


@lru_cache(maxsize=1)
def batch_id():
    return "pool-" + digest(manifest())


def choice(model, reply):
    if model == JEV:
        answer = reply["answers"]["action"]
        if not isinstance(answer, dict) or answer.get("type") != "choice":
            raise ValueError("incomplete Jev decision")
        value = answer["choice"]
    else:
        picks = reply["choices"]
        if len(picks) != 1 or picks[0].get("finish_reason") != "stop":
            raise ValueError("incomplete Mini decision")
        value = picks[0]["message"]["content"].strip()
    if not isinstance(value, str) or value not in CHOICES:
        raise ValueError("invalid ICP decision")
    return value
