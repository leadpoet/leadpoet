"""Run the bounded Pledgeleaf comparison against the node's loopback Inkling server."""
import argparse
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import time

from lab_arena import collection_ranked_campaign as native, ranked_campaign, ranked_cases
from lab_arena.collection_programs import INKLING_STUDENT, INKLING_STUDENT_REVISION


class InklingContract:
    MAX_TURNS = ranked_campaign.MAX_TURNS
    MAX_OUTPUT_TOKENS = ranked_campaign.MAX_OUTPUT_TOKENS
    SECONDS_PER_EPISODE = ranked_campaign.SECONDS_PER_EPISODE
    REVISIONS = {INKLING_STUDENT: INKLING_STUDENT_REVISION}

    @staticmethod
    def provider_policy(model):
        return {"runtime": "node_loopback", "temperature": 0}

    @staticmethod
    def build_request(fixture, model, messages, response_format):
        if (model != INKLING_STUDENT or fixture.case not in ranked_cases.cases(True)
                or ranked_campaign.digest(messages[:2]) != fixture.case.ranked_initial_messages_sha256
                or ranked_campaign.digest(response_format) != ranked_cases.ACTION_SCHEMA_SHA256):
            raise ValueError("Mini input differs from the bounded comparison")
        return {"model": model, "messages": messages, "response_format": response_format,
                "temperature": 0, "max_tokens": ranked_campaign.MAX_OUTPUT_TOKENS}


def verify_receipt(harness, receipt):
    case = ranked_cases.cases(True)[0]
    fixture = native.load_case(harness, case.market, case.seed, bounded_actions=True)
    turns = iter(receipt["turns"])
    def original(body):
        turn = next(turns, None)
        if turn is None or turn["request_sha256"] != ranked_campaign.digest(body):
            raise ValueError("Mini replay diverged from its original request")
        return turn["response"]
    grade = native._run_case(fixture, INKLING_STUDENT, original, InklingContract, True)
    if (next(turns, None) is not None or grade["finish"] != "submitted" or
            {k: v for k, v in grade.items() if k != "seconds"} !=
            {k: v for k, v in receipt["grade"].items() if k != "seconds"}):
        raise ValueError("Mini lacks a replay-verified matched submission")
    return grade["accepted"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harness", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    h = native.load_harness(args.harness)
    case = ranked_cases.cases(True)[0]
    fixture = native.load_case(h, case.market, case.seed, bounded_actions=True)
    deadline = time.monotonic() + ranked_campaign.SECONDS_PER_EPISODE
    turns = []

    def completion(body):
        timeout = min(100, deadline - time.monotonic())
        if timeout <= 0:
            raise TimeoutError("episode expired")
        conn = HTTPConnection("127.0.0.1", args.port, timeout=timeout)
        try:
            conn.request("POST", "/v1/chat/completions", ranked_campaign.wire_bytes(body),
                         {"Content-Type": "application/json"})
            reply = conn.getresponse()
            if reply.status != 200:
                raise RuntimeError(f"local model returned HTTP {reply.status}")
            response = json.loads(reply.read())
            turns.append({"request_sha256": ranked_campaign.digest(body), "response": response})
            return response
        finally:
            conn.close()
    grade = native._run_case(fixture, INKLING_STUDENT, completion, InklingContract, True)
    with os.fdopen(os.open(args.output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w", encoding="utf8") as f:
        json.dump({"grade": grade, "turns": turns}, f, sort_keys=True)
    print(json.dumps({key: grade[key] for key in ("market", "seed", "finish", "accepted", "credits", "initial_sha256")}))


if __name__ == "__main__":
    main()
