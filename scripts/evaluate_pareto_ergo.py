"""Owner evaluation of the frozen 50 P8 errors. The default is a no-inference preflight."""

import argparse
from collections import Counter
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import sys

from lab_arena import broker, collection_programs as programs
from lab_arena.collection_experiment import ExperimentMeter, load_experiment, read_inputs, source_revisions
from lab_arena.collection_generation import OutputLimitReached, output_charge
from lab_arena.collection_prices import evaluation_endpoint
from lab_arena.collection_sales_evidence import verify_sales_history
from lab_arena.collection_workflow import build_scenario, workflow_sources
from scripts.collection_review import read_file, write_new
from scripts.collection_teacher_screen import MAX_PATTERNS, MODEL, REVISION, ROUTE
from scripts.probe_full_thinking_routes import request


COHORT_SHA256 = "489b03ad2db34c915ac7f3e9b1e455ca7b759f0cbe31ec3b8f74d1c90b97c707"
TAG = "pareto-inference/mxfp4"
PROVIDER = "Pareto Inference"
# USD/token, with an explicit wire price ceiling of $1/$3 per million tokens.
PRICES = dict.fromkeys(broker.PRICED_COMPONENTS, "0") | {"prompt": "0.000001", "completion": "0.000003"}
TABLE = {"models": {MODEL: PRICES}}
ARM_FIELDS = ("max_steps", "max_tokens", "max_run_tokens", "reasoning_effort", "capture_reasoning")


def check_endpoint():
    endpoint = evaluation_endpoint(MODEL, TAG, REVISION)
    pricing = endpoint["pricing"]
    if (endpoint["provider_name"] != PROVIDER or endpoint["quantization"] != "mxfp4"
            or not {"prompt", "completion"} <= pricing.keys() or pricing.get("overrides")):
        raise ValueError("Pareto endpoint or pricing schedule changed")
    for field, value in pricing.items():
        if field in {"discount", "overrides"}:
            continue
        cap = PRICES["prompt"] if field == "input_cache_read" else PRICES.get(field, "0")
        if not 0 <= Decimal(str(value)) <= Decimal(cap):
            raise ValueError("Pareto endpoint exceeds the evaluation price ceiling")


def frozen_cases(path):
    raw = read_file(path)
    if hashlib.sha256(raw).hexdigest() != COHORT_SHA256:
        raise ValueError("expected the original frozen cohort bytes")
    cohort = json.loads(raw)
    cases = cohort["cases"]
    if (cohort["model"], cohort["revision"], cohort["route"]) != (MODEL, REVISION, ROUTE) or (
        len(cases) != MAX_PATTERNS or len({c["pattern"] for c in cases}) != MAX_PATTERNS
    ):
        raise ValueError("unexpected frozen comparison")
    return cases


def load_packs(args, cases, prompt):
    packs = {}
    for batch in sorted({c["batch_id"] for c in cases}):
        spec = load_experiment(json.loads(read_file(args.offers / (batch + ".json"))), prompt)
        program = spec.raw["program"]
        if (spec.batch_id != batch or (program["collection"], program["sandbox"], program["source_kind"])
                != ("C4", "P8", "funded_failure")):
            raise ValueError("unexpected correction pack")
        packs[batch] = spec
    return packs


def prepare(cases, packs, inputs, sources, prompt):
    # Verify the original grants, quarantine state, checkpoint, split and decision before spending.
    prepared = {}
    for batch, spec in packs.items():
        resolved, _, _ = read_inputs(spec, inputs, sources, prompt=prompt)
        arms = [{k: a[k] for k in ARM_FIELDS} for a in spec.raw["arms"]]
        if any(a != arms[0] for a in arms):
            raise ValueError("ambiguous comparison allowance")
        for case in (c for c in cases if c["batch_id"] == batch):
            source, _ = resolved[case["source_sha256"]]
            identity = programs.source_case(source)
            if (any(case[k] != v for k, v in identity.items())
                    or case["checkpoint_sha256"] != source["checkpoint_sha256"]
                    or source["student_model"] != programs.INKLING_STUDENT):
                raise ValueError("frozen student decision changed")
            task = build_scenario(sources[1], case["scenario_id"])
            prepared[case["pattern"]] = (task, source, spec.raw["program"], arms[0])
    return [prepared[c["pattern"]] for c in cases]


class SpendLimit(Exception):
    pass


class ReceiptError(Exception):
    pass


class OwnerCalls:
    versions = {MODEL: REVISION}

    def __init__(self, key, total_cap, case_cap):
        self.key = key
        self.total_cap = total_cap
        self.case_cap = case_cap
        self.known_cost = self.case_cost = self.dispatched = 0
        self.receipts = set()
        self.uncertain = False

    def model_call(self, request_id, body):
        if body["model"] != MODEL:
            raise ValueError("unexpected evaluation model")
        body = dict(body, provider={"only": [TAG], "allow_fallbacks": False, "zdr": True,
                                    "data_collection": "deny", "require_parameters": True,
                                    "max_price": {"prompt": 1, "completion": 3, "request": 0}})
        reserve = broker.max_openrouter_cost_microusd(TABLE, MODEL, body, max_output_tokens=body["max_tokens"])
        if reserve > min(self.total_cap - self.known_cost, self.case_cap - self.case_cost):
            raise SpendLimit()
        self.dispatched += 1
        self.uncertain = True
        result = request(body, self.key)
        response = result.get("response") or {}
        cost = broker.actual_openrouter_cost_microusd(TABLE, MODEL, response)
        receipt = response.get("id")
        if (result["status"] != 200 or cost is None or not isinstance(receipt, str)
                or not receipt.strip() or receipt in self.receipts):
            raise ReceiptError("missing or duplicate provider receipt")
        self.receipts.add(receipt)
        self.known_cost += cost
        self.case_cost += cost
        self.uncertain = False
        if (cost > reserve or response.get("provider") != PROVIDER or response.get("model") != MODEL
                or output_charge(response.get("usage"), body["max_tokens"]) is None):
            raise ReceiptError("response did not match the pinned, capped evaluation call")
        if len(response.get("choices", [])) == 1 and response["choices"][0].get("finish_reason") == "length":
            raise OutputLimitReached("completion limit")
        return response


def grade_case(harness, builders, task, source, program, arm, owner):
    meter = ExperimentMeter(owner, arm)
    events = []
    try:
        run = harness.run_task(
            {"type": "workflow", "scenario": task}, model=MODEL, world=builders.world(task),
            resume=source["checkpoint"], max_steps=arm["max_steps"], max_tokens=arm["max_tokens"],
            record=events.append, complete=lambda body: meter.model_call(str(len(meter.calls) + 1), body),
        )
    except ValueError as exc:
        # These are the pinned harness's post-receipt model-format failures.
        if meter.calls and str(exc) in {"incomplete model reply", "invalid model tool calls", "empty model answer",
                                        "unsupported assistant content", "invalid tool call identity"}:
            return {"status": "invalid_reply"}
        raise
    grade = builders.grade(task, run["out"])
    row = {"messages": run["messages"], "native_correction": True,
           "evidence": {"initial_state": task["state"], "finish": run["finish"], "out": run["out"], "grade": grade}}
    reference = json.loads(builders.perfect(task)["files"]["qualification.json"])
    evidence, _ = verify_sales_history({"experiment": {"program": program}}, row, reference, events)
    rescued = run["finish"] == "answered" and evidence["verified_decision"]
    unsupported = ("qualification.json" in run["out"]["files"] and not evidence["field_evidence"]["passed"])
    return {"status": "rescued" if rescued else "failed", "unsupported_memo": unsupported}


def run_screen(args, sources, prepared, revisions):
    if min(args.case_cap_microusd, args.total_cap_microusd) <= 0:
        raise ValueError("positive owner cost ceilings required")
    key = os.environ.get("ERGO_EVAL_OWNER_OPENROUTER_KEY", "").strip()
    if not key:
        raise ValueError("dedicated owner evaluation key required")
    owner = OwnerCalls(key, args.total_cap_microusd, args.case_cap_microusd)
    directory = args.cohort.with_name("pareto-ergo-evaluation-v1")
    directory.mkdir(mode=0o700)  # One invocation per frozen cohort, including interrupted runs.
    write_new(directory / "assignment.json", {
        "purpose": "evaluation_only", "assigned": len(prepared), "cohort_sha256": COHORT_SHA256,
        "model": MODEL, "revision": REVISION, "route": TAG, "harness": revisions[0], "builder": revisions[1],
        "total_cap_microusd": owner.total_cap, "case_cap_microusd": owner.case_cap,
    })
    outcomes = Counter()
    stopped = False
    for ordinal, case in enumerate(prepared):
        owner.case_cost = 0
        try:
            result = grade_case(*sources, *case, owner)
        except OutputLimitReached:
            result = {"status": "output_limit"}
        except SpendLimit:
            result = {"status": "budget_limited"}
        except ReceiptError:
            result = {"status": "incomplete", "reason": "provider_receipt"}
            stopped = True
        except Exception:
            # Transport/receipt and harness errors may contain model content. Never persist them or retry.
            result = {"status": "incomplete", "reason": "provider_transport" if owner.uncertain else "replay_or_grading"}
            stopped = True
        write_new(directory / f"case-{ordinal:02d}.json", dict(result, known_cost_microusd=owner.case_cost))
        outcomes[result["status"]] += 1
        if stopped:
            break
    completed = outcomes["rescued"] + outcomes["failed"] + outcomes["output_limit"] + outcomes["invalid_reply"]
    summary = {"assigned": len(prepared), "observed_model_outcomes": completed,
               "missing": len(prepared) - completed, "outcomes": dict(outcomes), "provider_calls": owner.dispatched,
               "known_cost_microusd": owner.known_cost, "charge_unresolved": owner.uncertain,
               "cost_per_verified_rescue_microusd": (
                   owner.known_cost / outcomes["rescued"] if outcomes["rescued"] and not owner.uncertain else None)}
    write_new(directory / "summary.json", summary)
    print(json.dumps(summary))
    return int(summary["missing"] > 0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cohort", "offers", "inputs", "prompt", "champion-repo", "poet-repo"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--run", action="store_true", help="execute the owner-funded evaluation")
    parser.add_argument("--total-cap-microusd", type=int, default=0)
    parser.add_argument("--case-cap-microusd", type=int, default=0)
    args = parser.parse_args(argv)
    cases = frozen_cases(args.cohort)
    prompt = json.loads(read_file(args.prompt))
    packs = load_packs(args, cases, prompt)
    revisions, = {source_revisions(spec.raw) for spec in packs.values()}
    with workflow_sources(args.champion_repo, args.poet_repo, corrections=True,
                          agent_revision=revisions[0], builder_revision=revisions[1]) as sources:
        prepared = prepare(cases, packs, args.inputs, sources, prompt)
        check_endpoint()
        if args.run:
            return run_screen(args, sources, prepared, revisions)
    print(json.dumps({"purpose": "evaluation_only", "verified_cases": len(prepared), "route": TAG, "provider_calls": 0}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
