"""Grade-only operator check: freshly grade a companies file against one frozen research case.

Run on the gateway as the `gateway` command of `scripts.collection_relay`, with the
unchanged `scripts.collection_research_worker` validator command. stdin/stdout are
the private relay channel. The grade uses platform keys only; it never claims a
collection job or touches miner funds. Per-company classes and platform cost are
printed to stderr; payloads and secrets are never printed.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import uuid

from lab_arena import collection_research_grading as grading, output


def load_companies(path, schema_version):
    value = json.loads(Path(path).read_text())
    if isinstance(value, dict):
        value = value.get("companies")
    return output.validate_companies(value, schema_version=schema_version)


def grade(case, companies, channel, broker_factory, job_id):
    checked, record = grading.run_grade(
        case, companies, channel, job_id=job_id, broker_factory=broker_factory,
    )
    return {
        "job_id": job_id,
        "scenario_reference": case["reference"]["run_id"],
        "native_coverage": checked["checks"]["native_coverage"],
        "native_qualified": checked["checks"]["native_qualified"],
        "classes": [
            {k: c[k] for k in ("company_index", "company", "class", "sub_reason", "covered")}
            for c in record.get("classes", [])
        ],
        "platform_cost_microusd": (record.get("ledger") or {}).get("committed_microusd", 0),
        "funding_source": "host",
        **({"error": record["error"]} if "error" in record else {}),
    }, record


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--research-case-index", type=Path, required=True)
    p.add_argument("--scenario-id", required=True)
    p.add_argument("--companies", type=Path, required=True, help="JSON list of companies, or {\"companies\": [...]}")
    p.add_argument("--environment-file", type=Path, help="Protected Arena gateway environment")
    p.add_argument("--record", type=Path, help="Write the full private grade record (new file)")
    args = p.parse_args(argv)
    if args.environment_file:
        from scripts.run_lab_arena_service import load_scoped_environment

        load_scoped_environment(args.environment_file)
    if args.record is not None and args.record.exists():
        p.error("record file already exists")
    from lab_arena.collection_research import FrozenResearchCases, send
    from lab_arena.store import ArenaStore
    from scripts.run_locked_collection import evidence_stores

    wire = sys.stdout.buffer
    sys.stdout = sys.stderr  # Reserve stdout for the private protocol.
    db, objects = evidence_stores()
    cases = FrozenResearchCases(ArenaStore(db), objects, json.loads(args.research_case_index.read_text()))
    if args.scenario_id not in cases.index:
        p.error("scenario is not in the frozen research case index")
    case = cases.load({"scenario_id": args.scenario_id})
    companies = load_companies(args.companies, case["icp"]["output_schema_version"])
    if not companies:
        send(wire, {"type": "idle"})
        p.error("no companies to grade")
    summary, record = grade(case, companies, (sys.stdin.buffer, wire), grading.platform_broker_factory(),
                            "operator-" + str(uuid.uuid4()))
    if args.record is not None:
        fd = os.open(args.record, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as handle:
            json.dump(record, handle, sort_keys=True)
    print(json.dumps(summary, sort_keys=True), file=sys.stderr, flush=True)
    return 0 if "error" not in summary else 1


if __name__ == "__main__":
    raise SystemExit(main())
