#!/usr/bin/env python3
"""Count collection-judge failure tags in private review bundles.

No database writes, object-store writes, provider calls or model execution.
Input files are owner-only (mode 0600) `collection.review.v1` bundles. The
output is a new private JSON file that is never overwritten. stdout carries
only counts and the report hash. With --compare-bundle, the output also holds a
per-tag comparison against a second set of bundles.

Failure tags guide collection, curation and evaluation slices. They are not
training labels.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load(paths):
    from scripts.collection_review import read_file

    return [json.loads(read_file(path)) for path in paths]


def main(argv=None):
    from lab_arena import failure_tag_report
    from scripts.collection_review import write_new

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, nargs="+", required=True,
                        help="private collection.review.v1 bundle(s)")
    parser.add_argument("--compare-bundle", type=Path, nargs="+",
                        help="baseline bundle(s); --bundle is the candidate")
    parser.add_argument("--examples-per-tag", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True,
                        help="new private JSON report; never overwritten")
    args = parser.parse_args(argv)
    try:
        report = failure_tag_report.build(_load(args.bundle), examples_per_tag=args.examples_per_tag)
        out = report
        if args.compare_bundle:
            baseline = failure_tag_report.build(_load(args.compare_bundle),
                                                examples_per_tag=args.examples_per_tag)
            out = {"candidate": report, "baseline": baseline,
                   "comparison": failure_tag_report.compare(baseline, report)}
        write_new(args.output, out)
    except Exception as exc:
        # Neither private values nor exception text belongs in logs.
        print("Arena failure tag report failed: " + type(exc).__name__, file=sys.stderr)
        return 1
    summary = {
        "report_hash": report["report_hash"],
        "runs_read": report["coverage"]["runs_read"],
        "judged_runs": report["judged_runs"],
        "tagged_runs": report["tagged_runs"],
        "critical_tagged_runs": report["runs_by_severity"]["critical"],
        "low_score_untagged_runs": report["low_score_untagged_runs"],
    }
    if args.compare_bundle:
        summary["critical_tags_rising"] = out["comparison"]["critical_tags_rising"]
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
