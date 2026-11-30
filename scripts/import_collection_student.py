"""Build a private replay-verified source from a native Poet training run."""

import argparse
import json
from pathlib import Path
import re

from lab_arena import collection_programs as programs
from lab_arena.collection_workflow import (
    experiment_revisions,
    prepare_student_source,
    workflow_sources,
)
from scripts.collection_review import read_file, write_new


def _resolve_builder_revision(spec, registry_sha256=None):
    task_name = str(spec["task"])
    seed = int(spec["seed"])
    if (
        registry_sha256 is None
        and seed < programs.BAND
        and re.fullmatch(r"C\d{2}|K\d{2}|B[1-8]|E[1-7]|P[1-9]|P10", task_name)
    ):
        _, builder = experiment_revisions([f"{task_name}-s{seed}"])
        return builder
    entry = programs.sandbox(task_name, registry_sha256)
    if entry["kind"] != "train":
        raise ValueError("evaluation sandbox cannot supply training student sources")
    _, _, ordinal = programs.identity(f"{task_name}-s{seed}")
    if not programs.is_eligible_training_ordinal(ordinal):
        raise ValueError("student scenario overlaps reserved dev ordinals")
    return entry["builder"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("champion-repo", "poet-repo", "run", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument(
        "--model", required=True, help="Exact student model in the producer record"
    )
    parser.add_argument(
        "--model-revision",
        help="Pinned local student weight revision when importing a local student run",
    )
    parser.add_argument(
        "--student-revision",
        action="append",
        default=[],
        help="Additional approved 40-hex bf16 student checkpoint SHA for multi-round post-training (repeatable)",
    )
    parser.add_argument(
        "--registry-sha256",
        help="Optional registered V3/V4 sandbox digest when importing against a specific revision",
    )
    parser.add_argument(
        "--provenance",
        type=Path,
        help="Private receipt pack for an approved owner-funded student",
    )
    args = parser.parse_args(argv)
    spec = json.loads(
        read_file(args.run / "trace.json", maximum=1024 * 1024, private=False)
    )
    builder = _resolve_builder_revision(spec, args.registry_sha256)
    with workflow_sources(
        args.champion_repo, args.poet_repo, corrections=True, builder_revision=builder
    ) as sources:
        provenance = (
            json.loads(read_file(args.provenance, maximum=32 * 1024 * 1024))
            if args.provenance
            else None
        )
        source = prepare_student_source(
            *sources,
            args.run,
            model=args.model,
            provenance=provenance,
            model_revision=args.model_revision,
            extra_student_revisions=args.student_revision,
        )
        write_new(args.output, source)
    print(
        json.dumps(
            {
                "source_sha256": source["source_sha256"],
                "checkpoint_sha256": source["checkpoint_sha256"],
                "branch_turn": source["branch_turn"],
                "student_model": source["student_model"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
