"""Check independently frozen training and hidden partitions before using a scenario."""

from __future__ import annotations

import hashlib
import json

PARTITIONS = ("template_id", "rule_pool", "tool_variant")


def _ids(values):
    if not isinstance(values, list) or not values or len(values) > 10000:
        raise ValueError("split requires an explicit nonempty pool")
    if any(type(v) is not str or not v.strip() or len(v) > 256 for v in values) or len(
        set(values)
    ) != len(values):
        raise ValueError("invalid or duplicate split identity")
    return set(values)


def admit_split(case, split_manifest):
    """Return a content binding using identities supplied by the trusted task builder."""
    if (
        set(split_manifest) != {"schema", "training", "heldout"}
        or split_manifest["schema"] != "collection.split.v1"
    ):
        raise ValueError("invalid frozen split manifest")
    if any(
        set(split_manifest[side]) != set(PARTITIONS) for side in ("training", "heldout")
    ):
        raise ValueError("incomplete split partition")
    for k in PARTITIONS:
        train, test = (
            _ids(split_manifest[side][k]) for side in ("training", "heldout")
        )
        if train & test or case.get(k) not in train:
            raise ValueError("unknown or held-out " + k)
    encoded = json.dumps(
        split_manifest,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return {
        **{k: case[k] for k in PARTITIONS},
        "manifest_sha256": hashlib.sha256(encoded.encode()).hexdigest(),
    }


def verify_split(stamp, split_manifest):
    if not isinstance(stamp, dict) or stamp != admit_split(stamp, split_manifest):
        raise ValueError("training split binding differs")
    return stamp


def admit_built_split(builders, task, shape, split):
    from lab_arena.collection_checkpoint import scenario_split

    identity = scenario_split(builders, task, shape)
    if identity["template_id"] in builders.evaluation_templates:
        raise ValueError("scenario uses a frozen evaluation template")
    from lab_arena.collection_workflow import NATIVE_PARTITIONS

    if identity["template_id"] in NATIVE_PARTITIONS or task.get("built_by") in {"sandbox.v3", "gtm_chains.v4", "gtm_frontier.v5"}:
        from lab_arena.collection_programs import producer_partition
        if not hasattr(builders, "training_partition") or split != (
            producer_partition(builders, identity["template_id"], int(task["seed"]))
            if task.get("built_by") in {"sandbox.v3", "gtm_chains.v4", "gtm_frontier.v5"} else builders.training_partition(identity["template_id"])
        ):
            raise ValueError(
                f"split differs from the producer-approved {identity['template_id']} partition"
            )
    return admit_split(identity, split)


def require_release_partition(settings):
    """Historical C/K/B/E/P1–P6 are known evaluation templates at their original pins."""
    from lab_arena.collection_workflow import NATIVE_PARTITIONS as pins

    if "program" in settings:
        from lab_arena.collection_programs import identity, program_entry
        family = settings["program"]["sandbox"]
        entry = program_entry(settings["program"])
        if (entry["kind"] != "train" or settings["split_sha256"] != entry["partition"]
                or any(identity(c["scenario_id"])[0] != family for c in settings["cases"])):
            raise ValueError("registered sandbox lacks its pinned training partition")
        return
    families = {case["scenario_id"].split("-s")[0] for case in settings["cases"]}
    if (
        len(families) != 1
        or not families <= pins.keys()
        or settings["split_sha256"] != "sha256:" + pins[next(iter(families))]
    ):
        raise ValueError(
            "historical or unverified evaluation partition is private audit only"
        )
