"""Bind registered V5 frontier-breaker producers (P16-P19) and their presentations to Arena."""

from functools import lru_cache
import importlib
import json
from pathlib import Path
import subprocess

V5_FAMILIES = ("P16", "P17", "P18", "P19")


def enable_frontier_v5(builders, family):
    from lab_arena.collection_programs import sandbox_for_builder

    entry = sandbox_for_builder(family, builders.source_revision)
    if entry["kind"] != "train" or entry["grader"] != "frontier_v5":
        raise ValueError("unregistered V5 frontier sandbox")
    if getattr(builders, "_arena_v5_bound", False):
        return
    tasks = Path(builders.__file__).parent
    relative = "docs/v5-frontier-charter.md"
    charter = tasks.parents[1] / relative
    charter.parent.mkdir(exist_ok=True)
    charter.write_bytes(
        subprocess.check_output(
            ["git", "-C", str(builders.poet_repo), "show", f"{builders.source_revision}:{relative}"]
        )
    )
    producer = importlib.import_module("gtm_frontier_v5")
    native = importlib.import_module("trace_rows")
    if Path(producer.__file__).parent != tasks or Path(native.__file__).parent != tasks:
        raise ValueError("V5 producer differs from the selected checkout")
    producer.register_in_process()
    for method in ("kind_of", "build", "world", "grade", "perfect", "tools_of", "play"):
        setattr(builders, method, getattr(native, method))

    original_identity = builders.training_identity
    original_partition = builders.training_partition
    original_units = builders.units

    def identity(task, shape=None):
        if task.get("built_by") != "gtm_frontier.v5":
            return original_identity(task, shape=shape)
        band = task["seed"] // producer.WIDTH
        if (
            builders.shape_of(shape) != builders.PLAIN
            or band not in (1, 2, 3)
            or not builders.guard.stamped(task)
            or task["tools"] != list(producer.tool_aliases(task["id"], band).values())
        ):
            raise ValueError("unknown or held-out V5 presentation")
        return producer.identifiers(task["id"], band, tier=task.get("tier", 3))

    @lru_cache(maxsize=4)
    def v5_partition(fam):
        proof = json.loads(producer.proof_path(fam).read_bytes())
        if (
            proof["family"] != fam
            or proof["scope"] != "v5_frontier_breaker_gtm"
            or any(
                producer.source_hash(tasks / name) != expected
                for name, expected in proof["sources"].items()
            )
        ):
            raise ValueError("V5 partition proof differs from the pinned producer")
        split = proof["split"]
        bands = [producer.identifiers(fam, band, tier=3) for band in (1, 2, 3, 4)]
        for key in ("template_id", "rule_pool", "tool_variant"):
            split["training"][key] = sorted({item[key] for item in bands[:3]})
            split["heldout"][key] = sorted(set(split["heldout"][key]) | {bands[3][key]})
            if set(split["training"][key]) & set(split["heldout"][key]):
                raise ValueError("overlapping V5 train and held-out identities")
        return split

    def partition(fam, *, seed=None):
        if fam not in producer.FAMILIES:
            return original_partition(fam, seed=seed)
        if type(seed) is not int or seed // producer.WIDTH not in (1, 2, 3):
            raise ValueError("unknown or held-out V5 presentation")
        return v5_partition(fam)

    builders.units = (
        lambda task, out: []
        if task.get("built_by") == "gtm_frontier.v5"
        else original_units(task, out)
    )
    builders.training_identity = identity
    builders.training_partition = partition
    builders._arena_v5_bound = True
