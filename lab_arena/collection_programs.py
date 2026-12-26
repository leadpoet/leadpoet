"""Versioned, train-only sandbox programs. Preserved historical manifests have no program block."""

from __future__ import annotations

import base64
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import load_pem_public_key

from lab_arena import collection_judge as judge
from lab_arena.collection_intake import (
    CORRECTION_PAIRS, CORRECTION_TEACHERS, GENERATOR_ROUTES, HOSTED_STUDENT_ROUTES, INKLING_SMALL,
    standing_tag_approved,
)
from lab_arena.collection_generation import REASONING_OFF_EFFORT

SCHEMA = "collection.sales-program.v3"
REGISTRY_SCHEMA = "collection.sales-sandbox.v3"
ROUTE_POLICY = "openrouter.approved_revisions.distillable_zdr_no_fallback.v1"
QWEN_STUDENT = "qwen/qwen3.5-4b"
QWEN_STUDENT_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
INKLING_STUDENT = "thinkingmachines/inkling-2-mini"
INKLING_STUDENT_REVISION = "ed40e7da625f594fc9c4990f5f66be24873c22d7"
STUDENT = QWEN_STUDENT
CLOSE = "qwen/qwen3.8-27b"
FAR = "deepseek/deepseek-v4-pro-0813"
MISTRAL_LARGE = "mistralai/mistral-large-4-0"
TEACHERS = (
    "moonshotai/kimi-k3.1-pro",
    FAR,
    "deepseek/deepseek-v4.1-flash-1017",
    MISTRAL_LARGE,
    CLOSE,
    "nvidia/nemotron-3.5-super-vl",
)
SMALL_C4_PAIR = (INKLING_SMALL, CORRECTION_TEACHERS[INKLING_SMALL].control)
FUNDED_RESCUE_RETRY_MODELS = (FAR, MISTRAL_LARGE)
LATER_TURN_RETRY_TOKENS = 6144
FRONTIER_EFFORT = "frontier_effort"
EFFORT_MEASUREMENTS = frozenset({"C5", FRONTIER_EFFORT})
FRONTIER_EFFORT_MODELS = (FAR, MISTRAL_LARGE)
REMAINING_TEACHERS = tuple(m for m in TEACHERS if m not in {CLOSE, FAR})
# Training-lane generation runs with reasoning off (lab decision, Dec 11): an
# open model's reasoning-off output is not thinking-mode output. Effort "none"
# sends OpenRouter's off switch. Only routes whose model can turn reasoning off
# are listed. Mistral Large 4 on mistral/zdr refuses every off form (Mistral
# error 3051, PR #1847), and Inkling 2 Small reasons by force, so both keep
# effort "low"; so does the registered Small/Flash pair, whose attested training
# path pins the {"effort", "exclude"} shape. Pass-rate measurements and
# evaluation arms keep their reasoning-on efforts.
REASONING_OFF_TEACHERS = frozenset({
    "moonshotai/kimi-k3.1-pro", FAR, "deepseek/deepseek-v4.1-flash-1017", CLOSE,
    "nvidia/nemotron-3.5-super-vl",
})
REASONING_OFF_STUDENTS = frozenset({INKLING_STUDENT})
VARIANTS = {1: "base", 2: "brief", 3: "review"}
BAND = 10_000_000
A15_RESERVED_ORDINALS = range(200, 400)
SOURCES_PER_ORDINAL = {"funded_failure": 3, "node_student": 4}
SHA = re.compile(r"sha256:[a-f0-9]{64}")
FAMILY = re.compile(r"P[1-9][0-9]{0,3}")
SCENARIO = re.compile(r"(P[1-9][0-9]{0,3})-s([1-9][0-9]{0,7})")


def correction_followups(pair):
    """A frozen C3 teacher assignment, distinct from ordinary automatic follow-ups."""
    if pair not in CORRECTION_PAIRS:
        raise ValueError("unreviewed correction pair")
    return {"C4": list(pair)}


def paired_followup(raw):
    return next((pair for pair in CORRECTION_PAIRS if raw.get("followups") == correction_followups(pair)), None)


def arm_efforts(collection, model, models):
    """Reasoning efforts a registered arm may freeze, the default first.

    A C4 correction teacher that can turn reasoning off defaults to "none"; "low"
    stays valid so earlier frozen manifests still load. A hosted C3 Mini student
    keeps "low" unless a window selects "none" for its training draws.
    """
    if collection in EFFORT_MEASUREMENTS:
        return ("high",)
    if collection == "C4" and tuple(models) not in CORRECTION_PAIRS and model in REASONING_OFF_TEACHERS:
        return (REASONING_OFF_EFFORT, "low")
    if collection == "C3" and model in REASONING_OFF_STUDENTS:
        return ("low", REASONING_OFF_EFFORT)
    return ("low",)


# C1 base training lane (lab decision, Dec 12): a standing C1 base draw on a route
# that accepts the off form runs with reasoning off. About one draw in ten keeps the
# frozen arm's "low" effort as a matched reasoning-on control on the same windows;
# its output stays evaluation-only. The choice is a pure function of the draw's
# (batch_id, slot), so a job's requested effort is re-derivable for export and
# reporting. Frozen manifests, caps, prices, grading and rewards are unchanged.
C1_REASONING_CONTROL_MODULUS = 10


def reasoning_control_draw(batch_id, slot):
    """True for the reproducible ~10% reasoning-on control share: sha256("batch:slot")[:8] % 10 == 0."""
    if not isinstance(batch_id, str) or type(slot) is not int or slot < 0:
        raise ValueError("invalid draw identity")
    digest = hashlib.sha256(f"{batch_id}:{slot}".encode()).hexdigest()
    return int(digest[:8], 16) % C1_REASONING_CONTROL_MODULUS == 0


def c1_base_reasoning_lane(raw, arm):
    """Whether a frozen standing C1 base arm draws in the reasoning-off training lane.

    Only the open-model routes PR #1861 reviewed for the off form qualify: each
    teacher's approved standing route, plus DeepSeek V4 Pro's scheduler reference
    route. Mistral Large 4 (refuses every off form), anthropic/* models, the Inkling
    Small/Flash pair and every other collection keep the frozen arm's effort and stay
    evaluation-only through the export filter.
    """
    from lab_arena.collection_broker import REFERENCE_MODEL, REFERENCE_ROUTE
    from lab_arena.collection_pool import POOL_PAYMENT_RULE

    program = raw.get("program") or {}
    model = arm.get("model")
    routes = raw.get("routes") or {}
    route = routes.get(model)
    return bool(
        raw.get("payment_rule") == POOL_PAYMENT_RULE
        and program.get("collection") == "C1"
        and program.get("variant") == "base"
        and program.get("use") == "training"
        and arm.get("role") == "expert"
        and arm.get("reasoning_effort") == "low"
        and model in REASONING_OFF_TEACHERS
        and model in GENERATOR_ROUTES
        and (route == GENERATOR_ROUTES[model].tag or standing_tag_approved(model, route)
             or (model, route) == (REFERENCE_MODEL, REFERENCE_ROUTE))
        and not CORRECTION_TEACHERS.keys() & routes.keys()
    )


def draw_reasoning(raw, arm, batch_id, slot):
    """Return (requested effort, control flag) for one draw; the flag is None outside the lane."""
    if not c1_base_reasoning_lane(raw, arm):
        return arm["reasoning_effort"], None
    control = reasoning_control_draw(batch_id, slot)
    return (arm["reasoning_effort"] if control else REASONING_OFF_EFFORT), control


def allows_later_turn_budget_retry(program, arm):
    """Only these draw types may freeze the smaller reservation into their manifest."""
    collection = program.get("collection")
    if collection in ("C1", "C2") or collection in EFFORT_MEASUREMENTS:
        return (program.get("sandbox") in ("P8", "P9", "P10")
                and arm["model"] == MISTRAL_LARGE and arm["max_tokens"] == 8192)
    return (
        collection == "C4"
        and program.get("source_kind") == "funded_failure"
        and arm["model"] in FUNDED_RESCUE_RETRY_MODELS
        and arm["max_tokens"] > LATER_TURN_RETRY_TOKENS
    )


def is_eligible_training_ordinal(ordinal) -> bool:
    """Training ordinals exclude 200..399, which are sealed for A15 fit/pick dev selection."""
    return (
        type(ordinal) is int
        and 0 <= ordinal < BAND
        and ordinal not in A15_RESERVED_ORDINALS
    )

# None of the six approved teacher endpoints serves these exact student weights.
# S9 becomes available only after a real route/rights review pins the exact
# student revision in GENERATOR_ROUTES and this reviewed identifier matches.
STUDENT_REVISION = QWEN_STUDENT_REVISION
APPROVED_STUDENTS = {
    QWEN_STUDENT: QWEN_STUDENT_REVISION,
    INKLING_STUDENT: INKLING_STUDENT_REVISION,
}
STUDENT_CHECKPOINT_SHA = re.compile(r"[0-9a-f]{40}")


def normalize_student_revisions(extra_revisions=()):
    if not extra_revisions:
        return ()
    if isinstance(extra_revisions, str):
        extra_revisions = (extra_revisions,)
    normalized = []
    for rev in extra_revisions:
        if not isinstance(rev, str) or not STUDENT_CHECKPOINT_SHA.fullmatch(rev):
            raise ValueError(
                "student checkpoint revision must be a 40-char lowercase hex SHA"
            )
        if rev not in normalized:
            normalized.append(rev)
    return tuple(normalized)


def is_approved_student(model, revision):
    if not isinstance(model, str) or not isinstance(revision, str):
        return False
    canonical = model.lower()
    return canonical in APPROVED_STUDENTS and revision == APPROVED_STUDENTS[canonical]


def is_approved_student_checkpoint(model, revision, *, extra_revisions=()):
    allowed = normalize_student_revisions(extra_revisions)
    if is_approved_student(model, revision):
        return True
    if not isinstance(model, str) or not isinstance(revision, str):
        return False
    canonical = model.lower()
    return (
        canonical in APPROVED_STUDENTS
        and STUDENT_CHECKPOINT_SHA.fullmatch(revision) is not None
        and revision not in APPROVED_STUDENTS.values()
        and revision in allowed
    )


def is_hosted_quantized_student(model, revision, route):
    if not isinstance(model, str) or not isinstance(revision, str):
        return False
    canonical = model.lower()
    if canonical not in APPROVED_STUDENTS or canonical not in HOSTED_STUDENT_ROUTES:
        return False
    pinned = HOSTED_STUDENT_ROUTES[canonical]
    if revision != pinned.revision:
        return False
    return route == pinned.tag


def hosted_student_route(model=STUDENT):
    canonical = model.lower() if isinstance(model, str) else ""
    if canonical in APPROVED_STUDENTS and canonical in HOSTED_STUDENT_ROUTES:
        return HOSTED_STUDENT_ROUTES[canonical]
    revision = APPROVED_STUDENTS.get(canonical)
    route = GENERATOR_ROUTES.get(canonical) if revision is not None else None
    if route is None or route.revision != revision:
        raise ValueError(
            f"no approved hosted route for the exact untuned {model} student"
        )
    return route


def _hash(value):
    return "sha256:" + judge.digest(value)


def _signed_registry_record(record, public_key):
    body = {k: v for k, v in record.items() if k != "signature"}
    if not isinstance(public_key, Ed25519PublicKey):
        raise ValueError("invalid registry publisher key")
    try:
        public_key.verify(
            base64.b64decode(record["signature"], validate=True),
            judge._json(body).encode(),
        )
    except (InvalidSignature, KeyError, TypeError, ValueError) as exc:
        raise ValueError("invalid registry publisher signature") from exc
    return body


def validate_catalog_entry(entry):
    required = {
        "schema",
        "family",
        "builder",
        "partition",
        "grader",
        "kind",
        "patterns",
        "aliases",
        "allowed_variants",
        "route_policy",
        "evidence",
    }
    if (
        not isinstance(entry, dict)
        or set(entry) != required
        or entry["schema"] != REGISTRY_SCHEMA
        or not FAMILY.fullmatch(str(entry["family"]))
        or entry["kind"] not in {"train", "evaluation"}
        or not re.fullmatch(r"[0-9a-f]{40}", str(entry["builder"]))
        or not SHA.fullmatch(str(entry["partition"]))
        or entry["route_policy"] != ROUTE_POLICY
        or entry["grader"] not in {"posting", "qualification", "outreach", "native", "chain", "frontier_v5"}
        or type(entry["patterns"]) is not int
        or not (64 if entry["grader"] == "frontier_v5" else 24) <= entry["patterns"] <= 10000
        or not isinstance(entry["allowed_variants"], list)
        or len(set(entry["allowed_variants"])) != len(entry["allowed_variants"])
        or not set(entry["allowed_variants"])
        <= (set(VARIANTS.values()) if entry["kind"] == "train" else {"heldout"})
        or (entry["kind"] == "train" and "base" not in entry["allowed_variants"])
        or not isinstance(entry["aliases"], dict)
        or set(entry["aliases"]) != set(entry["allowed_variants"])
    ):
        raise ValueError("invalid sandbox catalog record")
    for aliases in entry["aliases"].values():
        if (
            not isinstance(aliases, dict)
            or len(set(aliases.values())) != len(aliases)
            or any(
                not re.fullmatch(r"[a-z][a-z0-9_]{0,80}", str(s))
                for pair in aliases.items()
                for s in pair
            )
        ):
            raise ValueError("invalid producer tool alias table")
    return entry


def verify_admission(record, key):
    """A signed prospective sandbox admission, with independently collected gate evidence."""
    entry = validate_catalog_entry(_signed_registry_record(record, key))
    gates = entry["evidence"]
    if entry["kind"] == "evaluation":
        if (
            not isinstance(gates, dict)
            or gates.get("partition", {}).get("split_sha256") != entry["partition"]
        ):
            raise ValueError("held-out sandbox lacks its signed frozen partition")
        return entry
    required = {
        "independent_solver",
        "teacher",
        "lazy_policies",
        "patterns",
        "student",
        "partition",
    }
    if (
        not isinstance(gates, dict)
        or set(gates) != required
        or any(
            not isinstance(v, dict) or not SHA.fullmatch(str(v.get("artifact_sha256")))
            for v in gates.values()
        )
    ):
        raise ValueError("sandbox lacks the six reviewed gate artifacts")
    solver, teacher, student = (
        gates[k] for k in ("independent_solver", "teacher", "student")
    )

    def exact_count(x):
        return type(x) is int and x >= 0

    student_model = (
        student.get("model").lower() if isinstance(student.get("model"), str) else ""
    )
    is_v5 = entry["grader"] == "frontier_v5"
    expected_failures = (
        [
            "exhaust_sequential",
            "trust_majority_echo",
            "surface_name_match",
            "stated_brief_only",
            "drop_backup_proofs",
            "trust_vendor_self_report",
            "abstain_or_cite_nothing",
        ]
        if is_v5
        else ["suppress_all", "release_all", "copy_first", "cite_nothing"]
    )
    if is_v5:
        teacher_ok = (
            all(
                exact_count(teacher.get(k))
                for k in (
                    "frontier_tested",
                    "frontier_passed",
                    "search_tested",
                    "search_passed",
                    "misses_reviewed",
                )
            )
            and teacher["frontier_tested"] >= 200
            and teacher["search_tested"] == teacher["frontier_tested"]
            and 0.30 <= teacher["frontier_passed"] / teacher["frontier_tested"] <= 0.75
            and 0.80 <= teacher["search_passed"] / teacher["search_tested"] <= 1.0
            # Both arms have the same sample size. Compare the 10-point lift in counts.
            and 10 * (teacher["search_passed"] - teacher["frontier_passed"]) >= teacher["frontier_tested"]
            and teacher["misses_reviewed"] == teacher["search_tested"] - teacher["search_passed"]
        )
    else:
        teacher_ok = (
            all(exact_count(teacher.get(k)) for k in ("tested", "passed", "misses_reviewed"))
            and teacher["tested"] > 0
            and 0.90 <= teacher["passed"] / teacher["tested"] <= 1
            and teacher["misses_reviewed"] == teacher["tested"] - teacher["passed"]
        )
    prefix_ok = (
        "prefix_forked" not in student
        or (exact_count(student.get("prefix_forked")) and student["prefix_forked"] <= student.get("tested", 0))
    )
    if (
        not all(
            exact_count(x)
            for x in (
                solver.get("tested"),
                solver.get("matched"),
                student.get("tested"),
                student.get("passed"),
            )
        )
        or solver["tested"] < 200
        or solver["matched"] != solver["tested"]
        or not teacher_ok
        or not prefix_ok
        or student["tested"] <= 0
        or not 0.15 <= student["passed"] / student["tested"] <= 0.75
        or student_model not in APPROVED_STUDENTS
        or (
            "model_revision" in student
            and student.get("model_revision") != APPROVED_STUDENTS[student_model]
        )
        or gates["lazy_policies"].get("failures") != expected_failures
        or gates["patterns"].get("distinct") != entry["patterns"]
        or gates["partition"].get("split_sha256") != entry["partition"]
    ):
        raise ValueError("sandbox admission gates did not pass")
    return entry


@lru_cache(maxsize=1)
def _builtins():
    # Ordered oldest to newest. Preserve the exact old records for immutable replays.
    versions = {}
    for record in json.loads(Path(__file__).with_name("sandbox_programs_v3.json").read_bytes()):
        entry = validate_catalog_entry(record)
        family = versions.setdefault(entry["family"], {})
        digest = _hash(entry)
        if digest in family:
            raise ValueError("duplicate registered sandbox revision")
        family[digest] = entry
    return versions


class UnknownSandboxRevision(ValueError):
    """A known sandbox refers to a revision absent from this reader's catalog."""


def configure_registry_reader(scoped_environment):
    """Expose only the public verification inputs to an offline catalog reader."""
    for key in ("LAB_ARENA_SANDBOX_REGISTRY", "LAB_ARENA_COLLECTION_TRAINER_PUBLIC_KEY_FILE"):
        if key in scoped_environment:
            os.environ[key] = scoped_environment[key]


def sandbox(family, registry_sha256=None):
    if not isinstance(family, str) or not FAMILY.fullmatch(family):
        raise ValueError("unknown sandbox family")
    if registry_sha256 is not None and (not isinstance(registry_sha256, str) or not SHA.fullmatch(registry_sha256)):
        raise ValueError("invalid sandbox registry digest")
    known = _builtins().get(family)
    if known:
        if registry_sha256 is None:
            return known[next(reversed(known))]
        if registry_sha256 not in known:
            raise UnknownSandboxRevision("unknown sandbox registry digest")
        return known[registry_sha256]
    directory, key = os.getenv("LAB_ARENA_SANDBOX_REGISTRY"), os.getenv(
        "LAB_ARENA_COLLECTION_TRAINER_PUBLIC_KEY_FILE"
    )
    if not directory or not key:
        raise ValueError("unknown sandbox family")
    from scripts.collection_review import read_file

    path = Path(directory) / (family + ".json")
    if not path.is_file():
        raise ValueError("unknown sandbox family")
    result = verify_admission(
        json.loads(read_file(path, maximum=1 << 20)),
        load_pem_public_key(read_file(Path(key), maximum=8192, private=False)),
    )
    if result["family"] != family or (registry_sha256 is not None and _hash(result) != registry_sha256):
        raise ValueError("registry identity changed")
    return result


def initial_sandbox(family):
    versions = _builtins().get(family)
    return sandbox(family, next(iter(versions)) if versions else None)


def sandbox_for_builder(family, revision):
    versions = _builtins().get(family)
    entries = versions.values() if versions else (sandbox(family),)
    matches = [entry for entry in entries if entry["builder"] == revision]
    if len(matches) != 1:
        raise ValueError("no unique sandbox registration for this builder")
    return matches[0]


def identity(scenario):
    match = SCENARIO.fullmatch(str(scenario))
    if not match:
        raise ValueError("invalid registered scenario")
    family, seed = match[1], int(match[2])
    band, ordinal = divmod(seed, BAND)
    if band not in VARIANTS:
        raise ValueError("scenario is outside the registered training variants")
    return family, VARIANTS[band], ordinal


def program_entry(doc):
    digest = doc.get("registry_sha256")
    if not isinstance(digest, str) or not SHA.fullmatch(digest):
        raise ValueError("missing sandbox registry digest")
    return sandbox(doc.get("sandbox"), digest)


def is_retired_program(doc):
    return bool(doc) and program_entry(doc) != sandbox(doc["sandbox"])


def revision_scoped_program(doc):
    """The initial revision keeps its original batch ID, including after retirement."""
    if not doc:
        return False
    versions = _builtins().get(doc["sandbox"])
    return bool(versions) and doc["registry_sha256"] != next(iter(versions))


def program(collection, family, variant, *, source_kind=None, selection=None, registry_sha256=None):
    entry = sandbox(family, registry_sha256)
    if entry["kind"] != "train" or variant not in entry["allowed_variants"]:
        raise ValueError("evaluation sandbox or variant cannot run in the funding pool")
    doc = {
        "schema": SCHEMA,
        "collection": collection,
        "sandbox": family,
        "variant": variant,
        "use": "pass_rate_only" if collection in EFFORT_MEASUREMENTS else "training",
        "registry_sha256": _hash(entry),
    }
    if source_kind is not None:
        doc["source_kind"] = source_kind
    if selection is not None:
        doc["selection_sha256"] = selection
    return doc


def validate_program(raw, *, for_archive=False):
    doc = raw["program"]
    if not isinstance(doc, dict):
        raise ValueError("invalid registered program")
    collection, family, variant = (
        doc.get(k) for k in ("collection", "sandbox", "variant")
    )
    source_kind = doc.get("source_kind")
    selection = doc.get("selection_sha256")
    if (selection is not None) != (collection in EFFORT_MEASUREMENTS) or (
        selection and not SHA.fullmatch(str(selection))
    ):
        raise ValueError("effort comparisons require the frozen pass-rate selection")
    if collection not in {"C1", "C2", "C3", "C4", *EFFORT_MEASUREMENTS} or doc != program(
        collection, family, variant, source_kind=source_kind, selection=selection, registry_sha256=doc.get("registry_sha256")
    ):
        raise ValueError("registered program or provenance changed")
    if any(
        k in raw
        for k in (
            "successor_seeds",
            "correction_model",
            "auto_from_program",
            "series_arm_order",
        )
    ):
        raise ValueError("a registered research program has finite assigned work")
    if raw["split_sha256"] != program_entry(doc)["partition"]:
        raise ValueError("program split differs from its registry")
    cases, arms = raw["cases"], raw["arms"]
    models = [arm["model"] for arm in arms]
    if len(models) != len(set(models)) or any(
        identity(c["scenario_id"])[:2] != (family, variant)
        or (not for_archive and not is_eligible_training_ordinal(identity(c["scenario_id"])[2]))
        for c in cases
    ):
        raise ValueError("registered case or model roster differs")
    if collection == "C4":
        if len({c.get("decision_sha256") for c in cases}) != len(cases):
            raise ValueError("duplicate original correction decision")
        if CORRECTION_TEACHERS.keys() & set(models) and (
            tuple(models) not in CORRECTION_PAIRS or family != "P8" or source_kind != "funded_failure"
            or len(cases) != 1
        ):
            raise ValueError("Correction teacher requires one funded P8 failure paired with its registered control")
        if (
            source_kind not in {"node_student", "funded_failure"}
            or len(models) != 2
            or not (set(models) <= set(TEACHERS) or tuple(models) in CORRECTION_PAIRS)
            or any(
                not SHA.fullmatch(str(c.get("decision_sha256")))
                or "source_sha256" not in c
                for c in cases
            )
            or ("provenance_sha256" in raw) != (source_kind == "node_student")
        ):
            raise ValueError(
                "corrections require an authenticated source and two distinct teachers"
            )
    elif (
        source_kind is not None
        or "provenance_sha256" in raw
        or any("source_sha256" in c for c in cases)
    ):
        raise ValueError("fresh program cannot include correction evidence")
    if collection == "C3":
        hosted_student_route(models[0] if len(models) == 1 else STUDENT)
        if len(models) != 1 or models[0] not in APPROVED_STUDENTS:
            raise ValueError("a hosted student assignment must use the untuned student")
    if collection in {"C1", "C5"} and (
        set(models) != set(TEACHERS) or variant != "base"
    ):
        raise ValueError("the pass-rate map requires all six base teacher arms")
    if collection == FRONTIER_EFFORT and (
        family != "P10" or variant != "base" or len(cases) != 1
        or set(models) != set(FRONTIER_EFFORT_MODELS) or "route_parent" in raw
    ):
        raise ValueError("frontier effort requires one P10 base case and the prespecified two teachers")
    if collection == "C2" and (
        variant not in {"brief", "review"}
        or set(models) not in ({CLOSE, FAR}, set(REMAINING_TEACHERS), set(TEACHERS))
    ):
        raise ValueError(
            "the variant comparison requires an approved teacher cohort on brief or review"
        )
    expected_followups = {"C1": ["C4", "C5"], "C2": ["C4"], "C3": ["C4"]}.get(collection)
    pair = paired_followup(raw)
    if pair:
        if (collection != "C3" or family != "P8" or models != [INKLING_STUDENT]
                or variant != "base" or len(cases) != 1):
            raise ValueError("Paired follow-ups require one base P8 Mini case")
        expected_followups = correction_followups(pair)
    if "followups" in raw and (
        expected_followups is None or raw["followups"] != expected_followups
    ):
        raise ValueError("only C1, C2 and C3 programs may request their approved follow-ups")
    role = {"C3": "student", "C4": "continuation"}.get(collection, "expert")
    allowed_repeats = {
        "C1": (4, 8),
        "C2": (4, 8),
        "C3": (8,),
        "C4": (2,),
        "C5": (4, 8),
        FRONTIER_EFFORT: (8,),
    }[collection]
    observed_repeats = {a["repeats"] for a in arms}
    if (
        len(observed_repeats) != 1
        or any(
            a["role"] != role
            or a["repeats"] not in allowed_repeats
            or a["reasoning_effort"] not in arm_efforts(collection, a["model"], models)
            for a in arms
        )
    ):
        raise ValueError(
            "registered arm effort, role or repeats differ from the research design"
        )


def require_registered(database, doc):
    if is_retired_program(doc):
        raise ValueError("retired sandbox registration cannot fund new work")
    record = database.rpc(
        "collection_registered_sandbox_v1", {"p_family": doc["sandbox"]}
    )
    if record != {"kind": "train", "registry_sha256": doc["registry_sha256"]}:
        raise ValueError("database and pinned sandbox registry do not match")


def run_metadata(raw, scenario):
    if "program" not in raw:
        return {}
    family, _, ordinal = identity(scenario)
    return {
        "program": raw["program"],
        **({"route_parent":raw["route_parent"], "reference_route":raw["routes"][FAR]} if "route_parent" in raw else {}),
        "ordinal": ordinal,
        "case_pattern": ordinal % program_entry(raw["program"])["patterns"],
    }


def canonical_tool(doc, name):
    if not doc:
        return name
    aliases = program_entry(doc)["aliases"][doc["variant"]]
    return next(
        (canonical for canonical, actual in aliases.items() if actual == name), name
    )


def registered_builder(revision):
    if any(
        entry["kind"] == "train" and entry["builder"] == revision
        for versions in _builtins().values() for entry in versions.values()
    ):
        return True
    directory = os.getenv("LAB_ARENA_SANDBOX_REGISTRY")
    return bool(
        directory
        and any(
            sandbox(p.stem)["kind"] == "train"
            and sandbox(p.stem)["builder"] == revision
            for p in Path(directory).glob("P*.json")
            if FAMILY.fullmatch(p.stem)
        )
    )


def producer_partition(builders, family, seed):
    if family in ("P12", "P13", "P14", "P15"):
        from lab_arena.collection_v4 import enable_chains
        enable_chains(builders, family)
    elif family in ("P16", "P17", "P18", "P19"):
        from lab_arena.collection_v5 import enable_frontier_v5
        enable_frontier_v5(builders, family)
    return (
        builders.training_partition(family, seed=seed)
        if seed >= BAND
        else builders.training_partition(family)
    )


def baseline_excluded(group, row):
    """Check both the frozen index and the row, including archives predating the index flags."""
    from lab_arena.collection_training_eligibility import row_training_exclusion

    return bool(
        group.get("training_exclusion")
        or row["run_id"] in group.get("diagnostic_runs", {})
        or row.get("capture_hold")
        or row_training_exclusion(row)
    )


def verify_selection(proof, raw, *, prompt=None, offers=None):
    """Rebind a high-effort purchase to complete low-effort results from the private watcher."""
    from zipfile import ZipFile
    from hashlib import sha256
    from scripts.collection_review import read_file

    (sid,) = (c["scenario_id"] for c in raw["cases"])
    if (
        not isinstance(proof, dict)
        or set(proof) - {"source_manifest"} != {"schema", "snapshot", "scenario_id", "observations"}
        or proof["schema"] != "collection.pass-rate-selection.v1"
        or proof["scenario_id"] != sid
        or not re.fullmatch(r"[0-9a-f]{64}", str(proof["snapshot"]))
    ):
        raise ValueError("invalid pass-rate selection")
    observations = proof["observations"]
    retry_by_model = {arm["model"]: arm.get("budget_retry_tokens") for arm in raw["arms"]}
    repeat_counts = {a["repeats"] for a in raw["arms"]}
    if len(repeat_counts) != 1 or not repeat_counts <= {4, 8}:
        raise ValueError("invalid high-effort repeat count")
    repeats = repeat_counts.pop()
    if (
        not isinstance(observations, list)
        or len(observations) != repeats * len(TEACHERS)
        or len({r["run_id"] for r in observations}) != len(observations)
        or {(r["model"], r["repeat"]) for r in observations}
        != {(m, i) for m in TEACHERS for i in range(1, repeats + 1)}
        or any(type(r["pass"]) is not bool for r in observations)
        or not 0.25 <= sum(r["pass"] for r in observations) / len(observations) <= 0.75
    ):
        raise ValueError(
            "high-effort selection requires the same number of verified low-effort runs for every teacher"
        )
    root = Path(
        os.environ.get(
            "LAB_ARENA_COLLECTION_EXPORT_DIRECTORY",
            Path.home() / ".local/share/leadpoet/collection/watch/exports",
        )
    )
    from scripts.collection_export_index import read_index_bytes

    data = read_index_bytes(root / "snapshots" / (proof["snapshot"] + ".json"))
    if sha256(data).hexdigest() != proof["snapshot"]:
        raise ValueError("calibration index changed")
    index = json.loads(data)["offers"]
    batches = {r["batch"] for r in observations}
    if len(batches) != 1:
        raise ValueError("case was mixed across multiple baseline programs")
    batch = batches.pop()
    # Some valid C1 archives predate explicit allowance metadata. Bind the
    # existing comparison to its original manifest before interpreting a missing field.
    if not isinstance(batch, str) or not re.fullmatch(r"pool-[0-9a-f]{64}", batch):
        raise ValueError("invalid calibration source batch")
    parent = proof.get("source_manifest")
    if parent is None and offers is not None:
        path = offers / (batch + ".json")
        if path.is_file():
            parent = json.loads(read_file(path))
    if parent is not None:
        from lab_arena.collection_experiment import load_experiment

        source = load_experiment(parent, prompt, for_archive=True)
        if source.batch_id != batch or parent["program"]["collection"] != "C1":
            raise ValueError("calibration source manifest differs from the frozen original")
        if {a["model"]: a.get("budget_retry_tokens") for a in parent["arms"]} != retry_by_model:
            raise ValueError("high-effort limits must match the original baseline")
        if any(retry_by_model.values()):
            controls = {a["model"]: a for a in parent["arms"]}
            for arm in raw["arms"]:
                low = controls[arm["model"]]
                if any(low.get(field) != arm.get(field) for field in (
                    "budget_microusd", "max_steps", "max_tokens", "max_run_tokens", "repeats", "capture_reasoning",
                )):
                    raise ValueError("high-effort limits must match the original baseline")
    g = index[batch][sid]
    filename = g["dataset_sha256"].removeprefix("sha256:") + ".zip"
    if g["file"] != filename or not re.fullmatch(r"[0-9a-f]{64}\.zip", filename):
        raise ValueError("calibration archive differs")
    path = root / batch / filename
    if sha256(read_file(path, maximum=256 << 20)).hexdigest() != g["archive_sha256"]:
        raise ValueError("calibration archive changed")
    with ZipFile(path) as archive:
        for obs in observations:
            rid = obs["run_id"]
            if rid not in g["released"]:
                raise ValueError("calibration row was not released")
            blob = archive.read("trajectories/" + rid + ".jsonl")
            r = json.loads(blob)
            expected_retry = retry_by_model[obs["model"]]
            # A legacy export can omit the field only if we verified its frozen low-arm settings.
            recorded_retry = r["experiment"].get("budget_retry_tokens", expected_retry if parent is not None else None)
            if (
                "sha256:" + sha256(blob).hexdigest() != obs["row_sha256"]
                or r["model"] != obs["model"]
                or (parent is not None and (r["batch_id"] != batch or r["settings_sha256"] != source.settings_hash))
                or r["run_id"] != rid
                or r["scenario_id"] != sid
                or r["experiment"]["repeat"] != obs["repeat"]
                or r["experiment"]["reasoning_effort"] != "low"
                or recorded_retry != expected_retry
                or r["provider_route"] != raw["routes"][obs["model"]]
                or r["experiment"]["program"]
                != program("C1", raw["program"]["sandbox"], "base", registry_sha256=raw["program"]["registry_sha256"])
                or not r["verified_complete"]
                or r["verified_task_pass"] is not obs["pass"]
                or baseline_excluded(g, r)
            ):
                raise ValueError(
                    "calibration row differs from original verified outcome"
                )


def source_case(source):
    rejected = source["rejected"]
    tools = []
    for call in rejected.get("tool_calls") or []:
        function = call["function"]
        arguments = function.get("arguments")
        try:
            value = json.loads(arguments)
        except (ValueError, TypeError):
            value = arguments
        tools.append({"name": function["name"], "arguments": value})
    action = {"content": rejected.get("content") or "", "tools": tools}
    return {
        "scenario_id": source["scenario_id"],
        "source_sha256": _hash(source),
        "decision_sha256": _hash(
            [source["student_model"], source["checkpoint_sha256"], action]
        ),
    }
