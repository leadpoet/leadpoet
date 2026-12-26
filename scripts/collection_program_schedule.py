"""Compile finite, repeatable V3 experimentation packs from the reviewed registry and observed outcomes."""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from functools import partial
from io import BytesIO
from itertools import chain, groupby, islice
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile
from hashlib import sha256

from lab_arena import collection_programs as programs
from lab_arena.collection_broker import REFERENCE_MODEL, REFERENCE_ROUTE
from lab_arena.collection_experiment import SCHEMA, NAME, _hash, load_experiment
from lab_arena.collection_generation import CAPTURE_V2
from lab_arena.collection_intake import CORRECTION_PAIRS, GENERATOR_ROUTES, STANDING_ROUTES, standing_tag
from lab_arena.collection_pool import POOL_PAYMENT_RULE, POOL_TERMS_HASH
from lab_arena.collection_workflow import workflow_sources
from scripts.collection_export_index import read_index_bytes
from scripts.collection_program_caps import RECOMMENDED_CAPS_MICROUSD
from scripts.collection_review import read_file

FOLLOWUP_COLLECTION_ORDER = {"C3": 0, "C2": 1, "C1": 2}
FOLLOWUP_SANDBOX_ORDER = {"P8": 0, "P9": 1, "P10": 2, "P7": 3}
FOLLOWUP_VARIANT_ORDER = {"review": 0, "brief": 1, "base": 2}
DEFAULT_C4_TEACHERS = (
    programs.CLOSE,
    programs.FAR,
    "nvidia/nemotron-3.5-super-vl",
)
FRONTIER_C4_TEACHERS = ("moonshotai/kimi-k3.1-pro", programs.FAR, "mistralai/mistral-large-4-0")
FAST_C4_TEACHERS = (
    "deepseek/deepseek-v4.1-flash-1017",
    programs.CLOSE,
    "mistralai/mistral-large-4-0",
    "nvidia/nemotron-3.5-super-vl",
)


def _normalize_followup_collections(collections) -> set[str] | None:
    if collections is None:
        return None
    raw = (
        [c.strip().upper() for c in collections.split(",") if c.strip()]
        if isinstance(collections, str)
        else [str(c).strip().upper() for c in collections if str(c).strip()]
    )
    if not raw or any(c not in FOLLOWUP_COLLECTION_ORDER for c in raw):
        raise ValueError("follow-up collections filter must be a non-empty subset of C1, C2, C3")
    return set(raw)


def _normalize_c4_teachers(c4_teachers) -> tuple[str, ...]:
    if c4_teachers is None:
        return DEFAULT_C4_TEACHERS
    if isinstance(c4_teachers, str) and c4_teachers.strip().lower() == "fast":
        return FAST_C4_TEACHERS
    if isinstance(c4_teachers, str) and c4_teachers.strip().lower() == "frontier":
        return FRONTIER_C4_TEACHERS
    items = (
        [m.strip() for m in c4_teachers.split(",") if m.strip()]
        if isinstance(c4_teachers, str)
        else [str(m).strip() for m in c4_teachers if str(m).strip()]
    )
    deduped = tuple(dict.fromkeys(items))
    if tuple(items) in CORRECTION_PAIRS:
        return tuple(items)
    allowed = set(STANDING_ROUTES) | {REFERENCE_MODEL}
    if len(deduped) < 2 or any(m not in GENERATOR_ROUTES or m not in allowed for m in deduped):
        raise ValueError("c4_teachers requires at least two approved standing teacher models")
    return deduped


def funded_rescue_teachers(teacher_pool, source_model, decision, *, rotate=False):
    choices = tuple(model for model in teacher_pool if model != source_model)
    if len(choices) < 2:
        raise ValueError("at least two distinct C4 rescue teachers required")
    if rotate:
        offset = int(decision.removeprefix("sha256:"), 16) % len(choices)
        choices = choices[offset:] + choices[:offset]
    return choices[:2]


def _followup_manifest_sort_key(item: tuple[str, dict]) -> tuple[int, int, int, str]:
    batch_id, doc = item
    prog = doc.get("program") or {}
    return (
        FOLLOWUP_COLLECTION_ORDER.get(prog.get("collection"), 9),
        FOLLOWUP_SANDBOX_ORDER.get(prog.get("sandbox"), 9),
        FOLLOWUP_VARIANT_ORDER.get(prog.get("variant"), 9),
        batch_id,
    )


def _pack(
    doc,
    cases,
    models,
    cap,
    *,
    repeats=None,
    receipts=None,
    reference_route=REFERENCE_ROUTE,
    long_turn_models=(),
    mistral_budget_fallback=False,
    student_reasoning_effort="low",
):
    collection = doc["collection"]
    role = {"C3": "student", "C4": "continuation"}.get(collection, "expert")
    default_repeat = {"C3": 8, "C4": 2}.get(collection, 4)
    repeat = default_repeat if repeats is None else repeats
    arms = [
        dict(
            id=f"{role}-{i}",
            role=role,
            model=m,
            repeats=repeat,
            max_steps=32,
            max_tokens=16384 if m in long_turn_models else 8192,
            max_run_tokens=65536,
            reasoning_effort=_arm_effort(collection, m, models, student_reasoning_effort),
            capture_reasoning=True,
            budget_microusd=cap[m],
        )
        for i, m in enumerate(models, 1)
    ]
    if collection == "C4" or (mistral_budget_fallback and collection in ("C1", "C2")):
        for arm in arms:
            if programs.allows_later_turn_budget_retry(doc, arm):
                arm["budget_retry_tokens"] = programs.LATER_TURN_RETRY_TOKENS
    slots = len(cases) * repeat * len(models)
    raw = dict(
        schema=SCHEMA,
        id=f"v3-{collection.lower()}-{doc['sandbox'].lower()}-{doc['variant']}",
        mode="live",
        program=doc,
        payment_rule=POOL_PAYMENT_RULE,
        capture_version=CAPTURE_V2,
        terms_sha256=POOL_TERMS_HASH,
        split_sha256=programs.sandbox(doc["sandbox"])["partition"],
        arms=arms,
        cases=cases,
        max_slots=slots,
        budget_microusd=len(cases)
        * sum(a["budget_microusd"] * a["repeats"] for a in arms),
        question="Which observed sales decisions satisfy the frozen native checks?",
        pass_mark="Complete workflow and exact native task evidence.",
        routes={
            m: reference_route if m == REFERENCE_MODEL else standing_tag(m, models)
            for m in models
        },
    )
    if receipts:
        raw["provenance_sha256"] = _hash(receipts)
    return raw


def _arm_effort(collection, model, models, student_effort="low"):
    """Correction teachers default to reasoning off; a C3 student only when selected."""
    allowed = programs.arm_efforts(collection, model, models)
    if collection == "C3" and student_effort in allowed:
        return student_effort
    if collection == "C3" and student_effort != "low":
        raise ValueError("reasoning-off student draws require an approved off-capable student")
    return allowed[0]


def slot_keys(raw, *, scenarios=None):
    registry = (raw.get("program") or {}).get("registry_sha256")
    arms = [(a["model"], a["role"], a["reasoning_effort"], range(1, a["repeats"] + 1))
            for a in raw["arms"]]
    for case in raw["cases"]:
        sid = case["scenario_id"]
        if scenarios is not None and sid not in scenarios:
            continue
        decision = case.get("decision_sha256", case.get("source_sha256"))
        for model, role, effort, repeats in arms:
            for repeat in repeats:
                yield registry, sid, decision, model, role, effort, repeat


def _correction_key(raw, case):
    program = raw["program"]
    return (program["registry_sha256"], program["source_kind"],
            case["scenario_id"], case["decision_sha256"])


def source_coverage(raws):
    coverage = defaultdict(set)
    for raw in raws:
        metadata = raw.get("program") or {}
        if metadata.get("collection") != "C4" or programs.is_retired_program(metadata):
            continue
        for case in raw["cases"]:
            family, variant, ordinal = programs.identity(case["scenario_id"])
            coverage[(family, variant, ordinal, metadata["source_kind"])].add(
                case["decision_sha256"]
            )
    return coverage


def calibration_ordinals(family, *, start=0, count=200):
    if (
        type(start) is not int
        or type(count) is not int
        or start < 0
        or count < 1
    ):
        raise ValueError("invalid ordinal window")
    if start == 0 and count == 200:
        # Spread across pattern strata even when a future registry has more than 200.
        span = max(programs.sandbox(family)["patterns"], 200)
        ordinals = [i * span // 200 for i in range(200)]
    else:
        ordinals = [start + i for i in range(count)]
    if any(not programs.is_eligible_training_ordinal(n) for n in ordinals):
        raise ValueError(
            "training ordinals cannot overlap A15 reserved dev ordinals (200..399) or exceed band width"
        )
    return ordinals


def _select_ordinals(base_ordinals, *, band, parity):
    if parity == "default":
        selected = base_ordinals[:: 2 if band in (2, 3) else 1]
    elif parity == "even":
        selected = [n for n in base_ordinals if n % 2 == 0]
    elif parity == "odd":
        selected = [n for n in base_ordinals if n % 2 == 1]
    elif parity == "all":
        selected = list(base_ordinals)
    else:
        raise ValueError("unknown ordinal parity")
    if not selected:
        raise ValueError("selected ordinal parity produced no cases")
    return selected


def _c2_models(cohort):
    if cohort in ("default", "paired"):
        return (programs.CLOSE, programs.FAR)
    if cohort == "remaining":
        return programs.REMAINING_TEACHERS
    if cohort == "all":
        return programs.TEACHERS
    raise ValueError("unknown C2 teacher cohort")


def _append_chunked_packs(
    packs, make_pack, doc, family, band, ordinals, models, cap, *, size, repeats=None
):
    cases = [
        {"scenario_id": f"{family}-s{band * programs.BAND + n}"}
        for n in ordinals
    ]
    # The first case is always a separate canary. Expanding the
    # series keeps that exact manifest and never buys its slots twice.
    packs.append(make_pack(doc, cases[:1], models, cap, repeats=repeats))
    for i in range(1, len(cases), size):
        packs.append(make_pack(doc, cases[i : i + size], models, cap, repeats=repeats))


def publish(packs, prompt, directory, inputs, *, skip_owned_cases=False, new_only=False):
    """Fail before publishing a changed purchase of a slot. Retries reuse the original immutable ID."""
    from lab_arena import collection_email_rl, collection_gtm_workflows, collection_icp_fit, collection_p_panel_spec, collection_ranked_spec, collection_scorecard
    from lab_arena import collection_sales_workflows
    from lab_arena import collection_sales_recovery_index
    from lead_order_vault import icp_fit
    from scripts.prepare_collection_experiment import (
        lock_pool_directory,
        store_private_json,
    )

    evaluation_loaders = {icp_fit.SCHEMA: collection_icp_fit.load,
                          collection_icp_fit.FRONTIER_SCHEMA: collection_icp_fit.load,
                          collection_gtm_workflows.SCHEMA: collection_gtm_workflows.load,
                          collection_email_rl.SCHEMA: collection_email_rl.load,
                          collection_scorecard.SCHEMA: collection_scorecard.load,
                          collection_sales_workflows.SCHEMA: lambda raw: load_experiment(raw, prompt),
                          collection_sales_recovery_index.SCHEMA: lambda raw: load_experiment(raw, prompt),
                          collection_ranked_spec.SCHEMA: collection_ranked_spec.load,
                          collection_p_panel_spec.SCHEMA: collection_p_panel_spec.load}
    # Every slot key includes the scenario. Keep all manifests for global
    # quotas and validation, but expand only potentially conflicting slots.
    packs = list(packs)
    requested = {case["scenario_id"] for pack in packs for case in pack["cases"]}
    staged = {}
    with lock_pool_directory(directory):
        occupied = {}
        correction_owners = {}
        verified_owners = set()
        existing = []
        originals = {}
        for path in sorted(directory.glob("pool-*.json")):
            old = json.loads(read_file(path))
            # Frozen evaluations share this directory but own no training slots.
            load_evaluation = evaluation_loaders.get(old.get("schema"))
            if load_evaluation is not None:
                if load_evaluation(old).batch_id != path.stem:
                    raise ValueError("evaluation offer differs from its batch identity")
                continue
            existing.append(old)
            if "route_parent" not in old:
                originals[path.stem] = old
            program = old.get("program") or {}
            if program.get("collection") == "C4" and not programs.is_retired_program(program):
                for case in old["cases"]:
                    correction_owners.setdefault(_correction_key(old, case), (path.stem, old))
            for slot in slot_keys(old, scenarios=requested):
                occupied.setdefault(slot, old.get("route_parent", path.stem))
        for raw in packs:
            spec = load_experiment(raw, prompt)
            if programs.is_retired_program(raw["program"]):
                raise ValueError("retired sandbox versions cannot be purchased")
            bid = spec.batch_id
            if raw["program"]["collection"] == programs.FRONTIER_EFFORT:
                from lab_arena.collection_frontier_effort import reject_prior_purchase
                other_batches = (json.loads(read_file(path)) for path in directory.glob("*.json")
                                 if not path.name.startswith("pool-"))
                reject_prior_purchase(raw, chain(existing, other_batches, (s.raw for s in staged.values())))
            available = raw["cases"]
            if skip_owned_cases:
                # An extension can grow a previously staged, short final chunk.
                available = [case for case in available
                             if all(occupied.get(key, bid) == bid
                                    for key in slot_keys(dict(raw, cases=[case])))]
            elif raw["program"]["collection"] == "C4":
                # The discovery pass runs outside this lock. A concurrent publisher
                # may already have bought this exact decision using different teachers.
                available = []
                for case in raw["cases"]:
                    owner = correction_owners.get(_correction_key(raw, case))
                    if owner is None or owner[0] == bid:
                        available.append(case)
                    elif owner[0] not in verified_owners:
                        if load_experiment(owner[1], prompt).batch_id != owner[0]:
                            raise ValueError("prior correction differs from its frozen manifest")
                        verified_owners.add(owner[0])
            if not available:
                continue
            if len(available) != len(raw["cases"]):
                repeats = sum(a["repeats"] for a in raw["arms"])
                case_cap = sum(a["repeats"] * a["budget_microusd"] for a in raw["arms"])
                raw = dict(raw, cases=available, max_slots=len(available) * repeats,
                           budget_microusd=len(available) * case_cap)
                spec = load_experiment(raw, prompt)
                bid = spec.batch_id
            if raw["program"]["collection"] == "C4":
                for case in available:
                    correction_owners[_correction_key(raw, case)] = (bid, raw)
            purchase = raw.get("route_parent", bid)
            if purchase != bid:
                original = originals.get(purchase)
                if original is None or load_experiment(original, prompt).batch_id != purchase:
                    raise ValueError("standing route successor requires the original frozen pack")
            overlap = {
                occupied[s]
                for s in slot_keys(raw)
                if s in occupied and occupied[s] != purchase
            }
            if overlap:
                raise ValueError(
                    "an equivalent funded slot already exists in "
                    + ",".join(sorted(overlap))
                )
            for s in slot_keys(raw):
                occupied[s] = purchase
            staged[bid] = spec
        all_manifests = existing + [v.raw for v in staged.values()]
        for (*_, origin), decisions in source_coverage(all_manifests).items():
            if len(decisions) > programs.SOURCES_PER_ORDINAL[origin]:
                raise ValueError(
                    "correction source allocation exceeded for this ordinal"
                )
        maps = defaultdict(set)
        for raw in all_manifests:
            doc = raw.get("program") or {}
            if doc.get("collection") == "C5" and not programs.is_retired_program(doc):
                maps[doc["sandbox"]].update(
                    case["scenario_id"] for case in raw["cases"]
                )
        if any(len(seeds) > 50 for seeds in maps.values()):
            raise ValueError("effort sweep exceeds its frozen 50 selected seeds")
        required = set()
        for spec in staged.values():
            required.add(spec.raw["split_sha256"])
            required.update(
                c["source_sha256"] for c in spec.raw["cases"] if "source_sha256" in c
            )
            if spec.raw.get("provenance_sha256"):
                required.add(spec.raw["provenance_sha256"])
            if spec.raw["program"].get("selection_sha256"):
                required.add(spec.raw["program"]["selection_sha256"])
        for digest in sorted(required):
            path = inputs[0] / (digest[7:] + ".json")
            if digest in inputs[1]:
                if _hash(inputs[1][digest]) != digest:
                    raise ValueError("input does not match its address")
                store_private_json(path, inputs[1][digest])
            elif _hash(json.loads(read_file(path))) != digest:
                raise ValueError("existing experiment input changed")
        # Compiler retries return the frozen plan. Reconciliation reports
        # only offers actually created by this invocation.
        published = {}
        for bid, spec in staged.items():
            created = store_private_json(directory / (bid + ".json"), spec.raw)
            if created or not new_only:
                published[bid] = spec
    return [
        {
            "batch": bid,
            "slots": len(s.slots),
            "program": s.raw["program"],
            "max_microusd": s.raw["budget_microusd"],
        }
        for bid, s in published.items()
    ]


def compile_program(args):
    import importlib
    from scripts.run_lab_arena_service import load_scoped_environment
    from lab_arena.collection_experiment import verify_provenance

    if args.collection == "C3" and not getattr(args, "student_model", None):
        raise ValueError("Direct C3 preparation requires --student-model")
    requested_teachers = getattr(args, "c4_teachers", None)
    reserve_pair = args.collection == "C3" and requested_teachers is not None
    if reserve_pair:
        if (_normalize_c4_teachers(requested_teachers) not in CORRECTION_PAIRS
                or not getattr(args, "followups", False) or args.family != ["P8"]
                or getattr(args, "student_model", None) != programs.INKLING_STUDENT
                or getattr(args, "ordinal_count", None) != 1 or getattr(args, "all_variants", False)):
            raise ValueError("Paired follow-ups require one base P8 Mini case and the explicit pair")
    elif requested_teachers is not None and args.collection != "C4":
        raise ValueError("C4 teachers can only be selected for a correction")
    elif requested_teachers and _normalize_c4_teachers(requested_teachers) in CORRECTION_PAIRS:
        raise ValueError("A registered pair is only available through reconcile-v3 on funded Mini failures")
    if getattr(args, "student_model", None) is not None and args.collection not in (
        "C3",
        "scale-overnight",
        "pilot-wedge",
    ):
        raise ValueError("student model selection requires a hosted C3 program")
    teacher_cohort = getattr(args, "teacher_cohort", "default") or "default"
    if teacher_cohort != "default" and args.collection != "C2":
        raise ValueError("teacher cohort selection applies only to C2")
    ordinal_parity = getattr(args, "ordinal_parity", "default") or "default"
    if ordinal_parity != "default" and args.collection not in ("C1", "C2", "C3"):
        raise ValueError("ordinal parity selection applies only to C1, C2 and C3")
    custom_repeats = getattr(args, "repeats", None)
    if custom_repeats is not None and (
        args.collection
        not in ("C1", "C2", "expand-c2", "expand-overnight", "scale-overnight", "pilot-wedge")
        or custom_repeats not in (4, 8)
    ):
        raise ValueError("custom repeat count must be 4 or 8 on C1 or C2 programs")
    ordinal_start = getattr(args, "ordinal_start", 0)
    ordinal_count = getattr(args, "ordinal_count", 200)
    fallback = getattr(args, "mistral_budget_fallback", False)
    if fallback and (args.collection not in ("C1", "C2") or set(args.family) - {"P8", "P9", "P10"}
                     or (args.collection == "C2" and "mistralai/mistral-large-4-0" not in _c2_models(teacher_cohort))):
        raise ValueError("Mistral budget fallback requires a matched C1/C2 Mistral teacher pack on P8, P9 or P10")
    student_effort = getattr(args, "student_reasoning_effort", "low") or "low"
    if student_effort != "low" and args.collection != "C3":
        raise ValueError("student reasoning effort selection applies only to a hosted C3 program")
    make_pack = partial(
        _pack,
        reference_route=getattr(args, "reference_route", REFERENCE_ROUTE),
        long_turn_models=getattr(args, "long_turn_model", ()),
        mistral_budget_fallback=fallback,
        student_reasoning_effort=student_effort,
    )
    if args.environment_file:
        load_scoped_environment(args.environment_file)
    use_recommended = bool(getattr(args, "recommended_caps", False))
    cap_microusd = getattr(args, "cap_microusd", None)
    if args.collection in ("C4", "scale-overnight", "pilot-wedge") and cap_microusd is None:
        use_recommended = True
    if use_recommended:
        if cap_microusd is not None:
            raise ValueError("choose either --cap-microusd or --recommended-caps")
        if args.start_pack < 0 or (args.pack_count is not None and args.pack_count < 1):
            raise ValueError("invalid spending ceiling or pack range")
        cap = RECOMMENDED_CAPS_MICROUSD.copy()
    else:
        if (
            (type(cap_microusd) is not int or not 1 <= cap_microusd <= 10_000_000_000)
            or args.start_pack < 0
            or (args.pack_count is not None and args.pack_count < 1)
        ):
            raise ValueError("invalid spending ceiling or pack range")
        cap = dict.fromkeys(RECOMMENDED_CAPS_MICROUSD, cap_microusd)
    overrides = set()
    for override in args.cap_for:
        model, sep, value = override.partition("=")
        if (
            model not in cap
            or not sep
            or not value.isdecimal()
            or not 1 <= int(value) <= 10_000_000_000
            or model in overrides
        ):
            raise ValueError("invalid or duplicate per-model spending cap")
        overrides.add(model)
        cap[model] = int(value)
    prompt = json.loads(read_file(args.prompt))
    objects = {}
    packs = []
    size = 25
    for family in args.family:
        entry = programs.sandbox(family)
        with workflow_sources(
            args.champion_repo,
            args.poet_repo,
            corrections=True,
            builder_revision=entry["builder"],
        ) as sources:
            split = programs.producer_partition(sources[1], family, programs.BAND)
            if _hash(split) != entry["partition"]:
                raise ValueError("registry differs from producer split")
            native = (
                importlib.import_module("gtm_chains_v4")
                if entry.get("grader") == "chain"
                else (
                    importlib.import_module("gtm_frontier_v5")
                    if entry.get("grader") == "frontier_v5"
                    else getattr(sources[1], "sandbox_v3", None)
                )
            )
            if native is None or any(
                native.tool_aliases(family, b) != entry["aliases"][v]
                for b, v in programs.VARIANTS.items()
            ):
                raise ValueError(
                    "registered tool schemas differ from the pinned producer"
                )
            objects[_hash(split)] = split
            if args.collection in ("C1", "C2", "C3"):
                if args.student_bundle or args.exports:
                    raise ValueError("fresh programs do not take source evidence")
                base_ordinals = calibration_ordinals(
                    family, start=ordinal_start, count=ordinal_count
                )
                bands = (
                    (2, 3)
                    if args.collection == "C2"
                    else (
                        (1, 2, 3)
                        if args.collection == "C3" and getattr(args, "all_variants", False)
                        else (1,)
                    )
                )
                for band in bands:
                    ordinals = _select_ordinals(
                        base_ordinals, band=band, parity=ordinal_parity
                    )
                    doc = programs.program(
                        args.collection, family, programs.VARIANTS[band]
                    )
                    models = (
                        programs.TEACHERS
                        if args.collection == "C1"
                        else _c2_models(teacher_cohort)
                    )
                    if args.collection == "C3":
                        programs.hosted_student_route(args.student_model)
                        models = (args.student_model.lower(),)
                        cap.setdefault(
                            models[0],
                            RECOMMENDED_CAPS_MICROUSD.get(models[0], 15_000)
                            if use_recommended
                            else cap_microusd,
                        )
                    _append_chunked_packs(
                        packs,
                        make_pack,
                        doc,
                        family,
                        band,
                        ordinals,
                        models,
                        cap,
                        size=size,
                        repeats=custom_repeats,
                    )
                continue
            if args.collection == "expand-c2":
                if args.student_bundle or args.exports:
                    raise ValueError("fresh programs do not take source evidence")
                base_ordinals = calibration_ordinals(
                    family, start=ordinal_start, count=ordinal_count
                )
                for band in (2, 3):
                    doc = programs.program("C2", family, programs.VARIANTS[band])
                    for parity, models in (
                        ("even", programs.REMAINING_TEACHERS),
                        ("odd", programs.TEACHERS),
                    ):
                        _append_chunked_packs(
                            packs,
                            make_pack,
                            doc,
                            family,
                            band,
                            _select_ordinals(base_ordinals, band=band, parity=parity),
                            models,
                            cap,
                            size=size,
                            repeats=custom_repeats,
                        )
                continue
            if args.collection == "expand-overnight":
                if args.student_bundle or args.exports:
                    raise ValueError("fresh programs do not take source evidence")
                if ordinal_start == 0:
                    wave2_start = 400
                elif type(ordinal_start) is int and ordinal_start >= 400:
                    wave2_start = ordinal_start
                else:
                    raise ValueError(
                        "expand-overnight wave-2 ordinal start must be >= 400"
                    )
                c2_ordinals = calibration_ordinals(family, start=0, count=200)
                for band in (2, 3):
                    doc = programs.program("C2", family, programs.VARIANTS[band])
                    for parity, models in (
                        ("even", programs.REMAINING_TEACHERS),
                        ("odd", programs.TEACHERS),
                    ):
                        _append_chunked_packs(
                            packs,
                            make_pack,
                            doc,
                            family,
                            band,
                            _select_ordinals(c2_ordinals, band=band, parity=parity),
                            models,
                            cap,
                            size=size,
                            repeats=custom_repeats,
                        )
                wave2_ordinals = calibration_ordinals(
                    family, start=wave2_start, count=ordinal_count
                )
                _append_chunked_packs(
                    packs,
                    make_pack,
                    programs.program("C1", family, "base"),
                    family,
                    1,
                    wave2_ordinals,
                    programs.TEACHERS,
                    cap,
                    size=size,
                    repeats=8 if custom_repeats is None else custom_repeats,
                )
                continue
            if args.collection in ("scale-overnight", "pilot-wedge"):
                if args.student_bundle or args.exports:
                    raise ValueError("fresh programs do not take source evidence")
                if ordinal_start == 0:
                    wave2_start = 400
                elif type(ordinal_start) is int and ordinal_start >= 400:
                    wave2_start = ordinal_start
                else:
                    raise ValueError(
                        f"{args.collection} wave-2 ordinal start must be >= 400"
                    )
                student_model = (
                    getattr(args, "student_model", None) or programs.INKLING_STUDENT
                ).lower()
                programs.hosted_student_route(student_model)
                cap.setdefault(
                    student_model,
                    RECOMMENDED_CAPS_MICROUSD.get(student_model, 15_000)
                    if use_recommended
                    else cap_microusd,
                )
                wave1_ordinals = (
                    calibration_ordinals(family, start=0, count=200)
                    if ordinal_start == 0
                    else []
                )
                wave2_ordinals = calibration_ordinals(
                    family, start=wave2_start, count=ordinal_count
                )
                pilot = args.collection == "pilot-wedge"
                chain_pilot = pilot and entry["grader"] in {"chain", "frontier_v5"}
                student_bands = (2, 3) if pilot and not chain_pilot else (1, 2, 3)
                for c3_ordinals in (wave1_ordinals, wave2_ordinals):
                    if not c3_ordinals:
                        continue
                    for band in student_bands:
                        _append_chunked_packs(
                            packs,
                            make_pack,
                            programs.program("C3", family, programs.VARIANTS[band]),
                            family,
                            band,
                            c3_ordinals,
                            (student_model,),
                            cap,
                            size=size,
                        )
                if pilot and not chain_pilot and wave1_ordinals:
                    # Earlier C2 purchases can own the pair or its complement.
                    # Keep those cohorts separate so each missing cohort can still run.
                    for band in (2, 3):
                        doc = programs.program("C2", family, programs.VARIANTS[band])
                        for parity, models in (
                            ("even", (programs.CLOSE, programs.FAR)),
                            ("even", programs.REMAINING_TEACHERS),
                            ("odd", programs.TEACHERS),
                        ):
                            _append_chunked_packs(
                                packs, make_pack, doc, family, band,
                                _select_ordinals(wave1_ordinals, band=band, parity=parity),
                                models, cap, size=size, repeats=custom_repeats,
                            )
                teacher_waves = (wave1_ordinals, wave2_ordinals) if chain_pilot else (wave2_ordinals,)
                teacher_bands = (1, 2, 3) if chain_pilot else (2, 3)
                for ordinals in filter(None, teacher_waves):
                    for band in teacher_bands:
                        collection = "C1" if band == 1 else "C2"
                        _append_chunked_packs(
                            packs, make_pack, programs.program(collection, family, programs.VARIANTS[band]),
                            family, band, ordinals, programs.TEACHERS, cap, size=size,
                            repeats=8 if custom_repeats is None else custom_repeats,
                        )
                continue
            if args.collection == "C4" and args.student_bundle:
                receipt = json.loads(
                    read_file(args.student_bundle / "attestation.json")
                )
                if receipt["schema"] != "collection.poet-student-sources.v2":
                    raise ValueError("expected signed bulk student sources")
                candidates = []
                previous = source_coverage(
                    json.loads(read_file(p)) for p in args.directory.glob("pool-*.json")
                )
                for ref in sorted(receipt["sources"]):
                    if not programs.SHA.fullmatch(ref):
                        raise ValueError("invalid source hash")
                    val = json.loads(
                        read_file(args.student_bundle / "inputs" / (ref[7:] + ".json"))
                    )
                    if _hash(val) != ref:
                        raise ValueError("student source bytes changed")
                    src_family, src_variant, ordinal = programs.identity(val["scenario_id"])
                    if src_family != family:
                        continue
                    if not programs.is_eligible_training_ordinal(ordinal):
                        continue
                    decision = programs.source_case(val)["decision_sha256"]
                    prior = previous[(family, src_variant, ordinal, "node_student")]
                    if (
                        decision in prior
                        or len(prior) >= programs.SOURCES_PER_ORDINAL["node_student"]
                    ):
                        continue
                    prior.add(decision)
                    candidates.append((ref, val))
                for variant in programs.VARIANTS.values():
                    distinct = {}
                    for ref, v in candidates:
                        if programs.identity(v["scenario_id"])[1] == variant:
                            decision = programs.source_case(v)["decision_sha256"]
                            distinct.setdefault(decision, (ref, v))
                    values = list(distinct.values())
                    for i in range(0, len(values), size):
                        group = values[i : i + size]
                        cases = [programs.source_case(v) for _, v in group]
                        raw = make_pack(
                            programs.program(
                                "C4", family, variant, source_kind="node_student"
                            ),
                            cases,
                            _normalize_c4_teachers(requested_teachers)[:2],
                            cap,
                            receipts=receipt,
                        )
                        spec = load_experiment(raw, prompt)
                        verify_provenance(spec, receipt, dict(group))
                        from lab_arena.collection_checkpoint import (
                            validate_student_source,
                        )

                        for ref, v in group:
                            validate_student_source(*sources, v)
                        objects.update(group)
                        objects[_hash(receipt)] = receipt
                        packs.append(raw)
                continue
            raise ValueError(
                "funded C4 and C5 are compiled by reconcile-v3 from an opted-in C1 pack"
            )
    if getattr(args, "followups", False) or args.collection in ("scale-overnight", "pilot-wedge"):
        if args.collection not in (
            "C1",
            "C2",
            "C3",
            "expand-c2",
            "expand-overnight",
            "scale-overnight",
            "pilot-wedge",
        ):
            raise ValueError("only C1, C2 and C3 programs can opt into follow-ups")
        for raw in packs:
            if reserve_pair:
                raw["followups"] = programs.correction_followups(_normalize_c4_teachers(requested_teachers))
                continue
            raw["followups"] = (
                ["C4", "C5"] if raw["program"]["collection"] == "C1" else ["C4"]
            )
    if args.collection == "C4" and args.student_bundle and not packs:
        # An already covered student decision has nothing to publish under the paid admission lock.
        return []
    kept = packs[
        args.start_pack : (
            args.start_pack + args.pack_count if args.pack_count is not None else None
        )
    ]
    if fallback and not any(
        "budget_retry_tokens" in arm
        for pack in kept for arm in pack["arms"]
    ):
        raise ValueError("selected packs have no standard C1/C2 Mistral draw for the budget retry")
    return publish(kept, prompt, args.directory, (args.inputs, objects),
                   skip_owned_cases=args.collection in ("scale-overnight", "pilot-wedge"))


def generator_options(parser):
    parser.add_argument("--reference-route", choices=(REFERENCE_ROUTE, GENERATOR_ROUTES[REFERENCE_MODEL].tag),
                        default=REFERENCE_ROUTE, help="Pin the reviewed DeepSeek Pro route for new work")
    parser.add_argument("--long-turn-model", action="append", choices=tuple(GENERATOR_ROUTES), default=[],
                        help="Allow up to 16,384 tokens per turn for this model in new work")


def cli(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    generator_options(parser)
    parser.add_argument(
        "collection",
        choices=(
            "C1",
            "C2",
            "C3",
            "C4",
            "expand-c2",
            "expand-overnight",
            "scale-overnight",
            "pilot-wedge",
        ),
    )
    parser.add_argument("--family", action="append", required=True)
    for field in ("prompt", "directory", "inputs", "champion-repo", "poet-repo"):
        parser.add_argument("--" + field, type=Path, required=True)
    cap_group = parser.add_mutually_exclusive_group()
    cap_group.add_argument("--cap-microusd", type=int)
    cap_group.add_argument(
        "--recommended-caps",
        action="store_true",
        help="Use per-model ceilings that cover approved route reservations",
    )
    parser.add_argument(
        "--cap-for", action="append", default=[], metavar="MODEL=MICROUSD"
    )
    parser.add_argument("--ordinal-start", type=int, default=0)
    parser.add_argument("--ordinal-count", type=int, default=200)
    parser.add_argument("--mistral-budget-fallback", "--mistral-budget-retry", action="store_true",
                        help="Freeze an affordable 6144-token fallback in new matched Mistral C1/C2 comparisons")
    parser.add_argument(
        "--ordinal-parity",
        choices=("default", "even", "odd", "all"),
        default="default",
    )
    parser.add_argument(
        "--teacher-cohort",
        choices=("default", "paired", "remaining", "all"),
        default="default",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        choices=(4, 8),
        default=None,
        help="Override C1/C2 repeat count (use 8 on fresh waves to populate S3 reward groups)",
    )
    parser.add_argument("--start-pack", type=int, default=0)
    parser.add_argument("--pack-count", type=int)
    parser.add_argument("--followups", action="store_true")
    parser.add_argument(
        "--all-variants",
        action="store_true",
        help="For hosted C3, compile base, brief and review variants in one pass",
    )
    parser.add_argument("--exports", type=Path)
    parser.add_argument("--student-bundle", type=Path)
    parser.add_argument("--c4-teachers", help="C4 teachers, or reserve the Small and Flash pair on a single P8 Mini C3 case")
    parser.add_argument("--student-model", type=str.lower, choices=tuple(programs.APPROVED_STUDENTS),
                        help="Required for direct C3. The hosted route must pin the approved student revision.")
    parser.add_argument("--student-reasoning-effort", choices=("low", "none"), default="low",
                        help="Hosted C3 student training draws; none sends reasoning off (Inkling 2 Mini only)")
    parser.add_argument("--environment-file", type=Path)
    args = parser.parse_args(argv)
    if args.collection == "C3" and args.student_model is None:
        parser.error(
            f"C3 requires an explicit hosted model. Use --student-model {programs.INKLING_STUDENT}. "
            "Reasoning defaults to low. Use --student-reasoning-effort none for reasoning-off draws. "
            "Preparation alone does not fund a job."
        )
    if (
        args.collection not in ("C4", "scale-overnight", "pilot-wedge")
        and args.cap_microusd is None
        and not args.recommended_caps
    ):
        parser.error("choose --cap-microusd or --recommended-caps")
    if len(set(args.family)) != len(args.family):
        raise ValueError("duplicate sandbox")
    result = compile_program(args)
    print(json.dumps({"batches": result, "slots": sum(b["slots"] for b in result)}))
    return 0


def _unreviewed_cases(parents, roster, inputs, prompt):
    for batch, raw in parents:
        collection = raw["program"]["collection"]
        spec = load_experiment(raw, prompt)
        if spec.batch_id != batch:
            raise ValueError("baseline source identity changed")
        for sid, g in sorted(roster.get(batch, {}).items()):
            if not g.get("file"):
                continue
            family, var, ordn = programs.identity(sid)
            # The older marker did not cover C4 outside its calibration subset.
            # Keep its receipt and review these cases once under the expanded scope.
            old_ordinals = calibration_ordinals(family)
            if collection != "C3" or var != "base":
                old_ordinals = old_ordinals[::2]
            suffix = ".json" if ordn in old_ordinals else ".all-ordinals.json"
            if collection == "C1" and all(arm["repeats"] == 8 for arm in raw["arms"]):
                suffix = ".eight-draw.json"
            digest = g["dataset_sha256"].removeprefix("sha256:")
            if not re.fullmatch(r"[0-9a-f]{64}", digest) or g["file"] != digest + ".zip":
                raise ValueError("invalid baseline archive")
            mark = inputs / "program-followups" / batch / (digest + suffix)
            marker = {"batch": batch, "scenario": sid, "dataset_sha256": g["dataset_sha256"]}
            try:
                saved = json.loads(read_file(mark, maximum=1024))
            except FileNotFoundError:
                yield batch, sid, g, (mark, marker), family, var, ordn
            else:
                if saved != marker:
                    raise ValueError("follow-up marker differs from its baseline evidence")


def _followup_cases(manifests, roster, inputs, prompt, allowed_collections, include_c2, include_c3):
    queues = defaultdict(lambda: defaultdict(list))
    for batch, raw in sorted(manifests.items(), key=_followup_manifest_sort_key):
        collection = raw["program"]["collection"]
        if allowed_collections is not None and collection not in allowed_collections:
            continue
        if collection == "C1":
            if raw.get("followups") != ["C4", "C5"]:
                continue
        elif collection == "C2":
            if not include_c2 and raw.get("followups") != ["C4"]:
                continue
        elif collection == "C3":
            if not include_c3 and raw.get("followups") != ["C4"] and not programs.paired_followup(raw):
                continue
        else:
            continue
        program = raw["program"]
        matched = collection == "C2" and program["sandbox"] in ("P8", "P9")
        tier = (FOLLOWUP_COLLECTION_ORDER[collection], 0 if matched else 1)
        cell = (program["sandbox"], program["variant"]) if matched else None
        queues[tier][cell].append((batch, raw))

    for tier in sorted(queues):
        # The watcher can examine both presentations from both priority
        # sandboxes in one tick, even if a single manifest has 25 fresh archives.
        streams = deque(_unreviewed_cases(parents, roster, inputs, prompt)
                        for parents in queues[tier].values())
        while streams:
            stream = streams.popleft()
            item = next(stream, None)
            if item is not None:
                yield item
                streams.append(stream)


def stage_followups(
    *, directory, inputs, exports, prompt, database, objects, max_cases=1,
    reference_route=REFERENCE_ROUTE, long_turn_models=(),
    include_c2=False,
    include_c3=False,
    c4_teacher_cap_microusd=None,
    collections=None,
    recommended_c4_caps=True,
    c4_teachers=None,
    families=None,
    frontier_families=(),
    progress=None,
):
    """Reconcile a bounded number of newly released C1/C2/C3 groups (prioritizing C3 -> C2 -> C1)."""
    from lab_arena.collection_pool_source import funded_source, NoCorrectionState
    from scripts.prepare_collection_experiment import store_private_json

    if type(max_cases) is not int or not 1 <= max_cases <= 100:
        raise ValueError("invalid follow-up scan bound")
    if c4_teacher_cap_microusd is not None and (
        type(c4_teacher_cap_microusd) is not int
        or not 1 <= c4_teacher_cap_microusd <= 10_000_000_000
    ):
        raise ValueError("invalid C4 teacher cap")
    allowed_collections = _normalize_followup_collections(collections)
    teacher_pool = _normalize_c4_teachers(c4_teachers)
    selected = set(families or ())
    frontier_families = set(frontier_families)
    if teacher_pool in CORRECTION_PAIRS:
        if (allowed_collections != {"C3"} or selected != {"P8"}
                or frontier_families or c4_teacher_cap_microusd is None):
            raise ValueError("Correction teacher requires P8, C3 only, an explicit cap and no teacher rotation")
        # Check before reading the export or consuming any review markers.
        from lab_arena.collection_prices import check_teacher_catalog
        for model in teacher_pool:
            pin = STANDING_ROUTES[model]
            check_teacher_catalog(model, pin.tag, pin.revision)
    rotate_teachers = isinstance(c4_teachers, str) and c4_teachers.strip().lower() == "frontier"
    digest = json.loads(read_file(exports / "current.json"))["snapshot"]
    if not re.fullmatch(r"[a-f0-9]{64}", digest):
        raise ValueError("invalid release index")
    frozen = read_index_bytes(exports / "snapshots" / (digest + ".json"))
    if sha256(frozen).hexdigest() != digest:
        raise ValueError("release index changed")
    roster = json.loads(frozen)["offers"]
    manifests = {}
    for f in directory.glob("pool-*.json"):
        value = json.loads(read_file(f))
        if value.get("program") and not programs.is_retired_program(value["program"]):
            manifests[f.stem] = value
    prior_corrections = source_coverage(manifests.values())
    prior_maps = defaultdict(set)
    for value in manifests.values():
        p = value["program"]
        if p["collection"] == "C5":
            prior_maps[p["sandbox"]].update(c["scenario_id"] for c in value["cases"])
    result = []
    if any(programs.sandbox(family)["kind"] != "train" for family in selected | frontier_families):
        raise ValueError("follow-up selection requires training families")
    parents = manifests
    if selected:
        parents = {b: raw for b, raw in manifests.items() if raw["program"]["sandbox"] in selected}
    # The standing watcher passes --include-c3. Partition before reading any
    # archives or writing review markers, so neither teacher pool can race the other.
    requested_pair = teacher_pool if teacher_pool in CORRECTION_PAIRS else None
    parents = {b: raw for b, raw in parents.items()
               if programs.paired_followup(raw) == requested_pair}
    candidates = _followup_cases(parents, roster, inputs, prompt, allowed_collections, include_c2, include_c3)

    # Publishing revalidates the entire offer directory under its lock. Share
    # that scan across up to four cases with new offers before checkpointing.
    pending = []
    purchases = []
    sources = {}

    def flush():
        if purchases:
            packs = [pack for _, group in purchases for pack in group]
            owners = {
                load_experiment(pack, prompt).batch_id: review
                for review, group in purchases for pack in group
            }
            for staged in publish(packs, prompt, directory, (inputs, sources), new_only=True):
                # A concurrent owner may have won a decision since discovery.
                # Attribute only actual publications, never by list position.
                owners[staged["batch"]]["staged"].append(staged)
        # Even a case with no new offer can depend on an earlier decision
        # in this group. Mark nothing until every required offer is durable.
        for path, marker in pending:
            store_private_json(path, marker)
        if pending and progress is not None:
            # A timeout may prevent the final stdout report. These are cumulative
            # counts of completed checkpoints, never planned or in-flight work.
            counts = {"reviews": len(result), "offers": sum(len(r["staged"]) for r in result)}
            print(json.dumps({"followup_checkpoint": counts}), file=progress, flush=True)
        pending.clear()
        purchases.clear()
        sources.clear()

    # Adjacent cases of the same pack share its teacher policy.
    for batch, cases in groupby(islice(candidates, max_cases), key=lambda item: item[0]):
        raw = manifests[batch]
        collection = raw["program"]["collection"]
        baseline_caps = {a["model"]: a["budget_microusd"] for a in raw["arms"]}
        if c4_teacher_cap_microusd is not None:
            c4_caps = dict.fromkeys((*GENERATOR_ROUTES, *teacher_pool), c4_teacher_cap_microusd)
        elif recommended_c4_caps:
            c4_caps = {m: RECOMMENDED_CAPS_MICROUSD[m] for m in GENERATOR_ROUTES}
        else:
            # Preserve the explicit legacy option for callers replaying an older configuration.
            inherited_cap = max(baseline_caps.values())
            if collection == "C3":
                inherited_cap = max(inherited_cap, 35_000)
            c4_caps = {m: baseline_caps.get(m, inherited_cap) for m in GENERATOR_ROUTES}
        for _, sid, g, receipt, family, var, ordn in cases:
            expected_variants = (
                {"base"}
                if collection == "C1"
                else ({"brief", "review"} if collection == "C2" else {"base", "brief", "review"})
            )
            if var not in expected_variants or var != raw["program"]["variant"]:
                raise ValueError("unexpected calibration variant")
            archive_bytes = read_file(exports / batch / g["file"], maximum=256 << 20)
            if sha256(archive_bytes).hexdigest() != g["archive_sha256"]:
                raise ValueError("changed baseline archive")
            observations = []
            all_low_effort = True
            packs = []
            source_objects = {}
            expected_role = "student" if collection == "C3" else "expert"
            with ZipFile(BytesIO(archive_bytes)) as archive:
                del archive_bytes
                for rid in sorted(g["released"]):
                    data = archive.read("trajectories/" + rid + ".jsonl")
                    row = json.loads(data)
                    if (
                        not row["verified_complete"]
                        or type(row["verified_task_pass"]) is not bool
                    ):
                        continue
                    if (
                        row["scenario_id"] != sid
                        or row["run_id"] != rid
                        or row["experiment"]["program"] != raw["program"]
                        or row["experiment"]["role"] != expected_role
                        or row.get("capture_hold")
                    ):
                        raise ValueError("invalid baseline evidence")
                    # Diagnostic rows stay archived, but cannot complete a C5
                    # comparison or supply a C4 correction.
                    if programs.baseline_excluded(g, row) or not programs.is_eligible_training_ordinal(ordn):
                        continue
                    # A frozen low-effort arm can now draw with reasoning off.
                    # Those rows can still supply C4, but cannot calibrate C5.
                    if row["experiment"].get("reasoning_effort") != "low":
                        all_low_effort = False
                    observations.append(
                        {
                            "run_id": rid,
                            "batch": batch,
                            "model": row["model"],
                            "repeat": row["experiment"]["repeat"],
                            "pass": row["verified_task_pass"],
                            "row_sha256": "sha256:" + sha256(data).hexdigest(),
                        }
                    )
                    if (
                        row["verified_task_pass"]
                        or len(prior_corrections[(family, var, ordn, "funded_failure")])
                        >= programs.SOURCES_PER_ORDINAL["funded_failure"]
                    ):
                        continue
                    try:
                        source = funded_source(
                            database,
                            objects,
                            batch,
                            rid,
                            prompt,
                            classify_grounding=True,
                        )
                    except NoCorrectionState:
                        continue
                    if teacher_pool in CORRECTION_PAIRS and source["student_model"] != programs.INKLING_STUDENT:
                        raise ValueError("Correction teacher requires a verified funded Mini failure")
                    if not (
                        source["rejected_fatal"]
                        or source["failure"].get("unrepaired_grounding")
                    ):
                        continue
                    case = programs.source_case(source)
                    if (
                        case["decision_sha256"]
                        in prior_corrections[(family, var, ordn, "funded_failure")]
                    ):
                        continue
                    teachers = funded_rescue_teachers(
                        FRONTIER_C4_TEACHERS if family in frontier_families else teacher_pool,
                        source["student_model"],
                        case["decision_sha256"],
                        rotate=rotate_teachers or family in frontier_families,
                    )
                    packs.append(
                        _pack(
                            programs.program(
                                "C4", family, var, source_kind="funded_failure"
                            ),
                            [case],
                            teachers,
                            c4_caps,
                            reference_route=reference_route,
                            long_turn_models=long_turn_models,
                        )
                    )
                    source_objects[case["source_sha256"]] = source
                    prior_corrections[(family, var, ordn, "funded_failure")].add(
                        case["decision_sha256"]
                    )
            repeats = raw["arms"][0]["repeats"]
            if collection == "C1" and (ordn in calibration_ordinals(family) or repeats == 8):
                draws = {(r["model"], r["repeat"]) for r in observations}
                expected = {(m, i) for m in programs.TEACHERS for i in range(1, repeats + 1)}
                if (
                    all_low_effort
                    and sid not in prior_maps[family]
                    and len(prior_maps[family]) < 50
                    and len(observations) == len(expected)
                    and draws == expected
                    and 0.25 <= sum(r["pass"] for r in observations) / len(expected) <= 0.75
                ):
                    proof = {
                        "schema": "collection.pass-rate-selection.v1",
                        "snapshot": digest,
                        "scenario_id": sid,
                        "observations": observations,
                    }
                    if any("budget_retry_tokens" in a for a in raw["arms"]):
                        proof["source_manifest"] = raw
                    ref = _hash(proof)
                    source_objects[ref] = proof
                    sweep = _pack(
                        programs.program("C5", family, var, selection=ref),
                        [{"scenario_id": sid}], programs.TEACHERS, baseline_caps,
                        reference_route=raw["routes"][REFERENCE_MODEL], repeats=repeats,
                    )
                    # Reproduce the baseline limits and routes; effort is the variable in C5.
                    baseline = {a["model"]: a for a in raw["arms"]}
                    for arm in sweep["arms"]:
                        source_arm = baseline[arm["model"]]
                        for field in ("max_steps", "max_tokens", "max_run_tokens", "budget_retry_tokens"):
                            if field in source_arm:
                                arm[field] = source_arm[field]
                    packs.append(sweep)
                    prior_maps[family].add(sid)
            review = {"baseline": batch, "scenario": sid, "staged": [], "observations": len(observations)}
            result.append(review)
            pending.append(receipt)
            if packs:
                purchases.append((review, packs))
                sources.update(source_objects)
            if not purchases or len(purchases) == 4:
                flush()
    flush()
    return result


def reconcile_cli(argv):
    from concurrent.futures import ThreadPoolExecutor
    from lab_arena.collection_journal import ExportReads, VerifiedObjectCache
    from scripts.run_lab_arena_service import load_scoped_environment
    from scripts.run_locked_collection import evidence_stores
    from lab_arena.collection_intake import register_signatures

    parser = argparse.ArgumentParser(description=stage_followups.__doc__)
    for k in ("directory", "inputs", "exports", "prompt", "environment-file"):
        parser.add_argument("--" + k, type=Path, required=True)
    generator_options(parser)
    parser.add_argument("--max-cases", type=int, default=1)
    parser.add_argument(
        "--include-c2",
        action="store_true",
        help="Reconcile released C2 brief and review runs into C4 exact-state corrections",
    )
    parser.add_argument(
        "--include-c3",
        action="store_true",
        help="Reconcile released hosted C3 student failures into C4 exact-state corrections",
    )
    parser.add_argument(
        "--c4-teacher-cap-microusd",
        type=int,
        default=None,
        help="Explicit teacher cap for C4 exact-state rescues",
    )
    parser.add_argument(
        "--collections",
        default=None,
        help="Optional comma-separated subset of collections to scan (e.g. C3,C2)",
    )
    parser.add_argument("--family", dest="families", action="append", help="Only scan sources from this registered training family")
    parser.add_argument("--frontier-family", dest="frontier_families", action="append", default=[],
                        help="Use the rotating frontier C4 pool for new rescues in this training family")
    parser.add_argument(
        "--recommended-c4-caps",
        action="store_true",
        default=True,
        help="Use the default per-teacher C4 reservation ceilings",
    )
    parser.add_argument(
        "--c4-teachers",
        default=None,
        help="Comma-separated approved C4 teachers, fast, or frontier (Kimi BF16, DeepSeek Pro, Mistral Large)",
    )
    a = parser.parse_args(argv)
    load_scoped_environment(a.environment_file)
    register_signatures()
    db, objects = evidence_stores()
    cache = VerifiedObjectCache(a.exports.parent / "export-object-cache", read_only=True)
    with ThreadPoolExecutor(max_workers=4) as readers:
        result = stage_followups(
            directory=a.directory,
            inputs=a.inputs,
            exports=a.exports,
            prompt=json.loads(read_file(a.prompt)),
            database=db,
            objects=ExportReads(objects, readers, 4, cache=cache),
            max_cases=a.max_cases,
            reference_route=a.reference_route,
            long_turn_models=a.long_turn_model,
            include_c2=a.include_c2,
            include_c3=a.include_c3,
            c4_teacher_cap_microusd=a.c4_teacher_cap_microusd,
            collections=a.collections,
            recommended_c4_caps=a.recommended_c4_caps,
            c4_teachers=a.c4_teachers,
            families=a.families,
            frontier_families=a.frontier_families,
            progress=sys.stderr,
        )
    print(json.dumps({"reviewed": result}))
    return 0
