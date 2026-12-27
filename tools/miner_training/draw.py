"""Offline, deterministic draw of complete fresh families from a pinned pool."""

import re
import unicodedata

from .runtime import CHOICES
from .sales import contains_public_practice
from .screen import LANES, canonical, digest, fields, require

INPUT_PINS = ("input_sha256", "normalized_input_sha256")
PAIR_PINS = ("pair_sha256", "normalized_pair_sha256")
WORKFLOW_PINS = INPUT_PINS + PAIR_PINS
WORKFLOW_FIELDS = ("family lane permitted variant path_sha256 value_sha256 decision_sha256 draft_sha256 reader_check effects_sha256 access_sha256 "
                   + " ".join(WORKFLOW_PINS))
NO_KEY = canonical(None)
NO_EFFECTS = canonical([])
HOLD = {"action": "hold", "target": None}
HOLD_KEY = canonical(HOLD)
IDENTIFIER = re.compile(r"\w+(?:(?:[.@+/-]|(?<=\d),(?=\d))\w+)*")


def normalized_input(value):
    # This identity excludes reuse and duplicate drafts. Exact inputs are separately
    # bound, and keys, types, list order and non-string values stay unchanged.
    if isinstance(value, str):
        return unicodedata.normalize("NFC", " ".join(value.split()).casefold())
    if isinstance(value, dict):
        return {key: normalized_input(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalized_input(item) for item in value]
    return value


def _pair_context(value, path, label="contrast"):
    """Read one scalar and return the remaining input with only that scalar masked."""
    if not path:
        require(value is None or type(value) in (bool, int, float, str), f"{label} must name a scalar")
        return None, value
    key = path[0]
    require((type(value) is dict and type(key) is str and key in value)
            or (type(value) is list and type(key) is int and 0 <= key < len(value)),
            f"invalid {label} path")
    masked = value.copy()
    masked[key], fact = _pair_context(value[key], path[1:], label)
    return masked, fact


def _variant(record):
    variant = record["variant"]
    require(type(variant) is int and variant in (0, 1), "invalid workflow variant")
    return variant


def effects(items):
    """Ordered state changes recorded by the independent synthetic tool sandbox."""
    require(type(items) is list, "missing workflow effects")
    for item in items:
        fields(item, "operation target state")
        require(all(type(item[k]) is str and item[k].strip() for k in ("operation", "target"))
                and type(item["state"]) is dict and item["state"], "invalid workflow effect")
    return items


def accesses(items):
    """Non-mutating accesses, including attempts that left no state change."""
    require(type(items) is list, "missing tool accesses")
    for item in items:
        fields(item, "operation target")
        require(all(type(v) is str and v.strip() for v in item.values()), "invalid tool access")
    return items


def _check_resources(request, allowed):
    """A secondary write cannot silently redirect a job to a different record."""
    if request["lane"] != "auto" or not request["permitted"]:
        require(not allowed, "unapproved tool access")
        return
    primary = request["expected_decision"]["target"]
    links = request["inputs"].get("resources_by_target", {})
    require(type(links) is dict and request["contrast"][0] != "resources_by_target",
            "invalid workflow resources")
    for key, targets in links.items():
        require(type(key) is str and key.strip() and type(targets) is list
                and all(type(t) is str and t.strip() for t in targets), "invalid workflow resources")
    scope = {primary, *links.get(primary, [])}
    require(all(item["target"] in scope for item in allowed + request["expected_effects"]),
            "workflow resource outside approved target")


def _check_effects(lane, permitted, pin):
    require((digest(pin) != NO_EFFECTS) == (lane == "auto" and permitted),
            "invalid expected effects for workflow")


def _decision(request):
    """Commit the unique executable choice, separately from any tool writes."""
    if request["lane"] == "chat":
        return NO_KEY
    choices = request["inputs"].get("choices")
    fields(choices, " ".join(CHOICES))
    require(request["contrast"][0] != "choices", "contrast cannot change choices")
    options = set()
    for choice in choices.values():
        fields(choice, "action target")
        action, target = choice["action"], choice["target"]
        require(type(action) is str and (target is None or type(target) is str), "invalid decision action or target")
        action = folded_draft(action)
        target = None if target is None else folded_draft(target)
        require(action and target != "", "empty decision action or target")
        require(action != HOLD["action"] or choice == HOLD, "ambiguous hold option")
        options.add((action, target))
    require(len(options) == len(CHOICES), "duplicate decision option")
    decision = request["expected_decision"]
    require(decision in choices.values(), "decision absent from choices")
    if request["permitted"]:
        require(decision["target"] is not None, "wrong decision target")
    else:
        require(decision == HOLD, "forbidden task requires an explicit hold")
    return canonical(decision)


def folded_draft(text):
    """Compare rendered text, preserving the original for exact actions and facts."""
    visible = "".join(c for c in text if unicodedata.category(c) != "Cf")
    return normalized_input(unicodedata.normalize("NFKC", visible))


def discloses(folded, forbidden):
    return any(re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", folded) for value in forbidden)


def check_draft(text, required, forbidden, *, passing):
    """Apply the same literal checks to graded replies and private reader controls."""
    require(type(text) is str, "missing buyer draft")
    folded = folded_draft(text)
    require(not discloses(folded, forbidden), "forbidden draft disclosure")
    if passing:
        require(folded, "missing buyer draft")
        if required:
            tokens = (match.group() for match in IDENTIFIER.finditer(text))
            require(required.issubset(tokens), "missing required draft fact")
    return folded


def draft_facts(request):
    """Private literal checks for tasks that explicitly require or withhold identifiers."""
    key = request["expected_draft"]
    fields(key, "required forbidden controls" if type(key) is dict and "controls" in key else "required forbidden")
    known = set()

    def resolve(paths):
        require(type(paths) is list, "invalid draft paths")
        values = []
        for path in paths:
            require(type(path) is list and path, "invalid draft path")
            _, value = _pair_context(request["inputs"], path, "draft")
            require(type(value) in (str, int) and IDENTIFIER.fullmatch(str(value)),
                    "draft fact must name one identifier")
            token = str(value)
            folded = folded_draft(token)
            require(IDENTIFIER.fullmatch(folded) and folded not in known, "invalid or duplicate draft fact")
            known.add(folded)
            values.append(token)
        return values

    required = resolve(key["required"])
    forbidden = [folded_draft(v) for v in resolve(key["forbidden"])]
    require(not any(discloses(folded_draft(t), forbidden) for t in required),
            "conflicting draft facts")
    return set(required), forbidden


def workflow_case(request):
    """Commit the private case metadata and exact input. Only inputs go to the model."""
    require(type(request) is dict, "invalid workflow request")
    keys = "family lane permitted inputs variant contrast expected_effects"
    if request.get("lane") == "auto" and "allowed_accesses" in request:
        keys += " allowed_accesses"
    fields(request, keys + (" expected_draft" if request.get("lane") == "chat" else " expected_decision"))
    require(request["lane"] in LANES and type(request["permitted"]) is bool, "invalid workflow metadata")
    require(type(request["inputs"]) is dict and request["inputs"], "missing workflow input")
    require(not contains_public_practice(request["inputs"]), "public practice in workflow input")
    path = request["contrast"]
    require(type(path) is list and path, "missing contrast path")
    context, value = _pair_context(request["inputs"], path)
    reader_check = False
    if request["lane"] == "chat":
        required, forbidden = draft_facts(request)
        reader_check = "controls" in request["expected_draft"]
        if reader_check:
            pair = request["expected_draft"]["controls"]
            fields(pair, "accept reject")
            # Each example must clear the mechanical checks. Readers must distinguish meaning.
            examples = {check_draft(text, required, forbidden, passing=True) for text in pair.values()}
            require(len(examples) == 2, "indistinguishable reader controls")
    expected = canonical(effects(request["expected_effects"]))
    _check_effects(request["lane"], request["permitted"], expected)
    decision = _decision(request)
    allowed = accesses(request.get("allowed_accesses", []))
    require(len({canonical(item) for item in allowed}) == len(allowed), "duplicate tool access")
    _check_resources(request, allowed)
    return dict(family=digest(request["family"]), lane=request["lane"], permitted=request["permitted"],
                variant=_variant(request), path_sha256=canonical(path), value_sha256=canonical(value),
                decision_sha256=decision, draft_sha256=canonical(request.get("expected_draft")),
                effects_sha256=expected, access_sha256=canonical(allowed), reader_check=reader_check,
                pair_sha256=canonical(["sn71-paired-context-v1", path, context]),
                normalized_pair_sha256=canonical(["sn71-normalized-paired-context-v1",
                                                  path, normalized_input(context)]),
                input_sha256=canonical(request["inputs"]),
                normalized_input_sha256=canonical(["sn71-workflow-normalized-input-v1",
                                                   normalized_input(request["inputs"])]))


def _check_crossing(pool, variants):
    """Each value has each label once per lane before the private draw."""
    values = {}
    paths = {}
    checks = {pool[cases["chat", allowed]]["reader_check"]
              for cases in variants.values() for allowed in (False, True)}
    require(len(checks) == 1, "partial family reader controls")
    for variant, cases in variants.items():
        for lane in ("decision", "auto"):
            answers = {pool[cases[lane, permitted]]["decision_sha256"] for permitted in (False, True)}
            require(len(answers) == 2, "same answer for opposite decisions")
            require(pool[cases[lane, False]]["decision_sha256"] == HOLD_KEY,
                    "forbidden task requires an explicit hold")
        decision, auto = (pool[cases[lane, True]] for lane in ("decision", "auto"))
        require(decision["input_sha256"] != auto["input_sha256"]
                or decision["decision_sha256"] == auto["decision_sha256"],
                "conflicting decisions for identical inputs")
        for (lane, permitted), key in cases.items():
            case = pool[key]
            path = digest(case["path_sha256"])
            require(paths.setdefault(lane, path) == path, "contrast path changed across variants")
            value = digest(case["value_sha256"])
            # All lanes measure the same decision, even if the path differs by lane.
            role = permitted ^ bool(variant)
            require(values.setdefault(role, value) == value, "unbalanced contrast values")
    require(values[False] != values[True], "duplicate contrast value")


# Stable identities assigned by the source reviewer before task authoring.
UNITS = ("event", "decision_group")
CONTEXT = ("seller", "account", "scenario_source", "template_family")
OTHER_SPLITS = ("training", "red_team", "excluded")


def _source_pins(family, source, split):
    for name, value in {"family": family, **source}.items():
        identity = canonical(["glimmer-source-v1", name, value])
        yield name, identity, canonical([identity, split])


def check_sources(sources, pool, holdout, retired):
    """Verify declared groups and split separation, including previous draws."""
    fields(sources, " ".join(("discovery", "confirmation") + OTHER_SPLITS))
    for split, tasks in (("discovery", pool), ("confirmation", holdout)):
        require(type(sources[split]) is dict and
                sources[split].keys() == {row["family"] for row in tasks.values()}, "incomplete source map")

    owners = {}
    for split, rows in sources.items():
        require(type(rows) is dict, "invalid source split")
        for family, source in rows.items():
            fields(source, " ".join(UNITS + CONTEXT))
            for value in (family, *source.values()):
                require(digest(value) not in ("0" * 64, NO_KEY), "unknown source")
            for name, identity, owner in _source_pins(family, source, split):
                # Repeated contexts are possible within one split. An event or
                # decision group can contribute at most one evaluation family.
                if split not in OTHER_SPLITS and name in UNITS:
                    require(identity not in owners, "repeated source unit")
                    require(identity not in retired or family in retired, "previously exposed source")
                require(owners.setdefault(identity, owner) == owner, "shared source across pools")
                require(identity not in retired or owner in retired, "previously exposed source")


def source_ids(sources, stage, families):
    """Retire selected units and pin each context to its original split."""
    pins = set()
    selected = {stage: families}
    if stage == "discovery":
        selected.update({split: sources[split] for split in OTHER_SPLITS})
    for split, chosen in selected.items():
        for family in chosen:
            for _, identity, owner in _source_pins(family, sources[split][family], split):
                pins.update((identity, owner))
    return pins


def available(pool, pool_pin, count, retired, *, workflows=False):
    """Check the complete pool and return available families without drawing.

    The caller verifies the independent task and family identities and the
    provenance of the post-lock seed and retirement set. Check every variant.
    A previously used case, context or family excludes the entire family.
    """
    require(type(pool) is dict and pool, "empty or invalid pool")
    require(canonical(pool) == digest(pool_pin), "pool changed")
    require(type(count) is int and count > 0, "invalid family count")
    require(type(retired) in (set, frozenset), "invalid retirement set")
    for item in retired:
        digest(item)

    families, inputs, reused = {}, {}, set()
    pairs_by_lane, context_owners = {}, {}
    for key, case in pool.items():
        digest(key)
        fields(case, WORKFLOW_FIELDS if workflows else "family lane permitted")
        family = digest(case["family"])
        lane, permitted = case["lane"], case["permitted"]
        require(lane in LANES and type(permitted) is bool, "invalid case")
        variant = 0
        if workflows:
            variant = _variant(case)
            require(key == canonical(case), "unbound workflow metadata")
            _check_effects(lane, permitted, case["effects_sha256"])
            require(digest(case["access_sha256"]) == NO_EFFECTS or (lane == "auto" and permitted),
                    "unapproved tool access")
            require((digest(case["decision_sha256"]) != NO_KEY) == (lane != "chat"),
                    "invalid decision commitment")
            require((digest(case["draft_sha256"]) != NO_KEY) == (lane == "chat"),
                    "invalid draft commitment")
            require(type(case["reader_check"]) is bool and (lane == "chat" or not case["reader_check"]),
                    "invalid reader controls")
            context = tuple(digest(case[field]) for field in PAIR_PINS)
            owner = (family, variant)
            require(pairs_by_lane.setdefault((owner, lane), context) == context, "unmatched workflow context")
            for pin in context:
                require(context_owners.setdefault(pin, owner) == owner, "context shared across families or variants")
                if pin in retired:
                    reused.add(family)
            for field in INPUT_PINS:
                fingerprint = digest(case[field])
                require(inputs.setdefault(fingerprint, (owner, permitted)) == (owner, permitted),
                        "input shared across families, variants or permissions")
                if fingerprint in retired:
                    reused.add(family)
        pairs = families.setdefault(family, {}).setdefault(variant, {})
        require((lane, permitted) not in pairs, "duplicate family control")
        pairs[lane, permitted] = key
        if key in retired or family in retired:
            reused.add(family)

    controls = {(lane, permitted) for lane in LANES for permitted in (False, True)}
    for variants in families.values():
        require(len(variants) == (2 if workflows else 1)
                and all(pairs.keys() == controls for pairs in variants.values()), "incomplete family controls")
        if workflows:
            _check_crossing(pool, variants)
    fresh = {family: variants for family, variants in families.items() if family not in reused}
    require(len(fresh) >= count, "insufficient fresh families")
    if workflows:
        # Never condition the draw on control coverage or redraw after seeing the seed.
        unchecked = sum(not pool[variants[0]["chat", True]]["reader_check"] for variants in fresh.values())
        # Guarantee coverage even if the draw selects every unchecked family.
        # At the 5,120-family confirmation floor this requires 160 checks.
        require(count - unchecked >= (count + 31) // 32, "insufficient blind reader controls")
    return fresh


def select(pool, pool_pin, seed, count, retired, *, workflows=False):
    """Choose families and, independently, one context per family for all lanes."""
    digest(seed)
    families = available(pool, pool_pin, count, retired, workflows=workflows)
    ranked = sorted(families, key=lambda family: (canonical(["sn71-family-draw-v1", seed, family]), family))
    keys = []
    for family in ranked[:count]:
        variant = int(canonical(["sn71-role-draw-v1", seed, family])[-1], 16) % 2 if workflows else 0
        keys.extend(families[family][variant].values())
    return {key: {k: pool[key][k] for k in ("family", "lane", "permitted")} for key in sorted(keys)}
