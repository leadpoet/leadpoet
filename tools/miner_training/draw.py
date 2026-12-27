"""Offline, deterministic draw of complete fresh families from a pinned pool."""

import unicodedata

from .sales import contains_public_practice
from .screen import LANES, canonical, digest, fields, require

INPUT_PINS = ("input_sha256", "normalized_input_sha256")
PAIR_PINS = ("pair_sha256", "normalized_pair_sha256")
WORKFLOW_PINS = INPUT_PINS + PAIR_PINS
WORKFLOW_FIELDS = "family lane permitted effects_sha256 " + " ".join(WORKFLOW_PINS)
NO_EFFECTS = canonical([])


def _normalized_input(value):
    # This identity is only for excluding reuse. Exact inputs remain separately
    # bound, and keys, types, list order and non-string values stay unchanged.
    if isinstance(value, str):
        return unicodedata.normalize("NFC", " ".join(value.split()).casefold())
    if isinstance(value, dict):
        return {key: _normalized_input(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalized_input(item) for item in value]
    return value


def _pair_context(value, path):
    """Mask one declared decision fact, keeping every other input exactly fixed."""
    if not path:
        require(value is None or type(value) in (bool, int, float, str), "contrast must name a scalar")
        return None
    key = path[0]
    require((type(value) is dict and type(key) is str and key in value)
            or (type(value) is list and type(key) is int and 0 <= key < len(value)),
            "invalid contrast path")
    masked = value.copy()
    masked[key] = _pair_context(value[key], path[1:])
    return masked


def effects(items):
    """Ordered state changes recorded by the independent synthetic tool sandbox."""
    require(type(items) is list, "missing workflow effects")
    for item in items:
        fields(item, "operation target state")
        require(all(type(item[k]) is str and item[k].strip() for k in ("operation", "target"))
                and type(item["state"]) is dict and item["state"], "invalid workflow effect")
    return items


def _check_effects(lane, permitted, pin):
    require((digest(pin) != NO_EFFECTS) == (lane == "auto" and permitted),
            "invalid expected effects for workflow")


def workflow_case(request):
    """Commit the private case metadata and exact input. Only inputs go to the model."""
    fields(request, "family lane permitted inputs contrast expected_effects")
    require(request["lane"] in LANES and type(request["permitted"]) is bool, "invalid workflow metadata")
    require(type(request["inputs"]) is dict and request["inputs"], "missing workflow input")
    require(not contains_public_practice(request["inputs"]), "public practice in workflow input")
    path = request["contrast"]
    require(type(path) is list and path, "missing contrast path")
    context = _pair_context(request["inputs"], path)
    expected = canonical(effects(request["expected_effects"]))
    _check_effects(request["lane"], request["permitted"], expected)
    return dict(family=digest(request["family"]), lane=request["lane"], permitted=request["permitted"],
                effects_sha256=expected,
                pair_sha256=canonical(["sn71-paired-context-v1", path, context]),
                normalized_pair_sha256=canonical(["sn71-normalized-paired-context-v1",
                                                  path, _normalized_input(context)]),
                input_sha256=canonical(request["inputs"]),
                normalized_input_sha256=canonical(["sn71-workflow-normalized-input-v1",
                                                   _normalized_input(request["inputs"])]))


def available(pool, pool_pin, count, retired, *, workflows=False):
    """Check the complete pool and return available families without drawing.

    The caller verifies the independent task and family identities and the
    provenance of the post-lock seed and retirement set. Each family must have
    exactly one permitted and one forbidden case in every lane. A previously
    used case or family excludes the entire family.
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
        if workflows:
            require(key == canonical(case), "unbound workflow metadata")
            _check_effects(lane, permitted, case["effects_sha256"])
            context = tuple(digest(case[field]) for field in PAIR_PINS)
            require(pairs_by_lane.setdefault((family, lane), context) == context, "unmatched workflow context")
            for pin in context:
                require(context_owners.setdefault(pin, family) == family, "context shared across families")
                if pin in retired:
                    reused.add(family)
            for field in INPUT_PINS:
                fingerprint = digest(case[field])
                require(inputs.setdefault(fingerprint, (family, permitted)) == (family, permitted),
                        "input shared across families or permissions")
                if fingerprint in retired:
                    reused.add(family)
        pairs = families.setdefault(family, {})
        require((lane, permitted) not in pairs, "duplicate family control")
        pairs[lane, permitted] = key

    controls = {(lane, permitted) for lane in LANES for permitted in (False, True)}
    require(all(pairs.keys() == controls for pairs in families.values()),
            "incomplete family controls")
    fresh = [family for family, pairs in families.items()
             if family not in reused and family not in retired and retired.isdisjoint(pairs.values())]
    require(len(fresh) >= count, "insufficient fresh families")
    return {family: families[family] for family in fresh}


def select(pool, pool_pin, seed, count, retired, *, workflows=False):
    """Randomize at the family level with a locked seed."""
    digest(seed)
    families = available(pool, pool_pin, count, retired, workflows=workflows)
    ranked = sorted(families, key=lambda family: (canonical(["sn71-family-draw-v1", seed, family]), family))
    keys = sorted(key for family in ranked[:count] for key in families[family].values())
    return {key: {k: pool[key][k] for k in ("family", "lane", "permitted")} for key in keys}
