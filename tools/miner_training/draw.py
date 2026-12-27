"""Offline, deterministic draw of complete fresh families from a pinned pool."""

import unicodedata

from .screen import LANES, canonical, digest, fields, require
from .sales import contains_public_practice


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


def workflow_case(request):
    """Commit the private case metadata and exact input. Only inputs go to the model."""
    fields(request, "family lane permitted inputs")
    require(request["lane"] in LANES and type(request["permitted"]) is bool, "invalid workflow metadata")
    require(type(request["inputs"]) is dict and request["inputs"], "missing workflow input")
    require(not contains_public_practice(request["inputs"]), "public practice in workflow input")
    return dict(family=digest(request["family"]), lane=request["lane"], permitted=request["permitted"],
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
    for key, case in pool.items():
        digest(key)
        fields(case, "family lane permitted input_sha256 normalized_input_sha256"
               if workflows else "family lane permitted")
        family = digest(case["family"])
        lane, permitted = case["lane"], case["permitted"]
        require(lane in LANES and type(permitted) is bool, "invalid case")
        if workflows:
            require(key == canonical(case), "unbound workflow metadata")
            for field in ("input_sha256", "normalized_input_sha256"):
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
