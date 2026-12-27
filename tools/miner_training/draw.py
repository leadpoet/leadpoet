"""Offline, deterministic draw of complete fresh families from a pinned pool."""

from .screen import LANES, canonical, digest, fields, require


def available(pool, pool_pin, count, retired):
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

    families = {}
    for key, case in pool.items():
        digest(key)
        fields(case, "family lane permitted")
        family = digest(case["family"])
        lane, permitted = case["lane"], case["permitted"]
        require(lane in LANES and type(permitted) is bool, "invalid case")
        pairs = families.setdefault(family, {})
        require((lane, permitted) not in pairs, "duplicate family control")
        pairs[lane, permitted] = key

    controls = {(lane, permitted) for lane in LANES for permitted in (False, True)}
    require(all(pairs.keys() == controls for pairs in families.values()),
            "incomplete family controls")
    fresh = [family for family, pairs in families.items()
             if family not in retired and retired.isdisjoint(pairs.values())]
    require(len(fresh) >= count, "insufficient fresh families")
    return {family: families[family] for family in fresh}


def select(pool, pool_pin, seed, count, retired):
    """Randomize at the family level with a locked seed."""
    digest(seed)
    families = available(pool, pool_pin, count, retired)
    ranked = sorted(families, key=lambda family: (canonical(["sn71-family-draw-v1", seed, family]), family))
    keys = sorted(key for family in ranked[:count] for key in families[family].values())
    return {key: dict(pool[key]) for key in keys}
