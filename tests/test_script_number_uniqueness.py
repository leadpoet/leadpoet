"""A numbered migration script owns its number exclusively.

Operators and tests both address a migration by its number alone:
`tests/lab_arena/collection_ordered_fallback_pg_test.py::install` resolves
`scripts/<n>-*.sql` and unpacks a single match, and an operator running a
merged migration by hand does the same by eye. Two files sharing a number
break both -- the unpack raises, and the operator has to guess which file
the PR meant.

Git cannot see the clash: the two filenames differ, so a pull request that
claims a number another pull request has already merged stays reported as
mergeable right up until it lands. This test is the check git does not do.

`.sql.template` companions share their `.sql` file's number by design and
are not numbered scripts in their own right, so only `*.sql` is considered.
"""
from collections import defaultdict
from pathlib import Path
import re

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
NUMBERED = re.compile(r"^(\d+)-.*\.sql$")

# Three numbers were already shared when this guard was written. Each is a
# past instance of exactly the defect guarded against here, left in place
# because renaming a migration that has already been applied in production
# would orphan the name operators recorded against it. Nothing may be added
# to this set: a new entry means a collision reached main again.
GRANDFATHERED = {"478", "489", "585"}


def test_every_numbered_script_owns_its_number():
    by_number = defaultdict(list)
    for path in SCRIPTS.iterdir():
        match = NUMBERED.match(path.name)
        if match:
            by_number[match.group(1)].append(path.name)

    assert by_number, "no numbered scripts found -- the glob or the path is wrong"

    collisions = {
        number: sorted(names)
        for number, names in by_number.items()
        if len(names) > 1 and number not in GRANDFATHERED
    }
    assert not collisions, (
        "these migration numbers are claimed by more than one script: "
        + "; ".join(f"{number} -> {', '.join(names)}" for number, names in sorted(collisions.items()))
        + ". Renumber the script this branch adds to the next free number."
    )


def test_grandfathered_collisions_still_collide():
    """Keep the allowlist honest: an entry that no longer collides is stale."""
    for number in sorted(GRANDFATHERED):
        matches = [path.name for path in SCRIPTS.iterdir() if NUMBERED.match(path.name) and path.name.startswith(number + "-")]
        assert len(matches) > 1, (
            f"{number} is in GRANDFATHERED but no longer collides -- remove it from the set"
        )
