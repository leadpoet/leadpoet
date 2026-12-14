"""Offline archive inputs shared by the reveal proof tests."""

import json
from copy import deepcopy
from functools import lru_cache

from scripts.measure_subtensor_events_profile import profile_from_fixture


@lru_cache(maxsize=3)  # Up to three archives in one runtime's test module.
def _measure(raw):
    fixture = json.loads(raw)
    return fixture, profile_from_fixture(fixture)


def measured_fixture(path):
    # Re-read the bytes so a changed archive always gets measured again.
    return deepcopy(_measure(path.read_bytes()))
