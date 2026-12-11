"""Hold new funded collection claims while our validator's on-chain weights are stale.

Miners fund collection jobs with their own provider keys and are paid through
emissions. When the validator stops setting weights, finished work cannot pay
out, so new claims wait. In-flight jobs are untouched. The gate reopens on the
first read after a fresh weight set lands.

It only reads ``LastUpdate``. A failed read leaves collection open.
"""

from __future__ import annotations

import json
import os
import sys
import time

DEFAULT_UID = 0
DEFAULT_HOTKEY = "5FNVgRnrxMibhcBGEAaajGrYjsaCn441a5HuGUBUNnxEBLo9"
# 1.25 epochs at tempo 360: catches one missed weight set. Over Dec 7-10 normal
# gaps were 342-382 blocks and late sets reached ~451, real misses 898 and 1241.
DEFAULT_MAX_AGE_BLOCKS = 450
REFRESH_SECONDS = 60.0

MAX_AGE_ENV = "LEADPOET_COLLECTION_WEIGHT_PAUSE_BLOCKS"
UID_ENV = "LEADPOET_COLLECTION_WEIGHT_PAUSE_UID"
HOTKEY_ENV = "LEADPOET_COLLECTION_WEIGHT_PAUSE_HOTKEY"


def _log(event):
    try:
        sys.stderr.write(json.dumps(event, separators=(",", ":")) + "\n")
    except (OSError, ValueError, AttributeError):
        pass


class CachedRead:
    """Call ``read`` at most once per ``ttl`` seconds; a failure is cached too."""

    def __init__(self, read, *, ttl=REFRESH_SECONDS, clock=time.monotonic):
        self._read = read
        self._ttl = ttl
        self._clock = clock
        self._at = None
        self._value = None
        self._error = None

    def __call__(self):
        now = self._clock()
        if self._at is None or now - self._at >= self._ttl:
            self._at = now
            try:
                self._value, self._error = self._read(), None
            except Exception as exc:  # fail-open is decided by the caller
                self._value, self._error = None, exc
        if self._error is not None:
            raise self._error
        return self._value


class WeightGate:
    """``paused()`` is True only after a successful read shows stale weights."""

    def __init__(self, read_age, max_age_blocks=DEFAULT_MAX_AGE_BLOCKS, *, ttl=REFRESH_SECONDS,
                 clock=time.monotonic, log=_log):
        self.max_age_blocks = max_age_blocks
        self._read = CachedRead(read_age, ttl=ttl, clock=clock)
        self._log = log
        self._last_state = None

    def paused(self):
        if self.max_age_blocks <= 0:
            return False
        try:
            reading = self._read()
            age = int(reading["age"])
        except Exception as exc:
            state = "read_failed"
            event = {"event": "collection_weight_gate", "state": state, "paused": False,
                     "error": type(exc).__name__}
        else:
            state = "paused" if age > self.max_age_blocks else "open"
            event = {"event": "collection_weight_gate", "state": state, "paused": state == "paused",
                     "blocks_since_weights": age, "head": reading.get("head"),
                     "last_update": reading.get("last_update"), "max_age_blocks": self.max_age_blocks}
        # Always log a held claim; log other states when they change.
        if state == "paused" or state != self._last_state:
            self._log(event)
        self._last_state = state
        return state == "paused"


def settings(environ=None):
    env = os.environ if environ is None else environ
    try:
        max_age = int(env.get(MAX_AGE_ENV, DEFAULT_MAX_AGE_BLOCKS))
        uid = int(env.get(UID_ENV, DEFAULT_UID))
    except ValueError:
        max_age, uid = DEFAULT_MAX_AGE_BLOCKS, DEFAULT_UID
    return max_age, uid, env.get(HOTKEY_ENV) or DEFAULT_HOTKEY


def from_environment(read_age, environ=None):
    """Build the gate around ``read_age()``, which returns ``validator_weight_age``'s dict."""
    max_age, _, _ = settings(environ)
    return WeightGate(read_age, max_age)


_READERS = {}


def chain_reader(graph, environ=None):
    """A per-process cached reader; gates are rebuilt every tick but share this read."""
    _, uid, hotkey = settings(environ)
    key = (id(graph), uid, hotkey)
    cached = _READERS.get(key)
    if cached is None or cached[0] is not graph:
        if len(_READERS) > 16:
            _READERS.clear()
        cached = _READERS[key] = (graph, CachedRead(lambda: graph.validator_weight_age(uid, hotkey)))
    return cached[1]
