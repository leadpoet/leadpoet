"""Catch a miner key whose OpenRouter workspace stores the prompts sent through it.

A miner's signed consent says input and output logging is off on the key they
fund. OpenRouter proves otherwise one call at a time: once it has written a
generation's record, its stored-content read answers 200 with the prompt and
reply when the workspace kept them, and an exact 404 when it did not. A miner
can sample or switch logging on later, so every miner-key call is checked.

One stored call ends the run, revokes every funding grant of that miner hotkey
and bars them from enrolling again
(``scripts/815-collection-logging-findings.sql``). None of the miner's runs is
accepted after that, and a run that is not accepted earns nothing.

``LAB_ARENA_LOGGING_CHECK`` picks how far the check goes:

* ``proof`` (default): act on a stored call. A call OpenRouter would not
  answer for is counted in the log and the run stands.
* ``strict``: a run with a call that could not be checked is not accepted.
* ``off``: no check at enrollment or per call. Miners already barred stay barred.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from urllib.parse import urlencode

from lead_order_vault import privacy

OFF, PROOF, STRICT = "off", "proof", "strict"
SETTING = "LAB_ARENA_LOGGING_CHECK"
# OpenRouter wrote every tested generation's record within 8 seconds.
RECORD_SECONDS = 10.0
RETRY_SECONDS = 4.0
# How long a finishing run waits for the records of its last calls.
SETTLE_SECONDS = 30.0
READ_TIMEOUT_SECONDS = 8
# Longest one sweep holds up the call that runs it. The rest wait for the next.
SWEEP_SECONDS = 8.0
# Reads of one call that proved nothing before it counts as unchecked.
UNKNOWN_READS = 3
# Reads that found no record yet before the call counts as unchecked.
PENDING_READS = 6

_LOG = logging.getLogger(__name__)


class PromptStored(RuntimeError):
    """The miner's workspace stored a prompt this run sent. The run cannot be accepted."""


class PromptCheckUnavailable(RuntimeError):
    """Strict mode: OpenRouter would not say whether a call was stored."""


def mode():
    value = os.environ.get(SETTING, PROOF)
    if value not in (OFF, PROOF, STRICT):
        raise ValueError(SETTING + " must be off, proof or strict")
    return value


def stored_content(transport, secret, generation_id):
    """Ask OpenRouter, with the key that made the call, whether it kept that generation."""

    try:
        answer = transport.send(
            method="GET",
            url=privacy.CONTENT_URL + "?" + urlencode({"id": generation_id}),
            headers={"authorization": "Bearer " + secret},
            body=b"",
            timeout_seconds=READ_TIMEOUT_SECONDS,
        )
        return privacy.content_verdict(answer.status, json.loads(answer.body))
    except Exception as exc:  # noqa: BLE001 - a failed read proves nothing; the watch counts it.
        _LOG.warning("stored prompt read failed (%s)", type(exc).__name__)
        return privacy.UNKNOWN


class Watch:
    """One run's miner-key OpenRouter calls, each read once its record exists.

    ``report(request_id)`` records the finding and revokes the miner's grants.
    A stored call is remembered, so every later ``sweep`` raises again even
    when a caller swallowed the first one, and a report that failed is sent
    again first.
    """

    def __init__(self, report, *, strict, clock=time.monotonic, sleep=time.sleep):
        self._report, self._strict, self._clock, self._sleep = report, strict, clock, sleep
        self._lock = threading.Lock()
        self._waiting = []  # [ready_at, request_id, read, unknown_reads, pending_reads]
        self._stored = None  # request id of the stored call
        self._reported = False
        self.unchecked = 0

    def add(self, request_id, read):
        with self._lock:
            self._waiting.append([self._clock() + RECORD_SECONDS, request_id, read, 0, 0])

    def _refuse(self):
        if not self._reported:
            try:
                self._report(self._stored)
                self._reported = True
            except Exception as exc:  # noqa: BLE001 - the run still ends; the next sweep reports again.
                _LOG.warning("stored prompt finding was not recorded (%s)", type(exc).__name__)
        raise PromptStored("miner workspace stored a prompt")

    def _take(self, now):
        with self._lock:
            if self._stored is None:
                due = [entry for entry in self._waiting if entry[0] <= now]
                self._waiting = [entry for entry in self._waiting if entry[0] > now]
                return due
        self._refuse()

    def _read(self, due):
        stop = self._clock() + SWEEP_SECONDS
        for position, entry in enumerate(due):
            if position and self._clock() > stop:
                with self._lock:
                    self._waiting.extend(due[position:])
                return
            verdict = entry[2]()
            if verdict == privacy.STORED:
                with self._lock:
                    self._stored = entry[1]
                    self._waiting.extend(due[position + 1:])
                self._refuse()
            if verdict == privacy.CLEAN:
                continue
            # No answer, or no record yet: read again later, a bounded number of times.
            reads, limit = (3, UNKNOWN_READS) if verdict == privacy.UNKNOWN else (4, PENDING_READS)
            entry[reads] += 1
            with self._lock:
                if entry[reads] >= limit:
                    self.unchecked += 1
                else:
                    entry[0] = self._clock() + RETRY_SECONDS
                    self._waiting.append(entry)

    def sweep(self):
        """Read the calls whose record should exist by now. Raises ``PromptStored``."""

        self._read(self._take(self._clock()))

    def settle(self):
        """Read every call left, waiting for the newest records. Run this before a run is accepted."""

        deadline = self._clock() + SETTLE_SECONDS
        while True:
            self.sweep()
            with self._lock:
                if not self._waiting:
                    break
                wait = min(entry[0] for entry in self._waiting) - self._clock()
                if self._clock() + max(wait, 0) > deadline:
                    self.unchecked += len(self._waiting)
                    self._waiting = []
                    break
            if wait > 0:
                self._sleep(wait)
        if self.unchecked and self._strict:
            raise PromptCheckUnavailable("stored prompt check unavailable")
