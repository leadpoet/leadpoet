"""Catch a miner key whose OpenRouter workspace stores the prompts sent through it.

A miner's signed consent says input and output logging is off on the key they
fund. Runtime enforcement starts on December 3, 2026 at 20:00 UTC. Once
OpenRouter writes a generation's record, its stored-content read answers 200
with the prompt or reply if the workspace kept it, or an exact 404 if it did not. A miner
can switch logging on later, so the worker checks each eligible funded model
generation by default. A scoped proof-mode policy can sample synthetic Mini calls. A charged non-success response with a generation ID counts as
unchecked. Ordinary refusals without a generation do not produce findings.

One stored call ends the run, revokes every funding grant of that miner hotkey
and bars them from enrolling again
(``scripts/815-collection-logging-findings.sql``). None of the miner's runs is
accepted after that, and a run that is not accepted earns nothing.

The hotkey also loses every collection target not yet signed into an epoch's
weights and stays out of the subnet's other lanes until an operator clears the
finding (``scripts/817-collection-logging-forfeit.sql``). ``BannedHotkeys``
is the gateway's view of that list.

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
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from urllib.parse import urlencode

from lead_order_vault import privacy

OFF, PROOF, STRICT = "off", "proof", "strict"
SETTING = "LAB_ARENA_LOGGING_CHECK"
ENFORCE_FROM = "2026-12-03T20:00:00+00:00"
_ENFORCE_FROM_TIMESTAMP = datetime.fromisoformat(ENFORCE_FROM).timestamp()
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
# Local admission never reached the vault. Try again inside the existing
# sweep and settlement deadlines without spending a provider attempt.
_BUSY = object()
_BUSY_RETRY_SECONDS = 0.25

_LOG = logging.getLogger(__name__)


def call_checks_active() -> bool:
    """The database also checks the reservation timestamp before recording a finding."""
    return time.time() >= _ENFORCE_FROM_TIMESTAMP


class BannedHotkeys:
    """Hotkeys with an open finding, read from the database at most every ``seconds``.

    Admission paths ask on every request, so the answer is kept briefly. A read
    that fails raises: a ban list that cannot be read admits no one.
    """

    def __init__(self, read: Callable[[], list[str]], *, seconds: float = 30.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._read, self._seconds, self._clock = read, seconds, clock
        self._lock = threading.Lock()
        self._hotkeys: frozenset[str] = frozenset()
        self._expires = float("-inf")

    def __call__(self) -> frozenset[str]:
        if not call_checks_active():
            return frozenset()
        with self._lock:
            if self._clock() >= self._expires:
                self._hotkeys = frozenset(self._read())
                self._expires = self._clock() + self._seconds
            return self._hotkeys


class PromptStored(RuntimeError):
    """The miner's workspace stored a prompt this run sent. The run cannot be accepted."""


class PromptCheckUnavailable(RuntimeError):
    """Strict mode: OpenRouter would not say whether a call was stored."""


def mode():
    value = os.environ.get(SETTING, PROOF)
    if value not in (OFF, PROOF, STRICT):
        raise ValueError(SETTING + " must be off, proof or strict")
    return value


class FindingUnavailable(RuntimeError):
    """The worker observed stored content but could not durably record the finding."""


def stored_content(transport, secret, generation_id, *, sealed=False):
    """Ask OpenRouter, with the key that made the call, whether it kept that generation."""

    try:
        answer = transport.send(
            method="GET",
            url=privacy.CONTENT_URL + "?" + urlencode({"id": generation_id}),
            headers={"authorization": "Bearer " + secret},
            body=b"",
            timeout_seconds=READ_TIMEOUT_SECONDS,
            max_response_bytes=1024 * 1024,
        )
        if answer.internal_provenance:
            return privacy.UNKNOWN
        document = json.loads(answer.body)
        if sealed:
            return privacy.vault_verdict(answer.status, document)
        return privacy.content_verdict(answer.status, document, generation_id=generation_id)
    except Exception as exc:  # noqa: BLE001 - a failed read proves nothing; the watch counts it.
        if sealed:
            from lab_arena.lead_orders.vault_client import VaultTransportError

            if (isinstance(exc, VaultTransportError) and exc.forwarded is False
                    and exc.args == ("standing_vault_queue_timeout",)):
                return _BUSY
        _LOG.warning("stored prompt read failed (%s)", type(exc).__name__)
        return privacy.UNKNOWN


@dataclass
class _Pending:
    ready_at: float
    request_id: str
    generation_id: str
    read: Callable[[], object]
    unknown_reads: int = 0
    pending_reads: int = 0
    last_reason: str = "not_started"
    audit: object = None
    ticket: str | None = None


class Watch:
    """One run's miner-key OpenRouter calls, each read once its record exists.

    ``report(request_id, generation_id)`` records the finding and revokes the miner's grants.
    A stored call is remembered, so every later ``sweep`` raises again even
    when a caller swallowed the first one, and a report that failed is sent
    again first.
    """

    def __init__(self, report, *, strict, clock=time.monotonic, sleep=time.sleep):
        self._report, self._strict, self._clock, self._sleep = report, strict, clock, sleep
        self._lock = threading.Lock()
        self._sweep_lock = threading.Lock()
        self._waiting: list[_Pending] = []
        self._stored = None  # (request_id, generation_id) of the first stored call
        self._reported = False
        self.unchecked_reasons = Counter()
        self.sampled_out = 0
        self.audited = 0

    @property
    def unchecked(self):
        return sum(self.unchecked_reasons.values())

    def add(self, request_id, generation_id, read, *, audit=None, eligible=False):
        with self._lock:
            ticket = None
            if audit is not None and not self._strict:
                if not eligible or not generation_id:
                    audit.reset()
                else:
                    selected, ticket = audit.select()
                    if not selected:
                        self.sampled_out += 1
                        return
                    self.audited += 1
            if generation_id is None:
                self.unchecked_reasons["unattributed"] += 1
            else:
                self._waiting.append(_Pending(self._clock() + RECORD_SECONDS, request_id, generation_id,
                                              read, audit=audit, ticket=ticket))

    def _refuse(self):
        if not self._reported:
            try:
                if self._report(*self._stored) == "cleared":
                    # A pre-cutoff call or a delayed acknowledgement after clearance.
                    self._stored = None
                    return
                self._reported = True
            except Exception as exc:  # A DB outage cannot prove enforcement. Keep the watch for a retry.
                _LOG.warning("stored prompt finding was not recorded (%s)", type(exc).__name__)
                raise FindingUnavailable("stored prompt finding not recorded") from None
        raise PromptStored("miner workspace stored a prompt")

    def _take(self, now):
        with self._lock:
            if self._stored is None:
                due = [entry for entry in self._waiting if entry.ready_at <= now]
                self._waiting = [entry for entry in self._waiting if entry.ready_at > now]
                return due
        self._refuse()
        return []

    def _read(self, due, stop):
        only_local_waits = True
        for position, entry in enumerate(due):
            if self._clock() >= stop:
                with self._lock:
                    # Rotate a prefix that spent the whole sweep waiting
                    # locally. Otherwise keep the original retry order so
                    # slow reads cannot displace a pending provider retry.
                    if position and only_local_waits:
                        self._waiting[:0] = due[position:]
                    else:
                        self._waiting.extend(due[position:])
                return
            verdict = entry.read()
            if verdict is not _BUSY:
                only_local_waits = False
            if verdict == privacy.STORED:
                if entry.audit is not None:
                    entry.audit.reset()
                with self._lock:
                    self._stored = (entry.request_id, entry.generation_id)
                    self._waiting.extend(due[position + 1:])
                self._refuse()
                return
            if verdict == privacy.CLEAN:
                if entry.audit is not None:
                    entry.audit.clean(entry.ticket, entry.generation_id)
                continue
            # No answer, or no record yet: read again later, a bounded number of times.
            if verdict is _BUSY:
                # Defer this generation only. The next due read could already
                # prove storage and must still stop the next paid call.
                entry.last_reason = "local_queue"
                exhausted = False
            elif verdict == privacy.PENDING:
                entry.last_reason = "pending"
                entry.pending_reads += 1
                exhausted = entry.pending_reads >= PENDING_READS
            else:
                entry.last_reason = "unknown"
                entry.unknown_reads += 1
                exhausted = entry.unknown_reads >= UNKNOWN_READS
            if entry.audit is not None and (exhausted or entry.last_reason == "unknown"):
                entry.audit.reset()
                entry.ticket = None
            with self._lock:
                if exhausted:
                    self.unchecked_reasons[entry.last_reason] += 1
                else:
                    entry.ready_at = self._clock() + (_BUSY_RETRY_SECONDS if verdict is _BUSY else RETRY_SECONDS)
                    self._waiting.append(entry)

    def sweep(self):
        """Read the calls whose record should exist by now. Raises ``PromptStored``."""

        with self._sweep_lock:
            self._read(self._take(self._clock()), self._clock() + SWEEP_SECONDS)

    def settle(self):
        """Read every call left, waiting for the newest records. Run this before a run is accepted."""

        deadline = self._clock() + SETTLE_SECONDS
        while True:
            # Also wait for a concurrent sweep holding entries outside _waiting.
            with self._sweep_lock:
                self._read(self._take(self._clock()), deadline)
                with self._lock:
                    if not self._waiting:
                        break
                    wait = min(entry.ready_at for entry in self._waiting) - self._clock()
                    if self._clock() >= deadline or self._clock() + max(wait, 0) > deadline:
                        self.unchecked_reasons.update("deadline_" + entry.last_reason for entry in self._waiting)
                        audits = {entry.audit.key: entry.audit for entry in self._waiting
                                  if entry.audit is not None}
                        for audit in audits.values():
                            audit.reset()
                        self._waiting = []
                        break
            if wait > 0:
                self._sleep(wait)
        if self.unchecked and self._strict:
            raise PromptCheckUnavailable("stored prompt check unavailable")
