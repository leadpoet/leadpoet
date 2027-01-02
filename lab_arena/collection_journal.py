"""Immutable per-turn records shared by synthetic collection runners."""

from collections import deque
from contextlib import contextmanager
from itertools import islice
from pathlib import Path
from threading import get_ident, local
from time import monotonic_ns
from datetime import date, timedelta
import base64
import hashlib
import json
import os
import re
import shutil

from lab_arena import collection_judge as judge

MAX_EVENTS = 4096
MAX_EVENT_BYTES = 128 * 1024 * 1024
PREFETCH_BYTES = 2 * 1024 * 1024
CACHE_MAX_OBJECT_BYTES = 1024 * 1024
CACHE_KEEP_DAYS = 2
_CONTENT_ADDRESSED = re.compile(r"collection/[A-Za-z0-9_-]{1,128}/[A-Za-z0-9_-]{1,128}/[A-Za-z0-9_-]{1,128}-([0-9a-f]{64})\.json")


class VerifiedObjectCache:
    """Local copies of collection objects whose key names their own SHA-256.

    The exporter re-verifies the same immutable artifacts on every pass. A copy is
    returned only when its bytes still hash to the digest in its key, so every
    caller sees exactly the bytes S3 returned and keeps all of its own checks.
    Mutable pointers, journal events and indexes never match the key pattern.
    Day directories older than CACHE_KEEP_DAYS are removed; a hit is copied
    forward into today's directory, so objects still in use stay cached.
    A copy can outlive its S3 object. The bucket's COMPLIANCE Object Lock
    keeps every object for a year, longer than any copy is kept unread.
    """

    def __init__(self, directory, *, today=None, read_only=False):
        self.root = Path(directory)
        self.read_only = read_only
        self.today = today or date.today()
        keep = {(self.today - timedelta(days=d)).isoformat() for d in range(CACHE_KEEP_DAYS)}
        self._days = sorted(keep, reverse=True)
        if read_only:
            return  # Only the exporter owns cache creation and day rotation.
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        for entry in self.root.iterdir():
            if entry.is_dir() and entry.name not in keep:
                shutil.rmtree(entry, ignore_errors=True)

    @classmethod
    def open(cls, directory):
        """Return a cache, or None so the export reads S3 as before."""
        try:
            return cls(directory)
        except OSError:
            return None

    @staticmethod
    def digest(ref):
        match = _CONTENT_ADDRESSED.fullmatch(ref)
        return match.group(1) if match else None

    def _path(self, day, ref):
        # One file per exact key: equal bytes under another run's key are a
        # different object, and a key never read from S3 is never served.
        name = hashlib.sha256(ref.encode()).hexdigest()
        return self.root / day / name[:2] / (name + ".json")

    def get(self, ref, limit):
        digest = self.digest(ref)
        if digest is None:
            return None
        bound = min(limit, CACHE_MAX_OBJECT_BYTES)
        for day in self._days:
            path = self._path(day, ref)
            try:
                with path.open("rb") as stream:
                    size = os.fstat(stream.fileno()).st_size
                    if size > bound:
                        return None
                    # A small cache hit need not allocate the entire 1 MiB
                    # allowance. One extra byte detects growth before EOF.
                    raw = stream.read(size + 1)
            except OSError:
                continue
            if len(raw) != size or hashlib.sha256(raw).hexdigest() != digest:
                return None  # The ordinary S3 read enforces the limit and classifies errors.
            if day != self._days[0]:
                self._write(ref, raw)
            return raw
        return None

    def put(self, ref, raw):
        digest = self.digest(ref)
        if (digest is not None and raw is not None and len(raw) <= CACHE_MAX_OBJECT_BYTES
                and hashlib.sha256(raw).hexdigest() == digest):
            self._write(ref, raw)

    def _write(self, ref, raw):
        if self.read_only:
            return
        path = self._path(self._days[0], ref)
        try:
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            temporary = path.with_name(f".{path.stem}.{os.getpid()}.{get_ident()}")
            temporary.write_bytes(raw)
            os.replace(temporary, path)
        except OSError:
            pass  # A cache that cannot write only costs the original S3 read.


class ExportReads:
    """Read bounded private source objects concurrently. Keep validation in input order."""

    def __init__(self, objects, executor, width, *, overlap_receipts=False, before_read=None, cache=None):
        self.objects, self.executor, self.width = objects, executor, width
        self.overlap_receipts = overlap_receipts
        self.before_read = before_read
        self.cache = cache
        self._reader = local()
        self._documents = {}

    def read_small(self, read, item):
        self._reader.prefetch = True
        try:
            return read(item)
        finally:
            self._reader.prefetch = False

    def _bounded(self, method, ref, limit):
        if self.before_read is not None:
            self.before_read()
        if self.cache is not None:
            cached = self.cache.get(ref, limit)
            if cached is not None:
                return cached
        # Large replies stay on the original serial path. Concurrent
        # large replies would multiply memory consumption during an export.
        if getattr(self._reader, "prefetch", False) and limit > PREFETCH_BYTES:
            try:
                raw = method(ref, PREFETCH_BYTES)
            except ValueError as exc:
                raise _RepeatSerial from exc
        else:
            raw = method(ref, limit)
        if self.cache is not None:
            self.cache.put(ref, raw)
        return raw

    def prime(self, batch, run, manifest):
        """Keep only small, content-addressed documents from this one verified manifest."""
        self._documents = {}
        fields = (("settings", "settings"), ("generator", "generator"), ("packet", "judge-input"),
                  ("split", "split"), ("calls", "generation-receipts"), ("verification", "native-verification"))

        def load(field):
            member, kind = field
            link = manifest.get(member)
            digest = link.get("sha256") if isinstance(link, dict) else None
            if not isinstance(digest, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
                return None
            key = f"collection/{batch}/{run}/{kind}-{digest[7:]}.json"
            if link.get("key", key) != key:
                return None
            if self.before_read is not None:
                self.before_read()
            try:
                value = self.cache.get(key, PREFETCH_BYTES) if self.cache is not None else None
                if value is None:
                    value = self.objects.get_bounded(key, PREFETCH_BYTES)
                    if self.cache is not None:
                        self.cache.put(key, value)
            except ValueError:
                return None  # The ordinary validator can read larger documents serially.
            except Exception as error:
                # Raise a source error only if the ordinary validator reaches this field.
                return key, error
            if hashlib.sha256(value).hexdigest() == digest[7:]:
                return key, value
            # Do not supply unverified bytes. The ordinary read enforces its original
            # hash, path and error classification when the caller needs this field.
            return None

        self._documents = dict(pair for pair in ordered_reads(self, load, fields) if pair is not None)

    def get_bounded(self, ref, limit):
        if ref in self._documents:
            raw = self._documents[ref]
            if isinstance(raw, Exception):
                raise raw
            if len(raw) > limit:
                raise ValueError("object exceeds source size limit")
            return raw
        return self._bounded(self.objects.get_bounded, ref, limit)

    def get_optional_bounded(self, ref, limit):
        return self._bounded(self.objects.get_optional_bounded, ref, limit)

    def __getattr__(self, name):
        return getattr(self.objects, name)


class _RepeatSerial(Exception):
    pass


@contextmanager
def prepared_reads(objects, read, items):
    """Start bounded original-data reads and expose their results in input order."""
    if not isinstance(objects, ExportReads):
        yield map(read, items)
        return
    items = iter(items)

    def submit(item):
        return item, objects.executor.submit(objects.read_small, read, item)

    pending = deque(submit(item) for item in islice(items, objects.width))

    def results():
        while pending:
            item, future = pending.popleft()
            try:
                item_result = future.result()
            except _RepeatSerial:
                item_result = read(item)
            yield item_result
            for following in islice(items, 1):
                pending.append(submit(following))

    try:
        yield results()
    finally:
        for _, future in pending:
            future.cancel()


def ordered_reads(objects, read, items):
    with prepared_reads(objects, read, items) as results:
        yield from results


@contextmanager
def preserve_shutdown(error):
    """A failed evidence write must not turn a process stop into a retryable error."""
    try:
        yield
    except Exception as write_error:
        if isinstance(error, (KeyboardInterrupt, SystemExit)):
            raise error from write_error
        raise


@contextmanager
def record_interruption(save):
    """Preserve the attempt on trapped shutdown without turning a stop into a retryable error."""
    try:
        yield
    except (Exception, KeyboardInterrupt, SystemExit) as exc:
        with preserve_shutdown(exc):
            save(type(exc).__name__)
        raise


def write_recovery_pointer(objects, key, ref):
    """Verify the exact published bytes independently of the referenced artifact."""
    data = judge._json(ref).encode()
    objects.put(key, data)
    if objects.get_bounded(key, len(data)) != data:
        raise ValueError("private recovery pointer failed readback")


class _CallReader:
    """Recover original bytes. Authorization to grade or pay is separate."""

    def __init__(self, objects, batch, run_id, *, recovery=None):
        if not all(
            isinstance(s, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,128}", s)
            for s in (batch, run_id)
        ):
            raise ValueError("invalid collection journal coordinates")
        self.batch, self.run_id = batch, run_id
        self.objects = objects
        self._recovery = recovery

    @staticmethod
    def _call_kind(request_id, complete):
        # Launch reviews use the ledger's attempt-qualified ID, which contains ":".
        prefix = "judge-response-" if complete else "interrupted-"
        if complete and request_id.startswith("generate-research-"):
            prefix = "research-response-"
        return prefix + hashlib.sha256(request_id.encode()).hexdigest()

    def _read_saved(self, kind):
        from lab_arena.collection_workflow import read_artifact

        if self._recovery is None:
            key = f"collection/{self.batch}/{self.run_id}/saved/{kind}.json"
            pointer = json.loads(self.objects.get_bounded(key, 8192))
        else:
            pointer = self._recovery(kind)
        doc = read_artifact(self.objects, self.batch, self.run_id, kind, pointer, MAX_EVENT_BYTES)
        if not isinstance(doc, dict):
            raise ValueError("invalid provider call document")
        if self._recovery is not None:
            doc["unindexed"] = True
        return doc

    def read_decision_exchange(self, request_id, request_sha256):
        """Recover a single-turn evaluation against its reservation, before settlement."""
        return self._read_exchange("decision-exchange", request_id, request_sha256, "response")

    def read_campaign_exchange(self, request_id, request_sha256):
        """Recover a private turn by reservation. This cannot authorize payment or a grade."""
        if (not isinstance(request_id, str) or len(f"wire-{request_id}") > 128
                or not re.fullmatch(r"eval-(?:0|[1-9][0-9]*)", request_id)):
            raise ValueError("invalid campaign request ID")
        doc = self._read_exchange(f"wire-{request_id}", request_id, request_sha256, "body_utf8")
        cost = doc["miner_cost_microusd"]
        generation = doc["provider_generation_id"]
        if (not isinstance(generation, str) or not generation
                or (cost is not None and (type(cost) is not int or cost < 0))):
            raise ValueError("invalid campaign receipt fields")
        return doc

    def _read_exchange(self, kind, request_id, request_sha256, response_field):
        doc = self._read_saved(kind)
        if (
            doc["run_id"] != self.run_id or doc["request_id"] != request_id
            or doc["request_sha256"] != request_sha256 or doc["http_status"] != 200
            or hashlib.sha256(doc["request_utf8"].encode()).hexdigest() != request_sha256
            or hashlib.sha256(doc[response_field].encode()).hexdigest() != doc["response_sha256"]
        ):
            raise ValueError("provider exchange differs from reservation or recorded hashes")
        return doc

    def read_interrupted_call(self, request_id, request_sha256):
        """Recover private evidence against its reservation, even without a receipt."""
        return self._read_provider_call(request_id, request_sha256, complete=False)

    def read_judge_response(self, request_id, request_sha256):
        """Original HTTP response only. Verdict validation and settlement are independent."""
        doc = self._read_provider_call(request_id, request_sha256, complete=True)
        if (doc["provider"] != "judge" or doc["outcome"] != "judge_response"
                or doc["observed_status"] != 200 or doc["body_state"] != "received"
                or type(doc["cost_microusd"]) is not int or doc["cost_microusd"] < 0):
            raise ValueError("invalid original judge response")
        return doc

    def read_research_response(self, request_id, request_sha256):
        """Original HTTP response. Billing, identity and research eligibility are separate."""
        doc = self._read_provider_call(request_id, request_sha256, complete=True)
        cost = doc["cost_microusd"]
        if (not request_id.startswith("generate-research-") or doc.get("verified") is not False
                or doc["provider"] not in ("openrouter", "deepline") or doc["outcome"] != "research_response"
                or doc["observed_status"] != 200 or doc["body_state"] != "received"
                or (cost is not None and (type(cost) is not int or cost < 0))):
            raise ValueError("invalid original research response")
        return doc

    def _read_provider_call(self, request_id, request_sha256, *, complete):
        doc = self._read_saved(self._call_kind(request_id, complete))
        if (
            doc["run_id"] != self.run_id or doc["request_id"] != request_id
            or doc["request_sha256"] != request_sha256 or doc["complete"] is not complete
            or (doc["body_state"] in ("partial", "received")) != (doc["body_b64"] is not None)
        ):
            raise ValueError("provider call differs from reservation")
        for field, sha in (("request_b64", "request_sha256"), ("body_b64", "response_sha256")):
            if doc[field] is not None:
                data = base64.b64decode(doc[field], validate=True)
                if hashlib.sha256(data).hexdigest() != doc[sha]:
                    raise ValueError("provider call bytes differ from recorded hash")
        return doc


class WorkflowJournal(_CallReader):
    def __init__(self, objects, batch, run_id):
        super().__init__(objects, batch, run_id)
        self.path = f"collection/{batch}/{run_id}/events/"
        self.hashes = []
        self.unindexed = {}

    def recovery_fields(self):
        return {"unindexed": dict(self.unindexed)} if self.unindexed else {}

    def _unindexed_key(self, kind):
        # Artifact kinds never contain dots. An unconfirmed pointer cannot
        # collide with, replace or act as a normal saved pointer.
        return f"collection/{self.batch}/{self.run_id}/saved/{kind}.unindexed.json"

    def unindexed_calls(self, references=None):
        """Private inspection only, from an interruption's unindexed map or the failed write."""
        def recover(kind):
            links = references
            if links is None:
                record = json.loads(self.objects.get_bounded(self._unindexed_key(kind), 8192))
                links = record.get("unindexed") if isinstance(record, dict) else None
            ref = links.get(kind) if isinstance(links, dict) else None
            if not isinstance(ref, dict) or set(ref) != {"key", "sha256"}:
                raise ValueError("invalid unindexed call reference")
            return ref

        return _CallReader(self.objects, self.batch, self.run_id, recovery=recover)

    def save(self, kind, value, *, on_verified=None, index=None):
        """Publish a private recovery pointer before later grading or billing steps."""
        from lab_arena.collection_workflow import store_artifact

        ref = None
        try:
            ref = store_artifact(self.objects, self.batch, self.run_id, kind, value)
            self.unindexed[kind] = ref
            if on_verified is not None:
                on_verified(ref)
            key = f"collection/{self.batch}/{self.run_id}/saved/{kind}.json"
            write_recovery_pointer(self.objects, key, ref)
        except (Exception, KeyboardInterrupt, SystemExit) as error:
            # A lost object acknowledgement or failed readback can leave exact
            # bytes in storage. Never resend the object or certify the turn.
            try:
                if ref is None:
                    ref = store_artifact(self.objects, self.batch, self.run_id, kind, value, verify_only=True)
                    self.unindexed[kind] = ref
                write_recovery_pointer(self.objects, self._unindexed_key(kind), {"unindexed": {kind: ref}})
            except (Exception, KeyboardInterrupt, SystemExit) as recovery_error:
                # Honor a stop during ordinary failure handling. If both writes
                # were interrupted, preserve the first stop and its exit code.
                if isinstance(error, Exception) and not isinstance(recovery_error, Exception):
                    raise
                raise error from recovery_error
            raise
        if index is not None:
            index[kind] = ref
        del self.unindexed[kind]
        return ref

    def save_provider_call(self, doc):
        return self.save(self._call_kind(doc["request_id"], doc["complete"]), doc)

    def read_provider_error(self, request_id, request_sha256, vault_identity):
        """Classify a failed POST using the original pinned identity. Never settle it."""
        from lead_order_vault import trust
        from lead_order_vault.envelope import RECEIPT_SCHEMA
        from lab_arena import provider_costs

        evidence = self.read_interrupted_call(request_id, request_sha256)
        status = evidence.get("observed_status")
        if (evidence.get("provider") != "openrouter" or evidence.get("outcome") != "http_error"
                or type(status) is not int or not 400 <= status <= 599):
            raise ValueError("not an original HTTP error")
        receipt = trust.verify_signed(vault_identity, evidence.get("vault_receipt"))
        expected = {
            "schema": RECEIPT_SCHEMA, "host": "openrouter.ai", "outcome": "response",
            "standing_job": evidence.get("run_id"),
            "standing_request": evidence.get("request_id"),
            "provider": "openrouter",
            "method": "POST",
            "path": "/api/v1/chat/completions",
            "request_sha256": evidence.get("request_sha256"),
            "response_status": status,
            "response_sha256": evidence.get("response_sha256"),
        }
        if any(receipt.get(key) != value for key, value in expected.items()):
            raise ValueError("signed receipt does not authenticate the original provider error")
        usage = "unverified"
        cost = None
        if evidence["body_state"] == "received":
            raw = base64.b64decode(evidence["body_b64"], validate=True)
            try:
                body = provider_costs.parse_openrouter_bill(raw)
                if isinstance(body, dict):
                    usage = "present" if "usage" in body else "absent"
                    cost = provider_costs.openrouter_cost(body)
            except (ValueError, ArithmeticError, RecursionError):
                pass
        return {
            "evidence_kind": "original_provider_response",
            "provider_status": status,
            "provider_reported_usage": usage,
            "exact_cost_microusd": None if cost is None else cost.microusd,
            "exact_cost_status": "unresolved" if cost is None else "reported",
            "pre_generation_status": "unverified",
            "auxiliary_charge_status": "unresolved",
            "billing_lookup_status": "separate_evidence_required",
        }

    def append(self, event):
        index = len(self.hashes)
        if index != event["index"] or index >= MAX_EVENTS:
            raise ValueError("nonsequential collection event")
        data = judge._json(event).encode()
        if len(data) > MAX_EVENT_BYTES:
            raise ValueError("collection event too large")
        ref = self.path + f"{index:05d}.json"
        self.objects.put(ref, data)
        if self.objects.get_bounded(ref, len(data)) != data:
            raise ValueError("stored collection event failed readback")
        self.hashes.append("sha256:" + hashlib.sha256(data).hexdigest())

    def read(self, expected=None):
        """Stream verified event bytes; a hard stop may have no terminal index."""
        if expected is not None and (
            not isinstance(expected, list) or len(expected) > MAX_EVENTS
        ):
            raise ValueError("invalid collection event index")
        def read_event(index):
            return self.objects.get_optional_bounded(self.path + f"{index:05d}.json", MAX_EVENT_BYTES)

        # The committed index fixes the exact range. An unsealed failure must
        # still stop at its first missing event without probing past the boundary.
        reads = (map(read_event, range(MAX_EVENTS)) if expected is None
                 else ordered_reads(self.objects, read_event, range(len(expected))))
        for i, raw in enumerate(reads):
            if raw is None and expected is None:
                break
            if raw is None or json.loads(raw)["index"] != i:
                raise ValueError("run journal is missing or changed")
            digest = "sha256:" + hashlib.sha256(raw).hexdigest()
            if expected is not None and digest != expected[i]:
                raise ValueError("run journal is missing or changed")
            yield raw, digest

    def finish(self, status):
        """Anchor a normal return or trapped exception; a process kill leaves only its prefix."""
        data = judge._json({"status": status, "events": self.hashes}).encode()
        ref = self.path + "index.json"
        self.objects.put(ref, data)
        if self.objects.get_bounded(ref, len(data)) != data:
            raise ValueError("collection journal index failed readback")

    def comparison_index(
        self, *, complete, model=None, manifest_events=None, generator=None, verify_terminal=False, checkpoint=None
    ):
        """Read the original private journal before signing its manifest or failed prefix."""
        raw = self.objects.get_optional_bounded(self.path + "index.json", 512 * 1024)
        index = json.loads(raw) if raw is not None else None
        if index is not None and (
            set(index) != {"events", "status"}
            or index["status"] not in {"completed", "interrupted"}
            or not isinstance(index["events"], list)
        ):
            raise ValueError("invalid comparison journal index")
        if complete and (
            index is None
            or index["status"] != "completed"
            or manifest_events != index["events"]
        ):
            raise ValueError(
                "comparison manifest differs from its complete event index"
            )
        expected = None if index is None else index["events"]
        hashes = self.transcript_hashes(
            expected, model=model, generator=generator if complete else None,
            verify_terminal=verify_terminal, checkpoint=checkpoint,
        )
        return {
            "status": index["status"] if index is not None else "unsealed",
            "events": hashes,
        }

    def transcript_hashes(self, expected, *, model, generator=None, verify_terminal=False, checkpoint=None):
        """Check private events against the original assistant-visible transcript."""
        first = last = None
        hashes = []
        transcript = []
        restored = False
        for data, digest in self.read(expected):
            event = json.loads(data)
            if not hashes:
                first = event
            if generator is not None:
                kind = event["kind"]
                if kind == "start":
                    if checkpoint is not None and any(event[key] != checkpoint[key] for key in ("messages","tools")):
                        raise ValueError("continuation start differs from the verified student transcript")
                    transcript.extend(event["messages"])
                elif kind == "before" and checkpoint is not None and not restored:
                    if any(event[key] != checkpoint[key] for key in ("files","state","log")):
                        raise ValueError("continuation world differs from the verified student checkpoint")
                    restored = True
                elif kind == "reply":
                    reply = event["message"]
                    msg = {"role": reply["role"], "content": reply.get("content") or ""}
                    msg.update(
                        {
                            k: reply[k]
                            for k in ("tool_calls", "reasoning", "reasoning_content")
                            if reply.get(k)
                        }
                    )
                    transcript.append(msg)
                elif kind == "tool":
                    transcript.append(
                        {
                            "role": "tool",
                            "tool_call_id": event["call_id"],
                            "content": event["output"][:20000],
                        }
                    )
            last = event["kind"]
            hashes.append(digest)
        if hashes and (first["kind"] != "start" or first["model"] != model):
            raise ValueError("comparison generator identity differs from its journal")
        if generator is not None and (
            not hashes
            or last != "finish"
            or generator is None
            or transcript != generator["messages"]
            or first["tools"] != generator["tools"]
        ):
            raise ValueError(
                "complete comparison journal differs from generator evidence"
            )
        if verify_terminal:
            evidence = generator["evidence"]
            # The original finish is stored before scoring. Bind the attested
            # terminal state and the pinned code check embedded in that journal.
            if (last != "finish" or (checkpoint is not None and not restored)
                    or event["finish"] != evidence["finish"] or event["code_checks"] != evidence["grade"]
                    or any(event[k] != evidence["out"][k] for k in ("log","state","answer"))
                    or event["files"] != {**evidence["initial_files"], **evidence["out"]["files"]}):
                raise ValueError("terminal evidence differs from the original completed journal")
        return hashes


def interrupted_usage(adapter):
    """Read the bill while the lease is open. An unavailable bill is never a zero charge."""
    if adapter is None:
        return None
    try:
        return adapter.usage()
    except Exception:
        return None  # Preserve the original failure and any captured exchanges.


class CampaignExchanges:
    """Keep signatures on interrupted turns without exposing them to grading or replay."""

    def __init__(self):
        self.turns = []
        self._receipts = {}

    def record(self, journal, req, req_hash, resp_hash, status, cost, generation, wire, response, *, vault_receipt=None):
        """Checkpoint a bound evaluation reply before receipt I/O, grading or another turn."""
        if (req != f"eval-{len(self.turns)}" or status != 200
                or (cost is not None and (type(cost) is not int or cost < 0))
                or not isinstance(generation, str) or not generation or hashlib.sha256(wire).hexdigest() != req_hash
                or hashlib.sha256(response).hexdigest() != resp_hash):
            raise ValueError("invalid original campaign exchange")
        if cost is None:
            from lab_arena.collection_checkpoint import require_private_evidence

            # Unpriced turns are never replay inputs. Preserve the private
            # evidence checks on the existing unpriced wire format.
            require_private_evidence({"operation_id": "openrouter.chat", "effective_parameters": json.loads(wire)})
            require_private_evidence(json.loads(response))
        journal.save(f"wire-{req}", {
            "run_id": journal.run_id, "request_id": req, "request_sha256": req_hash,
            "response_sha256": resp_hash, "http_status": status, "miner_cost_microusd": cost,
            "provider_generation_id": generation, "request_utf8": wire.decode(), "body_utf8": response.decode(),
            "vault_receipt": vault_receipt,
        })
        if cost is not None:
            self.append(req, req_hash, resp_hash, cost, generation, response, vault_receipt)

    def evaluation_interruption(self, journal, adapter, slot, grade):
        """Keep verified objects with failed pointers separate from replayable exchanges."""
        usage = interrupted_usage(adapter)
        recovery = journal.recovery_fields() if journal else {}
        if self.turns or usage or recovery:
            return dict(slot=slot, grade=grade, exchanges=self.interrupted(), usage=usage, **recovery)
        return None

    def append(self, request_id, req_hash, resp_hash, cost, generation, response, vault_receipt):
        self.turns.append({
            "id": request_id, "request_sha256": req_hash, "response_sha256": resp_hash,
            "cost_microusd": cost, "generation_id": generation, "response": response.decode(),
        })
        if vault_receipt is not None:
            self._receipts[request_id] = vault_receipt

    def interrupted(self):
        return [
            dict(turn, vault_receipt=self._receipts[turn["id"]]) if turn["id"] in self._receipts else turn
            for turn in self.turns
        ]


class DecisionExchange:
    """Private evidence for one frozen evaluation request. The ledger still controls settlement."""

    def __init__(self, objects, job, request_id, request_sha256):
        self.journal = WorkflowJournal(objects, job["batch_id"], job["job_id"])
        self.request_id = request_id
        self.request_sha256 = request_sha256
        self.cap = job["budget_microusd"]
        self.saved = None
        self.write_ns = 0

    def record(self, request_id, req_hash, resp_hash, status, charge, generation_id, wire, response, *, vault_receipt=None):
        if (
            request_id != self.request_id or req_hash != self.request_sha256
            or req_hash != hashlib.sha256(wire).hexdigest()
            or resp_hash != hashlib.sha256(response).hexdigest()
            or status != 200 or not generation_id or self.saved is not None
            or type(charge) is not int or not 0 < charge <= self.cap
        ):
            raise ValueError("unverified original decision exchange")
        saved = dict(request_sha256=req_hash, response_sha256=resp_hash, cost_microusd=charge,
                     generation_id=generation_id, response=response.decode("utf-8"))
        start = monotonic_ns()
        self.journal.save("decision-exchange", dict(
            saved, run_id=self.journal.run_id, request_id=request_id,
            request_utf8=wire.decode("utf-8"), http_status=status, vault_receipt=vault_receipt,
        ))
        self.write_ns = monotonic_ns() - start
        self.saved = saved

    def elapsed_ms(self, start):
        # Keep private storage latency out of the evaluation benchmark.
        return (monotonic_ns() - start - self.write_ns) // 1_000_000

    @staticmethod
    def settled_cost(usage):
        """Only one fully settled provider call proves the cost of a single-turn attempt."""
        if not isinstance(usage, dict):
            return None
        cost = usage.get("settled_microusd")
        if (type(cost) is int and cost >= 0 and usage.get("inflight_calls") == 0
                and usage.get("reserved_or_uncertain_microusd") == 0
                and usage.get("providers") == {"openrouter": {"used": 1, "inflight": 0}}):
            return cost
        return None

    def settled(self, result, usage):
        if (
            self.saved is None or json.loads(self.saved["response"]) != result
            or self.settled_cost(usage) != self.saved["cost_microusd"]
        ):
            raise ValueError("decision exchange differs from original settled calls")
        return self.saved
