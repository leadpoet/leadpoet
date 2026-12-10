"""The lead-order key vault: the only place a miner's provider key is opened.

It runs on Phala Cloud in an Intel TDX VM. Its two private keys come from
dstack's KMS, which releases them only to builds approved on chain, so
Leadpoet cannot read a miner's key, even with full access to its own servers.

Endpoints:

* ``GET  /v1/identity``  public keys, their KMS signature chains, build ids,
                         and this boot's TLS key, signed by the receipts key.
* ``POST /v1/check``     open a newly registered key and validate it.
* ``POST /v1/call``      open a key, attach it, forward the request, and
                         return the response with a signed receipt.

The vault holds keys and proves their use; the gateway decides which models
and tools to pay for. So the vault's rules are about request shapes, not
names, and a new model or Deepline tool needs no vault change. Each tool's
host, key placement, routes and free check are one entry in ``tools.py``:

* OpenRouter: chat completions, Decisions, the generation cost read-back, and
  the read of whether the miner's workspace stored that generation.
* Deepline: ``POST /api/v2/integrations/<tool>/execute``, any tool.
* Tool market tools: their data endpoints only, never account, billing or
  key management, nor a queued task that bills later.
* The key only where its tool expects it, no redirects, bounded sizes, only
  the broker may call ``check`` and ``call``.

Every forwarded call gets a receipt with a per-key sequence number, so a call
the gateway hides shows up as a gap. No database, files or request logs.

The vault ends TLS itself, with a key made at boot and held only in memory.
Phala's gateway passes the TLS stream through unread, and clients trust the
certificate only because the identity's receipts key signed it.
"""

from __future__ import annotations

import base64
from contextlib import contextmanager
import datetime
import hashlib
import hmac
import http.client
import json
import math
import os
import re
import signal
import socket
import ssl
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Dict, List, Mapping, Optional, Tuple
from urllib.parse import quote, unquote_to_bytes, urlsplit

from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from . import endpoint_registry as registry
from . import envelope as env
from . import privacy
from . import provider_inference
from . import standing_credit
from .tools import HOSTS, TOOLS, Tool
from .envelope import (CALLER_HEADER, CHECK_TIMEOUT_SECONDS, ENCRYPTION_DOMAIN, IDENTITY_SCHEMA,
                       KEY_ALGORITHM, RECEIPT_SCHEMA, RECEIPTS_DOMAIN, TLS_SCHEMA, canonical, spki_sha256)

# Handshake, headers and body together; a per-read timeout alone would let a
# client that sends one byte at a time hold a connection slot forever.
REQUEST_READ_SECONDS = 10.0
REFUSED_BODY_DISCARD = 65536
MAX_REQUEST_HEAD = 32 * 1024  # request line and headers; http.server alone allows about 6.4 MB

_HEADER_NAME = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]{1,64}")
METHODS = ("GET", "POST")
DROPPED_HEADERS = frozenset({
    "connection", "keep-alive", "proxy-authorization", "proxy-authenticate", "proxy-connection",
    "te", "trailer", "transfer-encoding", "upgrade", "host", "content-length", "cookie", "set-cookie",
    # Bodies pass through unchanged and http.client does not decompress, so
    # ask the provider for plain bytes.
    "accept-encoding",
})
# The only request headers sent on. Anything else the gateway adds, such as a
# method or URL override a provider's front might honor, is dropped.
FORWARDED_HEADERS = frozenset({
    "authorization", "accept", "content-type", "user-agent",
    "x-deepline-execute-response-contract", "x-deepline-execute-response-intent", "x-deepline-tool-error-schema",
})
MAX_REQUEST_BODY = 2 * 1024 * 1024  # vault request JSON; carries a <=1 MiB provider body
MAX_PROVIDER_BODY = 1024 * 1024
MAX_RESPONSE_BYTES = 16 * 1024 * 1024
MAX_TIMEOUT_SECONDS = 300.0
MIN_CALLER_TOKEN = 32

OPENROUTER_CURRENT_KEY_URL = "https://openrouter.ai/api/v1/key"
OPENROUTER_KEY_URL = "https://openrouter.ai/api/v1/keys/{key_hash}"
# Only the previously shipped legacy student. New teachers use consent-bound
# provider inference. Their model/provider pins belong to the training registry.
_DIRECT_LICENSE_CHAT_ROUTES = frozenset({("thinkingmachines/inkling-2-mini", "primeintellect/fp4")})

# Evaluation is a generic, non-training namespace.  It deliberately contains
# no model, campaign, or case allowlist; the gateway acknowledgement binds the
# exact model, route and request bytes for each request.
EVALUATION_NAMESPACE = "evaluation"
EVALUATION_PURPOSE = "evaluation_chat_v1"
# The most one evaluation call may be authorized to cost: the whole wire at
# the prompt price ceiling, max_tokens at the completion price ceiling, and the
# request price. One spend limit for every model and output length, instead of
# a token count that a new model or a longer answer would outgrow.
MAX_EVALUATION_CALL_MICROUSD = 25_000_000
# An absolute ceiling on output, above any model's output limit, so a charge
# that max_price does not name (separately priced reasoning, say) stays bounded
# even on a route priced at zero. Longer answers need no release below it.
MAX_EVALUATION_OUTPUT_TOKENS = 1_048_576
MAX_EVALUATION_MESSAGES = 128
MAX_EVALUATION_TURNS = MAX_EVALUATION_MESSAGES // 2
_EVALUATION_SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")
_EVALUATION_REQUIRED_FIELDS = frozenset({"model", "messages", "max_tokens", "usage", "provider", "response_format"})
_INT32_LIMIT = 2**31  # a type bound on counts, not a roster limit
_EVALUATION_REASONING_EFFORTS = frozenset({"none", "minimal", "low", "medium", "high", "xhigh", "max"})
MAX_EVALUATION_STOP_SEQUENCES = 4
MAX_EVALUATION_STOP_CHARS = 256
# Anthropic raises any reasoning budget to 1,024 tokens. Reasoning that is on
# needs a request limit above that floor, so no provider has to raise it.
MIN_EVALUATION_REASONING_OUTPUT_TOKENS = 1025


class VaultError(Exception):
    def __init__(self, code: str, status: int = 400) -> None:
        super().__init__(code)
        self.code = code
        self.status = status
        self.timings_ms = None


@contextmanager
def _measure_phase(private, phase):
    if private is None or "timings_ms" not in private:
        yield
        return
    started = time.monotonic_ns()
    try:
        yield
    finally:
        private["timings_ms"][phase] = (time.monotonic_ns() - started) // 1_000_000


def _evaluation_canonical(value) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def _evaluation_sha256(value: bytes) -> str:
    return "sha256:" + hashlib.sha256(value).hexdigest()


def _evaluation_text_sha256(value: str) -> str:
    return _evaluation_sha256(value.encode("utf-8"))


def _evaluation_visible_assistant(body: bytes):
    """Return the only visible assistant message from a paid chat response."""

    try:
        document = json.loads(body)
        choices = document.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            return None
        if choices[0].get("finish_reason", "stop") != "stop":
            return None
        message = choices[0].get("message")
        if (
            not isinstance(message, dict)
            or message.get("role") != "assistant"
            or not isinstance(message.get("content"), str)
        ):
            return None
        return {"role": "assistant", "content": message["content"]}
    except (ValueError, TypeError, UnicodeError, RecursionError):
        return None


def _evaluation_response_binding(messages, body: bytes):
    """Hash the exact transcript that the next native turn must submit."""

    assistant = _evaluation_visible_assistant(body)
    if assistant is None:
        return None
    try:
        transcript = list(messages) + [assistant]
        return {
            "transcript_prefix_sha256": _evaluation_sha256(_evaluation_canonical(transcript)),
            "assistant_content_sha256": _evaluation_text_sha256(assistant["content"]),
        }
    except (TypeError, ValueError, UnicodeError, RecursionError, OverflowError):
        return None


def _evaluation_number(value, low, high) -> bool:
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and low <= value <= high)


def _evaluation_reasoning(value, max_tokens: int) -> bool:
    """Reasoning settings that keep reasoning inside the request's own output limit."""

    if not isinstance(value, dict) or not value or set(value) - {"enabled", "effort", "max_tokens", "exclude"}:
        return False
    if any(key in value and type(value[key]) is not bool for key in ("enabled", "exclude")):
        return False
    if "effort" in value and (not isinstance(value["effort"], str)
                              or value["effort"] not in _EVALUATION_REASONING_EFFORTS):
        return False
    if "max_tokens" in value and ("effort" in value or type(value["max_tokens"]) is not int
                                  or not 0 <= value["max_tokens"] < max_tokens):
        return False
    if value.get("enabled") is False:
        # Off means off: no budget or effort rides along with it.
        return not {"effort", "max_tokens"} & set(value)
    return value.get("effort") == "none" or max_tokens >= MIN_EVALUATION_REASONING_OUTPUT_TOKENS


def _evaluation_object(pairs):
    document = dict(pairs)
    if len(document) != len(pairs):
        # The vault checks one value of a repeated member; a provider might read another.
        raise ValueError
    return document


def _evaluation_range(low, high):
    return lambda value, max_tokens: _evaluation_number(value, low, high)


def _evaluation_stop(value, max_tokens) -> bool:
    stops = [value] if isinstance(value, str) else value
    return (isinstance(stops, list) and 1 <= len(stops) <= MAX_EVALUATION_STOP_SEQUENCES
            and all(isinstance(stop, str) and 1 <= len(stop) <= MAX_EVALUATION_STOP_CHARS for stop in stops))


# Optional chat fields a roster may add without a vault release, each with its
# check. They change how the model writes, not what a call may bill: the call
# stays inside MAX_EVALUATION_CALL_MICROUSD, MAX_EVALUATION_OUTPUT_TOKENS and
# the gateway's reservation for it. OpenRouter bills reasoning as output
# inside max_tokens on most providers and derives each effort level from
# max_tokens; a roster that turns reasoning on for a route whose provider bills
# it separately takes that risk with its route choice. Every other field is
# refused, including fields OpenRouter adds later: new fields have brought paid
# work (plugins, web search, fallback models, service tiers, predicted outputs,
# a second token limit) that max_tokens and max_price do not bound.
_EVALUATION_OPTIONS = {
    "temperature": _evaluation_range(0.0, 2.0),
    "top_p": _evaluation_range(0.0, 1.0),
    "top_k": lambda value, max_tokens: type(value) is int and 0 <= value < _INT32_LIMIT,
    "frequency_penalty": _evaluation_range(-2.0, 2.0),
    "presence_penalty": _evaluation_range(-2.0, 2.0),
    "repetition_penalty": _evaluation_range(0.0, 2.0),
    "min_p": _evaluation_range(0.0, 1.0),
    "top_a": _evaluation_range(0.0, 1.0),
    "seed": lambda value, max_tokens: type(value) is int and -(2**63) <= value < 2**63,
    "stop": _evaluation_stop,
    "reasoning": _evaluation_reasoning,
}
EVALUATION_OPTIONAL_FIELDS = frozenset(_EVALUATION_OPTIONS)
# What check_evaluation_body raises for a body it refuses.
EVALUATION_BODY_ERRORS = (ValueError, TypeError, KeyError, OverflowError, RecursionError)


def _evaluation_prices(prices) -> bool:
    return (isinstance(prices, dict) and set(prices) == {"prompt", "completion", "request"}
            and all(not isinstance(value, bool) and isinstance(value, (int, float))
                    and math.isfinite(value) and value >= 0 for value in prices.values()))


def _evaluation_response_format(value) -> bool:
    # Required here; provider_inference also admits no response_format at all.
    return value is not None and provider_inference.strict_response_format(value)


def check_evaluation_body(parsed, wire_bytes: int) -> None:
    """Raise one of EVALUATION_BODY_ERRORS unless the vault forwards this body.

    ``wire_bytes`` is the length of the exact wire. Pure, so the gateway runs
    the same check on a roster's requests before it freezes them. The caller
    checks the request number against the scope.
    """

    if (
        not isinstance(parsed, dict)
        or set(parsed) - _EVALUATION_REQUIRED_FIELDS - EVALUATION_OPTIONAL_FIELDS
        or not isinstance(parsed.get("model"), str)
        or not 1 <= len(parsed["model"]) <= 256
        or not isinstance(parsed.get("messages"), list)
        or len(parsed["messages"]) < 2
        or len(parsed["messages"]) > MAX_EVALUATION_MESSAGES
        or any(not isinstance(message, dict)
               or set(message) - {"role", "content"}
               or message.get("role") not in {"system", "user", "assistant"}
               or not isinstance(message.get("content"), str)
               for message in parsed["messages"])
        or parsed["messages"][0].get("role") != "system"
        or parsed["messages"][1].get("role") != "user"
        or (len(parsed["messages"]) - 2) % 2
        or any(parsed["messages"][index].get("role")
               != ("assistant" if index % 2 == 0 else "user")
               for index in range(2, len(parsed["messages"])))
        or parsed.get("usage") != {"include": True}
        or type(parsed.get("max_tokens")) is not int
        or not 1 <= parsed["max_tokens"] <= MAX_EVALUATION_OUTPUT_TOKENS
        or not _evaluation_response_format(parsed.get("response_format"))
        or any(not _EVALUATION_OPTIONS[name](parsed[name], parsed["max_tokens"])
               for name in set(parsed) - _EVALUATION_REQUIRED_FIELDS)
    ):
        raise ValueError
    policy = parsed.get("provider")
    if (
        not isinstance(policy, dict)
        or set(policy) - {"only", "zdr", "allow_fallbacks", "data_collection",
                          "max_price", "require_parameters"}
        or not isinstance(policy.get("only"), list)
        or len(policy["only"]) != 1
        or not isinstance(policy["only"][0], str)
        or policy.get("zdr") is not True
        or policy.get("allow_fallbacks") is not False
        or policy.get("data_collection") != "deny"
        or policy.get("require_parameters") is not True
        or not _evaluation_prices(policy.get("max_price"))
        or type(wire_bytes) is not int or wire_bytes < 1
        or provider_inference.call_liability_microusd(policy["max_price"], wire_bytes, parsed["max_tokens"])
        > MAX_EVALUATION_CALL_MICROUSD
    ):
        raise ValueError


def _evaluation_request_binding(messages, turn: int):
    """Validate and hash the prior native transcript in a follow-up wire."""

    if turn == 0:
        return {}
    if turn < 1 or turn >= MAX_EVALUATION_TURNS or len(messages) != 2 + turn * 2:
        raise ValueError
    return {
        "previous_transcript_prefix_sha256": _evaluation_sha256(
            _evaluation_canonical(messages[:-1])
        ),
        "previous_assistant_content_sha256": _evaluation_text_sha256(messages[-2]["content"]),
    }


class UpstreamError(Exception):
    """The provider could not be reached or did not answer in full."""

    def __init__(self, message: str, observed_status: Optional[int] = None,
                 observed_headers: Optional[List[Tuple[str, str]]] = None) -> None:
        super().__init__(message)
        self.observed_status = observed_status
        # Headers that arrived before the failure; they carry the provider's
        # request id, which the broker needs to read the cost back.
        self.observed_headers = observed_headers or []


@dataclass(frozen=True)
class UpstreamResponse:
    status: int
    headers: List[Tuple[str, str]]
    body: bytes


Upstream = Callable[[str, str, str, Mapping[str, str], bytes, float, int], UpstreamResponse]


# Provider request ids, kept on a withheld answer so its cost can be read back.
REQUEST_ID_HEADERS = frozenset({"x-generation-id", "x-deepline-request-id", "x-vercel-id"})


def _record_standing_generation(receipt, headers, data=None):
    if "standing_job" not in receipt or receipt["method"] != "POST":
        return
    deepline = receipt.get("provider") == "deepline"
    field = "x-deepline-request-id" if deepline else "x-generation-id"
    identities = [value for name, value in headers if name == field]
    if data is not None:
        try:
            document = json.loads(data)
        except (ValueError,UnicodeError,RecursionError):
            document = None
        if isinstance(document, dict):
            keys = ("job_id", "request_id", "requestId") if deepline else ("id",)
            identities.extend(document[key] for key in keys if key in document)
    if (identities and all(isinstance(i,str) and i==identities[0] for i in identities)
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,199}",identities[0])):
        receipt["deepline_request_id" if deepline else "generation_id"] = identities[0]


def _kept_headers(headers) -> List[List[str]]:
    return [[name.lower(), value] for name, value in headers if name.lower() not in DROPPED_HEADERS]


def echoes(secret: str, data: bytes) -> bool:
    """The key appears in ``data`` literally, URL-encoded, or JSON-escaped,
    in one JSON body or in any ``data:`` line of a streamed one."""

    # The key and its URL-encoded form, each as is and decoded once: decoding
    # alone misses an encoded key after a stray "%" or one encoded twice.
    spellings = (secret.encode("utf-8"), quote(secret, safe="").encode("ascii"))

    def holds(text: bytes) -> bool:
        decoded = unquote_to_bytes(text) if b"%" in text else text
        return any(form in text or form in decoded for form in spellings)

    if holds(data):
        return True
    if b"\\" not in data:  # without an escape, JSON decoding changes nothing
        return False
    for document in [data] + [line[5:] for line in data.splitlines() if line.startswith(b"data:")]:
        try:
            # Pairs, not a dict: a duplicate member is still seen.
            pending = [json.loads(document, object_pairs_hook=list)]
        except (UnicodeDecodeError, ValueError):
            continue
        except RecursionError:
            return True  # cannot be inspected, so it is withheld
        while pending:
            value = pending.pop()
            if isinstance(value, str):
                text = value.encode("utf-8", errors="surrogatepass")
                if holds(text):
                    return True
            elif isinstance(value, (list, tuple)):
                pending.extend(value)
    return False


def header_echoes(secret: str, headers) -> bool:
    return any(echoes(secret, ("%s: %s" % (name, value)).encode("utf-8", errors="surrogatepass"))
               for name, value in headers)


def https_upstream(method: str, host: str, target: str, headers: Mapping[str, str], body: bytes,
                   timeout: float, max_bytes: int, *, port: int = 443,
                   context: Optional[ssl.SSLContext] = None) -> UpstreamResponse:
    """One HTTPS/1.1 request, certificate checked, no redirects, done within ``timeout`` in total.

    ``port`` and ``context`` exist for the loopback test; the vault always
    uses 443 and the system's trust store.
    """

    deadline = time.monotonic() + timeout
    connection = http.client.HTTPSConnection(host, port, timeout=timeout,
                                             context=context or ssl.create_default_context())
    if host not in HOSTS and port == 443 and context is None:
        connection._create_connection = registry.public_connection
    status: Optional[int] = None
    seen: List[Tuple[str, str]] = []

    def time_left() -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise UpstreamError("upstream_timeout", status, seen)
        return remaining

    try:
        connection.request(method, target, body=body if method == "POST" else None, headers=dict(headers))
        # Our own handle: getresponse() drops the connection's socket when
        # the answer says it will close the connection.
        sock = connection.sock
        sock.settimeout(time_left())
        response = connection.getresponse()
        status, seen = response.status, list(response.getheaders())
        chunks: List[bytes] = []
        size = 0
        # The response closes the socket once the body is in.
        while not response.isclosed():
            # Each read gets only the time left, so a provider that trickles
            # its answer cannot outlast the caller's timeout.
            sock.settimeout(time_left())
            chunk = response.read1(65536)
            if not chunk:
                break
            size += len(chunk)
            if size > max_bytes:
                raise UpstreamError("response_too_large", status, seen)
            chunks.append(chunk)
        # read1() reports EOF without raising when Content-Length is unmet.
        if response.length not in (None, 0):
            raise UpstreamError("upstream_incomplete", status, seen)
        return UpstreamResponse(status, seen, b"".join(chunks))
    except UpstreamError:
        raise
    except TimeoutError:
        raise UpstreamError("upstream_timeout", status, seen) from None
    except (OSError, http.client.HTTPException, ssl.SSLError):
        raise UpstreamError("upstream_unavailable", status, seen) from None
    finally:
        connection.close()


class Vault:
    """Request handling, independent of HTTP and of dstack so it can be tested."""

    def __init__(self, *, encryption_key: ec.EllipticCurvePrivateKey, receipts_key: ec.EllipticCurvePrivateKey,
                 identity: Mapping, caller_token: str, tls_spki_sha256: str, upstream: Upstream = https_upstream,
                 clock: Callable[[], float] = time.time, attest: Optional[Callable[[str], Mapping]] = None,
                 registry_signers=(), registry_database=None) -> None:
        if not isinstance(caller_token, str) or len(caller_token) < MIN_CALLER_TOKEN:
            raise ValueError("caller token too short")
        self._encryption_key = encryption_key
        self._receipts_key = receipts_key
        self._caller_token = caller_token.encode("utf-8")
        self._upstream = upstream
        self._clock = clock
        self.boot_id = str(uuid.uuid4())
        self.receipts_public_key = env.compressed(receipts_key.public_key()).hex()
        self._identity = dict(identity, schema=IDENTITY_SCHEMA, training_chat=provider_inference.TRAINING_CHAT,
                              boot_id=self.boot_id, booted_at=int(clock()))
        self._registry_signers = tuple(registry_signers)
        self._registry_database = registry_database
        if registry_database and len(self._registry_signers) == 2:
            self._identity["tool_registry_v1"] = list(self._registry_signers)
        # Binds this boot's TLS key to the KMS-issued receipts key.
        self._identity["tls"] = self._signed({"schema": TLS_SCHEMA, "boot_id": self.boot_id,
                                              "spki_sha256": tls_spki_sha256})
        # Produce the hardware report once, before this boot begins serving.
        self._attestation = attest(env.boot_report_data(self._identity)) if attest else None
        self._lock = threading.Lock()
        self._calls: Dict[str, int] = {}

    # -- public, unauthenticated ------------------------------------------------

    def identity(self) -> Mapping:
        return self._identity

    def attestation(self) -> Mapping:
        if self._attestation is None:
            raise VaultError("attestation_unavailable", 503)
        return self._attestation

    # -- Leadpoet's broker only ---------------------------------------------------

    def authorize(self, token: Optional[str]) -> None:
        if not token or not hmac.compare_digest(token.encode("utf-8"), self._caller_token):
            raise VaultError("caller_unauthorized", 401)

    def _registry_fields(self, document):
        try:
            scope = registry.verify(document, now=self._clock())
            if not self._registry_database or tuple(scope["signers"]) != self._registry_signers:
                raise VaultError("registry_signers_untrusted", 403)
            policy = document["policy"]
            digest = hashlib.sha256(registry.signing_bytes(policy)).hexdigest()
            return {"registry_sha256": digest, "registry_version": policy["version"]}
        except ValueError:
            raise VaultError("registry_invalid", 403) from None

    def install_registry(self, document):
        """Confirm the gateway has published this update, including revocation."""
        return self._active_registry(document, self._registry_fields(document), install=True)

    def _active_registry(self, document, fields, *, install=False):
        # A restored vault disk must not resurrect an old signed grant. Ask the
        # fixed gateway on every use, before opening any credential.
        claim = {"scope": registry.purpose(document["policy"]["scope"]),
                 "digest": fields["registry_sha256"], "nonce": os.urandom(32).hex(), "install": install}
        try:
            reply = self._upstream(
                "POST", "gateway.subnet71.com", "/arena/v1/collection/vault/registry",
                {"x-sn71-registry": env.registry_mac(self._caller_token, claim),
                 "content-type": "application/json"},
                canonical(claim), env.STANDING_CONSUME_TIMEOUT_SECONDS, 1024,
            )
            if reply.status != 200 or json.loads(reply.body) != claim:
                raise ValueError
            registry.advance(self._registry_database, claim["scope"], fields["registry_version"], claim["digest"])
        except (UpstreamError, ValueError, TypeError, RecursionError):
            raise VaultError("registry_inactive", 403) from None
        return fields

    def check(self, request: Mapping) -> Mapping:
        """Validate a newly sealed key with its provider, as registration did."""

        if isinstance(request, Mapping) and "registry" in request:
            if set(request) != {"provider", "envelope", "registry"}:
                raise VaultError("request_invalid")
            provider = request["provider"]
            fields = self._registry_fields(request["registry"])
            scope = request["registry"]["policy"]["scope"]
            if provider != scope["provider"]:
                raise VaultError("registry_provider_mismatch", 403)
            self._active_registry(request["registry"], fields)
            runtime, header = self._open(request["envelope"], provider, registry.purpose(scope))
            if not request["registry"]["policy"]["routes"]:
                raise VaultError("registry_revoked", 403)
            if provider not in TOOLS:
                return dict(provider=provider, miner_hotkey=header.miner_hotkey,
                            key_fingerprint=env.fingerprint(provider, runtime), status="unchecked")

        if not isinstance(request, Mapping) or not set(request) <= {
            "provider",
            "envelope",
            "management_envelope",
            "deepline_envelope",
            "standing_consent",
            "standing_paid",
            "registry",
        }:
            raise VaultError("request_invalid")
        provider = request.get("provider")
        if "standing_paid" in request and (
            request["standing_paid"] is not True or "standing_consent" not in request
        ):
            raise VaultError("request_invalid")
        runtime_purpose, management_purpose = "runtime", "management"
        consent = request.get("standing_consent")
        if "deepline_envelope" in request and (
            request["deepline_envelope"] is None
            or not isinstance(consent, dict)
            or not isinstance(consent.get("body"), dict)
            or consent["body"].get("task_scope") != "live_gtm_research"
        ):
            raise VaultError("request_invalid")
        if "standing_consent" in request:
            if (provider not in ("openrouter", "deepline") or not isinstance(consent, dict) or not isinstance(consent.get("body"), dict)
                    or consent.get("scope") != "lab_arena.collection.register.v1"
                    or consent.get("round_id") != "finney:71:locked-collection:live"
                    or consent["body"].get("task_scope") not in ("sales_sandbox", "live_gtm_research")):
                raise VaultError("request_invalid")
            funded = consent["body"].get("funded_provider")
            if "funded_provider" in consent["body"]:
                fields = {"provider", "envelope", "standing_consent", "standing_paid"}
                if provider == "openrouter":
                    fields.add("management_envelope")
                if (consent["body"]["task_scope"] != "live_gtm_research" or funded != provider
                        or request.get("standing_paid") is not True or set(request) != fields):
                    raise VaultError("request_invalid")
            elif provider != "openrouter":
                raise VaultError("request_invalid")
            consent_sha256 = "sha256:" + hashlib.sha256(env.canonical(consent)).hexdigest()
            runtime_purpose = env.standing_purpose(
                "paid" if request.get("standing_paid") else "runtime", consent_sha256
            )
            management_purpose = env.standing_purpose("management", consent_sha256)
        if "registry" not in request:
            runtime, header = self._open(request.get("envelope"), provider, runtime_purpose)
        if consent is not None and header.miner_hotkey != consent.get("hotkey"):
            raise VaultError("envelope_mismatch")
        key_fingerprint = env.fingerprint(provider, runtime)
        result = {"provider": provider, "miner_hotkey": header.miner_hotkey, "key_fingerprint": key_fingerprint}
        try:
            if provider == "openrouter":
                management, management_header = self._open(request.get("management_envelope"), provider, management_purpose)
                if management_header.miner_hotkey != header.miner_hotkey:
                    raise VaultError("envelope_mismatch")
                deepline_runtime = None
                if request.get("deepline_envelope") is not None:
                    deepline_runtime, deepline_header = self._open(
                        request.get("deepline_envelope"), "deepline", env.standing_purpose("paid", consent_sha256)
                    )
                    if deepline_header.miner_hotkey != header.miner_hotkey:
                        raise VaultError("envelope_mismatch")
                if consent is not None:
                    keys = {"openrouter_api_key": runtime, "openrouter_management_key": management}
                    if deepline_runtime is not None:
                        keys["deepline_api_key"] = deepline_runtime
                    if "sha256:" + hashlib.sha256(env.canonical(keys)).hexdigest() != consent["body"].get("credentials_sha256"):
                        raise VaultError("standing_credentials_mismatch")
                checked_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
                current = self._check_openrouter(runtime, management)
                if deepline_runtime is not None:
                    dl_tool = TOOLS["deepline"]
                    self._probe(dl_tool, dl_tool.balance_url, deepline_runtime, "deepline_api_key")
                if request.get("standing_paid"):
                    result["standing_fingerprint"] = "sha256:" + hashlib.sha256(runtime.encode()).hexdigest()
                    result["standing_protocol"] = "native-reservation-v1"
                    result["provider_credit"] = self._standing_credit(
                        runtime, current, checked_at, management=management
                    )
                    if deepline_runtime is not None:
                        result["deepline_fingerprint"] = "sha256:" + hashlib.sha256(
                            deepline_runtime.encode()
                        ).hexdigest()
            else:
                if request.get("management_envelope") is not None:
                    raise VaultError("request_invalid")
                if consent is not None:
                    scoped_keys = {"deepline_api_key": runtime}
                    if "sha256:" + hashlib.sha256(env.canonical(scoped_keys)).hexdigest() != consent["body"].get("credentials_sha256"):
                        raise VaultError("standing_credentials_mismatch")
                    result["standing_fingerprint"] = "sha256:" + hashlib.sha256(runtime.encode()).hexdigest()
                    result["standing_protocol"] = "native-reservation-v1"
                tool = TOOLS[provider]
                if tool.balance_url is None:
                    # No free check: opened and named only. Its calls prove it.
                    return dict(result, status="unchecked")
                checked_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
                account = self._probe(tool, tool.balance_url, runtime, provider + "_api_key")
                if consent is not None:
                    proof = standing_credit.deepline(account, checked_at)
                    if proof is None:
                        raise VaultError("check_unavailable", 503)
                    result["provider_credit"] = proof
                    if consent["body"].get("source_profile") == "public-company-html-v1":
                        # An unavailable optional quote must never invalidate a legitimate
                        # enrollment or block existing supported, funded operations.
                        try:
                            detail = self._probe(tool, "https://code.deepline.com" + standing_credit.FIRECRAWL_TERMS_PATH,
                                                 runtime, "research_price", metadata_only=True)
                            plan = self._probe(tool, "https://code.deepline.com" + standing_credit.BILLING_PLAN_PATH,
                                               runtime, "research_price")
                            prices = standing_credit.authenticated_plain_html_tariff(detail, plan)
                            if prices:
                                result["research_tool_prices"] = prices
                        except (VaultError, _Invalid):
                            pass
                if provider == "findymail" and account.get("has_capacity") is not None:
                    # Usage plans expose remaining capacity as a boolean. Their
                    # numeric credits may be zero even when requests can run.
                    if type(account["has_capacity"]) is not bool:
                        raise VaultError("check_unavailable", 503)
                    if not account["has_capacity"]:
                        raise _Invalid("findymail_api_key_no_credit")
                    return dict(result, status="valid", has_capacity=True)
                balance = _field(account, tool.balance_field)
                if tool.balance_field and balance is None:
                    raise VaultError("check_unavailable", 503)
                if balance is not None:
                    if balance < 0:  # ZeroBounce's answer for a key it does not know
                        raise _Invalid(provider + "_api_key_invalid")
                    if balance <= 0:
                        raise _Invalid(provider + "_api_key_no_credit")
                    result["balance"] = balance
        except _Invalid as invalid:
            return dict(result, status="invalid", reason=invalid.code)
        return dict(result, status="valid")

    def standing_call(self, document: Mapping) -> Mapping:
        if (
            not isinstance(document, dict)
            or set(document) != {"request", "standing"}
            or not isinstance(document["standing"], dict)
        ):
            raise VaultError("request_invalid")
        request = document["request"]
        private = {}
        if privacy.standing_openrouter_operation(request):
            private["timings_ms"] = {}
        try:
            result = self.call(request, standing=document["standing"], private=private)
        except VaultError as exc:
            exc.timings_ms = private.get("timings_ms")
            raise
        return {**result, **private}

    def _authorize_evaluation_chat(self, scope, method, parts, body, sealed, header):
        fields = {"namespace", "purpose", "job", "lease", "request"}
        if (
            method != "POST"
            or header.provider != "openrouter"
            or parts.path != "/api/v1/chat/completions"
            or parts.query
            or set(scope) != fields
            or scope.get("namespace") != EVALUATION_NAMESPACE
            or scope.get("purpose") != EVALUATION_PURPOSE
            or any(not isinstance(scope[key], str) or not 0 < len(scope[key]) <= 160
                   for key in ("job", "lease"))
            or not isinstance(scope.get("request"), str)
            or not re.fullmatch(r"eval-(?:[0-9]|[1-5][0-9]|6[0-3])", scope["request"])
        ):
            raise VaultError("evaluation_request_invalid")
        try:
            parsed = json.loads(body, object_pairs_hook=_evaluation_object)
            check_evaluation_body(parsed, len(body))
            turn = int(scope["request"][5:])
            if turn != (len(parsed["messages"]) - 2) // 2:
                raise ValueError
            policy = parsed["provider"]
            digest = hashlib.sha256(body).hexdigest()
            # The evaluation roster pins UTF-8 JSON, matching the runner's
            # manifest hash. Keep the legacy envelope canonicalization
            # unchanged for every other standing route.
            initial_messages_sha256 = _evaluation_sha256(
                _evaluation_canonical(parsed["messages"][:2])
            )
            response_schema = _evaluation_sha256(
                _evaluation_canonical(parsed["response_format"])
            )
            request_binding = _evaluation_request_binding(parsed["messages"], turn)
            claim = dict(scope, boot=self.boot_id, hotkey=header.miner_hotkey,
                         request_hash=digest, envelope_hash=hashlib.sha256(sealed.encode()).hexdigest(),
                         model=parsed["model"], route=policy["only"][0], wire_bytes=len(body),
                         purpose=EVALUATION_PURPOSE, limits=policy["max_price"],
                         tokens=parsed["max_tokens"], response_schema_sha256=response_schema,
                         initial_messages_sha256=initial_messages_sha256, **request_binding)
            # The gateway reconstructs the complete wire using its pinned simulator.
            # Only model-visible assistant content travels to the fixed gateway.
            claim["assistant_history"] = [message["content"] for message in parsed["messages"][2::2]]
            answer = self._standing_decision(claim)
            expected = {
                "authorized": True, "namespace": EVALUATION_NAMESPACE,
                "purpose": EVALUATION_PURPOSE, "job": scope["job"],
                "lease": scope["lease"], "request": scope["request"],
                "request_hash": digest, "boot": self.boot_id,
                "model": parsed["model"], "route": policy["only"][0],
                "limits": policy["max_price"], "tokens": parsed["max_tokens"],
                "response_schema_sha256": response_schema,
                "initial_messages_sha256": initial_messages_sha256,
            }
            expected.update(request_binding)
            if not isinstance(answer, Mapping) or any(answer.get(key) != value for key, value in expected.items()):
                raise ValueError
            if request_binding:
                return {"observe_credit": answer.get("observe_credit") is True, **request_binding}
            return answer.get("observe_credit") is True
        except (ValueError, TypeError, KeyError, UnicodeError, RecursionError, OverflowError):
            raise VaultError("evaluation_reservation_unavailable", 403) from None

    def _authorize_standing(self, scope, method, parts, body, sealed, header):
        if not isinstance(scope, dict):
            raise VaultError("standing_request_invalid")
        if scope.get("namespace") == EVALUATION_NAMESPACE:
            return self._authorize_evaluation_chat(scope, method, parts, body, sealed, header)
        fields = {"job", "lease", "request"}
        if method == "GET":
            if set(scope) != {"job", "request", "original_receipt"}:
                raise VaultError("standing_readback_invalid")
            try:
                proof = scope["original_receipt"]
                receipt = proof["document"]
                self._receipts_key.public_key().verify(
                    bytes.fromhex(proof["signature"]), canonical(receipt), ec.ECDSA(hashes.SHA256())
                )
                deepline = header.provider == "deepline"
                generation = receipt["deepline_request_id" if deepline else "generation_id"]
                paths = ("/api/v2/billing/usage",) if deepline else ("/api/v1/generation", "/api/v1/generation/content")
                parameter = "request_id=" if deepline else "id="
                if (
                    not isinstance(generation, str)
                    or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._:-]{0,199}", generation)
                    or receipt["provider"] != header.provider
                    or parts.path not in paths or parts.query != parameter + quote(generation, safe="")
                    or receipt["method"] != "POST"
                    or receipt["standing_job"] != scope["job"]
                    or receipt["standing_request"] != scope["request"]
                    or receipt["standing_envelope"] != hashlib.sha256(sealed.encode()).hexdigest()
                ):
                    raise ValueError
            except (InvalidSignature, ValueError, KeyError, TypeError):
                raise VaultError("standing_readback_invalid") from None
            claim = {
                "readback": True,
                "job": scope["job"],
                "request": scope["request"],
                "boot": receipt["boot_id"],
                "request_hash": receipt["request_sha256"],
                "envelope_hash": receipt["standing_envelope"],
            }
            if self._standing_decision(claim).get("authorized") is not True:
                raise VaultError("standing_readback_unavailable", 403)
            return
        from lead_order_vault import icp_fit
        if (
            method != "POST"
            or (header.provider == "openrouter" and parts.path not in (icp_fit.CHAT, "/api/v1/responses", icp_fit.DECISIONS))
            or parts.query
            or set(scope) != fields
            or not all(isinstance(scope[k], str) and 0 < len(scope[k]) <= 160 for k in fields)
        ):
            raise VaultError("standing_request_invalid")
        try:
            parsed = json.loads(body)
            digest = hashlib.sha256(body).hexdigest()
            common = dict(scope, boot=self.boot_id, hotkey=header.miner_hotkey, request_hash=digest,
                          envelope_hash=hashlib.sha256(sealed.encode()).hexdigest())
            if header.provider == "deepline":
                tool = parsed["operation"]
                if (set(parsed) != {"provider", "operation", "payload"} or not isinstance(tool, str)
                        or parts.path != f"/api/v2/integrations/{tool}/execute" or not isinstance(parsed["payload"], dict)):
                    raise ValueError
                params = {"tool": tool, "payload": parsed["payload"]}
                normalized = json.dumps(params, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
                answer = self._standing_decision(dict(common, tool=tool,
                    parameters_hash="sha256:" + hashlib.sha256(normalized.encode()).hexdigest()))
                if answer.get("authorized") is not True or answer.get("request_hash") != digest or answer.get("boot") != self.boot_id:
                    raise ValueError
                return False
            policy = parsed["provider"]
            if parts.path == icp_fit.DECISIONS or scope["request"].startswith("icp-"):
                model = parsed["model"]
                case_id = scope["request"].removeprefix("icp-")
                if scope["request"] != "icp-" + case_id:
                    raise ValueError
                icp_fit.check_wire(model, case_id, parts.path, body)
                answer = self._standing_decision(dict(common, model=model, route=icp_fit.ROUTES[model],
                    limits=policy["max_price"], tokens=icp_fit.TOKENS[model], wire_bytes=len(body)))
                if answer.get("authorized") is not True or answer.get("request_hash") != digest or answer.get("boot") != self.boot_id:
                    raise ValueError
                return answer.get("observe_credit") is True
            tools = parsed.get("tools", [])
            responses = parts.path == "/api/v1/responses"
            common_fields = {"model", "tools", "reasoning", "provider", "tool_choice", "parallel_tool_calls"}
            if responses:
                allowed = common_fields | {"max_output_tokens", "input", "instructions", "text", "include",
                                           "prompt_cache_key", "max_tool_calls", "store", "stream"}
                if (parsed.get("store") is not False or parsed.get("stream") is not False
                        or not isinstance(parsed.get("input"), (list, str)) or not parsed["input"]
                        or not isinstance(tools, list) or any(not isinstance(t, dict)
                            or t.get("type") != "function" or not isinstance(t.get("name"), str) for t in tools)):
                    raise ValueError
            else:
                allowed = common_fields | {"messages", "max_tokens", "usage", "response_format"}
                if (parsed.get("usage") != {"include": True} or not isinstance(tools, list)
                        or any(not isinstance(t,dict) or set(t) != {"type","function"} or t.get("type") != "function" for t in tools)
                        or not isinstance(parsed.get("messages"),list) or not parsed["messages"]
                        or any(not isinstance(m,dict) or not isinstance(m.get("content"),str)
                               or m.get("role") not in ("system","user","assistant","tool") for m in parsed["messages"])):
                    raise ValueError
            only = policy["only"] if isinstance(policy, dict) and "only" in policy else None
            direct_license = (
                not responses
                and isinstance(only, list)
                and len(only) == 1
                and isinstance(only[0], str)
                and (parsed.get("model"), only[0]) in _DIRECT_LICENSE_CHAT_ROUTES
            )
            if (
                set(parsed) - allowed
                or not isinstance(policy, dict)
                or set(policy)
                - {
                    "only",
                    "zdr",
                    "allow_fallbacks",
                    "data_collection",
                    "enforce_distillable_text",
                    "max_price",
                    "require_parameters",
                }
                or policy.get("zdr") is not True
                or policy.get("allow_fallbacks") is not False
                or (
                    policy.get("enforce_distillable_text") is not True
                    if not direct_license
                    else policy.get("enforce_distillable_text", True) is not True
                )
                or policy.get("data_collection") != "deny"
                or not isinstance(policy["only"], list)
                or len(policy["only"]) != 1
                or not isinstance(policy["only"][0], str)
            ):
                raise ValueError
            choice = parsed.get("tool_choice", "auto")
            if choice not in ("auto", "none", "required") and not (
                isinstance(choice, dict)
                and set(choice) == {"type", "function"}
                and choice.get("type") == "function"
            ):
                raise ValueError
            claim = dict(
                common,
                model=parsed["model"],
                route=policy["only"][0],
                limits=policy["max_price"],
                tokens=parsed["max_output_tokens" if responses else "max_tokens"],
                wire_bytes=len(body),
            )
            if responses:
                claim["research_responses"] = True
            answer = self._standing_decision(claim)
            if (
                answer.get("authorized") is not True
                or answer.get("request_hash") != digest
                or answer.get("boot") != self.boot_id
            ):
                raise ValueError
            return answer.get("observe_credit") is True
        except (UpstreamError, ValueError, TypeError, KeyError, UnicodeError, RecursionError):
            raise VaultError("standing_reservation_unavailable", 403) from None

    def _standing_decision(self, claim):
        # Fixed HTTPS authority in the measured image. The caller cannot redirect the decision.
        try:
            reply = self._upstream(
                "POST",
                "gateway.subnet71.com",
                "/arena/v1/collection/vault/consume",
                {
                    "x-sn71-standing-reservation": env.reservation_mac(self._caller_token, claim),
                    "content-type": "application/json",
                },
                canonical(claim),
                env.STANDING_CONSUME_TIMEOUT_SECONDS,
                4096,
            )
            answer = json.loads(reply.body)
            if reply.status != 200 or not isinstance(answer, dict):
                raise ValueError
            return answer
        except (UpstreamError, ValueError, TypeError, UnicodeError, RecursionError):
            raise VaultError("standing_reservation_unavailable", 403) from None

    def provider_inference_call(self, document: Mapping) -> Mapping:
        """Run one provider-scoped, miner-consented inference request.

        This deliberately has no URL or arbitrary-header input.  The grant
        and sealed envelope bind the provider, model, workflow and exact wire
        hash; the measured policy binds the egress host and path.
        """

        try:
            envelope, consent, grant, body, parsed, timeout, max_bytes = provider_inference.parse_document(document)
            header, _ = env.read_header(envelope)
            policy, claim = provider_inference.validate_grant(
                grant,
                envelope=envelope,
                consent=consent,
                header=header,
                body=body,
                parsed=parsed,
                boot_id=self.boot_id,
                registration=document.get("registration"),
            )
        except (provider_inference.InferenceError, env.EnvelopeError) as error:
            raise VaultError(str(error) or "inference_request_invalid", 403) from None

        try:
            answer = self._standing_decision(claim)
        except VaultError:
            raise VaultError("inference_authorization_unavailable", 403) from None
        observe_credit = False
        if "training" in claim and isinstance(answer, Mapping):
            answer = dict(answer)
            observe_credit = answer.pop("observe_credit", False) is True
        if not isinstance(answer, Mapping) or answer.get("authorized") is not True or answer != {**claim, "authorized": True}:
            raise VaultError("inference_not_authorized", 403)
        request = {
            "method": provider_inference.METHOD,
            "url": "https://" + policy.host + policy.path,
            "headers": {
                "authorization": "Bearer " + envelope,
                "content-type": "application/json",
            },
            "body_b64": document["body_b64"],
            "timeout_seconds": timeout,
            "max_response_bytes": max_bytes,
        }
        # Normal call processing performs key placement, bounded upstream I/O,
        # response scrubbing and signed receipt creation. This flag is private
        # to this measured route and cannot be set through the HTTP document.
        private = {}
        result = self.call(request, private=private, _provider_inference={
            "claim": claim, "envelope": envelope, "policy": policy, "observe_credit": observe_credit,
        })
        return {**result, **private}

    def call(self, request: Mapping, *, standing=None, private=None, _provider_inference=None) -> Mapping:
        """Forward one provider request with the miner's key in place of its envelope."""

        inference_policy = _provider_inference.get("policy") if isinstance(_provider_inference, Mapping) else None
        registered = None
        if isinstance(request, Mapping) and "registry" in request:
            if standing is not None or _provider_inference is not None:
                raise VaultError("registry_scope_invalid", 403)
            request = dict(request)
            registered = request.pop("registry")
            registry_fields = self._registry_fields(registered)
            scope = registered["policy"]["scope"]
        method, parts, headers, body, timeout, max_bytes = _parse_call(
            request, standing=standing is not None, inference_policy=inference_policy,
            registry_host=scope["host"] if registered is not None else None,
        )
        if registered is not None:
            provider = scope["provider"]
            try:
                route_tool = registry.tool_for(registered["policy"], method, parts.path, parts.query)
            except ValueError:
                raise VaultError("path_not_allowed", 403) from None
        else:
            provider = inference_policy.provider if inference_policy is not None else HOSTS[parts.hostname]
        sealed = headers.pop("authorization", "")
        if not sealed.startswith("Bearer " + env.PREFIX):
            raise VaultError("credential_missing")
        credit_due = _provider_inference is not None and _provider_inference.get("observe_credit") is True
        evaluation_binding = None
        try:
            envelope = sealed[len("Bearer ") :]
            if _provider_inference is not None:
                if (
                    not isinstance(_provider_inference, Mapping)
                    or _provider_inference.get("envelope") != envelope
                    or not isinstance(_provider_inference.get("claim"), Mapping)
                    or _provider_inference["claim"].get("provider") != provider
                    or _provider_inference["claim"].get("route") != parts.path
                    or method != provider_inference.METHOD
                ):
                    raise VaultError("inference_scope_mismatch", 403)
                header, _ = env.read_header(envelope)
                if (
                    header.provider != provider
                    or inference_policy is None
                    or not header.purpose.startswith(inference_policy.envelope_kind + ":")
                ):
                    raise VaultError("inference_scope_mismatch", 403)
                secret, header = env.open_envelope(envelope, self._encryption_key)
            elif registered is not None:
                self._active_registry(registered, registry_fields)
                secret, header = self._open(envelope, provider, registry.purpose(scope))
            elif standing is None:
                secret, header = self._open(envelope, provider, "runtime")
            else:
                header, _ = env.read_header(envelope)
                if (
                    provider not in ("openrouter", "deepline")
                    or not header.purpose.startswith("standing-paid:")
                    or header.provider != provider
                ):
                    raise VaultError("standing_scope_mismatch")
                with _measure_phase(private, "authorization"):
                    authorization = self._authorize_standing(standing, method, parts, body, envelope, header)
                if isinstance(authorization, Mapping):
                    evaluation_binding = authorization
                    credit_due = authorization.get("observe_credit") is True
                elif standing.get("namespace") == EVALUATION_NAMESPACE:
                    evaluation_binding = {"observe_credit": authorization is True}
                    credit_due = authorization is True
                else:
                    credit_due = authorization
                secret, header = self._open(envelope, provider, header.purpose)
        except env.EnvelopeError:
            raise VaultError(
                "inference_scope_mismatch" if _provider_inference is not None else "standing_scope_mismatch",
                403 if _provider_inference is not None else 400,
            ) from None
        except VaultError as error:
            if registered is not None or _provider_inference is not None or standing is not None or error.code in ("request_invalid", "provider_mismatch"):
                raise
            # The key cannot be used. Answer like the provider would, so the
            # broker retires this key and moves on; nothing was sent or billed.
            return _refusal(401, "vault_key_unusable", None)
        key_fingerprint = env.fingerprint(provider, secret)
        target = parts.path + ("?" + parts.query if parts.query else "")
        claim = _provider_inference["claim"] if _provider_inference is not None else None
        # The receipt hashes the target before the key is placed in it.
        if (standing is not None or _provider_inference is not None) and provider == "openrouter" and method == "POST":
            headers["x-openrouter-metadata"] = "enabled"
        if inference_policy is not None and provider == "decisionmodels":
            outbound = provider_inference.forwarded_headers(inference_policy, secret, claim["region"])
            keyed_target = target
            receipt_headers = {key: value for key, value in outbound.items() if key.lower() != "authorization"}
        else:
            if registered is not None:
                headers = {"accept": "application/json"}
                if method == "POST":
                    headers["content-type"] = "application/json"
                outbound, keyed_target = route_tool.place(secret, headers, target)
            else:
                outbound, keyed_target = TOOLS[provider].place(secret, headers, target)
            receipt_headers = headers
        key_sequence, at = self._count(key_fingerprint)
        # Per key only: a global count would show each miner everyone's volume.
        receipt = {"schema": RECEIPT_SCHEMA, "boot_id": self.boot_id,
                   "key_sequence": key_sequence, "at": at,
                   "key_fingerprint": key_fingerprint, "miner_hotkey": header.miner_hotkey, "provider": provider,
                   "method": method, "host": parts.hostname, "path": parts.path,
                   "target_sha256": hashlib.sha256(target.encode("ascii")).hexdigest(),
                   # The miner's key is not in this hash: the forwarded
                   # headers as sent, with authorization left out.
                   "headers_sha256": hashlib.sha256(canonical(receipt_headers)).hexdigest(),
                   "request_sha256": hashlib.sha256(body).hexdigest()}
        if registered is not None:
            receipt.update(**registry_fields,
                           registry_envelope=hashlib.sha256(envelope.encode()).hexdigest())
        if _provider_inference is not None:
            receipt.update(
                **provider_inference.receipt_fields(claim),
                inference_namespace=provider_inference.NAMESPACE,
                inference_purpose=provider_inference.PURPOSE,
                inference_job=claim["job"],
                inference_request=claim["request"],
                inference_workflow=claim["workflow"],
                inference_model=claim["model"],
                inference_region=claim["region"],
                inference_consent_sha256=claim["consent_sha256"],
                inference_envelope_sha256=claim["envelope_hash"],
            )
        if _provider_inference is not None and provider == "openrouter":
            # The native payer ledger settles from the same verified receipt fields.
            receipt.update(standing_job=claim["job"], standing_request=claim["request"],
                           standing_envelope=hashlib.sha256(envelope.encode()).hexdigest())
        if standing is not None:
            receipt.update(
                standing_job=standing["job"],
                standing_request=standing["request"],
                standing_envelope=hashlib.sha256(envelope.encode()).hexdigest(),
            )
        if standing is not None and provider == "deepline" and method == "POST":
            # Pin the frozen native billing identity for an exact delayed GET.
            operation = json.loads(body)
            receipt["deepline_operation"] = operation["operation"]
            receipt["deepline_provider"] = operation["provider"]
        if credit_due:
            private["standing_credit"] = self._standing_credit(
                secret, None, datetime.datetime.now(datetime.timezone.utc).isoformat()
            )
            receipt["standing_credit_sha256"] = hashlib.sha256(
                canonical(private["standing_credit"])
            ).hexdigest()
        privacy_read = provider == "openrouter" and parts.path == privacy.CONTENT_PATH
        if privacy_read:
            timeout = min(timeout, privacy.CONTENT_TIMEOUT_SECONDS)
            max_bytes = min(max_bytes, privacy.CONTENT_MAX_BYTES)
        try:
            with _measure_phase(private, "provider"):
                response = self._upstream(method, parts.hostname, keyed_target, outbound, body, timeout, max_bytes)
            # The vault requests identity encoding. Opaque coded bytes cannot
            # undergo the normal key-echo inspection or safely be returned.
            if any(k.lower() == "content-encoding" and v.strip().lower() not in ("", "identity")
                   for k, v in response.headers):
                raise UpstreamError("response_encoding_unsupported", response.status,
                                    [(k, v) for k, v in response.headers if k.lower() in REQUEST_ID_HEADERS])
        except Exception as caught:  # the call is counted, so every failure must get a receipt
            error = caught if isinstance(caught, UpstreamError) else UpstreamError("upstream_unavailable")
            receipt.update(outcome="transport_error", response_status=error.observed_status, response_sha256=None)
            observed = [] if privacy_read else _kept_headers(error.observed_headers)
            if header_echoes(secret, observed):
                observed = []
            _record_standing_generation(receipt,observed)
            return {"transport_error": str(error), "observed_status": error.observed_status,
                    "observed_headers": observed,
                    "receipt": self._signed(receipt)}
        response_headers = _kept_headers(response.headers)
        if echoes(secret, response.body) or header_echoes(secret, response_headers):  # also URL-encoded
            receipt.update(outcome="key_echo_withheld", response_status=response.status, response_sha256=None)
            ids = [[name, value] for name, value in response_headers
                   if not privacy_read and name in REQUEST_ID_HEADERS
                   and not echoes(secret, value.encode("utf-8", errors="surrogatepass"))]
            _record_standing_generation(receipt,ids)
            return _refusal(502, "vault_response_withheld", self._signed(receipt), ids)
        if privacy_read:
            # The vault signs the verdict it delivers. Neither stored content nor
            # arbitrary headers leave the attested boundary on this GET.
            try:
                payload = json.loads(response.body)
            except (ValueError, RecursionError):
                payload = None
            generation_id = standing["original_receipt"]["document"]["generation_id"]
            verdict = privacy.content_verdict(response.status, payload, generation_id=generation_id)
            response = UpstreamResponse(response.status, [], canonical({"content_verdict": verdict}))
            response_headers = [["content-type", "application/json"]]
        _record_standing_generation(receipt,response_headers,response.body)
        receipt.update(outcome="response", response_status=response.status,
                       response_sha256=hashlib.sha256(response.body).hexdigest())
        if evaluation_binding is not None and response.status == 200:
            try:
                request_messages = json.loads(body)["messages"]
                binding = _evaluation_response_binding(request_messages, response.body)
            except (ValueError, TypeError, KeyError, UnicodeError, RecursionError):
                binding = None
            if binding is not None:
                receipt.update(binding)
        return {"status": response.status, "headers": response_headers,
                "body_b64": base64.b64encode(response.body).decode("ascii"), "receipt": self._signed(receipt)}

    # -- internals ----------------------------------------------------------------

    def _open(self, sealed, provider, purpose) -> Tuple[str, env.Header]:
        if (provider not in env.PROVIDERS and not purpose.startswith(registry.PREFIX)) or not isinstance(sealed, str):
            raise VaultError("request_invalid")
        try:
            header, _ = env.read_header(sealed)
            if header.provider != provider:
                raise VaultError("provider_mismatch")
            if header.purpose != purpose:
                raise VaultError("purpose_mismatch")
            return env.open_envelope(sealed, self._encryption_key)
        except env.EnvelopeError as error:
            raise VaultError(str(error)) from None

    def _count(self, key_fingerprint: str) -> Tuple[int, int]:
        """Number a call with this key's next sequence number and the time."""

        with self._lock:
            self._calls[key_fingerprint] = self._calls.get(key_fingerprint, 0) + 1
            return self._calls[key_fingerprint], int(self._clock())

    def _signed(self, document: Mapping) -> Mapping:
        signature = self._receipts_key.sign(canonical(document), ec.ECDSA(hashes.SHA256()))
        return {"document": document, "signature": signature.hex(), "public_key": self.receipts_public_key}

    def _probe(self, tool: Tool, url: str, secret: str, key_name: str, *, metadata_only=False) -> Mapping:
        """GET ``url`` with ``secret``; a refusal is ``<key_name>_invalid`` or ``_no_credit``."""

        parts = urlsplit(url)
        probe_headers = {"accept": "application/json", "user-agent": "leadpoet-lead-order-vault/1"}
        if metadata_only:
            probe_headers["x-deepline-tool-meta-only"] = "1"
        headers, target = tool.place(secret, probe_headers, parts.path + ("?" + parts.query if parts.query else ""))
        try:
            response = self._upstream("GET", parts.hostname, target, headers, b"",
                                      min(3, CHECK_TIMEOUT_SECONDS) if key_name == "research_price" else CHECK_TIMEOUT_SECONDS, 65536)
        except UpstreamError:
            raise VaultError("check_unavailable", 503) from None
        if response.status in tool.invalid_statuses:
            raise _Invalid(key_name + "_invalid")
        if tool == TOOLS["prospeo"] and response.status == 400:
            # Their account probe uses 400 for both an invalid key and internal failures.
            try:
                error = json.loads(response.body)
            except (ValueError, RecursionError):
                error = None
            if isinstance(error, dict) and error.get("error_code") == "INVALID_API_KEY":
                raise _Invalid(key_name + "_invalid")
        if response.status == 402 or (tool == TOOLS["hunter"] and response.status == 429):
            raise _Invalid(key_name + "_no_credit")
        if response.status != 200:
            raise VaultError("check_unavailable", 503)
        try:
            document = json.loads(response.body)
        except ValueError:
            raise VaultError("check_unavailable", 503) from None
        return document if isinstance(document, Mapping) else {}

    def _check_openrouter(self, runtime: str, management: str) -> None:
        openrouter = TOOLS["openrouter"]
        current = self._probe(openrouter, OPENROUTER_CURRENT_KEY_URL, runtime, "openrouter_api_key").get("data")
        if not isinstance(current, Mapping) or current.get("disabled") is True or current.get("is_management_key") is not False:
            raise _Invalid("openrouter_api_key_invalid")
        remaining = current.get("limit_remaining")
        if isinstance(remaining, (int, float)) and not isinstance(remaining, bool) and remaining <= 0:
            raise _Invalid("openrouter_api_key_no_credit")
        runtime_hash = hashlib.sha256(runtime.encode("utf-8")).hexdigest()
        managed = self._probe(openrouter, OPENROUTER_KEY_URL.format(key_hash=runtime_hash), management,
                              "openrouter_management_key").get("data")
        if not isinstance(managed, Mapping) or managed.get("hash") != runtime_hash or managed.get("disabled") is True:
            raise _Invalid("openrouter_management_key_invalid")
        # A workspace that stores or forwards prompts may not fund work.
        try:
            workspace = privacy.workspace_id(current)
            if managed.get("workspace_id") != workspace:
                raise privacy.Unreadable("workspace_id")
            reason = privacy.refusal(
                workspace,
                self._probe(openrouter, privacy.WORKSPACE_URL.format(workspace_id=workspace), management,
                            "openrouter_management_key"),
                self._probe(openrouter, privacy.DESTINATIONS_URL.format(workspace_id=workspace), management,
                            "openrouter_management_key"),
            )
        except (privacy.Unreadable, _Invalid):
            # The key's ownership was verified above. Privacy read errors
            # leave the workspace unverified.
            raise VaultError("check_unavailable", 503) from None
        if reason:
            raise _Invalid(reason)

        return current

    def _standing_credit(self, runtime, info, started, *, management=None):
        tool = TOOLS["openrouter"]

        def get(url, secret):
            return self._probe(tool, url, secret, "standing_credit").get("data")

        try:
            if info is None:
                info = get(OPENROUTER_CURRENT_KEY_URL, runtime)
            owner = standing_credit.owner(info)
            if not owner or info.get("is_management_key") is not False or info.get("disabled") is True:
                return None
            try:
                wallet = get("https://openrouter.ai/api/v1/credits", runtime)
            except (VaultError, _Invalid):
                if (
                    not management
                    or standing_credit.owner(get(OPENROUTER_CURRENT_KEY_URL, management)) != owner
                ):
                    return None
                wallet = get("https://openrouter.ai/api/v1/credits", management)
            return standing_credit.proof(info, wallet, started)
        except (VaultError, _Invalid, KeyError, TypeError, ValueError, AttributeError):
            return None


class _Invalid(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


_NUMBER = re.compile(r"-?[0-9]{1,15}(?:\.[0-9]{1,6})?")


def _field(document, path: Tuple):
    """The number at ``path`` in a probe's answer, or None when it is not there."""

    value = document
    for step in path:
        value = value.get(step) if isinstance(value, Mapping) else None
    if isinstance(value, str) and _NUMBER.fullmatch(value):  # ZeroBounce sends its credits as text
        value = float(value)
    if path and (type(value) is int or (type(value) is float and math.isfinite(value))):
        return value
    return None


def _refusal(status: int, code: str, receipt: Optional[Mapping], headers=()) -> Mapping:
    """An answer the vault gives in the provider's place."""

    return {"status": status, "headers": [["content-type", "application/json"], *headers],
            "body_b64": base64.b64encode(canonical({"error": {"code": code}})).decode("ascii"),
            "receipt": receipt}


def _parse_call(request: Mapping, *, standing=False, inference_policy=None, registry_host=None):
    allowed = {"method", "url", "headers", "body_b64", "timeout_seconds", "max_response_bytes"}
    if not isinstance(request, Mapping) or not set(request) <= allowed or not {"method", "url", "headers"} <= set(request):
        raise VaultError("request_invalid")
    method = request["method"]
    if method not in METHODS:
        raise VaultError("method_not_allowed")
    url = request["url"]
    if not isinstance(url, str) or len(url) > 4096:
        raise VaultError("url_invalid")
    parts = urlsplit(url)
    try:
        port = parts.port
    except ValueError:
        raise VaultError("url_invalid") from None
    expected_host = inference_policy.host if inference_policy is not None else registry_host
    if registry_host is not None and url != "https://" + registry_host + parts.path + ("?" + parts.query if parts.query else ""):
        raise VaultError("host_not_allowed")
    if (parts.scheme != "https"
            or (parts.hostname not in HOSTS if expected_host is None else parts.hostname != expected_host)
            or port not in (None, 443)
            or parts.username is not None or parts.password is not None or parts.fragment
            or parts.netloc.lower() not in (parts.hostname, parts.hostname + ":443")):
        raise VaultError("host_not_allowed")
    provider = inference_policy.provider if inference_policy is not None else HOSTS.get(parts.hostname)
    if inference_policy is not None and (standing or method != "POST" or parts.path != inference_policy.path or parts.query):
        raise VaultError("path_not_allowed")
    if provider == "openrouter" and parts.path == privacy.CONTENT_PATH and not standing:
        raise VaultError("path_not_allowed")
    exact_lookup = (standing and provider == "deepline" and method == "GET"
                    and parts.path == "/api/v2/billing/usage" and re.fullmatch(r"request_id=[A-Za-z0-9._~%:-]{1,600}", parts.query))
    research_model = standing and provider == "openrouter" and method == "POST" and parts.path == "/api/v1/responses" and not parts.query
    if registry_host is None and inference_policy is None and (
        (not (exact_lookup or research_model) and not TOOLS[provider].route(method, parts.path, parts.query))
        or TOOLS[provider].caller_sets_key(parts.query)
    ):
        raise VaultError("path_not_allowed")
    raw_headers = request["headers"]
    if not isinstance(raw_headers, Mapping) or len(raw_headers) > 64:
        raise VaultError("headers_invalid")
    headers: Dict[str, str] = {}
    for name, value in raw_headers.items():
        # Checked here, before the call is counted, so http.client never
        # refuses a header after the count went up.
        if (not isinstance(name, str) or not isinstance(value, str) or not _HEADER_NAME.fullmatch(name)
                or len(value) > 8192 or any(c in value for c in "\r\n\x00") or not value.isascii()):
            raise VaultError("headers_invalid")
        lowered = name.lower()
        if lowered in headers:
            raise VaultError("headers_invalid")
        if lowered in FORWARDED_HEADERS:
            headers[lowered] = value
    body_b64 = request.get("body_b64")
    if body_b64 is None:
        body = b""
    elif isinstance(body_b64, str):
        try:
            body = base64.b64decode(body_b64, validate=True)
        except ValueError:
            raise VaultError("body_invalid") from None
    else:
        raise VaultError("body_invalid")
    if len(body) > MAX_PROVIDER_BODY or (method == "GET" and body):
        raise VaultError("body_invalid")
    timeout = request.get("timeout_seconds", 30)
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not 0 < timeout <= MAX_TIMEOUT_SECONDS:
        raise VaultError("timeout_invalid")
    max_bytes = request.get("max_response_bytes")
    if max_bytes is None:
        max_bytes = MAX_RESPONSE_BYTES
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or not 0 < max_bytes <= MAX_RESPONSE_BYTES:
        raise VaultError("max_response_bytes_invalid")
    return method, parts, headers, body, float(timeout), max_bytes


# -- HTTP -------------------------------------------------------------------------


def make_handler(vault: Vault):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 30  # a slow client cannot hold a thread for long
        server_version = "lead-order-vault/1"
        sys_version = ""

        def log_message(self, *args) -> None:  # no request logs, ever
            return

        def setup(self) -> None:
            super().setup()
            self.rfile = _HeadLimit(self.rfile)

        def _reply(self, status: int, document: Mapping) -> None:
            data = canonical(document)
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.send_header("cache-control", "no-store")
            # One request per connection, so an idle client holds no slot.
            self.send_header("connection", "close")
            self.end_headers()
            self.wfile.write(data)

        def _handle(self, action: Callable[[], Mapping]) -> None:
            try:
                self._reply(200, action())
            except VaultError as error:
                detail = {"error": error.code}
                if error.timings_ms:
                    detail["timings_ms"] = error.timings_ms
                self._reply(error.status, detail)
            except Exception:  # never echo internals; the request is not logged
                self._reply(500, {"error": "vault_error"})

        def do_GET(self) -> None:
            self.server.request_read()
            parts = urlsplit(self.path)
            routes = {"/v1/identity": vault.identity, "/v1/attestation": vault.attestation,
                      "/healthz": lambda: {"ok": True}}
            route = routes.get(parts.path)
            self._handle(route if route else _not_found)

        def do_POST(self) -> None:
            routes = {
                "/v1/call": vault.call,
                "/v1/registry": vault.install_registry,
                "/v1/check": vault.check,
                "/v1/standing/call": vault.standing_call,
                "/v1/provider-inference": vault.provider_inference_call,
            }
            route = routes.get(urlsplit(self.path).path)

            def action() -> Mapping:
                length = self.headers.get("content-length", "")
                if not (length.isascii() and length.isdigit()) or int(length) > MAX_REQUEST_BODY:
                    raise VaultError("request_too_large", 413)
                try:
                    if route is None:
                        _not_found()
                    vault.authorize(self.headers.get(CALLER_HEADER))
                except VaultError:
                    # Closing on unread data resets the connection, and the
                    # caller would lose the answer. A stranger's body is not
                    # buffered beyond this.
                    self.rfile.read(min(int(length), REFUSED_BODY_DISCARD))
                    raise
                body = self.rfile.read(int(length))
                self.server.request_read()
                try:
                    request = json.loads(body)
                except ValueError:
                    raise VaultError("request_invalid") from None
                return route(request)

            self._handle(action)

    return Handler


class _HeadLimit:
    """``rfile`` with at most ``MAX_REQUEST_HEAD`` bytes of lines; the body is read as sent."""

    def __init__(self, raw) -> None:
        self._raw = raw
        self._left = MAX_REQUEST_HEAD

    def readline(self, limit: int = -1) -> bytes:
        line = self._raw.readline(self._left + 1 if limit < 0 else min(limit, self._left + 1))
        self._left -= len(line)
        if self._left < 0:
            raise http.client.LineTooLong("request head")
        return line

    def __getattr__(self, name: str):
        return getattr(self._raw, name)


class BoundedServer(ThreadingHTTPServer):
    """The vault's HTTPS server: at most ``MAX_CONNECTIONS`` at once, the rest closed.

    Each connection's TLS handshake runs in its own worker thread, so a slow
    client cannot stall the accept loop. A connection that has not delivered
    its whole request, handshake included, within ``REQUEST_READ_SECONDS``
    is cut; the handler calls ``request_read`` once it has.
    """

    # Not daemons: server_close() waits for calls in flight, so a restart
    # does not cut a billed call or lose its receipt.
    daemon_threads = False
    request_queue_size = 128  # the listen backlog; Python's default of 5 drops bursts
    MAX_CONNECTIONS = 128

    def __init__(self, address, handler, ssl_context: ssl.SSLContext) -> None:
        super().__init__(address, handler)
        self._ssl_context = ssl_context
        self._slots = threading.BoundedSemaphore(self.MAX_CONNECTIONS)
        self._reading = threading.local()

    def process_request(self, request, client_address) -> None:
        if not self._slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self._slots.release()
            raise

    def process_request_thread(self, request, client_address) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()

    def finish_request(self, request, client_address) -> None:
        try:
            # No I/O yet: the handshake runs below, under the read deadline.
            tls = self._ssl_context.wrap_socket(request, server_side=True, do_handshake_on_connect=False)
        except OSError:  # the client already left
            return
        timer = threading.Timer(REQUEST_READ_SECONDS, _shutdown, args=(tls,))
        timer.daemon = True
        self._reading.timer = timer
        timer.start()
        try:
            with tls:
                try:
                    tls.do_handshake()
                except OSError:  # includes ssl.SSLError: a failed handshake is just closed
                    return
                super().finish_request(tls, client_address)
        finally:
            timer.cancel()

    def request_read(self) -> None:
        """The whole request has arrived; the read deadline no longer applies."""

        self._reading.timer.cancel()

    def handle_error(self, request, client_address) -> None:
        # socketserver would print a traceback with the client's address;
        # the vault never logs requests. A reset client is not an error.
        pass


def _shutdown(connection: socket.socket) -> None:
    # The base method, so the TLS layer is not torn down under its reader.
    try:
        socket.socket.shutdown(connection, socket.SHUT_RDWR)
    except OSError:
        pass


def tls_server_context() -> Tuple[ssl.SSLContext, str]:
    """A new P-256 TLS key for this boot, never written to disk, and its SPKI hash."""

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "lead-order-vault")])
    now = datetime.datetime.now(datetime.timezone.utc)
    certificate = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
                   .serial_number(x509.random_serial_number())
                   .not_valid_before(now - datetime.timedelta(hours=1))
                   .not_valid_after(now + datetime.timedelta(days=3650))
                   .sign(key, hashes.SHA256()))
    pem = certificate.public_bytes(serialization.Encoding.PEM) + key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    # ssl loads keys only from a path. In the vault that path is an in-memory
    # file; elsewhere (local tests) a temporary file removed right after.
    if sys.platform.startswith("linux"):
        descriptor = os.memfd_create("lead-order-vault-tls")
        try:
            os.write(descriptor, pem)
            context.load_cert_chain("/proc/self/fd/%d" % descriptor)
        finally:
            os.close(descriptor)
    else:
        with tempfile.NamedTemporaryFile() as handle:
            handle.write(pem)
            handle.flush()
            context.load_cert_chain(handle.name)
    return context, spki_sha256(certificate.public_bytes(serialization.Encoding.DER))


def _not_found() -> Mapping:
    raise VaultError("not_found", 404)


# -- dstack ------------------------------------------------------------------------


class Dstack:
    """The dstack guest agent on its Unix socket (API v1)."""

    def __init__(self, socket_path: str) -> None:
        self._socket_path = socket_path

    def post(self, method: str, body: Mapping) -> Mapping:
        path = self._socket_path

        class Connection(http.client.HTTPConnection):
            def connect(self) -> None:
                self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                self.sock.settimeout(30)
                self.sock.connect(path)

        connection = Connection("localhost")
        try:
            data = canonical(body)
            connection.request("POST", "/v1/" + method, body=data,
                               headers={"content-type": "application/json", "content-length": str(len(data))})
            response = connection.getresponse()
            payload = response.read()
            if response.status != 200:
                raise RuntimeError("dstack %s failed with status %d" % (method, response.status))
            return json.loads(payload)
        finally:
            connection.close()

    def key(self, domain: str) -> Tuple[ec.EllipticCurvePrivateKey, Mapping]:
        reply = self.post("GetKey", {"domain": domain, "algorithm": KEY_ALGORITHM})
        private_key = ec.derive_private_key(int(reply["key"], 16), ec.SECP256K1())
        public_key = env.compressed(private_key.public_key()).hex()
        if reply.get("public_key", public_key).lower() != public_key:
            raise RuntimeError("dstack returned a public key that does not match its private key")
        return private_key, {"domain": domain, "algorithm": KEY_ALGORITHM, "public_key": public_key,
                             "signature_chain": list(reply["signature_chain"])}


def main() -> None:
    caller_token = os.environ.get("LEAD_ORDER_VAULT_CALLER_TOKEN", "")
    dstack = Dstack(os.environ.get("DSTACK_SOCKET", "/var/run/dstack.sock"))
    encryption_key, encryption = dstack.key(ENCRYPTION_DOMAIN)
    receipts_key, receipts = dstack.key(RECEIPTS_DOMAIN)
    info = dstack.post("Info", {})
    identity = {name: info.get(name) for name in ("app_id", "compose_hash", "instance_id", "os_image_hash")}
    identity.update(encryption=encryption, receipts=receipts)
    tls_context, tls_spki = tls_server_context()
    vault = Vault(encryption_key=encryption_key, receipts_key=receipts_key, identity=identity,
                  caller_token=caller_token, tls_spki_sha256=tls_spki,
                  registry_signers=registry.SAFE_OWNERS,
                  registry_database="/var/lib/vault-routes/versions.sqlite3",
                  attest=lambda report: dstack.post("Attest", {"report_data": report}))
    server = BoundedServer(("0.0.0.0", int(os.environ.get("PORT", "8080"))), make_handler(vault), tls_context)
    # On stop, refuse new connections and let calls in flight finish; each
    # ends within MAX_TIMEOUT_SECONDS plus REQUEST_READ_SECONDS.
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.shutdown).start())
    server.serve_forever()
    server.server_close()


if __name__ == "__main__":
    main()
