"""The gateway's side of the lead-order key vault (``lead_order_vault``).

Miner keys never reach the gateway. It stores each miner's sealed envelope
and uses it as the request's credential: ``VaultTransport`` sends the request
to the vault, which swaps the envelope for the key, forwards it to the
provider, and returns the answer with a signed receipt. Leadpoet's own keys
keep the direct transport.

The client talks only to a TLS session the vault itself ends: it pins the
certificate that the vault's KMS-verified identity signed (``trust.connect``),
so Phala's gateway cannot read the caller token or the envelopes.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from pathlib import Path
import threading
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional
from urllib.parse import urlsplit

import httpx

from lab_arena import broker as arena_broker
from lab_arena.broker import ProviderResponse, ProviderTransportError
from lead_order_vault import envelope, privacy, trust
from lead_order_vault.envelope import CALLER_HEADER, CHECK_TIMEOUT_SECONDS as _VAULT_PROBE_SECONDS
from lead_order_vault.tools import HOSTS, TOOLS
from lead_order_vault import endpoint_registry as registry


def prepare_provider_inference(job, lease_hash, request_id, sealed_key, consent, wire, liability, *,
                               registration=None, timeout_seconds, max_response_bytes):
    """Build the exact request to reserve on an existing funded lease before dispatch."""
    from lead_order_vault import provider_inference as inference

    policy = inference.POLICIES[consent["provider"]]
    grant = {
        "namespace": inference.NAMESPACE, "purpose": inference.PURPOSE,
        "job": job["job_id"], "lease": lease_hash, "request": request_id,
        "workflow": job["batch_id"], "model": job["model"], "miner_hotkey": job["miner_hotkey"],
        "provider": policy.provider, "route": policy.path,
        "task_scope": consent["task_scope"], "region": consent["region"], "opt_in": consent["opt_in"],
        "consent_sha256": inference.consent_sha256(consent),
        "registration_hash": inference.consent_sha256(registration) if registration is not None else None,
        "envelope_hash": "sha256:" + hashlib.sha256(sealed_key.encode()).hexdigest(),
        "request_hash": "sha256:" + hashlib.sha256(wire).hexdigest(), "liability": dict(liability),
    }
    request = {
        "envelope": sealed_key, "consent": consent, "grant": grant,
        "body_b64": base64.b64encode(wire).decode("ascii"),
        "timeout_seconds": timeout_seconds, "max_response_bytes": max_response_bytes,
    }
    if registration is not None:
        request["registration"] = registration
    return request


# Time for the vault itself on top of the provider's own timeout.
VAULT_OVERHEAD_SECONDS = 15.0
# A check probes the runtime key, the management key, then the workspace's
# logging switches and its trace destinations.
CHECK_REQUEST_SECONDS = 4 * _VAULT_PROBE_SECONDS + VAULT_OVERHEAD_SECONDS
CONNECT_SECONDS = 10.0
# A failed connection, or none free in the pool, sent nothing.
_NOT_SENT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)


class VaultUnavailable(RuntimeError):
    """The vault could not be reached or refused the request; carries a safe code."""

    def __init__(self, code: str, *, forwarded: Optional[bool], status: Optional[int] = None,
                 reason=None, timings_ms=None) -> None:
        super().__init__(code)
        self.code = code
        self.reason = reason
        self.timings_ms = timings_ms
        # The vault's HTTP status; None when it could not be reached.
        self.status = status
        # False: the vault did not send anything to the provider. None: unknown.
        self.forwarded = forwarded

    @property
    def retryable(self) -> bool:
        # 401 is our caller token, not the miner's key.
        return self.status is None or self.status >= 500 or self.status == 401


@dataclass(frozen=True)
class VaultResponse(ProviderResponse):
    """A provider answer that came through the vault, with the vault's receipt."""

    vault_receipt: Optional[Mapping[str, Any]] = None


class VaultTransportError(ProviderTransportError):
    """The provider call failed. ``forwarded`` False means nothing was sent."""

    def __init__(self, message: str, *, forwarded: Optional[bool], observed_status: Optional[int] = None,
                 vault_receipt: Optional[Mapping[str, Any]] = None, openrouter_generation_id: Optional[str] = None,
                 deepline_job_id: Optional[str] = None) -> None:
        super().__init__(message, observed_status=observed_status, openrouter_generation_id=openrouter_generation_id,
                         deepline_job_id=deepline_job_id)
        self.forwarded = forwarded
        self.vault_receipt = vault_receipt


def _registry_for(sealed):
    """Reload on every use. Never take a registry or filename from a worker."""
    try:
        header, _ = envelope.read_header(sealed)
    except envelope.EnvelopeError:
        return None  # Legacy malformed credentials are refused by the vault.
    if not header.purpose.startswith(registry.PREFIX):
        return None
    try:
        directory = os.environ["LEADPOET_TOOL_REGISTRY_DIR"]
        if not Path(directory).is_absolute():
            raise ValueError
        name = header.purpose.removeprefix(registry.PREFIX) + ".json"
        with (Path(directory) / name).open("rb") as stream:
            raw = stream.read(131073)
        if len(raw) > 131072:
            raise ValueError
        doc = json.loads(raw)
        scope = registry.verify(doc, now=time.time())
        registry.validate_tool(scope, header.provider, TOOLS[header.provider])
        if registry.purpose(scope) != header.purpose:
            raise ValueError
        return doc
    except (ValueError, TypeError, KeyError, OSError, RecursionError):
        raise VaultUnavailable("tool_registry_unavailable", forwarded=False) from None


class VaultClient:
    """``deployment`` comes from ``trust.load_deployment``: url, app id, KMS root."""

    def __init__(self, deployment: Mapping[str, Any], caller_token: str, *, batch_owner_reads=False) -> None:
        self._batch_owner_reads = batch_owner_reads
        self._url = str(deployment["url"]).rstrip("/")
        self._deployment = deployment
        self._token = caller_token
        self._client: Optional[httpx.Client] = None
        self._identity = None
        self._lock = threading.Lock()
        self._verifying = threading.Lock()
        self._verifications = 0
        self._verification_failure = None

    def _pinned(self, failed: Optional[httpx.Client] = None) -> httpx.Client:
        """The pinned client; with ``failed``, a freshly verified one unless another thread already replaced it.

        One verification runs at a time, outside the client lock. A caller
        that waited for another's verification takes its result instead of
        reading Base again. A replaced client is left open so requests already
        in flight on it finish.
        """

        with self._lock:
            if self._client is not None and (self._client is not failed):
                return self._client
            seen = self._verifications
        with self._verifying:
            with self._lock:
                if self._client is not None and (self._client is not failed):
                    return self._client
                if self._verifications != seen:
                    raise VaultUnavailable("vault_unverified", forwarded=False, reason=self._verification_failure)
            verification = "identity_or_boot"
            verified = False
            try:
                try:
                    identity, certificate = trust.connect(self._deployment)
                    verification = "base_owner"
                    if self._batch_owner_reads:
                        trust.on_chain(self._deployment, identity, trust.BASE_RPC, batch=True)
                    else:
                        trust.on_chain(self._deployment, identity, trust.BASE_RPC)
                except (trust.TrustError, OSError, ValueError, KeyError, TypeError):
                    raise VaultUnavailable("vault_unverified", forwarded=False, reason=verification) from None
                fresh = httpx.Client(verify=trust.tls_context(certificate), follow_redirects=False, trust_env=False)
                verified = True
            finally:
                if not verified:
                    # Callers waiting for this verification take its failure.
                    with self._lock:
                        self._verifications += 1
                        self._verification_failure = verification
            with self._lock:
                self._verifications += 1
                if self._client is None or self._client is failed:
                    self._client = fresh
                    self._identity = identity
                    return fresh
                current = self._client
        fresh.close()
        return current

    def _post(self, path: str, document: Mapping[str, Any], timeout: float) -> Dict[str, Any]:
        client = self._pinned()
        try:
            return self._document(self._send(client, path, document, timeout))
        except _NOT_SENT:
            pass
        # Verify the vault again, which picks up its new TLS key after a
        # restart, and retry once.
        try:
            return self._document(self._send(self._pinned(failed=client), path, document, timeout))
        except _NOT_SENT as exc:
            reason = "connect_error"
            if isinstance(exc, httpx.ConnectTimeout):
                reason = "connect_timeout"
            elif isinstance(exc, httpx.PoolTimeout):
                reason = "pool_timeout"
            raise VaultUnavailable("vault_unreachable", forwarded=False, reason=reason) from None

    def _send(self, client: httpx.Client, path: str, document: Mapping[str, Any], timeout: float) -> httpx.Response:
        try:
            # A short connect limit, so an outage fails fast and is retried.
            return client.post(self._url + path, json=document, headers={CALLER_HEADER: self._token},
                               timeout=httpx.Timeout(timeout, connect=CONNECT_SECONDS))
        except _NOT_SENT:
            raise
        except httpx.HTTPError as exc:
            reason = "transport_error"
            if isinstance(exc, httpx.ReadTimeout):
                reason = "read_timeout"
            elif isinstance(exc, httpx.WriteTimeout):
                reason = "write_timeout"
            raise VaultUnavailable("vault_unreachable", forwarded=None, reason=reason) from None

    @staticmethod
    def _document(response: httpx.Response) -> Dict[str, Any]:
        try:
            document = response.json()
        except (ValueError, RecursionError):
            document = None
        if response.status_code != 200 or not isinstance(document, dict):
            code = document.get("error") if isinstance(document, dict) else None
            status = response.status_code
            # Over the pinned session only the vault answers, and it refuses
            # with a 4xx only before it contacts the provider.
            raise VaultUnavailable("vault_" + str(code or status), status=status,
                                   forwarded=False if 400 <= status < 500 else None,
                                   timings_ms=document.get("timings_ms") if isinstance(document, dict) else None)
        return document

    def check(
        self,
        *,
        provider: str,
        envelope: str,
        management_envelope: Optional[str] = None,
        deepline_envelope: Optional[str] = None,
        standing_consent: Optional[Mapping] = None,
        standing_paid: bool = False,
    ) -> Dict[str, Any]:
        document: Dict[str, Any] = {"provider": provider, "envelope": envelope}
        if management_envelope is not None:
            document["management_envelope"] = management_envelope
        if deepline_envelope is not None:
            document["deepline_envelope"] = deepline_envelope
        if standing_paid:
            document["standing_paid"] = True
        if standing_consent is not None:
            document["standing_consent"] = standing_consent
        routes = _registry_for(envelope)
        if routes is not None:
            document["registry"] = routes
        return self._post("/v1/check", document, CHECK_REQUEST_SECONDS)

    def standing_call(self, document, scope, timeout):
        privacy_read = document["method"] == "GET" and urlsplit(document["url"]).path == privacy.CONTENT_PATH
        # The vault asks the gateway before a read and keeps working on it after
        # a caller leaves. Wait as long as it can work, so a released read permit
        # is a free vault connection.
        request_timeout = (
            min(timeout, privacy.CONTENT_TIMEOUT_SECONDS) + envelope.STANDING_CONSUME_TIMEOUT_SECONDS
            + VAULT_OVERHEAD_SECONDS if privacy_read else
            timeout + VAULT_OVERHEAD_SECONDS + envelope.STANDING_CONSUME_TIMEOUT_SECONDS + 2 * _VAULT_PROBE_SECONDS
        )
        result = self._post("/v1/standing/call", {"request": document, "standing": scope}, request_timeout)
        signed = result.get("receipt")
        if signed is None:
            raise VaultUnavailable("standing_vault_receipt_missing", forwarded=None)
        try:
            receipt = trust.verify_signed(self._identity, signed)
            wire = base64.b64decode(document.get("body_b64") or "", validate=True)
            expected = hashlib.sha256(wire).hexdigest()
            sealed = document["headers"]["authorization"].removeprefix("Bearer ")
            header, _ = envelope.read_header(sealed)
            target = urlsplit(document["url"])
            path_query = target.path + ("?" + target.query if target.query else "")
            if (
                receipt.get("standing_job") != scope["job"]
                or receipt.get("standing_request") != scope["request"]
                or receipt.get("request_sha256") != expected
                or receipt.get("method") != document["method"]
                or receipt.get("miner_hotkey") != header.miner_hotkey
                or receipt.get("provider") != header.provider
                or header.provider != HOSTS.get(target.hostname)
                or receipt.get("host") != target.hostname
                or receipt.get("path") != target.path
                or receipt.get("target_sha256") != hashlib.sha256(path_query.encode()).hexdigest()
                or receipt.get("standing_envelope") != hashlib.sha256(sealed.encode()).hexdigest()
            ):
                raise ValueError
            _verify_credit(result, receipt)
            if privacy_read and receipt.get("outcome") == "transport_error":
                # The signed, scope-checked receipt proves the free read reached the provider path.
                raise VaultUnavailable("standing_vault_receipt_invalid", forwarded=None,
                                       reason="provider_transport_error", timings_ms=result.get("timings_ms"))
            if privacy_read and receipt.get("outcome") != "response":
                raise ValueError
            if receipt.get("outcome") == "response" and (
                result.get("status") != receipt.get("response_status")
                or hashlib.sha256(base64.b64decode(result["body_b64"], validate=True)).hexdigest()
                != receipt.get("response_sha256")
            ):
                raise ValueError
        except (trust.TrustError, ValueError, KeyError, TypeError):
            raise VaultUnavailable("standing_vault_receipt_invalid", forwarded=None) from None
        return result

    def install_registry(self, routes):
        """Send an update or revocation to the pinned boot without a paid call."""
        registry.verify(routes, now=time.time())
        result = self._post("/v1/registry", routes, CHECK_REQUEST_SECONDS)
        policy = routes["policy"]
        if result != {"registry_sha256": hashlib.sha256(registry.signing_bytes(policy)).hexdigest(),
                      "registry_version": policy["version"]}:
            raise VaultUnavailable("registry_ack_invalid", forwarded=False)
        return result

    def call(self, document: Mapping[str, Any], timeout: float) -> Dict[str, Any]:
        if "registry" in document:
            raise VaultUnavailable("tool_registry_override", forwarded=False)
        sealed = document["headers"].get("authorization", "").removeprefix("Bearer ")
        routes = _registry_for(sealed)
        if routes is None:
            return self._post("/v1/call", document, timeout + VAULT_OVERHEAD_SECONDS)
        policy = routes["policy"]
        target = urlsplit(document["url"])
        try:
            registry.tool_for(policy, document["method"], target.path, target.query)
            if target.hostname != policy["scope"]["host"]:
                raise ValueError
        except ValueError:
            raise VaultUnavailable("tool_route_denied", forwarded=False) from None
        result = self._post("/v1/call", dict(document, registry=routes), timeout + VAULT_OVERHEAD_SECONDS)
        try:
            receipt = trust.verify_signed(self._identity, result["receipt"])
            path = target.path + ("?" + target.query if target.query else "")
            expected = {
                "boot_id": self._identity["boot_id"],
                "registry_sha256": hashlib.sha256(registry.signing_bytes(policy)).hexdigest(),
                "registry_version": policy["version"],
                "registry_envelope": hashlib.sha256(sealed.encode()).hexdigest(),
                "provider": policy["scope"]["provider"], "host": target.hostname,
                "method": document["method"], "path": target.path,
                "target_sha256": hashlib.sha256(path.encode("ascii")).hexdigest(),
                "request_sha256": hashlib.sha256(base64.b64decode(document.get("body_b64") or "", validate=True)).hexdigest(),
            }
            if any(receipt.get(k) != v for k, v in expected.items()):
                raise ValueError
            if "transport_error" in result:
                if receipt["outcome"] != "transport_error":
                    raise ValueError
            elif (receipt["outcome"] != "response" or result["status"] != receipt["response_status"]
                  or hashlib.sha256(base64.b64decode(result["body_b64"], validate=True)).hexdigest()
                  != receipt["response_sha256"]):
                raise ValueError
        except (trust.TrustError, ValueError, TypeError, KeyError, AttributeError):
            raise VaultUnavailable("tool_registry_receipt_invalid", forwarded=None) from None
        return result

    def require_training_chat(self):
        """Check the capability on the verified boot before leasing a training job."""
        from lead_order_vault.provider_inference import TRAINING_CHAT
        self._pinned()
        if not self._identity or self._identity.get("training_chat") != TRAINING_CHAT:
            raise VaultUnavailable("training_vault_upgrade_required", forwarded=False)

    def provider_inference(self, document: Mapping[str, Any]) -> Dict[str, Any]:
        """Dispatch one leased inference request and authenticate its exact response."""
        from lead_order_vault import provider_inference as inference
        grant = document["grant"]
        timeout = float(document.get("timeout_seconds", 30)) + envelope.STANDING_CONSUME_TIMEOUT_SECONDS
        if grant["request"].startswith("generate-"):
            timeout += 2 * _VAULT_PROBE_SECONDS
        result = self._post("/v1/provider-inference", document, timeout + VAULT_OVERHEAD_SECONDS)
        try:
            receipt = trust.verify_signed(self._identity, result["receipt"])
            wire = base64.b64decode(document["body_b64"], validate=True)
            expected = {
                **inference.receipt_fields({**grant, "consent": document["consent"]}),
                "boot_id": self._identity["boot_id"],
                "provider": grant["provider"], "host": inference.POLICIES[grant["provider"]].host,
                "path": grant["route"], "method": inference.METHOD, "miner_hotkey": grant["miner_hotkey"],
                "inference_namespace": inference.NAMESPACE, "inference_purpose": inference.PURPOSE,
                "inference_job": grant["job"], "inference_request": grant["request"],
                "inference_workflow": grant["workflow"], "inference_model": grant["model"],
                "inference_region": grant["region"], "inference_consent_sha256": grant["consent_sha256"],
                "inference_envelope_sha256": "sha256:" + hashlib.sha256(document["envelope"].encode()).hexdigest(),
                "request_sha256": hashlib.sha256(wire).hexdigest(),
            }
            if any(receipt.get(key) != value for key, value in expected.items()):
                raise ValueError
            if grant["request"].startswith("generate-"):
                _verify_credit(result, receipt)
                if (receipt.get("standing_job") != grant["job"]
                        or receipt.get("standing_request") != grant["request"]
                        or receipt.get("standing_envelope") != grant["envelope_hash"][7:]):
                    raise ValueError
                if receipt.get("outcome") == "transport_error" and "transport_error" in result:
                    return result
            if receipt.get("outcome") != "response":
                raise VaultUnavailable("provider_inference_incomplete", forwarded=None)
            if (result.get("status") != receipt.get("response_status") or
                    hashlib.sha256(base64.b64decode(result["body_b64"], validate=True)).hexdigest()
                    != receipt.get("response_sha256")):
                raise ValueError
        except (trust.TrustError, ValueError, KeyError, TypeError):
            raise VaultUnavailable("provider_inference_receipt_invalid", forwarded=None) from None
        return result


def _verify_credit(result, receipt):
    if ("standing_credit" in result or "standing_credit_sha256" in receipt) and (
        "standing_credit" not in result
        or receipt.get("standing_credit_sha256")
        != hashlib.sha256(envelope.canonical(result["standing_credit"])).hexdigest()
    ):
        raise ValueError


def _headers(pairs: Any) -> Dict[str, str]:
    if not isinstance(pairs, list):
        return {}
    return {str(pair[0]).lower(): str(pair[1]) for pair in pairs if isinstance(pair, list) and len(pair) == 2}


class VaultTransport:
    """``ProviderTransport`` for miner keys: the credential is the sealed envelope."""

    def __init__(self, vault: VaultClient) -> None:
        self._vault = vault

    def send(self, *, method: str, url: str, headers: Mapping[str, str], body: bytes,
             timeout_seconds: float, max_response_bytes: Optional[int] = None) -> ProviderResponse:
        document: Dict[str, Any] = {
            "method": method, "url": url, "headers": dict(headers), "timeout_seconds": float(timeout_seconds),
            "body_b64": base64.b64encode(body).decode("ascii") if body else None,
        }
        if max_response_bytes is not None:
            document["max_response_bytes"] = int(max_response_bytes)
        try:
            result = self._vault.call(document, float(timeout_seconds))
        except VaultUnavailable as exc:
            raise VaultTransportError(exc.code, forwarded=exc.forwarded) from None
        receipt = result.get("receipt")
        if "transport_error" in result:
            observed = result.get("observed_status")
            # Request ids from headers that arrived before the failure, as the
            # direct transport reports them, so the cost can be read back.
            seen = _headers(result.get("observed_headers"))
            provider = HOSTS.get(urlsplit(url).hostname or "")
            raise VaultTransportError(
                "provider_unreachable", forwarded=True, vault_receipt=receipt,
                observed_status=observed if isinstance(observed, int) else None,
                openrouter_generation_id=(arena_broker._openrouter_generation_identity(None, seen)[1]
                                          if provider == "openrouter" else None),
                deepline_job_id=arena_broker._deepline_response_header_request_id(seen) if provider == "deepline" else None)
        try:
            status = int(result["status"])
            response_headers = _headers(result.get("headers"))
            content = base64.b64decode(result.get("body_b64") or "", validate=True)
        except (KeyError, TypeError, ValueError):
            raise VaultTransportError("vault_answer_invalid", forwarded=None, vault_receipt=receipt) from None
        return VaultResponse(status=status, headers=response_headers, body=content, vault_receipt=receipt)


__all__ = ["VaultClient", "VaultResponse", "VaultTransport", "VaultTransportError", "VaultUnavailable"]
