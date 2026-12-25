"""Generic evaluation-only vault admission stays separate from paid collection."""

from types import SimpleNamespace
from urllib.parse import urlsplit
import hashlib
import json

import pytest

from lead_order_vault import provider_inference
from lead_order_vault.envelope import canonical
from lead_order_vault.vault import (
    Vault, VaultError, _evaluation_response_binding, check_evaluation_body,
)


SCOPE = {
    "namespace": "evaluation",
    "purpose": "evaluation_chat_v1",
    "job": "eval-job-1",
    "lease": "eval-lease-1",
    "request": "eval-0",
}


def wire():
    return {
        "model": "future/provider-model",
        "messages": [
            {"role": "system", "content": "generic policy"},
            {"role": "user", "content": "opaque fixture"},
        ],
        "max_tokens": 256,
        "usage": {"include": True},
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "result",
                "strict": True,
                "schema": {"type": "object", "properties": {}, "additionalProperties": False},
            },
        },
        "provider": {
            "only": ["provider/route"],
            "zdr": True,
            "allow_fallbacks": False,
            "data_collection": "deny",
            "require_parameters": True,
            "max_price": {"prompt": 0.001, "completion": 0.002, "request": 0.25},
        },
    }


def _vault(answer):
    claims = []

    def decide(claim):
        claims.append(claim)
        return answer(claim) if callable(answer) else answer

    vault = object.__new__(Vault)
    vault.boot_id = "boot-evaluation"
    vault._standing_decision = decide
    return vault, claims


def _authorize(vault, scope=SCOPE, payload=None, path="/api/v1/chat/completions"):
    body = canonical(payload or wire())
    header = SimpleNamespace(provider="openrouter", miner_hotkey="miner-evaluation")
    return Vault._authorize_standing(vault, scope, "POST", urlsplit(path), body, "sealed-envelope", header)


def test_evaluation_chat_requires_exact_gateway_binding_and_never_credits():
    def ack(claim):
        return {
            "authorized": True,
            "namespace": "evaluation",
            "purpose": claim["purpose"],
            "job": claim["job"],
            "lease": claim["lease"],
            "request": claim["request"],
            "request_hash": claim["request_hash"],
            "boot": claim["boot"],
            "model": claim["model"],
            "route": claim["route"],
            "limits": claim["limits"],
            "tokens": claim["tokens"],
            "response_schema_sha256": claim["response_schema_sha256"],
            "initial_messages_sha256": claim["initial_messages_sha256"],
        }

    vault, claims = _vault(ack)
    assert _authorize(vault) is False
    assert len(claims) == 1
    assert claims[0]["namespace"] == "evaluation"
    assert claims[0]["purpose"] == "evaluation_chat_v1"
    assert claims[0]["model"] == "future/provider-model"
    assert claims[0]["route"] == "provider/route"
    assert claims[0]["wire_bytes"] > 0
    assert claims[0]["initial_messages_sha256"].startswith("sha256:")


def test_evaluation_chat_returns_only_explicit_gateway_observe_credit():
    def ack(claim):
        return {
            "authorized": True,
            "namespace": "evaluation",
            "purpose": claim["purpose"],
            "job": claim["job"],
            "lease": claim["lease"],
            "request": claim["request"],
            "request_hash": claim["request_hash"],
            "boot": claim["boot"],
            "model": claim["model"],
            "route": claim["route"],
            "limits": claim["limits"],
            "tokens": claim["tokens"],
            "response_schema_sha256": claim["response_schema_sha256"],
            "initial_messages_sha256": claim["initial_messages_sha256"],
            "observe_credit": True,
        }

    vault, _ = _vault(ack)
    assert _authorize(vault) is True


def test_evaluation_chat_binds_paired_transcript_to_request_number():
    payload = wire()
    payload["messages"] += [
        {"role": "assistant", "content": '{"calls":[{"arguments":{},"name":"directory"}]}'},
        {"role": "user", "content": '{"tool_results":[{"name":"directory","result":{}}],"turns_remaining":63}'},
    ]
    scope = {**SCOPE, "request": "eval-1"}

    def ack(claim):
        return {
            "authorized": True,
            "namespace": claim["namespace"],
            "purpose": claim["purpose"],
            "job": claim["job"],
            "lease": claim["lease"],
            "request": claim["request"],
            "request_hash": claim["request_hash"],
            "boot": claim["boot"],
            "model": claim["model"],
            "route": claim["route"],
            "limits": claim["limits"],
            "tokens": claim["tokens"],
            "response_schema_sha256": claim["response_schema_sha256"],
            "initial_messages_sha256": claim["initial_messages_sha256"],
                "previous_transcript_prefix_sha256": claim["previous_transcript_prefix_sha256"],
                "previous_assistant_content_sha256": claim["previous_assistant_content_sha256"],
        }

    vault, claims = _vault(ack)
    assert _authorize(vault, scope=scope, payload=payload)["observe_credit"] is False
    assert claims[0]["initial_messages_sha256"].startswith("sha256:")
    assert claims[0]["previous_transcript_prefix_sha256"].startswith("sha256:")
    assert claims[0]["previous_assistant_content_sha256"].startswith("sha256:")


def test_evaluation_gateway_receives_only_original_visible_assistant_history():
    payload = wire()
    payload["messages"] += [
        {"role": "assistant", "content": '{"calls":[{"arguments":{},"name":"directory"}]}'},
        {"role": "user", "content": '{"tool_results":[{"name":"directory","result":{}}],"turns_remaining":63}'},
    ]
    scope = {**SCOPE, "request": "eval-1"}
    vault, claims = _vault(lambda claim: {**claim, "authorized": True})
    assert isinstance(_authorize(vault, scope=scope, payload=payload), dict)

    assert claims[0]["assistant_history"] == [payload["messages"][-2]["content"]]
    assert "tool_results" not in json.dumps(claims[0])


def test_evaluation_receipt_binding_changes_for_visible_assistant_mutation():
    messages = wire()["messages"]
    response = b'{"choices":[{"message":{"role":"assistant","content":"{\\"calls\\":[]}"}}]}'
    binding = _evaluation_response_binding(messages, response)
    assert binding["transcript_prefix_sha256"].startswith("sha256:")
    assert binding["assistant_content_sha256"].startswith("sha256:")
    mutated = response.replace(b"calls", b"other")
    assert _evaluation_response_binding(messages, mutated)["assistant_content_sha256"] != binding[
        "assistant_content_sha256"
    ]


def test_evaluation_hashes_use_utf8_canonical_messages_and_schema():
    payload = wire()
    payload["messages"][1]["content"] = "café"

    def ack(claim):
        return {"authorized": True, **{key: claim[key] for key in (
            "namespace", "purpose", "job", "lease", "request", "request_hash",
            "boot", "model", "route", "limits", "tokens", "response_schema_sha256",
            "initial_messages_sha256")}}

    vault, claims = _vault(ack)
    assert _authorize(vault, payload=payload) is False
    expected_messages = json.dumps(
        payload["messages"][:2], ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")
    expected_schema = json.dumps(
        payload["response_format"], ensure_ascii=False, sort_keys=True,
        separators=(",", ":"), allow_nan=False).encode("utf-8")
    assert claims[0]["initial_messages_sha256"] == "sha256:" + hashlib.sha256(expected_messages).hexdigest()
    assert claims[0]["response_schema_sha256"] == "sha256:" + hashlib.sha256(expected_schema).hexdigest()


@pytest.mark.parametrize(
    "change",
    [
        lambda body: body["provider"].update(allow_fallbacks=True),
        lambda body: body["provider"].update(only=["provider/route", "fallback"]),
        lambda body: body["provider"].update(data_collection="allow"),
        lambda body: body["provider"].update(require_parameters=False),
        lambda body: body["provider"].update(enforce_distillable_text=True),
        lambda body: body["provider"].pop("max_price"),
        lambda body: body.update(tools=[]),
        lambda body: body["response_format"]["json_schema"].update(strict=False),
        # One call may not be authorized to cost more than the per-call cap.
        lambda body: (body.update(max_tokens=30_000), body["provider"]["max_price"].update(completion=1000)),
        lambda body: body["provider"]["max_price"].update(request=25.01),
        lambda body: body["provider"]["max_price"].update(prompt=10**9),
        lambda body: body.update(max_tokens=2**31),
        # A variant suffix or router can add billed work max_price does not bound.
        lambda body: body.update(model="future/provider-model:online"),
        lambda body: body.update(model="openrouter/auto"),
        lambda body: body.update(model="openai/gpt-4o-search-preview"),
        lambda body: body.update(model="x" * 161),
        # A route priced at zero still has an output ceiling.
        lambda body: (body.update(max_tokens=1_048_577),
                      body["provider"].update(max_price={"prompt": 0, "completion": 0, "request": 0})),
        lambda body: body.update(max_tokens=0),
        lambda body: body.update(max_tokens=1.0),
    ],
)
def test_evaluation_chat_rejects_unsafe_usage(change):
    payload = wire()
    change(payload)
    vault, claims = _vault({"authorized": True})
    with pytest.raises(VaultError, match="evaluation_reservation_unavailable|evaluation_request_invalid"):
        _authorize(vault, payload=payload)
    assert claims == []


@pytest.mark.parametrize("field", ["job", "lease", "request", "purpose", "model", "route", "limits", "tokens", "initial_messages_sha256"])
def test_evaluation_chat_rejects_missing_gateway_ack(field):
    def ack(claim):
        answer = {
            "authorized": True,
            "namespace": "evaluation",
            "purpose": claim["purpose"],
            "job": claim["job"],
            "lease": claim["lease"],
            "request": claim["request"],
            "request_hash": claim["request_hash"],
            "boot": claim["boot"],
            "model": claim["model"],
            "route": claim["route"],
            "limits": claim["limits"],
            "tokens": claim["tokens"],
            "response_schema_sha256": claim["response_schema_sha256"],
            "initial_messages_sha256": claim["initial_messages_sha256"],
        }
        answer.pop(field)
        return answer

    vault, claims = _vault(ack)
    with pytest.raises(VaultError, match="evaluation_reservation_unavailable"):
        _authorize(vault)
    assert len(claims) == 1


def test_legacy_standing_chat_shape_remains_unchanged():
    payload = wire()
    payload.pop("response_format")
    payload["provider"]["only"] = ["provider/route"]
    payload["provider"].pop("require_parameters")
    payload["provider"]["enforce_distillable_text"] = True
    claim_response = {"authorized": True}

    def ack(claim):
        return {**claim_response, "request_hash": claim["request_hash"], "boot": claim["boot"]}

    vault, claims = _vault(ack)
    legacy_scope = {"job": "legacy-job", "lease": "legacy-lease", "request": "legacy-request"}
    assert _authorize(vault, scope=legacy_scope, payload=payload) is False
    assert "purpose" not in claims[0]


@pytest.mark.parametrize(
    "model, route, admitted",
    [
        # The open-weight student may skip the distillable filter on any one ZDR route.
        ("thinkingmachines/inkling-2-mini", "primeintellect/fp4", True),
        ("thinkingmachines/inkling-2-mini", "primeintellect/flex", True),
        # Every other model keeps the filter.
        ("future/provider-model", "provider/route", False),
    ],
)
def test_standing_chat_distillable_filter_exception_is_per_model(model, route, admitted):
    payload = wire()
    payload.pop("response_format")
    payload["provider"].pop("require_parameters")
    payload.update(model=model)
    payload["provider"]["only"] = [route]
    vault, claims = _vault(lambda claim: {"authorized": True, "request_hash": claim["request_hash"],
                                          "boot": claim["boot"]})
    scope = {"job": "legacy-job", "lease": "legacy-lease", "request": "legacy-request"}
    if admitted:
        assert _authorize(vault, scope=scope, payload=payload) is False
        assert claims[0]["route"] == route
    else:
        with pytest.raises(VaultError, match="standing_reservation_unavailable"):
            _authorize(vault, scope=scope, payload=payload)
        assert claims == []


@pytest.mark.parametrize(
    "options, admitted",
    [
        ({"temperature": 0.7, "top_p": 0.9, "seed": 7, "stop": ["END"], "top_k": 40, "verbosity": "low"}, True),
        ({"min_p": 0.05, "frequency_penalty": -1, "presence_penalty": 1, "repetition_penalty": 1.1}, True),
        ({"temperature": 3}, False),
        ({"seed": True}, False),
        ({"stop": []}, False),
        ({"logprobs": True}, False),
    ],
)
def test_standing_chat_takes_the_shared_sampling_options(options, admitted):
    payload = wire()
    payload.pop("response_format")
    payload["provider"].pop("require_parameters")
    payload["provider"]["enforce_distillable_text"] = True
    payload.update(options)
    vault, claims = _vault(lambda claim: {"authorized": True, "request_hash": claim["request_hash"],
                                          "boot": claim["boot"]})
    scope = {"job": "legacy-job", "lease": "legacy-lease", "request": "legacy-request"}
    if admitted:
        assert _authorize(vault, scope=scope, payload=payload) is False
        assert len(claims) == 1
    else:
        with pytest.raises(VaultError, match="standing_reservation_unavailable"):
            _authorize(vault, scope=scope, payload=payload)
        assert claims == []


@pytest.mark.parametrize("request_id", ["job-1", "eval-", "eval-64", "eval-" + "x" * 64])
def test_evaluation_request_id_is_reserved(request_id):
    vault, claims = _vault({"authorized": True})
    scope = {**SCOPE, "request": request_id}
    with pytest.raises(VaultError, match="evaluation_request_invalid"):
        _authorize(vault, scope=scope)
    assert claims == []


def _echo_ack(claim):
    return {"authorized": True, **{key: claim[key] for key in (
        "namespace", "purpose", "job", "lease", "request", "request_hash",
        "boot", "model", "route", "limits", "tokens", "response_schema_sha256",
        "initial_messages_sha256")}}


def test_reasoning_off_mini_wire_passes_with_the_unchanged_gateway_claim():
    plain = wire()
    plain["model"] = "thinkingmachines/inkling-2-mini"
    plain["provider"]["only"] = ["primeintellect/flex"]
    reasoning_off = {**plain, "reasoning": {"enabled": False}}

    vault, claims = _vault(_echo_ack)
    assert _authorize(vault, payload=plain) is False
    assert _authorize(vault, payload=reasoning_off) is False

    # The live gateway checks the claim's exact field set. Options change only
    # the request bytes, which the request hash binds.
    assert set(claims[0]) == set(claims[1])
    assert claims[1]["request_hash"] == hashlib.sha256(canonical(reasoning_off)).hexdigest()
    assert claims[1]["request_hash"] != claims[0]["request_hash"]
    assert claims[1]["tokens"] == claims[0]["tokens"]
    assert claims[1]["limits"] == claims[0]["limits"]


@pytest.mark.parametrize(
    "options",
    [
        {"reasoning": {"enabled": False}},
        {"reasoning": {"enabled": False, "exclude": True}},
        {"reasoning": {"effort": "none"}},
        {"max_tokens": 1025, "reasoning": {"effort": "minimal"}},
        {"max_tokens": 4096, "reasoning": {"effort": "high"}},
        {"max_tokens": 8192, "reasoning": {"enabled": True, "effort": "max"}},
        # Output length is bounded by the per-call cost, not a token count.
        {"max_tokens": 131_072},
        {"max_tokens": 65_536, "reasoning": {"effort": "xhigh"}},
        {"max_tokens": 4096, "reasoning": {"max_tokens": 0}},
        {"max_tokens": 4096, "reasoning": {"max_tokens": 4095}},
        {"temperature": 0, "top_p": 1, "top_k": 40, "seed": 7},
        {"frequency_penalty": -2, "presence_penalty": 2, "repetition_penalty": 1.1, "min_p": 0.05, "top_a": 0},
        {"stop": "END"},
        {"stop": ["END", "STOP", "</answer>", "\n\n"]},
        {"verbosity": "max"},
    ],
)
def test_evaluation_chat_admits_bounded_options(options):
    vault, claims = _vault(_echo_ack)
    assert _authorize(vault, payload={**wire(), **options}) is False
    assert len(claims) == 1


@pytest.mark.parametrize(
    "options",
    [
        # Paid work that max_tokens and max_price do not bound.
        {"plugins": [{"id": "web"}]},
        {"web_search_options": {"search_context_size": "high"}},
        {"models": ["provider/other-model"]},
        {"route": "fallback"},
        {"n": 4},
        {"service_tier": "priority"},
        {"prediction": {"type": "content", "content": "x" * 1000}},
        {"max_completion_tokens": 8192},
        {"modalities": ["image", "text"]},
        {"image_config": {"aspect_ratio": "16:9"}},
        {"tools": [{"type": "function", "function": {"name": "search"}}]},
        {"tool_choice": "required"},
        {"stream": True},
        {"prompt_cache_key": "k"},
        {"cache_control": {"type": "ephemeral"}},
        {"transforms": ["middle-out"]},
        {"user": "miner"},
        # Aliases outside the one checked reasoning object.
        {"reasoning_effort": "high"},
        {"include_reasoning": True},
        # A field OpenRouter adds later is refused until the vault reviews it.
        {"future_paid_option": True},
        # Reasoning that could reach past the request's own output limit.
        {"max_tokens": 4096, "reasoning": {"max_tokens": 4096}},
        {"max_tokens": 4096, "reasoning": {"max_tokens": 100_000}},
        {"max_tokens": 4096, "reasoning": {"max_tokens": True}},
        {"max_tokens": 4096, "reasoning": {"effort": "high", "max_tokens": 100}},
        # Reasoning that is on needs room above Anthropic's 1,024-token floor.
        {"max_tokens": 1024, "reasoning": {"effort": "minimal"}},
        {"reasoning": {"max_tokens": 0}},
        {"reasoning": {"enabled": True}},
        {"reasoning": {"exclude": False}},
        {"reasoning": {"effort": "ultra"}},
        {"reasoning": {"effort": ["high"]}},
        {"reasoning": {"enabled": False, "effort": "high"}},
        {"reasoning": {"enabled": False, "max_tokens": 100}},
        {"reasoning": {"enabled": "false"}},
        {"reasoning": {"summary": "detailed"}},
        {"reasoning": {}},
        {"reasoning": "off"},
        # Sampling values outside their documented ranges or types.
        {"temperature": 2.5},
        {"temperature": True},
        {"temperature": float("nan")},
        {"temperature": 10**400},
        {"top_p": -0.1},
        {"top_k": -1},
        {"top_k": 1.5},
        {"seed": 2**63},
        {"stop": []},
        {"stop": ["a", "b", "c", "d", "e"]},
        {"stop": ["x" * 257]},
        {"stop": [""]},
        {"verbosity": "loud"},
        # Logprobs can outgrow the response limit after the call is billed.
        {"logprobs": True},
        {"top_logprobs": 5},
        {"logit_bias": {"50256": -100}},
    ],
)
def test_evaluation_option_outside_the_bounded_set_never_reaches_the_gateway(options):
    vault, claims = _vault({"authorized": True})
    with pytest.raises(VaultError, match="evaluation_reservation_unavailable"):
        _authorize(vault, payload={**wire(), **options})
    assert claims == []


def test_paid_option_with_a_complete_gateway_ack_is_still_refused():
    """The vault, not the gateway, keeps unbounded spend away from a miner's key."""

    vault, claims = _vault(lambda claim: {**_echo_ack(claim), "observe_credit": True})
    for options in ({"plugins": [{"id": "web"}]}, {"models": ["a/b"]}, {"n": 2}, {"max_completion_tokens": 9000}):
        with pytest.raises(VaultError, match="evaluation_reservation_unavailable"):
            _authorize(vault, payload={**wire(), **options})
    assert claims == []


@pytest.mark.parametrize(
    "original, repeated",
    [
        (b'"max_tokens":4096', b'"max_tokens":8192,"max_tokens":4096'),
        (b'"reasoning":{"enabled":false}', b'"reasoning":{"enabled":true,"enabled":false}'),
        (b'"reasoning":{"enabled":false}', b'"reasoning":{"effort":"max"},"reasoning":{"enabled":false}'),
    ],
)
def test_evaluation_body_with_a_repeated_member_is_refused(original, repeated):
    plain = canonical({**wire(), "max_tokens": 4096, "reasoning": {"enabled": False}})
    assert plain.count(original) == 1
    header = SimpleNamespace(provider="openrouter", miner_hotkey="miner-evaluation")
    path = urlsplit("/api/v1/chat/completions")
    vault, claims = _vault(_echo_ack)
    assert Vault._authorize_standing(vault, SCOPE, "POST", path, plain, "sealed-envelope", header) is False
    with pytest.raises(VaultError, match="evaluation_reservation_unavailable"):
        Vault._authorize_standing(vault, SCOPE, "POST", path, plain.replace(original, repeated),
                                  "sealed-envelope", header)
    assert len(claims) == 1


def _routed(model, route, **policy):
    body = wire()
    return {**body, "model": model, "provider": {**body["provider"], "only": [route], **policy}}


def _forwards(body):
    try:
        check_evaluation_body(body, len(canonical(body)))
    except (ValueError, TypeError, KeyError):
        return False
    return True


RETAINED = ("anthropic/claude-opus-5.6", "google-vertex/global")


@pytest.mark.parametrize("model,route", [RETAINED, ("future/provider-model", "provider/route")])
def test_a_request_must_say_plainly_whether_its_provider_keeps_it(model, route):
    for zdr in (True, False):
        assert _forwards(_routed(model, route, zdr=zdr))
    for zdr in (None, 0, 1, "false", "true"):
        assert not _forwards(_routed(model, route, zdr=zdr))
    missing = _routed(model, route)
    del missing["provider"]["zdr"]
    assert not _forwards(missing)
    # Only retention is relaxed. Training use, fallbacks and a second provider stay refused.
    for change in ({"data_collection": "allow"}, {"allow_fallbacks": True}, {"require_parameters": False},
                   {"only": [route, "anthropic"]}, {"only": []}):
        assert not _forwards(_routed(model, route, **{"zdr": False, **change}))


@pytest.mark.parametrize("model,route", [RETAINED, ("future/provider-model", "provider/route")])
def test_the_vault_forwards_a_kept_request_only_when_the_gateway_approves_exactly_that(model, route):
    body = _routed(model, route, zdr=False)

    def approve(**extra):
        return lambda claim: {**_echo_ack(claim), **extra}

    vault, claims = _vault(approve(zero_retention=False))
    assert _authorize(vault, payload=body) is False
    assert claims[0]["zero_retention"] is False
    # A gateway that never heard of the field, or answers anything else, approves nothing.
    for answer in (_echo_ack, approve(zero_retention=True), approve(zero_retention=None),
                   approve(zero_retention=0), {"authorized": False}):
        vault, claims = _vault(answer)
        with pytest.raises(VaultError, match="evaluation_reservation_unavailable"):
            _authorize(vault, payload=body)
        assert len(claims) == 1
    # A zero-retention request sends the same claim as before.
    vault, claims = _vault(_echo_ack)
    assert _authorize(vault, payload=_routed(model, route)) is False
    assert "zero_retention" not in claims[0]


def test_a_kept_request_stays_out_of_training():
    # The consent-bound inference path keeps its own zero-retention rule.
    with pytest.raises(provider_inference.InferenceError, match="provider_policy_invalid"):
        provider_inference._parse_json(canonical(_routed(*RETAINED, zdr=False)))


def test_standing_collection_still_needs_zero_retention():
    scope = {"job": "job-1", "lease": "lease-1", "request": "turn-0"}
    for model in (RETAINED[0], "future/provider-model"):
        def body(zdr):
            sent = _routed(model, "google-vertex/global", zdr=zdr, enforce_distillable_text=True)
            del sent["response_format"]
            return sent

        def ack(claim):
            return {"authorized": True, "request_hash": claim["request_hash"], "boot": claim["boot"]}
        vault, claims = _vault(ack)
        _authorize(vault, scope=scope, payload=body(True))
        assert len(claims) == 1
        for zdr in (False, None, 1):
            with pytest.raises(VaultError, match="standing_reservation_unavailable"):
                _authorize(vault, scope=scope, payload=body(zdr))
        assert len(claims) == 1
