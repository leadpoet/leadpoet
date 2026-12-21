"""The generic job lane's spec core: hashes, slot expansion, Path E/T wires and pure policy gates."""

import copy
import datetime
import hashlib
import io
import json

import pytest

from lab_arena import collection_prices
from lab_arena import lab_job_spec as lane
from lab_arena.contracts import ArenaSignatureError
from lab_arena.signing import LocalSigner
from lead_order_vault import provider_inference
from lead_order_vault.vault import check_evaluation_body

MODEL = "vendor/model-a"
ROUTE = "deepinfra/fp8"
REVISION = "vendor/model-a-20261201"
NOW = datetime.datetime(2026, 12, 18, tzinfo=datetime.timezone.utc)
SCHEMA_FORMAT = {"type": "json_schema", "json_schema": {"name": "action", "strict": True,
                                                         "schema": {"type": "object"}}}
TOOL = {"type": "function", "function": {"name": "lookup", "parameters": {
    "type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]}}}


def case(label, text, **extra):
    return {"case_id": label, "sources": ["authored-1"],
            "messages": [{"role": "system", "content": "You are a sales analyst."},
                         {"role": "user", "content": text}], **extra}


def pack(*cases):
    return {"schema": lane.PACK_SCHEMA, "cases": list(cases)}


def arm(path="E", **settings):
    base = {"max_tokens": 4096, "reasoning": None, "temperature": None, "top_p": None, "seed": None,
            "tool_mode": "json_action", "response_format": SCHEMA_FORMAT}
    if path == "T":
        base.update(reasoning={"effort": "low", "exclude": False}, tool_mode="native", response_format=None)
    base.update(settings)
    return {"provider": "openrouter", "model": MODEL, "route": ROUTE, "revision": REVISION, "path": path,
            "settings": base, "max_price": {"prompt": 1, "completion": 4, "request": 0},
            "slot_cap_microusd": 500_000}


def spec(the_pack, *arms, purpose="evaluation", use=None, **changes):
    arms = list(arms) or [arm()]
    use = use or ("training_eligible" if purpose == "training_generation" else "evaluation_only")
    body = {
        "schema": lane.SCHEMA, "purpose": purpose, "use": use, "experiment": "lane unit test",
        "case_pack_sha256": lane.pack_sha256(lane.normalize_pack(the_pack, {"content_sources": SOURCES})),
        "arms": arms, "repeats": 2, "max_turns": 4, "canary": copy.deepcopy(lane.CANARY),
        "failure_policy": {"window": 10, "same_issue": 3, "cooldown_s": 900, "max_cooldown_s": 21600,
                           "failed_probes_to_review": 3, "retry_uncharged": 2, "max_leases_per_slot": 3},
        "route_max_concurrent": {MODEL + "@" + ROUTE: 4},
        "max_spend_microusd": 10_000_000, "expires_at": "2027-01-31T00:00:00Z",
        "content_sources": copy.deepcopy(SOURCES),
    }
    body.update(changes)
    return body


SOURCES = [{"id": "authored-1", "class": "synthetic_authored", "licence": "leadpoet-authored",
            "training_permitted": True}]
PACK = pack(case("b", "Rank these accounts."), case("a", "Summarize this account."))


def signed(body):
    signer = LocalSigner.generate()
    return signer, lane.sign_spec(signer, body)


def verify(signer, document, now=NOW):
    return lane.verify_spec(document, public_key_der=signer.public_key_der,
                            expected_public_key_hash=signer.public_key_hash, now=now)


# Hashes and identity -------------------------------------------------------------------------


def test_golden_hashes_and_batch_id():
    body = spec(PACK, arm(temperature="0.7"))
    normalized = lane.normalize_pack(PACK, body)
    assert lane.pack_sha256(normalized) == (
        "sha256:efc8ab3098029db9b788fbf8c2d17f7e846ffa74e8fe2a91593ad16afdd62ee4")
    # Independent reproduction with hashlib and json only: sorted case-content hashes.
    def plain(value):
        return "sha256:" + hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                                     ensure_ascii=False).encode()).hexdigest()
    contents = sorted(plain({k: v for k, v in c.items() if k != "case_id"}) for c in normalized["cases"])
    assert plain(contents) == lane.pack_sha256(normalized)
    digest = lane.spec_sha256(body)
    assert digest == "sha256:3f4ac2dd35fe22dd52d18bab6d58cece94d2d1dbc27797bf983b161f64f47290"
    assert plain(lane.normalize_spec(body)) == digest
    assert lane.batch_id(digest) == "pool-" + digest.removeprefix("sha256:")


def test_float_settings_hash_like_their_decimal_strings():
    assert lane.spec_sha256(spec(PACK, arm(temperature=0.7, top_p=1))) == lane.spec_sha256(
        spec(PACK, arm(temperature="0.70", top_p="1.0")))


def test_case_label_is_not_content_and_relabelled_duplicates_are_refused():
    assert lane.case_sha256(case("x", "same")) == lane.case_sha256(case("y", "same"))
    with pytest.raises(lane.LabJobSpecError, match="pack_duplicate_case_content"):
        lane.normalize_pack(pack(case("x", "same"), case("y", "same")), {"content_sources": SOURCES})
    with pytest.raises(lane.LabJobSpecError, match="pack_duplicate_case_id"):
        lane.normalize_pack(pack(case("x", "one"), case("x", "two")), {"content_sources": SOURCES})


def test_pack_order_does_not_change_its_hash_and_a_changed_pack_is_refused():
    body = spec(PACK)
    reordered = pack(*reversed(PACK["cases"]))
    assert lane.pack_sha256(lane.normalize_pack(reordered, body)) == body["case_pack_sha256"]
    with pytest.raises(lane.LabJobSpecError, match="pack_hash_mismatch"):
        lane.check_pack(lane.normalize_spec(body), pack(case("a", "Summarize this account!")))


def test_case_must_cite_declared_sources():
    with pytest.raises(lane.LabJobSpecError, match="case_sources_invalid"):
        lane.normalize_pack(pack({**case("a", "x"), "sources": ["unknown"]}), {"content_sources": SOURCES})


# Signing -------------------------------------------------------------------------------------


def test_sign_verify_round_trips_through_json():
    signer, document = signed(spec(PACK))
    restored = json.loads(json.dumps(document))
    body = verify(signer, restored)
    assert restored[lane.HASH_FIELD] == lane.spec_sha256(body)


def test_tampered_other_key_and_expired_specs_are_refused():
    signer, document = signed(spec(PACK))
    tampered = copy.deepcopy(document)
    tampered["repeats"] = 3
    with pytest.raises(Exception):
        verify(signer, tampered)
    other = LocalSigner.generate()
    with pytest.raises(ArenaSignatureError):
        lane.verify_spec(document, public_key_der=other.public_key_der,
                         expected_public_key_hash=other.public_key_hash, now=NOW)
    with pytest.raises(lane.LabJobSpecError, match="spec_expired"):
        verify(signer, document, now=datetime.datetime(2027, 2, 1, tzinfo=datetime.timezone.utc))


# Caps and schema bounds ------------------------------------------------------------------------


def test_spec_above_the_per_spec_cap_is_refused():
    assert lane.PER_SPEC_CAP_MICROUSD == 100_000_000 and lane.DAILY_CAP_MICROUSD == 500_000_000
    lane.normalize_spec(spec(PACK, max_spend_microusd=lane.PER_SPEC_CAP_MICROUSD))
    with pytest.raises(lane.LabJobSpecError, match="max_spend_microusd_invalid"):
        lane.normalize_spec(spec(PACK, max_spend_microusd=lane.PER_SPEC_CAP_MICROUSD + 1))
    with pytest.raises(lane.LabJobSpecError, match="slot_cap_microusd_invalid"):
        lane.normalize_spec(spec(PACK, {**arm(), "slot_cap_microusd": lane.PER_SPEC_CAP_MICROUSD + 1}))


@pytest.mark.parametrize("field,value,reason", [
    ("repeats", 33, "repeats_invalid"),
    ("max_turns", lane.MAX_TURNS + 1, "max_turns_invalid"),
    ("canary", {"slots": [0, 1, 2], "require": "accepted_no_429"}, "canary_invalid"),
    ("route_max_concurrent", {"other@route": 4}, "route_max_concurrent_invalid"),
    ("expires_at", "2027-01-31", "expires_at_invalid"),
])
def test_schema_bounds(field, value, reason):
    with pytest.raises(lane.LabJobSpecError, match=reason):
        lane.normalize_spec(spec(PACK, **{field: value}))


def test_more_than_three_leases_per_slot_is_refused():
    body = spec(PACK)
    body["failure_policy"]["max_leases_per_slot"] = 4
    with pytest.raises(lane.LabJobSpecError, match="failure_policy_max_leases_per_slot_invalid"):
        lane.normalize_spec(body)


# Path mapping --------------------------------------------------------------------------------


def test_reasoning_null_is_refused_on_path_t():
    with pytest.raises(lane.LabJobSpecError, match="reasoning_required_on_path_t"):
        lane.normalize_spec(spec(PACK, arm("T", reasoning=None), purpose="training_generation"))


def test_tool_choice_is_refused_on_path_e():
    with pytest.raises(lane.LabJobSpecError, match="tool_choice_not_allowed_on_path_e"):
        lane.normalize_spec(spec(PACK, arm(tool_choice="auto")))


def test_path_must_fit_purpose_and_training_cannot_use_path_e():
    with pytest.raises(lane.LabJobSpecError, match="path_does_not_fit_purpose"):
        lane.normalize_spec(spec(PACK, arm("E"), purpose="training_generation"))
    with pytest.raises(lane.LabJobSpecError, match="training_use_needs_training_purpose"):
        lane.normalize_spec(spec(PACK, arm("E"), use="training_eligible"))


def test_tools_need_path_t():
    tooled = pack(case("a", "Look this up.", tools=[TOOL]))
    body = lane.normalize_spec(spec(tooled))
    with pytest.raises(lane.LabJobSpecError, match="tools_need_path_t"):
        lane.check_pack(body, tooled)


def test_every_path_e_wire_passes_the_vault_validator_on_every_turn():
    body = lane.normalize_spec(spec(PACK, arm(temperature="0.7", top_p="0.9", seed=7,
                                              reasoning={"effort": "high", "exclude": False})))
    normalized = lane.check_pack(body, PACK)
    history = []
    for turn in range(body["max_turns"]):
        wire = lane.build_wire(body, 0, normalized["cases"][0], history)
        check_evaluation_body(wire, len(lane.wire_bytes(wire)))
        assert lane.check_wire(body, 0, normalized["cases"][0], history, wire) == "eval-%d" % turn
        assert wire["temperature"] == 0.7 and wire["seed"] == 7 and "enforce_distillable_text" not in wire["provider"]
        history += [{"role": "assistant", "content": '{"a":%d}' % turn}, {"role": "user", "content": "next"}]
    with pytest.raises(lane.LabJobSpecError, match="turn_limit_reached"):
        lane.build_wire(body, 0, normalized["cases"][0], history)


def test_provider_default_reasoning_omits_the_field_on_path_e():
    body = lane.normalize_spec(spec(PACK))
    wire = lane.build_wire(body, 0, lane.check_pack(body, PACK)["cases"][0], [])
    assert "reasoning" not in wire and wire["provider"]["only"] == [ROUTE]


def test_every_path_t_wire_passes_the_training_validator_and_states_distillable_text():
    tooled = pack(case("a", "Look this up.", tools=[TOOL]))
    body = lane.normalize_spec(spec(tooled, arm("T", tool_choice="auto"), purpose="training_generation"))
    normalized = lane.check_pack(body, tooled)
    wire = lane.build_wire(body, 0, normalized["cases"][0], [])
    assert wire["provider"]["enforce_distillable_text"] is True and wire["tools"] == [TOOL]
    provider_inference.training_chat(lane.wire_bytes(wire), "generate-1")
    history = [{"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": '{"q":"x"}'}}]},
               {"role": "tool", "tool_call_id": "c1", "content": "result"}]
    follow = lane.build_wire(body, 0, normalized["cases"][0], history)
    assert lane.check_wire(body, 0, normalized["cases"][0], history, follow) == "generate-2"


def test_a_wire_the_vault_would_refuse_fails_the_pack_check():
    # Reasoning on with no room above the 1,024-token floor: the evaluation vault refuses it.
    body = lane.normalize_spec(spec(PACK, arm(max_tokens=512, reasoning={"effort": "high", "exclude": False})))
    with pytest.raises(lane.LabJobSpecError, match="wire_refused_by_path_e"):
        lane.check_pack(body, PACK)


# Slots ---------------------------------------------------------------------------------------


def test_slots_are_deterministic_sorted_and_idempotent():
    body = lane.normalize_spec(spec(PACK, arm(), arm(temperature="1")))
    normalized = lane.check_pack(body, PACK)
    first = lane.slots(body, normalized)
    assert first == lane.slots(body, lane.check_pack(body, pack(*reversed(PACK["cases"]))))
    assert len(first) == 2 * 2 * 2 and [s["slot"] for s in first] == list(range(8))
    assert [(s["case_sha256"], s["arm"], s["repeat"]) for s in first] == sorted(
        (s["case_sha256"], s["arm"], s["repeat"]) for s in first)
    assert len({s["job_id"] for s in first}) == 8
    assert first[0]["job_id"] == str(lane.job_id(lane.spec_sha256(body), 0))


# Policy gates --------------------------------------------------------------------------------


def test_training_rights_that_are_only_declared_are_refused():
    body = lane.normalize_spec(spec(PACK, arm("T"), purpose="training_generation", use="training_eligible"))
    with pytest.raises(lane.LabJobSpecError, match="content_source_unreviewed"):
        lane.check_sources(body)
    registry = {"authored-1": {"class": "synthetic_authored", "licence": "leadpoet-authored",
                               "training_permitted": False}}
    with pytest.raises(lane.LabJobSpecError, match="content_source_training_not_permitted"):
        lane.check_sources(body, registry)
    registry["authored-1"]["training_permitted"] = True
    lane.check_sources(body, registry)
    lane.check_sources(lane.normalize_spec(spec(PACK)))  # evaluation needs no training rights


def test_training_source_review_is_limited_to_the_verified_spec():
    body = lane.normalize_spec(spec(PACK, arm("T"), purpose="training_generation"))
    rights = {**SOURCES[0], "spec_hashes": (lane.spec_sha256(body),)}
    registry = {"authored-1": rights}
    lane.check_sources(body, registry)
    for changes in ({"experiment": "other"}, {"case_pack_sha256": "sha256:" + "3" * 64},
                    {"max_spend_microusd": 12345678}, {"expires_at": "2027-02-01T00:00:00Z"}):
        altered = {**body, **changes, lane.HASH_FIELD: lane.spec_sha256(body)}
        with pytest.raises(lane.LabJobSpecError, match="content_source_unreviewed"):
            lane.check_sources(altered, registry)
    with pytest.raises(lane.LabJobSpecError, match="content_source_unreviewed"):
        lane.check_sources(body, {"authored-1": {**rights, "spec_hashes": ()}})


def test_claiming_a_reviewed_name_does_not_authorize_other_training_inputs():
    body = lane.normalize_spec(spec(PACK, arm("T"), purpose="training_generation"))
    body["content_sources"][0]["id"] = "deepseek-contact-v1"
    with pytest.raises(lane.LabJobSpecError, match="content_source_unreviewed"):
        lane.check_sources(body)


def test_consent_is_fail_closed_until_reviewed_terms_exist():
    body = lane.normalize_spec(spec(PACK))
    consent = {"opt_in": True, "provider": "openrouter", "model": "*", "task_scope": "lab_research"}
    terms = "sha256:" + "1" * 64
    assert lane.SPEC_CONSENT_TERMS == {}
    assert not lane.consent_covers(body, consent, terms)
    reviewed = {terms: {"provider": "openrouter", "task_scope": "lab_research", "training": False}}
    assert lane.consent_covers(body, consent, terms, reviewed)
    assert not lane.consent_covers(body, {**consent, "task_scope": "sales_sandbox"}, terms, reviewed)
    training = lane.normalize_spec(spec(PACK, arm("T"), purpose="training_generation", use="training_eligible"))
    assert not lane.consent_covers(training, consent, terms, reviewed)


def test_a_private_identifier_anywhere_refuses_the_whole_pack():
    fingerprints = {lane.identifier_fingerprint("customer.example")}
    clean = lane.normalize_pack(PACK, {"content_sources": SOURCES})
    lane.scan_pack(clean, fingerprints)
    dirty = lane.normalize_pack(pack(case("a", "Email jo@Customer.example about it.")), {"content_sources": SOURCES})
    with pytest.raises(lane.LabJobSpecError, match="private_identifier_in_pack"):
        lane.scan_pack(dirty, fingerprints)
    with pytest.raises(lane.LabJobSpecError, match="private_fingerprints_missing"):
        lane.scan_pack(clean, set())


class _Catalog:
    def __init__(self, *, retention=False, distillable=True, parameters=("max_tokens", "response_format")):
        self.pages = {
            "https://openrouter.ai/api/v1/endpoints/zdr": [
                {"model_id": MODEL, "tag": ROUTE, "name": "DeepInfra | " + REVISION,
                 "safety_retention": retention, "status": 0}],
            "https://openrouter.ai/api/v1/models/" + MODEL + "/endpoints": {"id": MODEL, "endpoints": [
                {"tag": ROUTE, "status": 0, "model_id": MODEL, "name": "DeepInfra | " + REVISION,
                 "supported_parameters": list(parameters)}]},
            "https://openrouter.ai/api/v1/models?distillable=true": [
                {"id": MODEL, "canonical_slug": REVISION}] if distillable else [],
        }

    def __call__(self, request, timeout):
        payload = json.dumps({"data": self.pages[request.full_url]}).encode()

        class Response(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        return Response(payload)


def test_routes_need_strict_zdr_a_pinned_endpoint_and_training_permission():
    body = lane.normalize_spec(spec(PACK))
    assert ROUTE in str(lane.check_routes(body, open_url=_Catalog()))
    with pytest.raises(collection_prices.CatalogError, match="strict zero-retention"):
        lane.check_routes(body, open_url=_Catalog(retention=True))
    with pytest.raises(collection_prices.CatalogError, match="route lacks response_format"):
        lane.check_routes(body, open_url=_Catalog(parameters=("max_tokens",)))
    training = lane.normalize_spec(spec(PACK, arm("T", response_format=None), purpose="training_generation",
                                        use="training_eligible"))
    with pytest.raises(collection_prices.CatalogError, match="distillable"):
        lane.check_routes(training, open_url=_Catalog(distillable=False,
                                                      parameters=("max_tokens", "reasoning")))
    lane.check_routes(training, open_url=_Catalog(parameters=("max_tokens", "reasoning")))


def test_full_registration_gate():
    signer, document = signed(spec(PACK))
    body, normalized = lane.check_registration(
        document, PACK, public_key_der=signer.public_key_der, expected_public_key_hash=signer.public_key_hash,
        fingerprints={lane.identifier_fingerprint("customer.example")}, open_url=_Catalog(), now=NOW)
    assert lane.spec_sha256(body) == document[lane.HASH_FIELD]
    assert [c["case_id"] for c in normalized["cases"]] == [c["case_id"] for c in lane.normalize_pack(PACK, body)["cases"]]


def test_path_e_cases_open_with_exactly_system_and_user():
    alone = pack({**case("a", "x"), "messages": [{"role": "user", "content": "x"}]})
    body = lane.normalize_spec(spec(alone))
    with pytest.raises(lane.LabJobSpecError, match="path_e_case_needs_system_and_user"):
        lane.check_pack(body, alone)
    # Cases only open a conversation: model and tool turns come from history, so request ids match turns.
    with pytest.raises(lane.LabJobSpecError, match="case_messages_invalid"):
        lane.normalize_pack(pack({**case("a", "x"), "messages": case("a", "x")["messages"] + [
            {"role": "assistant", "content": "{}"}]}), {"content_sources": SOURCES})


def test_check_wire_refuses_any_wire_the_spec_does_not_build():
    body = lane.normalize_spec(spec(PACK))
    opening = lane.check_pack(body, PACK)["cases"][0]
    wire = lane.build_wire(body, 0, opening, [])
    for change in ({"model": "vendor/other"}, {"max_tokens": 8192},
                   {"provider": {**wire["provider"], "only": ["other/route"]}},
                   {"provider": {**wire["provider"], "max_price": {"prompt": 999, "completion": 999, "request": 0}}}):
        with pytest.raises(lane.LabJobSpecError, match="wire_differs_from_spec"):
            lane.check_wire(body, 0, opening, [], {**wire, **change})
    with pytest.raises(lane.LabJobSpecError, match="arm_index_invalid"):
        lane.check_wire(body, -1, opening, [], wire)


def test_one_call_above_the_slot_cap_is_refused():
    body = lane.normalize_spec(spec(PACK, {**arm(), "slot_cap_microusd": 1000}))
    with pytest.raises(lane.LabJobSpecError, match="call_liability_above_slot_cap"):
        lane.check_pack(body, PACK)


def test_path_t_is_always_held_to_training_rights():
    with pytest.raises(lane.LabJobSpecError, match="training_purpose_needs_training_use"):
        lane.normalize_spec(spec(PACK, arm("T"), purpose="training_generation", use="evaluation_only"))


def test_prices_a_float_cannot_carry_exactly_are_refused():
    assert lane.decimal_text(0.1, "p", lane.Decimal(0), lane.Decimal(1)) == "0.1"
    with pytest.raises(lane.LabJobSpecError, match="too_precise"):
        lane.decimal_text("0.1000000000000000000001", "p", lane.Decimal(0), lane.Decimal(1))


def test_consent_terms_without_a_task_scope_cover_nothing():
    body = lane.normalize_spec(spec(PACK))
    terms = "sha256:" + "2" * 64
    reviewed = {terms: {"provider": "openrouter", "training": False}}
    assert not lane.consent_covers(body, {"opt_in": True, "provider": "openrouter", "model": "*"}, terms, reviewed)


def test_subdomains_of_a_private_domain_are_refused():
    fingerprints = {lane.identifier_fingerprint("acme.com")}
    for text in ("See mail.acme.com today.", "Visit www.acme.com/about", "Write to a@eu.mail.acme.com"):
        dirty = lane.normalize_pack(pack(case("a", text)), {"content_sources": SOURCES})
        with pytest.raises(lane.LabJobSpecError, match="private_identifier_in_pack"):
            lane.scan_pack(dirty, fingerprints)
    lane.scan_pack(lane.normalize_pack(pack(case("a", "notacme.com is fine")), {"content_sources": SOURCES}),
                   fingerprints)


def test_a_wire_json_cannot_encode_is_a_clean_refusal():
    body = lane.normalize_spec(spec(PACK))
    opening = lane.check_pack(body, PACK)["cases"][0]
    wire = lane.build_wire(body, 0, opening, [])
    with pytest.raises(lane.LabJobSpecError, match="wire_invalid"):
        lane.check_wire(body, 0, opening, [], {**wire, "temperature": float("nan")})


# Pins ----------------------------------------------------------------------------------------


def _pins_for(body_without_pins, kind="content"):
    body = lane.normalize_spec(body_without_pins)
    normalized = lane.check_pack(body, PACK)
    pins = []
    for case_ in normalized["cases"]:
        wire = lane.build_wire(body, 0, case_, [])
        digest = lane.content_sha256(wire) if kind == "content" else lane.wire_sha256(wire)
        pins.append({"case_sha256": lane.case_sha256(case_), "arm": 0, "kind": kind, "sha256": digest})
    return pins


def test_specs_without_pins_keep_their_hash():
    body = spec(PACK, arm(temperature="0.7"))
    assert lane.spec_sha256({**body, "pins": []}) == lane.spec_sha256(body) == (
        "sha256:3f4ac2dd35fe22dd52d18bab6d58cece94d2d1dbc27797bf983b161f64f47290")


def test_content_digest_ignores_routing_billing_and_settings():
    case_ = lane.normalize_pack(PACK, {"content_sources": SOURCES})["cases"][0]
    one = lane.normalize_spec(spec(PACK, arm()))
    other = lane.normalize_spec(spec(PACK, {**arm(temperature="1", max_tokens=8192), "route": "nebius/fp8"},
                                     route_max_concurrent={MODEL + "@nebius/fp8": 4}))
    first, second = lane.build_wire(one, 0, case_, []), lane.build_wire(other, 0, case_, [])
    assert lane.wire_sha256(first) != lane.wire_sha256(second)
    assert lane.content_sha256(first) == lane.content_sha256(second)
    # Independent reproduction: sorted-key compact JSON of messages only (no tools on this case).
    plain = json.dumps({"messages": first["messages"]}, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    assert lane.content_sha256(first) == "sha256:" + hashlib.sha256(plain.encode()).hexdigest()


@pytest.mark.parametrize("kind", ["content", "wire"])
def test_matching_pins_pass_and_one_mismatch_refuses_the_spec(kind):
    base = spec(PACK)
    pins = _pins_for(base, kind)
    body = lane.normalize_spec({**base, "pins": pins})
    assert lane.spec_sha256(body) != lane.spec_sha256(base)
    lane.check_pack(body, PACK)
    bad = copy.deepcopy(pins)
    bad[0]["sha256"] = "sha256:" + "0" * 64
    with pytest.raises(lane.LabJobSpecError, match="pinned_%s_mismatch" % kind):
        lane.check_pack(lane.normalize_spec({**base, "pins": bad}), PACK)


def test_content_digest_definition_for_stored_bodies():
    stored = {"model": "x", "messages": [{"role": "user", "content": "Grüße, café ✓"}], "provider": {"only": ["r"]}}
    plain = json.dumps({"messages": stored["messages"]}, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=False, allow_nan=False).encode("utf-8")
    assert lane.content_sha256(stored) == "sha256:" + hashlib.sha256(plain).hexdigest()
    assert lane.content_sha256({**stored, "tools": []}) == lane.content_sha256({**stored, "tools": None}) == (
        lane.content_sha256(stored))
    assert lane.content_sha256({**stored, "tools": [TOOL]}) != lane.content_sha256(stored)
    for malformed in ({"model": "x"}, {**stored, "tools": {"type": "function"}}, {**stored, "tools": "x"}):
        with pytest.raises(lane.LabJobSpecError, match="content_request_invalid"):
            lane.content_sha256(malformed)


def test_pins_must_cover_every_case_of_a_pinned_arm():
    base = spec(PACK)
    with pytest.raises(lane.LabJobSpecError, match="pins_do_not_cover_every_case"):
        lane.check_pack(lane.normalize_spec({**base, "pins": _pins_for(base)[:1]}), PACK)


def test_pins_must_name_a_case_in_the_pack_and_a_real_arm_once():
    base = spec(PACK)
    pins = _pins_for(base)
    with pytest.raises(lane.LabJobSpecError, match="pin_case_unknown"):
        lane.check_pack(lane.normalize_spec({**base, "pins": pins + [dict(pins[0], case_sha256="sha256:" + "1" * 64)]}),
                        PACK)
    with pytest.raises(lane.LabJobSpecError, match="pin_invalid"):
        lane.normalize_spec({**base, "pins": [dict(pins[0], arm=1)]})
    with pytest.raises(lane.LabJobSpecError, match="pin_duplicate"):
        lane.normalize_spec({**base, "pins": [pins[0], dict(pins[0])]})
